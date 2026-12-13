"""Read-only view of the bot's own source code, for the ``inspect_source`` tool.

The model can list, search and read the Python source of the running
``sector_ai`` package, so it can check what the bot really does and describe a
fix in words. Nothing here writes, executes or connects anywhere.

Scope is the installed package directory and nothing else: that is the one
place the source exists in every deployment (a clone, ``pip install``, or the
container image, which deletes ``/app/src`` after installing). The repository's
``.env``, ``.git``, tests, docs and database files live outside it and cannot be
named. Inside it, only files with a source suffix are visible; dot-names,
``__pycache__``, symbolic links, junctions and anything that resolves outside
the package are refused, so a secret, database or log that ended up in the
directory is still out of reach. A deployment that ships no ``.py`` files
(bytecode only, a zip archive) has no source root, and the tool is not offered.
"""

import asyncio
import json
import logging
from functools import lru_cache
from pathlib import Path, PurePosixPath

from .tools import NONE, AgentTool

logger = logging.getLogger(__name__)

PACKAGE = "sector_ai"
#: The only file types the tool shows; everything else in the tree is invisible.
SOURCE_SUFFIXES = frozenset({".py", ".pyi", ".mako"})
MAX_PATH_CHARS = 300
MAX_QUERY_CHARS = 200
#: Larger files are not source anyone wrote by hand; they are skipped.
MAX_FILE_BYTES = 2_000_000
MAX_DEPTH = 8
MAX_FILES = 2000
MAX_SEARCH_MATCHES = 50
DEFAULT_READ_LINES = 200
MAX_READ_LINES = 400
MAX_MATCH_CHARS = 240
#: Room left under ``tool_result_max_chars`` so the result is never cut blindly.
RESULT_MARGIN = 64

OUT_OF_SCOPE = "That path is outside the readable source tree."
NOT_FOUND = "No such source file or directory. Use action=list to see the files."
UNAVAILABLE = "The bot's source code is not available in this deployment."


class SourceError(ValueError):
    """A request the tool refuses; the message is safe to show the model."""


@lru_cache(maxsize=1)
def source_root() -> Path | None:
    """The package directory, or None when the deployment carries no source."""
    try:
        root = Path(__file__).resolve().parent
        if root.name == PACKAGE and (root / "__init__.py").is_file():
            return root
    except (OSError, RuntimeError):
        pass
    return None


def _visible_name(name: str, *, directory: bool) -> bool:
    if not name or name.startswith(".") or name == "__pycache__":
        return False
    # Windows opens "x.py." and "x.py " as "x.py", and ":" names a data stream.
    if name != name.strip() or name.endswith(".") or any(char in name for char in ':\\/*?"<>|'):
        return False
    if any(ord(char) < 32 for char in name):
        return False
    return directory or PurePosixPath(name).suffix.lower() in SOURCE_SUFFIXES


def _request_parts(path) -> list[str]:
    """Split a model-supplied path into package-relative names, or refuse it."""
    if path is None:
        return []
    if not isinstance(path, str) or len(path) > MAX_PATH_CHARS:
        raise SourceError(f"path must be text of at most {MAX_PATH_CHARS} characters.")
    text = path.strip().replace("\\", "/")
    if text.startswith("/") or ":" in text or "\x00" in text:
        raise SourceError(OUT_OF_SCOPE)
    parts = [part for part in text.split("/") if part not in ("", ".")]
    # Tracebacks and repository paths say src/sector_ai/...; listings say sector_ai/...
    if parts[:2] == ["src", PACKAGE]:
        parts = parts[1:]
    if parts[:1] == [PACKAGE]:
        parts = parts[1:]
    if any(part == ".." for part in parts):
        raise SourceError(OUT_OF_SCOPE)
    return parts


def _plain(entry: Path) -> bool:
    """True for a real file or directory: no symlink, no junction, no alias."""
    try:
        return not entry.is_symlink() and entry.resolve(strict=True) == entry
    except (OSError, RuntimeError):
        return False


def _locate(root: Path, path) -> Path:
    """Resolve a requested path to a visible file or directory inside ``root``."""
    parts = _request_parts(path)
    current = root
    for index, part in enumerate(parts):
        if not _visible_name(part, directory=True):
            raise SourceError(OUT_OF_SCOPE)
        current = current / part
        # Not plain: missing, a link, or another spelling (case, short name) of a real entry.
        plain = _plain(current)
        if plain and current.is_dir():
            continue
        if index < len(parts) - 1:
            raise SourceError(NOT_FOUND)
        # The same answer whether or not a non-source file exists, so the tool
        # cannot be used to probe for a database, key or config file.
        if not _visible_name(part, directory=False):
            raise SourceError(OUT_OF_SCOPE)
        if not plain or not current.is_file():
            raise SourceError(NOT_FOUND)
    return current


def _display(root: Path, target: Path) -> str:
    return "/".join((PACKAGE, *target.relative_to(root).parts))


def _files(root: Path, start: Path) -> list[Path]:
    """Every visible source file at or under ``start``, in a stable order."""
    if start.is_file():
        return [start]
    found = []

    def walk(directory: Path, depth: int) -> None:
        try:
            entries = sorted(directory.iterdir(), key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            if len(found) >= MAX_FILES:
                return
            if not _plain(entry):
                continue
            if entry.is_dir():
                if depth < MAX_DEPTH and _visible_name(entry.name, directory=True):
                    walk(entry, depth + 1)
            elif entry.is_file() and _visible_name(entry.name, directory=False):
                found.append(entry)

    walk(start, 1)
    return found


def _read_lines(target: Path) -> list[str] | None:
    """The file's lines, or None when it is too large or unreadable."""
    try:
        if target.stat().st_size > MAX_FILE_BYTES:
            return None
        return target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


def _size(result: dict) -> int:
    return len(json.dumps(result, ensure_ascii=False))


def _largest(count: int, build, limit: int) -> dict | None:
    """``build(n)`` for the largest ``n <= count`` whose JSON fits ``limit``."""
    full = build(count)
    if _size(full) <= limit:
        return full
    best = None
    low, high = 0, count - 1
    while low <= high:
        middle = (low + high) // 2
        candidate = build(middle)
        if _size(candidate) <= limit:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def list_source(root: Path, path=None, *, limit: int) -> dict:
    start = _locate(root, path)
    entries = []
    for target in _files(root, start):
        lines = _read_lines(target)
        if lines is not None:
            entries.append({"path": _display(root, target), "lines": len(lines)})

    def build(count):
        result = {"status": "success", "root": _display(root, start), "files": entries[:count]}
        if count < len(entries):
            result.update(truncated=True, total_files=len(entries), note="Pass a subdirectory as path to see the rest.")
        return result

    return _largest(len(entries), build, limit) or {"status": "error", "error": "The tool result limit is too small."}


def search_source(root: Path, query, path=None, *, limit: int) -> dict:
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        raise SourceError(f"query must be 1-{MAX_QUERY_CHARS} characters of literal text to find.")
    start = _locate(root, path)
    needle = query.casefold()
    matches = []
    more = False
    for target in _files(root, start):
        for number, line in enumerate(_read_lines(target) or [], 1):
            if needle not in line.casefold():
                continue
            if len(matches) >= MAX_SEARCH_MATCHES:
                more = True
                break
            text = line.strip()
            if len(text) > MAX_MATCH_CHARS:
                text = text[:MAX_MATCH_CHARS] + "…"
            matches.append({"path": _display(root, target), "line": number, "text": text})
        if more:
            break

    def build(count):
        result = {"status": "success", "query": query, "matches": matches[:count]}
        if more or count < len(matches):
            result.update(truncated=True, note="More matches exist; narrow the query or pass a path.")
        return result

    return _largest(len(matches), build, limit) or {"status": "error", "error": "The tool result limit is too small."}


def read_source(root: Path, path, start_line=None, max_lines=None, *, limit: int) -> dict:
    if not isinstance(path, str) or not path.strip():
        raise SourceError("read needs the path of a source file.")
    for name, value, ceiling in (("start_line", start_line, None), ("max_lines", max_lines, MAX_READ_LINES)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1 or (ceiling and value > ceiling):
            raise SourceError(f"{name} must be a whole number from 1{f' to {ceiling}' if ceiling else ''}.")
    target = _locate(root, path)
    if target.is_dir():
        raise SourceError("That is a directory; use action=list for it.")
    lines = _read_lines(target)
    if lines is None:
        raise SourceError("That file is too large or cannot be read.")
    first = start_line or 1
    shown = _display(root, target)
    if first > max(len(lines), 1):
        raise SourceError(f"{shown} has only {len(lines)} lines.")
    # One very long line must not crowd out the rest, or fail to fit at all.
    width = max(80, min(1000, limit // 8))
    window = [
        f"{number}: {line if len(line) <= width else line[:width] + '…[line cut]'}"
        for number, line in enumerate(lines[first - 1 : first - 1 + (max_lines or DEFAULT_READ_LINES)], first)
    ]

    def build(count):
        result = {
            "status": "success",
            "path": shown,
            "start_line": first,
            "end_line": first + count - 1,
            "total_lines": len(lines),
            "content": "\n".join(window[:count]),
        }
        if first + count - 1 < len(lines):
            result["next_start_line"] = first + count
        return result

    result = _largest(len(window), build, limit) if window else build(0)
    if result is None or (window and result["end_line"] < first):
        return {"status": "error", "error": "The tool result limit is too small to show a line of this file."}
    return result


def inspect_source(root: Path, arguments: dict, *, limit: int) -> dict:
    """Run one read-only action; every refusal comes back as an error result."""
    action = arguments.get("action")
    try:
        # Every later check compares against fully resolved paths.
        root = root.resolve(strict=True)
        if action == "list":
            return list_source(root, arguments.get("path"), limit=limit)
        if action == "search":
            return search_source(root, arguments.get("query"), arguments.get("path"), limit=limit)
        if action == "read":
            return read_source(
                root, arguments.get("path"), arguments.get("start_line"), arguments.get("max_lines"), limit=limit
            )
    except SourceError as error:
        return {"status": "error", "error": str(error)}
    except (OSError, RuntimeError) as error:
        logger.warning("Source inspection failed: %s", error)
        return {"status": "error", "error": UNAVAILABLE}
    return {"status": "error", "error": "action must be list, search or read."}


def inspect_source_tool(context, root: Path) -> AgentTool:
    """Let the model read the bot's own source; it cannot change anything."""

    async def invoke(arguments):
        limit = context.settings.tool_result_max_chars - RESULT_MARGIN
        return await asyncio.to_thread(inspect_source, root, arguments, limit=limit)

    return AgentTool(
        "inspect_source",
        "Read this bot's own source code (the installed sector_ai Python package), read-only, to check what the bot "
        "can actually do or to find the cause of a bug and propose a fix in words. action=list shows the source "
        "files with their line counts, action=search finds a literal, case-insensitive string, and action=read "
        "returns numbered lines of one file (continue with next_start_line). Nothing can be changed or run, and "
        "configuration, secrets, logs and chat data are not part of it.",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "search", "read"]},
                "path": {
                    "type": "string",
                    "maxLength": MAX_PATH_CHARS,
                    "description": "File or directory such as sector_ai/agent.py. Required for read; optional "
                    "scope for list and search.",
                },
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_CHARS,
                    "description": "Literal text to find; required for search.",
                },
                "start_line": {"type": "integer", "minimum": 1, "description": "First line to read; default 1."},
                "max_lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_READ_LINES,
                    "description": f"Lines to read; default {DEFAULT_READ_LINES}.",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        effects=NONE,
    )
