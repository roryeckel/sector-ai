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
import os
import stat
from functools import lru_cache
from pathlib import Path, PurePosixPath

from .tools import NONE, AgentTool

logger = logging.getLogger(__name__)

PACKAGE = "sector_ai"
#: The only file types the tool shows; everything else in the tree is invisible.
SOURCE_SUFFIXES = frozenset({".py", ".pyi", ".mako"})
MAX_PATH_CHARS = 300
#: stat.FILE_ATTRIBUTE_REPARSE_POINT: a Windows symbolic link, junction or other redirection.
REPARSE_POINT = 0x400
MAX_QUERY_CHARS = 200
#: Larger files are not source anyone wrote by hand; they are skipped.
MAX_FILE_BYTES = 2_000_000
MAX_DEPTH = 8
MAX_FILES = 2000
#: Directory entries one request may look at, whether or not they are source.
MAX_ENTRIES = 10_000
#: Bytes one list or search may read in total; the package is about 2 MB.
MAX_SCAN_BYTES = 32_000_000
WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "123456789\u00b9\u00b2\u00b3"}
)
MAX_SEARCH_MATCHES = 50
DEFAULT_READ_LINES = 200
MAX_READ_LINES = 400
MAX_MATCH_CHARS = 240
#: Room left under ``tool_result_max_chars`` so the result is never cut blindly.
RESULT_MARGIN = 64
#: One result takes at most this fraction of the model's context window,
#: counting source code at about three characters per token.
WINDOW_SHARE = 8
#: All results of one turn together take at most this fraction of it.
TURN_SHARE = 4
CHARS_PER_TOKEN = 3
MIN_RESULT_CHARS = 1000
#: With fewer input tokens than this (the context window less the reserved
#: output) the tool is not offered: its schema and results would crowd out the
#: conversation.
SOURCE_MIN_WINDOW = 8192

OUT_OF_SCOPE = "That path is outside the readable source tree."
NOT_FOUND = "No such source file or directory. Use action=list to see the files."
UNAVAILABLE = "The bot's source code is not available in this deployment."


class SourceError(ValueError):
    """A request the tool refuses; the message is safe to show the model."""


@lru_cache(maxsize=1)
def source_root() -> Path | None:
    """The package directory, or None when the deployment carries no source."""
    try:
        # The directory this module was loaded from, resolved as a directory: a
        # source.py that is itself a link must not move the root to its target.
        root = Path(__file__).parent.resolve(strict=True)
        if root.name == PACKAGE and _plain(root / "__init__.py") and (root / "__init__.py").is_file():
            return root
    except (OSError, RuntimeError):
        pass
    return None


def _visible_name(name: str, *, directory: bool) -> bool:
    if not name or name.startswith(".") or name.lower() == "__pycache__":
        return False
    # Refused before anything touches the file system: Windows opens these as devices.
    if name.split(".")[0].rstrip(" ").upper() in WINDOWS_DEVICES:
        return False
    # Windows opens "x.py." and "x.py " as "x.py", and ":" names a data stream.
    if name != name.strip() or name.endswith(".") or any(char in name for char in ':\\/*?"<>|'):
        return False
    # Control characters, and the surrogates a non-UTF-8 file name decodes to,
    # which could not be written into a result.
    if not name.isprintable():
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
    # Measured as the tool shows it, so every path it returns is accepted back.
    if len("/".join((PACKAGE, *parts))) > MAX_PATH_CHARS:
        raise SourceError(f"path must be text of at most {MAX_PATH_CHARS} characters.")
    return parts


def _plain(entry: Path, scan: "_Scan | None" = None) -> bool:
    """True for a real file or directory: no symlink, no junction, no alias."""
    try:
        # A link or Windows junction is refused by looking at the entry itself,
        # before anything follows it: its target may be anywhere, a network
        # share included.
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & REPARSE_POINT:
            return False
        # Compared as text: Windows paths compare equal across letter case, which
        # would let AGENT.PY or __PYCACHE__ stand in for the real name.
        return str(entry.resolve(strict=True)) == str(entry)
    except (OSError, RuntimeError):
        # Not a link that is left out on purpose: the entry could not be examined.
        if scan is not None:
            scan.complete = False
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


class _Scan:
    """What one list or search has used. ``complete`` turns False when a limit left something out."""

    def __init__(self):
        self.entries = 0
        self.files = 0
        self.bytes = 0
        self.complete = True
        #: Set once the file or byte limit is reached: nothing further is opened.
        self.stopped = False

    def stop(self) -> None:
        self.complete = False
        self.stopped = True


def _files(root: Path, start: Path, scan: _Scan):
    """Yield visible source files at or under ``start`` in a stable order, within the scan limits."""
    if start.is_file():
        if len(_display(root, start)) > MAX_PATH_CHARS:
            scan.complete = False
        else:
            yield start
        return

    def walk(directory: Path, depth: int):
        if scan.entries >= MAX_ENTRIES:
            # Its contents cannot be counted without spending more than allowed.
            scan.complete = False
            return
        names = []
        try:
            with os.scandir(directory) as entries:
                while True:
                    # Checked before the next entry is fetched, so the limit is
                    # the work done; at exactly the limit the rest is unknown.
                    if scan.entries >= MAX_ENTRIES:
                        scan.complete = False
                        break
                    entry = next(entries, None)
                    if entry is None:
                        break
                    scan.entries += 1
                    names.append(entry.name)
        except OSError:
            scan.complete = False
            return
        # The entries that were admitted are still used; only what lies beyond them is lost.
        for name in sorted(names):
            if scan.stopped:
                return
            entry = directory / name
            if not _visible_name(name, directory=True):
                continue
            if scan.bytes >= MAX_SCAN_BYTES or scan.files >= MAX_FILES:
                # Before the entry is even examined. Something that might be
                # source is left, so the result is incomplete.
                scan.stop()
                return
            if not _plain(entry, scan):
                continue
            if entry.is_dir():
                if depth >= MAX_DEPTH:
                    scan.complete = False
                else:
                    yield from walk(entry, depth + 1)
            elif entry.is_file() and _visible_name(name, directory=False):
                if len(_display(root, entry)) > MAX_PATH_CHARS:
                    # A path the tool would not accept back is not offered.
                    scan.complete = False
                    continue
                scan.files += 1
                yield entry

    yield from walk(start, 1)


def _read_lines(target: Path, scan: _Scan | None = None) -> list[str] | None:
    """The file's lines, or None when it is too large, unreadable or not a regular file."""
    lines = _read(target, scan)
    if lines is None and scan is not None:
        # A file left out, whatever the reason, makes a listing or search partial:
        # an empty result must not read as proof that something does not exist.
        scan.complete = False
    return lines


def _read(target: Path, scan: _Scan | None) -> list[str] | None:
    if scan is not None and scan.bytes >= MAX_SCAN_BYTES:
        scan.stop()
        return None
    # The path was checked a moment ago. Where the platform can, open it without
    # following a link put there since, and judge the opened file, not the name.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(target, flags)
    except OSError:
        return None
    data = b""
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
            return None
        if scan is not None and scan.bytes + info.st_size > MAX_SCAN_BYTES:
            scan.stop()
            return None
        # Never past the size just checked: a file that grows meanwhile is read up to there.
        while len(data) < info.st_size:
            chunk = os.read(descriptor, info.st_size - len(data))
            if not chunk:
                break
            data += chunk
    except OSError:
        return None
    finally:
        os.close(descriptor)
        if scan is not None:
            scan.bytes += len(data)
    # Only real line breaks count, so line numbers match an editor's.
    lines = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return lines[:-1] if lines[-1] == "" else lines


SCAN_CUT = "Incomplete: a size limit was reached or something could not be read. Pass a narrower path."
TOO_SMALL = "The tool result limit is too small for this."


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


def _whole(name: str, value, ceiling: int | None = None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or (ceiling and value > ceiling):
        raise SourceError(f"{name} must be a whole number from 1{f' to {ceiling}' if ceiling else ''}.")
    return value


def list_source(root: Path, path=None, start=None, *, limit: int) -> dict:
    first = _whole("start", start) or 1
    top = _locate(root, path)
    scan = _Scan()
    entries = []
    for target in _files(root, top, scan):
        lines = _read_lines(target, scan)
        if lines is not None:
            entries.append({"path": _display(root, target), "lines": len(lines)})
    if first > max(len(entries), 1):
        # A count is only stated when the scan established it.
        raise SourceError(f"There are only {len(entries)} files here." if scan.complete else SCAN_CUT)
    page = entries[first - 1 :]

    def build(count):
        result = {"status": "success", "root": _display(root, top), "files": page[:count]}
        if first > 1 or count < len(page):
            result["start"] = first
        if count < len(page):
            # Continue the same listing, so files directly in a directory are reachable too.
            result.update(truncated=True, next_start=first + count)
        if scan.complete:
            result["total_files"] = len(entries)
        else:
            # Not a total: the scan itself stopped early.
            result.update(truncated=True, note=SCAN_CUT)
        return result

    result = _largest(len(page), build, limit)
    if result is None or (page and not result["files"]):
        return {"status": "error", "error": TOO_SMALL}
    return result


def search_source(root: Path, query, path=None, *, limit: int) -> dict:
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        raise SourceError(f"query must be 1-{MAX_QUERY_CHARS} characters of literal text to find.")
    top = _locate(root, path)
    needle = query.casefold()
    scan = _Scan()
    matches = []
    more = False
    for target in _files(root, top, scan):
        for number, line in enumerate(_read_lines(target, scan) or [], 1):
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
        elif not scan.complete:
            result.update(truncated=True, note=SCAN_CUT)
        return result

    result = _largest(len(matches), build, limit)
    if result is None or (matches and not result["matches"]):
        return {"status": "error", "error": TOO_SMALL}
    return result


def read_source(root: Path, path, start=None, max_lines=None, *, limit: int) -> dict:
    if not isinstance(path, str) or not path.strip():
        raise SourceError("read needs the path of a source file.")
    first = _whole("start", start) or 1
    wanted = _whole("max_lines", max_lines, MAX_READ_LINES) or DEFAULT_READ_LINES
    target = _locate(root, path)
    if target.is_dir():
        raise SourceError("That is a directory; use action=list for it.")
    lines = _read_lines(target)
    if lines is None:
        raise SourceError("That file is too large or cannot be read.")
    shown = _display(root, target)
    if first > max(len(lines), 1):
        raise SourceError(f"{shown} has only {len(lines)} lines.")
    # One very long line must not crowd out the rest, or fail to fit at all.
    width = max(80, min(1000, limit // 8))
    window = [
        f"{number}: {line if len(line) <= width else line[:width] + '…[line cut]'}"
        for number, line in enumerate(lines[first - 1 : first - 1 + wanted], first)
    ]

    def build(count):
        result = {
            "status": "success",
            "path": shown,
            "start": first,
            "end": first + count - 1,
            "total_lines": len(lines),
            "content": "\n".join(window[:count]),
        }
        if first + count - 1 < len(lines):
            result["next_start"] = first + count
        return result

    result = _largest(len(window), build, limit) if window else build(0)
    if result is None or (window and result["end"] < first):
        return {"status": "error", "error": TOO_SMALL}
    return result


def inspect_source(root: Path, arguments: dict, *, limit: int) -> dict:
    """Run one read-only action; every refusal comes back as an error result."""
    action = arguments.get("action")
    try:
        # The root is fixed at startup; if it is gone or has become a link
        # since, nothing is read through it.
        if not _plain(root) or not root.is_dir():
            return {"status": "error", "error": UNAVAILABLE}
        if action == "list":
            return list_source(root, arguments.get("path"), arguments.get("start"), limit=limit)
        if action == "search":
            return search_source(root, arguments.get("query"), arguments.get("path"), limit=limit)
        if action == "read":
            return read_source(
                root, arguments.get("path"), arguments.get("start"), arguments.get("max_lines"), limit=limit
            )
    except SourceError as error:
        return {"status": "error", "error": str(error)}
    except (OSError, RuntimeError) as error:
        logger.warning("Source inspection failed: %s", error)
        return {"status": "error", "error": UNAVAILABLE}
    return {"status": "error", "error": "action must be list, search or read."}


def result_limit(context) -> int:
    """Characters one result may take: the configured cap, and a share of the model's window."""
    limit = context.settings.tool_result_max_chars - RESULT_MARGIN
    # The newest tool results cannot be compacted away before the model reads
    # them, so one read must leave room for the conversation and a second read.
    # The window is the one already known: this tool never asks the server.
    # What counts is the room for input, after any reserved output.
    room = context.chat_input_room(context.known_context_budget())
    return max(MIN_RESULT_CHARS, min(limit, room * CHARS_PER_TOKEN // WINDOW_SHARE))


def turn_limit(context) -> int:
    """Characters all source results of one turn may take together."""
    room = context.chat_input_room(context.known_context_budget())
    return max(result_limit(context), room * CHARS_PER_TOKEN // TURN_SHARE)


TURN_SPENT = (
    "This turn has already read as much source as fits the context window. Answer from what you have read; "
    "more can be read in a later turn."
)


def inspect_source_tool(context, root: Path) -> AgentTool:
    """Let the model read the bot's own source; it cannot change anything."""

    # The tools are built once per turn, so this counts the turn's source results.
    # A batch of tool calls and its results cannot be compacted apart, so together
    # they must leave room for the conversation and the answer.
    used = 0

    async def invoke(arguments):
        nonlocal used
        remaining = turn_limit(context) - used
        if used and remaining < MIN_RESULT_CHARS:
            return {"status": "error", "error": TURN_SPENT}
        limit = min(result_limit(context), max(remaining, MIN_RESULT_CHARS))
        result = await asyncio.to_thread(inspect_source, root, arguments, limit=limit)
        used += _size(result)
        return result

    # Kept short: every chat request carries this schema.
    return AgentTool(
        "inspect_source",
        "Read this bot's own source code (the installed sector_ai package), read-only: check what the bot can "
        "really do, or find a bug and propose a fix in words. list shows files, search finds literal text, read "
        "returns numbered lines; continue with next_start. It cannot change or run anything and sees no "
        "configuration, secrets or chat data.",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "search", "read"]},
                "path": {
                    "type": "string",
                    "maxLength": MAX_PATH_CHARS,
                    "description": "File or directory, e.g. sector_ai/agent.py.",
                },
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_CHARS,
                    "description": "Literal text for search.",
                },
                "start": {"type": "integer", "minimum": 1, "description": "First line (read) or file (list)."},
                "max_lines": {"type": "integer", "minimum": 1, "maximum": MAX_READ_LINES},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        # Not served from the turn's result cache: a repeated call must pass
        # the turn budget like any other, or repeats would fill the window.
        cacheable=False,
        effects=NONE,
    )
