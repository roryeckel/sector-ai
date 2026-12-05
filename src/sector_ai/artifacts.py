"""Shared source handling for generated code and visual artifacts."""

import re

from .logging_utils import redact_for_user
from .settings import Settings


def source_excerpt(source: str, settings: Settings, *, tool_result: bool = False) -> tuple[str, bool]:
    # Redact the whole source first, so a secret straddling the cut cannot
    # leave an unrecognized prefix in the stored excerpt.
    source = redact_for_user(source, settings, json_escaped=True)
    limit = settings.artifact_history_max_chars
    if tool_result:
        limit = min(limit, settings.tool_result_max_chars // 2)
    return source[:limit], len(source) > limit


def artifact_source_fields(key: str, source: str, settings: Settings) -> dict:
    excerpt, truncated = source_excerpt(source, settings, tool_result=True)
    fields = {key: excerpt} if excerpt else {}
    if truncated:
        fields.update(source_truncated=True, source_chars=len(source))
    return fields


DEFAULT_HTML_FILENAME = "Website.html"
_FILENAME_HEADER = re.compile(r"\[\[filename:[ \t]*(.*?)\]\]", re.IGNORECASE)
_SAFE_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,95}")
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9]", re.IGNORECASE)
_CODE_FENCE = re.compile(r"[ \t]*(`{3,})([\w.+#-]*)[ \t]*\r?")

_CODE_LANGUAGE_EXTENSIONS = {
    language: extension
    for extension, languages in (
        ("py", "python py python3"), ("js", "javascript js"), ("jsx", "jsx"),
        ("ts", "typescript ts"), ("tsx", "tsx"), ("sh", "sh bash shell"),
        ("zsh", "zsh"), ("fish", "fish"), ("ps1", "powershell ps1 pwsh"),
        ("c", "c"), ("cpp", "cpp c++ cxx"), ("cs", "csharp cs c#"),
        ("java", "java"), ("kt", "kotlin kt"), ("swift", "swift"), ("go", "go golang"),
        ("rs", "rust rs"), ("rb", "ruby rb"), ("php", "php"), ("pl", "perl pl"),
        ("lua", "lua"), ("r", "r"), ("sql", "sql"), ("json", "json"),
        ("yaml", "yaml yml"), ("toml", "toml"), ("ini", "ini"), ("xml", "xml"),
        ("html", "html"), ("css", "css"), ("scss", "scss"), ("svg", "svg"),
        ("md", "markdown md"), ("txt", "text plaintext txt"),
        ("dart", "dart"), ("zig", "zig"), ("ex", "elixir ex"), ("hs", "haskell hs"),
    )
    for language in languages.split()
}
_CODE_EXTENSIONS = set(_CODE_LANGUAGE_EXTENSIONS.values()) | {
    "cjs", "mjs", "cts", "mts", "cc", "h", "hpp", "kts", "yml", "htm", "rst", "vue", "svelte", "tex",
}


def split_filename_header(text: str) -> tuple[str | None, str]:
    """Take optional filename metadata from the first line, not the payload."""
    head, _, source = text.lstrip("\r\n").partition("\n")
    match = _FILENAME_HEADER.fullmatch(head.strip())
    return (match[1].strip() or None, source) if match else (None, text)


def _safe_filename(name: str | None) -> str | None:
    if not isinstance(name, str) or not _SAFE_FILENAME.fullmatch(name) or name.endswith((" ", ".")):
        return None
    if _WINDOWS_DEVICE.fullmatch(name.split(".", 1)[0].rstrip()):
        return None
    return name


def code_filename(suggestion: str | None, language: str = "") -> str:
    """Accept a source extension or infer one from the Markdown fence."""
    name = _safe_filename(suggestion)
    extension = _CODE_LANGUAGE_EXTENSIONS.get(language.lower(), "txt")
    if name:
        _, dot, suffix = name.rpartition(".")
        if dot and suffix.lower() in _CODE_EXTENSIONS:
            return name
        if not dot:
            if name.lower() in {"dockerfile", "makefile"}:
                return name
            return f"{name}.{extension}"
    return f"Code.{extension}"


def html_filename(suggestion: str | None) -> str:
    """Only send generated pages with a real HTML extension."""
    name = _safe_filename(suggestion)
    if not name:
        return DEFAULT_HTML_FILENAME
    stem, dot, suffix = name.rpartition(".")
    if not dot:
        return f"{name}.html"
    if suffix.lower() in {"html", "htm"}:
        return f"{stem}.html"
    return DEFAULT_HTML_FILENAME


def unfence_code(text: str) -> tuple[str, str]:
    """Return source and language without stripping code indentation."""
    head, opening, body = text.strip("\r\n").partition("\n")
    match = _CODE_FENCE.fullmatch(head)
    if not opening or not match:
        return text, ""
    source, newline, tail = body.rpartition("\n")
    return (source + newline, match[2]) if tail.strip() == match[1] else (text, "")
