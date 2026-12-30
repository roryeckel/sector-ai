"""Documents as extracted text in the shared transcript.

A user message keeps its caption in ``content`` and its documents as records
in ``additional_kwargs["documents"]``. Every text projection (prompts,
compaction, engagement, token fingerprints) renders one marker line per
document, and the extracted text follows the message content, so the caption
the user actually wrote stays first. Only an allowlisted file type is
extracted; other documents are recorded with a marker so the model can say so.

A document record holds:

* ``id``, ``file_id`` - Telegram identifiers, kept like photos'.
* ``file_name`` - sanitized when the record is built, and re-sanitized when
  a record is rendered, so a persisted or hand-built record cannot regress.
* ``mime_type`` - as Telegram reported it.
* ``size`` - as Telegram reported it, until the file is downloaded: then the
  bytes downloaded, which ``measured_size`` also holds. Only a downloaded
  file has ``measured_size`` (``0`` for an empty one, its ``size`` then as
  reported), so a ``size`` without it is a declaration.
* ``format`` - ``pdf``, ``docx`` or ``text``; absent when unsupported.
* ``status`` - ``pending`` (metadata only), ``extracted``, ``failed`` or
  ``unsupported``; ``error`` explains a failure in a few words.
* ``pages``/``pages_extracted`` - PDF only; how many pages the file has and
  how many were read (a page left unread by the page cap is not read, a
  blank page beyond an exhausted character budget counts as read once it
  was probed and found empty).
* ``text``/``characters``/``truncated`` - the extracted text; ``characters``
  is the measured length of the extracted text when nothing was left
  unread (None when the read stopped early, pages remain unread, or a page
  failed — except text files, which are fully decoded first and always
  know their full length), and ``truncated`` says whether the character
  budget cut anything.
* ``fence`` - a random tag drawn at extraction. The lines that open and
  close the rendered text carry it, so text inside a file cannot forge the
  end of its own block: it would have to guess the tag.

The original bytes are never kept: extraction is one-way, and the transcript
carries text only.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import unicodedata
import xml.parsers.expat as expat
import zipfile
from io import BytesIO
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import httpx
import pypdfium2 as pdfium

from .errors import StoreStopped
from .gifs import message_animation
from .logging_utils import unexpected_error_reason

logger = logging.getLogger(__name__)

PDF_MIME_TYPE = "application/pdf"
DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
#: Overall bound for one loader call, which runs while the conversation lock
#: is held: a stalled download cannot stall the whole chat.
DOCUMENT_LOAD_TIMEOUT = 120.0
#: Plain text, Markdown, tabular and structured-data extensions.
TEXT_EXTENSIONS = frozenset(
    {".txt", ".text", ".log", ".md", ".markdown", ".mdx", ".csv", ".tsv", ".json", ".jsonl", ".ndjson"}
)
#: Source code and configuration extensions, read as plain text.
CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyw",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".kt",
        ".kts",
        ".scala",
        ".swift",
        ".c",
        ".h",
        ".cpp",
        ".cc",
        ".cxx",
        ".hpp",
        ".hh",
        ".cs",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".pl",
        ".pm",
        ".lua",
        ".r",
        ".jl",
        ".ex",
        ".exs",
        ".erl",
        ".hrl",
        ".hs",
        ".clj",
        ".cljc",
        ".edn",
        ".dart",
        ".vue",
        ".svelte",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".html",
        ".htm",
        ".xhtml",
        ".xml",
        ".xsl",
        ".dtd",
        ".sql",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".ps1",
        ".psm1",
        ".bat",
        ".cmd",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".properties",
        ".env",
        ".makefile",
        ".mk",
        ".gradle",
        ".cmake",
        ".dockerfile",
        ".tf",
        ".tfvars",
        ".hcl",
        ".proto",
        ".graphql",
        ".gql",
        ".diff",
        ".patch",
        ".tex",
        ".ipynb",
    }
)
#: Structured types without a recognizable extension, plus the text/* family.
TEXT_MIME_TYPES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/javascript",
        "application/typescript",
        "application/x-yaml",
        "application/yaml",
        "application/toml",
        "application/x-sh",
        "application/x-python",
        "application/sql",
        "application/xhtml+xml",
    }
)
WORDPROCESSING_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
#: A text box carries the same content in a ``mc:Choice`` and a
#: ``mc:Fallback`` branch; only the choice is read.
MARKUP_COMPATIBILITY_URI = "http://schemas.openxmlformats.org/markup-compatibility/2006"
#: A DOCX archive with far more entries than this is treated as hostile.
MAX_ARCHIVE_ENTRIES = 10000
#: A DOCX body with more elements than this is treated as hostile: a body
#: of millions of empty ``<w:p/>`` compresses well and holds no text, so
#: only an element ceiling stops it before it burns CPU.
MAX_XML_ELEMENTS = 500000
#: Structural nesting (paragraphs, cells, rows, tables) deeper than this is
#: treated as hostile; Word never writes anything close to it.
MAX_XML_DEPTH = 256
#: Bytes of central directory allowed per permitted entry: real entries
#: take well under this, so a directory larger than the entry cap allows
#: is hostile whatever count the archive claims.
MAX_DIRECTORY_BYTES_PER_ENTRY = 1024

#: PDFium is not thread-safe (its own metadata: "Inherently not
#: thread-safe"), so every in-process pdfium call (SVG rasterisation, and
#: the extraction function when called directly) holds this lock. Uploaded
#: PDFs are not parsed in this process at all: see ``_read_pdf_isolated``.
PDFIUM_LOCK = threading.Lock()

#: A PDF's cost is not bounded by its size: pdfium decompresses and parses a
#: page's whole content stream inside one native call, so a file under 1 MB
#: can take gigabytes and minutes. Uploaded PDFs are therefore parsed in a
#: child process that is killed after this many seconds...
PDF_WORKER_TIMEOUT = 30.0
#: ...and cannot commit more memory than this (a Job Object on Windows,
#: ``RLIMIT_AS`` elsewhere).
PDF_WORKER_MEMORY_LIMIT = 1024 * 1024 * 1024
#: At most this many PDF workers run at once, across all chats, so the
#: memory limit above also bounds the total.
PDF_WORKER_SLOTS = threading.BoundedSemaphore(2)


#: Characters that would let a file name forge marker lines or mislead a
#: reader: line separators, brackets and bidirectional/zero-width marks.
INVISIBLE_NAME_CHARS = frozenset("[]\u200b\u200c\u200d\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff")
#: Unicode categories that are invisible or unstable in a file name: format
#: characters (more bidirectional and zero-width marks), line/paragraph
#: separators, private use and unassigned code points.
CONTROL_NAME_CATEGORIES = frozenset({"Cf", "Zl", "Zp", "Co", "Cn"})


def flatten_name_text(name: str) -> str:
    """Make a name's text safe for marker rendering, one character at a time.

    NFKC first: fullwidth brackets (``［``) and other compatibility forms
    normalize to the ASCII characters that actually forge markers, so one
    rule covers their look-alikes. Control characters, format characters,
    brackets and separators then become spaces; path separators are left for
    the caller, which knows whether they are meaningful.
    """
    normalized = unicodedata.normalize("NFKC", name)
    return "".join(
        " "
        if (
            ord(char) < 32
            or 0x7F <= ord(char) <= 0x9F
            or char in INVISIBLE_NAME_CHARS
            or unicodedata.category(char) in CONTROL_NAME_CATEGORIES
            or char in "[]\u301a\u301b"
        )
        else char
        for char in normalized
    )


def safe_filename(name: str) -> str:
    """Flatten a sender-chosen file name so it cannot forge marker lines.

    Line breaks, control characters, brackets and bidirectional/zero-width
    marks would let one file name add extra marker lines, fake a
    ``[document ...]`` marker or mislead a reader about its extension, so
    they are flattened; path separators become underscores. The name is also
    capped, since it is metadata, not content.
    """
    cleaned = flatten_name_text(name).replace("\\", "_").replace("/", "_")
    return " ".join(cleaned.split())[:120] or "document"


#: Whole file names (dotfiles and extensionless configs) read as plain text;
#: ``Path.suffix`` cannot see these, so they are matched by name.
TEXT_FILE_NAMES = frozenset({".env", ".makefile", ".dockerfile", "makefile", "dockerfile"})


def _classify(file_name: str, mime_type: str) -> str | None:
    """The supported format for a file name and MIME type, or None.

    A recognized extension decides: a ``notes.txt`` sent with a wrong or
    generic MIME type stays text, and only a missing or unrecognized
    extension falls back to the MIME type (``text/*`` and a few structured
    types count as text).
    """
    path = Path(file_name) if file_name else None
    extension = path.suffix.lower() if path else ""
    name = path.name.lower() if path else ""
    if extension == ".pdf":
        return "pdf"
    if extension == ".docx":
        return "docx"
    if extension in TEXT_EXTENSIONS or extension in CODE_EXTENSIONS or name in TEXT_FILE_NAMES:
        return "text"
    mime = (mime_type or "").lower()
    if mime == PDF_MIME_TYPE:
        return "pdf"
    if mime == DOCX_MIME_TYPE:
        return "docx"
    if mime.startswith("text/") or mime in TEXT_MIME_TYPES:
        return "text"
    return None


def _identifiable(media) -> bool:
    """A real Telegram media object, not an arbitrary attribute on a mock."""
    return any(isinstance(getattr(media, attribute, None), str) for attribute in ("file_id", "file_unique_id"))


def document_record(message) -> dict | None:
    """Metadata-only record, enough to render a marker without downloading."""
    from .chat_metadata import attachment_access

    document = getattr(message, "document", None)
    if document is None or not _identifiable(document) or message_animation(message) is not None:
        return None
    file_name = getattr(document, "file_name", None)
    mime_type = getattr(document, "mime_type", None)
    fmt = _classify(
        file_name if isinstance(file_name, str) else "",
        mime_type if isinstance(mime_type, str) else "",
    )
    record = {"type": "document"}
    if fmt is not None:
        record["format"] = fmt
    identifier = getattr(document, "file_unique_id", None) or getattr(document, "file_id", None)
    if isinstance(identifier, str) and identifier:
        record["id"] = identifier
    # A later edit can fetch a still image sent as a file.
    file_id = getattr(document, "file_id", None)
    if isinstance(file_id, str) and file_id:
        record["file_id"] = file_id
    if isinstance(file_name, str) and file_name.strip():
        record["file_name"] = safe_filename(file_name)
    if isinstance(mime_type, str) and mime_type:
        record["mime_type"] = mime_type
    size = getattr(document, "file_size", None)
    if type(size) is int and size > 0:
        record["size"] = size
    # A SKILL.md upload is a pending skill draft, never ordinary document text:
    # if it reaches an ordinary record (an edit replacing another attachment),
    # its record is a content-free placeholder and is never downloaded/extracted.
    if is_skill_import_document(message):
        record["status"] = "failed"
        record["error"] = "not extracted"
        return record
    # A supported file stays "pending" until its turn downloads and extracts
    # it; an unsupported one is final, so no download is ever attempted.
    record["status"] = "pending" if fmt is not None else "unsupported"
    if is_image_document(record):
        record.update(attachment_access(message))
    return record


def document_source(record: dict) -> dict:
    """What ``load_documents`` takes from a document, by its record: any record of it states this, so none keeps a copy.

    The file, the format it is classified as (``_classify``: its name's
    extension, else its MIME type, so another name or MIME type classified
    alike is the same read), and the size the limit judges.
    """
    return {key: record.get(key) for key in ("id", "format", "size")}


def document_inputs(source: dict, settings, measured: int | None = None) -> dict:
    """A ``document_source`` as it takes effect: two with the same inputs are read alike.

    The size limit counts by its outcome. The size is ``measured``, the one
    an earlier load downloaded (the same bytes, whatever a version
    declares), else the declared one.
    """
    size = source["size"] if measured is None else measured
    return {
        "id": source["id"],
        "format": source["format"],
        "too_large": (size or 0) > int(settings.document_max_bytes),
    }


def message_document_records(message) -> list[dict]:
    """The document records attached to a stored message, if any."""
    records = getattr(message, "additional_kwargs", {}).get("documents") or []
    return [record for record in records if isinstance(record, dict)] if isinstance(records, list) else []


def has_document(message) -> bool:
    """Whether the message carries a document that is not a GIF animation."""
    document = getattr(message, "document", None)
    return document is not None and _identifiable(document) and message_animation(message) is None


#: The Agent Skills convention's filename for a skill definition document.
SKILL_DOCUMENT_FILENAME = "skill.md"


def is_skill_import_document(message) -> bool:
    """Whether a message carries a single document named SKILL.md (case-insensitive).

    This is deliberately a filename check on Telegram document metadata, not
    command parsing: the document handler receives every uploaded document and
    routes this one before normal extraction. The basename is taken from either
    path separator because Telegram preserves sender-chosen file names.
    """
    document = getattr(message, "document", None)
    if document is None or not _identifiable(document) or message_animation(message) is not None:
        return False
    file_name = getattr(document, "file_name", None)
    if not isinstance(file_name, str):
        return False
    normalized = unicodedata.normalize("NFKC", file_name).replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1]
    return basename.casefold() == SKILL_DOCUMENT_FILENAME


_SKILL_PLACEHOLDER_KEYS = frozenset(
    {"type", "format", "id", "file_id", "file_name", "mime_type", "size", "measured_size", "status", "error"}
)


def is_skill_import_placeholder(record) -> bool:
    """Whether a document record is the content-free placeholder for a SKILL.md draft."""
    return (
        isinstance(record, dict)
        and record.get("type") == "document"
        and record.get("status") == "failed"
        and record.get("error") == "not extracted"
        and set(record) <= _SKILL_PLACEHOLDER_KEYS
    )


def _normalize_text(text: str) -> str:
    """Windows and classic Mac line endings become ``\\n``; NUL bytes vanish."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


#: Control characters that mean "not plain text": C0 outside the usual line
#: and tab marks, and the whole C1 range.
_BINARY_TEXT = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f]")


def _cap_text(text: str, max_chars: int) -> tuple[str, bool, int]:
    """The capped text, whether the cap cut it, and its full length."""
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars], True, len(text)
    return text, False, len(text)


#: Opening brackets a marker line could start with or be mistaken for: the
#: ASCII one, every code point NFKC maps to it, and the square, corner,
#: angle, lenticular and tortoise-shell look-alikes a reader would take for
#: one. Only a bracket followed by a marker word counts (see
#: ``MARKER_WORDS``), so including the corner and angle brackets that open
#: ordinary CJK or math text costs nothing.
MARKER_BRACKETS = frozenset("[［﹇⁅⟦⟬⦋⦍⦏⦗⹕⹗❲【〔〖〘〚︗︹︻﹝⎡⌈「｢⸢⟨〈〈")
_MARKER_BRACKET = re.compile("[" + "".join(re.escape(char) for char in sorted(MARKER_BRACKETS)) + "]")
#: The words the bot's own bracketed lines start with: the envelope, media
#: markers, the document fence and the engagement/edit notes. Every one of
#: them is followed by more text (``[photo, …``, ``[document: …``,
#: ``[telegram {…``), never by the closing bracket, so ``[telegram]`` (a TOML
#: section) or ``[Document](url)`` (a link) are not markers. The compaction
#: transcript's role labels are the exception: ``[human] text``.
MARKER_WORDS = re.compile(
    r"(?:telegram|document|photo|gif|voice|audio|sticker|extracted text|end of extracted text|"
    r"message edited|non-text|truncated)(?![a-z\]])"
    r"|(?:human|ai|system|tool)\] "
)
#: Letters and symbols that render as blank space, which ``isspace`` and the
#: format/mark categories below do not cover.
BLANK_CHARACTERS = frozenset("ᅟᅠ឴឵⠀ㅤﾠ")
#: Categories that are invisible ahead of a bracket: format characters,
#: combining marks, controls, private use, unassigned and separators.
INVISIBLE_CATEGORIES = frozenset({"Cf", "Mn", "Me", "Cc", "Co", "Cn", "Zs", "Zl", "Zp"})
#: Visible characters after a bracket collected to recognize a marker word:
#: enough for the longest word. Invisible padding is skipped without
#: counting, so no amount of it pushes the word out of reach, and only these
#: few characters are ever normalized.
MARKER_PROBE_CHARS = 40
#: Dash look-alikes NFKC leaves alone, mapped so ``[non‑text`` matches.
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—−﹣－", "-"))


def _invisible(char: str) -> bool:
    return char.isspace() or char in BLANK_CHARACTERS or unicodedata.category(char) in INVISIBLE_CATEGORIES


def _marker_probe(segment: str, start: int) -> str:
    """The visible text after a bracket, normalized for matching a marker word.

    Invisible characters are skipped (a whitespace run becomes one space),
    then the short result is NFKC-normalized and case-folded, and anything
    invisible those produce — the combining dot ``İ`` folds into — is
    dropped again, so fullwidth letters, padding and case do not hide the
    word. Linear in the segment, and only ``MARKER_PROBE_CHARS`` visible
    characters are ever normalized.
    """
    kept = []
    visible = 0
    space = False
    for char in segment[start:]:
        if char.isspace():
            # Kept only between visible characters: a trailing line
            # boundary is not text.
            space = bool(kept)
            continue
        if _invisible(char):
            continue
        if space:
            kept.append(" ")
            space = False
        kept.append(char)
        visible += 1
        if visible >= MARKER_PROBE_CHARS:
            break
    probe = unicodedata.normalize("NFKC", "".join(kept)).casefold().translate(_DASHES)
    probe = "".join(" " if part.isspace() else part for part in probe if part.isspace() or not _invisible(part))
    return re.sub(" {2,}", " ", probe).strip()


def _marker_bracket(segment: str) -> int | None:
    """The offset of a forged marker's opening bracket in a line segment.

    The first visible character must be a bracket, and the visible text
    after it must start with a marker word (see ``_marker_probe``).
    """
    for index, char in enumerate(segment):
        if char in MARKER_BRACKETS:
            return index if MARKER_WORDS.match(_marker_probe(segment, index + 1)) else None
        if not _invisible(char):
            return None
    return None


def _defang_markers(text: str) -> str:
    """Neuter lines in extracted text that imitate the bot's own markers.

    A line whose first visible character is an opening bracket followed by
    a marker word (``[telegram``, ``[document:``, ``[photo``, ``[end of
    extracted text from`` …) could pose as the envelope, a media marker or
    a fence, so that leading bracket becomes a parenthesis. "Visible" skips
    whitespace, zero-width and format characters, combining marks and
    blank-rendering letters; every Unicode line boundary starts a new
    segment; look-alike brackets and fullwidth letters count. Ordinary
    bracketed lines — TOML tables, JSON arrays, Markdown links, log levels —
    are left exactly as they are. Each replacement is one code point for
    one, so the text keeps its length and the work is linear. The fence
    does not rely on this: its lines carry a random tag the text cannot know.
    """
    if not _MARKER_BRACKET.search(text):
        return text
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if not _MARKER_BRACKET.search(line):
            continue
        offset = 0
        changed = line
        # Each Unicode line boundary starts a segment; ``keepends`` keeps
        # the offsets, so each bracket is replaced in place.
        for segment in line.splitlines(keepends=True):
            position = _marker_bracket(segment)
            if position is not None:
                at = offset + position
                changed = changed[:at] + "(" + changed[at + 1 :]
            offset += len(segment)
        lines[index] = changed
    return "\n".join(lines)


def _read_pdf(data: bytes, settings) -> tuple[int, int, str, bool, int | None]:
    """Extract text from up to ``document_max_pages`` PDF pages, in order.

    Page-level failures (a damaged page, an unsupported encoding) yield no
    text for that page instead of failing the whole file, and leave the
    record's length unknown; a file no reader can open fails here so the
    record can say why. Reading stops once ``document_max_chars``
    characters have been read — extraction is budgeted, so a small file
    whose text streams decompress to megabytes cannot be materialised just
    to cap it afterwards. Page separators count against the budget, and the
    budget counts raw pdfium characters: a page that held more characters
    than the remaining budget marks the record truncated even if
    normalization (line endings, NUL removal) would have let the shorter
    text fit. The third return value is the measured length of the
    extracted text when the whole file was read, and None when the read
    stopped early, pages remain unread, or a page failed.
    """
    max_pages = int(settings.document_max_pages)
    max_chars = int(settings.document_max_chars)
    with PDFIUM_LOCK:
        try:
            pdf = pdfium.PdfDocument(BytesIO(data))
        except Exception as error:
            raise ValueError("corrupt or password-protected PDF") from error
        try:
            total = len(pdf)
            page_count = min(total, max_pages) if max_pages > 0 else total
            parts = []
            used = 0
            extracted = 0
            truncated = False
            stopped = False
            damaged = False
            for index in range(page_count):
                if max_chars > 0 and used >= max_chars:
                    # The budget is spent; whether text was really lost is
                    # decided by the probe after the loop.
                    stopped = True
                    break
                raw = ""
                available = 0
                wanted = 0
                page = None
                try:
                    page = pdf[index]
                    try:
                        textpage = page.get_textpage()
                        try:
                            # count_chars() first: a count beyond the page makes
                            # pdfium walk off its active range. One character
                            # past the remaining budget says whether this page
                            # alone already overflows it.
                            available = textpage.count_chars()
                            if max_chars <= 0:
                                wanted = available
                            else:
                                wanted = min(available, max_chars - used + 1)
                            raw = textpage.get_text_range(0, wanted) if wanted > 0 else ""
                        finally:
                            textpage.close()
                    except Exception:
                        raw = ""
                        available = 0
                        wanted = 0
                        damaged = True
                except Exception:
                    raw = ""
                    available = 0
                    wanted = 0
                    damaged = True
                finally:
                    if page is not None:
                        page.close()
                extracted = index + 1
                if wanted < available:
                    # The page held more raw characters than the budget could
                    # take. Normalization may have made the kept text fit, but
                    # the page was read only in part: never call it complete.
                    part = _normalize_text(raw)
                    separator = 2 if parts else 0
                    if part and (max_chars <= 0 or used + separator < max_chars):
                        take = len(part) if max_chars <= 0 else min(len(part), max_chars - used - separator)
                        if take > 0:
                            parts.append(part[:take])
                            used += separator + take
                    truncated = True
                    break
                part = _normalize_text(raw)
                if not part:
                    continue
                separator = 2 if parts else 0  # the join between page texts
                if max_chars > 0 and used + separator + len(part) > max_chars:
                    take = max_chars - used - separator
                    if take > 0:
                        parts.append(part[:take])
                    truncated = True
                    break
                parts.append(part)
                used += separator + len(part)
            if stopped and not truncated:
                # The budget is spent and nothing has been dropped so far.
                # Whether the remaining pages lose text is probed cheaply:
                # a page with no text layer loses nothing, so a file whose
                # budget was filled by complete pages is still complete.
                for probe_index in range(extracted, page_count):
                    page = None
                    try:
                        page = pdf[probe_index]
                        textpage = page.get_textpage()
                        try:
                            if textpage.count_chars() > 0:
                                truncated = True
                                break
                        finally:
                            textpage.close()
                    except Exception:
                        # A page that cannot be opened may hold unseen text.
                        truncated = True
                        break
                    finally:
                        if page is not None:
                            page.close()
                else:
                    # Every remaining page is textless: nothing was lost.
                    extracted = page_count
        finally:
            pdf.close()
    text = _defang_markers(_normalize_text("\n\n".join(parts)))
    if max_chars > 0 and len(text) > max_chars:
        # The per-page budget should have prevented this; never overstate.
        text = text[:max_chars]
        truncated = True
    characters = None if truncated or damaged or extracted < total else len(text)
    return total, extracted, text, truncated, characters


def _limit_worker_resources(memory_limit: int, cpu_seconds: int) -> None:
    """Cap this (child) process's memory and CPU time before it reads a PDF."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_uint64)
                for name in ("Reads", "Writes", "Others", "ReadBytes", "WriteBytes", "OtherBytes")
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job_object_limit_process_time = 0x2
        job_object_limit_process_memory = 0x100
        job_object_extended_limit_information = 9
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = job_object_limit_process_memory | job_object_limit_process_time
        limits.BasicLimitInformation.PerProcessUserTimeLimit = cpu_seconds * 10_000_000
        limits.ProcessMemoryLimit = memory_limit
        if not kernel32.SetInformationJobObject(
            job, job_object_extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
        if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
        # The handle is deliberately left open: the job lives as long as
        # this process does.
    else:
        import resource

        # A host may already impose lower hard limits, which a process can
        # never raise: tighten, never loosen. macOS does not enforce
        # RLIMIT_AS and some versions refuse to set it at all; there the
        # memory limit is skipped and the wall-clock timeout and RLIMIT_CPU
        # still apply. Anywhere else, a limit that cannot be set fails closed.
        for kind, wanted in ((resource.RLIMIT_AS, memory_limit), (resource.RLIMIT_CPU, cpu_seconds)):
            _soft, hard = resource.getrlimit(kind)
            value = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
            try:
                resource.setrlimit(kind, (value, value))
            except (ValueError, OSError):
                if kind == resource.RLIMIT_AS and sys.platform == "darwin":
                    continue
                raise


def _pdf_worker_main(argv=None, stdin=None, stdout=None) -> int:
    """Child-process entry point: read a PDF from stdin, write JSON to stdout.

    The limits are applied before a single byte of the PDF is read, and a
    worker that cannot apply them refuses to parse at all (fail closed,
    with its own reason, so a host problem does not read as a bad file). A
    readable failure (a corrupt file) is reported as ``{"error": ...}``; a
    file that exceeds the limits kills the process instead, which the
    parent reports as too complex.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    max_pages, max_chars, memory_limit, cpu_seconds = (int(value) for value in arguments[:4])
    try:
        _limit_worker_resources(memory_limit, cpu_seconds)
    except Exception as error:
        result = {"error": "the PDF reader could not limit its resources", "detail": str(error)[:200]}
    else:
        data = (stdin if stdin is not None else sys.stdin.buffer).read()
        settings = SimpleNamespace(document_max_pages=max_pages, document_max_chars=max_chars)
        try:
            total, extracted, text, truncated, characters = _read_pdf(data, settings)
            result = {
                "pages": total,
                "pages_extracted": extracted,
                "text": text,
                "truncated": truncated,
                "characters": characters,
            }
        except ValueError as error:
            result = {"error": str(error)}
    out = stdout if stdout is not None else sys.stdout.buffer
    out.write(json.dumps(result).encode("utf-8"))
    out.flush()
    return 0


#: The child imports only this module (stdlib, pypdfium2 and ``gifs``).
_PDF_WORKER_CODE = "import sys; from sector_ai.documents import _pdf_worker_main; sys.exit(_pdf_worker_main())"
#: Environment variables the child keeps: what the OS and the interpreter
#: need to start (a relocated or shared-libpython build needs its home and
#: library path). Everything else (the bot token, API keys) stays out of the
#: process that parses hostile files with native code. ``COVERAGE_*`` lets a
#: coverage run measure the child; it carries no secrets.
_WORKER_ENVIRONMENT = frozenset(
    {
        "PATH",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "PYTHONHOME",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
    }
)
#: Bytes of stderr kept from a failed worker, for the log line.
_WORKER_STDERR_TAIL = 4096
#: stderr text that means the interpreter never got to the PDF.
_STARTUP_FAILURES = ("ModuleNotFoundError", "ImportError", "Fatal Python error")


def _worker_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if name.upper() in _WORKER_ENVIRONMENT or name.upper().startswith("COVERAGE_")
    }


def _worker_code(code: str) -> str:
    """``code`` prefixed so the child can import this very package.

    The package's directory is added to the child's ``sys.path`` only when
    the interpreter does not already have it — a wheel install's
    site-packages is already there and must not move ahead of the standard
    library — and never through ``PYTHONPATH``, so nothing else the parent
    could see (its working directory included) reaches the child.
    """
    root = str(Path(__file__).resolve().parent.parent)
    return (
        "import os, sys; "
        f"root = {root!r}; "
        "known = {os.path.normcase(os.path.abspath(entry)) for entry in sys.path if entry}; "
        "sys.path.insert(0, root) if os.path.normcase(root) not in known else None; " + code
    )


def _drain(stream, limit: int, chunks: list, overflow: threading.Event, *, tail: bool = False) -> None:
    """Read a pipe to its end, keeping at most ``limit`` bytes.

    stdout keeps its head and flags an overflow (the answer is then
    discarded); stderr keeps its tail, which is where an error ends up.
    """
    kept = 0
    while chunk := stream.read(65536):
        if tail:
            chunks.append(chunk)
            kept += len(chunk)
            while chunks and kept - len(chunks[0]) >= limit:
                kept -= len(chunks.pop(0))
        elif kept + len(chunk) > limit:
            overflow.set()
        else:
            chunks.append(chunk)
            kept += len(chunk)


def _read_pdf_isolated(data: bytes, settings) -> tuple[int, int, str, bool, int | None]:
    """``_read_pdf`` in a killable, memory-capped child process.

    Blocking; runs in a worker thread (the caller holds a worker slot). The
    child runs with ``-P`` (no working-directory imports) and a minimal
    environment, is killed when it outlives ``PDF_WORKER_TIMEOUT``, and a
    child that dies (the memory cap makes allocation fail) is reported as a
    PDF too complex to read. Nothing the child says is trusted in size: its
    answer is read up to what ``document_max_chars`` can need, and the text
    is re-capped here.
    """
    if getattr(sys, "frozen", False):
        # A packaged build's ``sys.executable`` is the bot itself, not an
        # interpreter that can run the worker.
        raise ValueError("PDF reading is not available in this build")
    max_chars = int(settings.document_max_chars)
    # JSON escapes can make a character up to 12 bytes (a surrogate pair).
    stdout_limit = (max_chars if max_chars > 0 else 1_000_000) * 12 + 4096
    process = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-c",
            _worker_code(_PDF_WORKER_CODE),
            str(int(settings.document_max_pages)),
            str(max_chars),
            str(PDF_WORKER_MEMORY_LIMIT),
            str(int(PDF_WORKER_TIMEOUT) + 1),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_worker_environment(),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    overflow = threading.Event()
    readers = [
        threading.Thread(target=_drain, args=(process.stdout, stdout_limit, out_chunks, overflow), daemon=True),
        threading.Thread(
            target=_drain,
            args=(process.stderr, _WORKER_STDERR_TAIL, err_chunks, overflow),
            kwargs={"tail": True},
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()
    # The deadline covers everything, the stdin write included: a child
    # that never reads cannot block this thread past it.
    killed = threading.Event()

    def kill() -> None:
        if process.poll() is not None:
            return  # it finished on its own just as the deadline came
        killed.set()
        process.kill()

    timer = threading.Timer(PDF_WORKER_TIMEOUT, kill)
    timer.daemon = True
    timer.start()
    try:
        try:
            process.stdin.write(data)
        except OSError:
            pass  # the child stopped reading (it refused to start); its answer says why
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
        process.wait()
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
        for reader in readers:
            # Bounded: only a process that inherited the pipes could keep
            # them open past the child's exit.
            reader.join(timeout=5)
    if killed.is_set() and process.returncode != 0:
        raise ValueError("the PDF took too long to read")
    stdout = b"".join(out_chunks)
    try:
        result = json.loads(stdout) if process.returncode == 0 and stdout and not overflow.is_set() else None
    except ValueError:
        result = None
    if not isinstance(result, dict):
        stderr = b"".join(err_chunks).decode("utf-8", "replace")
        if any(marker in stderr for marker in _STARTUP_FAILURES):
            # The interpreter never reached the PDF: a host problem, not
            # a hostile file, and it must not read like one.
            logger.error("The PDF worker could not start (exit %s): %s", process.returncode, stderr[-500:])
            raise ValueError("the PDF reader could not start")
        logger.warning(
            "The PDF worker exited with %s%s: %s",
            process.returncode,
            " (answer too large)" if overflow.is_set() else "",
            stderr[-500:],
        )
        raise ValueError("the PDF is too complex to read")
    if "error" in result:
        if result.get("detail"):
            logger.warning("The PDF worker could not start: %s", result["detail"])
        raise ValueError(str(result["error"]))
    pages, extracted, text = int(result["pages"]), int(result["pages_extracted"]), str(result["text"])
    truncated = bool(result["truncated"])
    characters = result.get("characters")
    characters = characters if type(characters) is int else None
    if max_chars > 0 and len(text) > max_chars:
        # The child's caps should have prevented this; never overstate.
        text, truncated, characters = text[:max_chars], True, None
    return pages, extracted, text, truncated, characters


async def _acquire_pdf_slot() -> None:
    """Wait for a PDF worker slot without tying up a thread while waiting.

    Polled, so it works on any event loop and a cancelled wait holds
    nothing. The slot is released by the worker thread when it finishes.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + PDF_WORKER_TIMEOUT
    while not PDF_WORKER_SLOTS.acquire(blocking=False):
        if loop.time() >= deadline:
            raise ValueError("too many PDFs are being read right now")
        await asyncio.sleep(0.05)


def _consume_abandoned(job) -> None:
    """Mark an abandoned job's error as seen, so asyncio does not log it."""
    if not job.cancelled():
        job.exception()


def _in_slot(function, *args):
    """Run ``function`` in a worker thread and give the slot back after."""
    try:
        return function(*args)
    finally:
        PDF_WORKER_SLOTS.release()


#: How an uploaded PDF is read; tests swap in the in-process reader.
_extract_pdf = _read_pdf_isolated


def _reject_dtd(*_args) -> None:
    """Raised from expat handlers: the exception aborts and leaves the parse."""
    raise ValueError("the document declares XML entities")


class _ElementCeiling(Exception):
    """Raised to stop the parse when a body has too many elements."""


def _check_archive_directory(data: bytes) -> None:
    """Reject an archive whose central directory is too big to walk.

    Run before ``zipfile`` walks the central directory: an archive with
    hundreds of thousands of entries would otherwise build that many
    ``ZipInfo`` objects before the entry cap could be applied. ``zipfile``
    walks the directory by its byte size, not its entry count, so both are
    checked — a forged count of 1 cannot hide a 13 MB directory. ZIP64 is
    rejected outright: its locator makes ``zipfile`` replace both fields
    with 64-bit ones read elsewhere, and Word never needs it.
    """
    tail = data[-(65536 + 22) :]
    position = tail.rfind(b"PK\x05\x06")
    if position < 0 or len(tail) - position < 22:
        return  # not a ZIP at all; ``zipfile`` says so
    entries = int.from_bytes(tail[position + 10 : position + 12], "little")
    directory_size = int.from_bytes(tail[position + 12 : position + 16], "little")
    start = len(data) - len(tail) + position
    if (
        entries > MAX_ARCHIVE_ENTRIES
        or directory_size > MAX_ARCHIVE_ENTRIES * MAX_DIRECTORY_BYTES_PER_ENTRY
        # ``zipfile`` looks for the ZIP64 locator exactly 20 bytes back.
        or (start >= 20 and data[start - 20 : start - 16] == b"PK\x06\x07")
    ):
        raise ValueError("the DOCX archive has too many entries")


class _DocxTextReader:
    """A streaming state machine for the text of a DOCX body.

    No element tree is ever built. expat callbacks fold paragraphs, cells,
    rows and tables into text as the XML streams past, and every buffer is
    bounded by the character budget: a paragraph stops collecting once it
    holds all that can still fit, and structured text (cells, rows, tables)
    is trimmed the same way, so a compressed element bomb — a small upload
    whose body is millions of empty ``<w:p/>`` — cannot allocate hundreds
    of megabytes before the budget is consulted. An element ceiling stops a
    no-text bomb before it burns CPU; when text was already read, hitting
    the ceiling is truncation rather than failure. With no tree to walk,
    deeply nested XML cannot exhaust the Python stack either, and
    structural nesting beyond ``MAX_XML_DEPTH`` is rejected; the innermost
    paragraph is tracked on its own stack, so no callback ever walks the
    nesting (a deep cell stack cannot make each tab cost O(depth)). A ``DOCTYPE``
    or entity declaration raises instead of expanding, whatever the
    encoding, because the handlers see every one of them. Text boxes that
    carry a ``mc:Fallback`` branch are read once, from the ``Choice``.
    """

    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars
        self.blocks: list[str] = []
        self.used = 0
        self.elements = 0
        self.in_text = 0
        self.run_depth = 0
        self.fallback_depth = 0
        self.overflow = False
        # Frames for the elements that structure text; runs and wrappers
        # carry none. Each frame is [kind, payload, length, full].
        self.stack = [["root", None, 0, False]]
        # The open paragraph frames, innermost last (also on ``stack``).
        self.paragraphs = []

    def _paragraph(self):
        """The innermost paragraph frame, or None when there is none."""
        return self.paragraphs[-1] if self.paragraphs else None

    def _open(self, kind: str) -> None:
        if len(self.stack) > MAX_XML_DEPTH:
            raise ValueError("the DOCX XML is nested too deeply")
        frame = [kind, [], 0, False]
        self.stack.append(frame)
        if kind == "p":
            self.paragraphs.append(frame)

    def _close(self):
        frame = self.stack.pop()
        if frame[0] == "p":
            self.paragraphs.pop()
        return frame

    def start(self, tag, _attributes) -> None:
        self.elements += 1
        if self.elements > MAX_XML_ELEMENTS:
            raise _ElementCeiling
        if tag == WORDPROCESSING_URI + "}t":
            self.in_text += 1
        elif tag == WORDPROCESSING_URI + "}p":
            self._open("p")
        elif tag == WORDPROCESSING_URI + "}tc":
            self._open("tc")
        elif tag == WORDPROCESSING_URI + "}tr":
            self._open("tr")
        elif tag == WORDPROCESSING_URI + "}tbl":
            self._open("tbl")
        elif tag == WORDPROCESSING_URI + "}r":
            self.run_depth += 1
        elif tag == MARKUP_COMPATIBILITY_URI + "}Fallback":
            self.fallback_depth += 1
        elif tag in (WORDPROCESSING_URI + "}tab", WORDPROCESSING_URI + "}br", WORDPROCESSING_URI + "}cr"):
            # Content tabs, line and column breaks live in runs; a ``w:tab``
            # in paragraph properties only defines a tab stop.
            if self.run_depth > 0 and self.fallback_depth == 0 and not self.overflow:
                paragraph = self._paragraph()
                if paragraph is not None:
                    paragraph[1].append("\t" if tag.endswith("tab") else "\n")
                    paragraph[2] += 1

    def _fold(self, frame) -> None:
        """Fold a closed frame's text into its parent, or emit it at root."""
        kind, payload = frame[0], frame[1]
        if kind == "p":
            text = "".join(payload)
        elif kind == "tc":
            # A cell's paragraphs join with spaces; blanks vanish.
            text = " ".join(part for part in payload if part)
        elif kind == "tr":
            text = "\t".join(payload)
        else:
            text = "\n".join(payload)
        parent = self.stack[-1]
        if parent[0] == "tc":
            # A paragraph or table nested in a cell reads as part of it,
            # in document order. A table keeps its tabs: stripping them
            # would drop a leading empty cell and shift its columns.
            self._feed(parent, text.strip("\n") if kind == "tbl" else text.strip())
        elif parent[0] == "tr":
            # A row keeps its empty cells, so columns stay aligned.
            self._feed(parent, text, keep_empty=kind == "tc")
        elif parent[0] in ("p", "tbl"):
            # A paragraph nested in a paragraph (a text box inside a run of
            # the outer one) merges into it, like a run would.
            self._feed(parent, text)
        else:
            self._emit(text)

    def end(self, tag) -> None:
        if tag == WORDPROCESSING_URI + "}t":
            self.in_text -= 1
        elif tag == WORDPROCESSING_URI + "}r":
            self.run_depth -= 1
        elif tag == MARKUP_COMPATIBILITY_URI + "}Fallback":
            self.fallback_depth -= 1
        elif tag in (
            WORDPROCESSING_URI + "}p",
            WORDPROCESSING_URI + "}tc",
            WORDPROCESSING_URI + "}tr",
            WORDPROCESSING_URI + "}tbl",
        ):
            self._fold(self._close())

    def character_data(self, data: str) -> None:
        if not self.in_text or self.fallback_depth or self.overflow:
            return
        paragraph = self._paragraph()
        if paragraph is None:
            return
        paragraph[1].append(data)
        paragraph[2] += len(data)
        if 0 < self.max_chars and paragraph[2] > self.max_chars - self.used + 1:
            # A single run can be megabytes; the buffer stops at the budget
            # and everything after it in this paragraph is dropped, so the
            # budget — not the file size — bounds the memory held.
            kept = "".join(paragraph[1])[: self.max_chars - self.used + 1]
            paragraph[1] = [kept]
            paragraph[2] = len(kept)
            paragraph[3] = True
            self.overflow = True

    def _feed(self, parent, text: str, keep_empty: bool = False) -> None:
        """Add structured text to a frame, bounded by the character budget.

        Text that only partly fits is cut to the room left rather than
        dropped, so a cell cut by the budget still carries the row and
        table read before it. Once the budget is spent, nothing more
        (empty cells included) is added.
        """
        if 0 < self.max_chars:
            room = max(0, self.max_chars - self.used - parent[2])
            if len(text) > room:
                text = text[:room]
                self.overflow = True
        if not text and (self.overflow or not keep_empty):
            return
        parent[1].append(text)
        parent[2] += len(text)

    def _emit(self, text: str) -> None:
        """Add one body block, counting the joiner against the budget."""
        if not text.strip():
            return
        separator = 1 if self.blocks else 0  # the newline join between blocks
        if 0 < self.max_chars and self.used + separator + len(text) > self.max_chars:
            take = self.max_chars - self.used - separator
            if take > 0:
                self.blocks.append(text[:take])
                self.used = self.max_chars
            self.overflow = True
            return
        self.blocks.append(text)
        self.used += separator + len(text)

    def flush(self) -> None:
        """Fold frames still open when the parse was cut short into blocks.

        Only runs after an element ceiling: the buffered text is folded
        innermost-first through the same budgeted path as a closing tag, so
        the content read before the ceiling survives in document order.
        """
        while len(self.stack) > 1:
            self._fold(self._close())


def _read_docx(data: bytes, settings) -> tuple[str, bool, int | None]:
    """Extract paragraph text (and simple tables) from a DOCX body.

    The archive is untrusted: its central directory's entry count and byte
    size are checked before ``zipfile`` walks it (ZIP64 is rejected), only
    the compressions whose decompressed output stays bounded are accepted (CPython bounds deflate reads; a bzip2 or LZMA
    chunk can expand gigabytes inside one ``read()`` call), the body is
    read in chunks so its declared and actual size are both bounded, and
    DTDs are rejected at the parser level (a byte-prefix scan alone would
    be bypassable with a long prolog or a re-encoded body). Extraction
    stops at ``document_max_chars``, counting the separators, and never
    materialises the body or its text beyond what the budget can keep; the
    full length is only reported when it was actually measured.
    """
    limit = int(settings.document_max_bytes)
    max_chars = int(settings.document_max_chars)
    _check_archive_directory(data)
    try:
        archive = zipfile.ZipFile(BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ValueError("not a valid DOCX archive") from error
    reader = _DocxTextReader(max_chars)
    parser = expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = True
    parser.StartElementHandler = reader.start
    parser.EndElementHandler = reader.end
    parser.CharacterDataHandler = reader.character_data
    parser.StartDoctypeDeclHandler = _reject_dtd
    parser.EntityDeclHandler = _reject_dtd
    truncated = False
    with archive:
        names = archive.namelist()
        if len(names) > MAX_ARCHIVE_ENTRIES:
            raise ValueError("the DOCX archive has too many entries")
        if "word/document.xml" not in names:
            raise ValueError("not a Word document")
        info = archive.getinfo("word/document.xml")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            # Word only writes deflate or stored; anything else turns the
            # chunked read into an unbounded decompression.
            raise ValueError("unsupported DOCX compression")
        if info.file_size > limit:
            raise ValueError("the document body is too large")
        try:
            with archive.open(info) as body:
                fed = 0
                head = b""
                while True:
                    chunk = body.read(65536)
                    if not chunk:
                        break
                    fed += len(chunk)
                    if fed > limit:
                        # The header can lie about the uncompressed size;
                        # the bytes actually read cannot.
                        raise ValueError("the document body is too large")
                    if len(head) < 4200:
                        # Fast path: a DOCTYPE in the buffered head is
                        # rejected without parsing (expat fails a misplaced
                        # one before its handlers ever fire). The parser
                        # handlers remain the real gate — they catch every
                        # DTD, in any encoding, anywhere in the file.
                        head += chunk[: 4200 - len(head)]
                        lowered = head.lower()
                        if b"<!doctype" in lowered or b"<!entity" in lowered:
                            raise ValueError("the document declares XML entities")
                    try:
                        parser.Parse(chunk, False)
                    except expat.ExpatError as error:
                        raise ValueError("the DOCX XML is malformed") from error
                try:
                    parser.Parse(b"", True)
                except expat.ExpatError as error:
                    raise ValueError("the DOCX XML is malformed") from error
        except _ElementCeiling:
            # Text read before the ceiling is kept: hitting the ceiling is
            # truncation, not failure, unless nothing was read at all.
            if reader.blocks or any(frame[2] for frame in reader.stack):
                truncated = True
                reader.flush()
            else:
                raise ValueError("the DOCX XML has too many elements") from None
    text = _defang_markers(_normalize_text("\n".join(reader.blocks)))
    if max_chars > 0 and len(text) > max_chars:
        # The per-block budget should have prevented this; never overstate.
        text = text[:max_chars]
        truncated = True
    truncated = truncated or reader.overflow
    return text, truncated, None if truncated else len(text)


def _read_text(data: bytes, settings) -> tuple[str, bool, int]:
    """Decode a text-like file; a BOM picks UTF-8-sig or UTF-16 explicitly.

    Strict UTF-8 (with a BOM, or UTF-16 with a BOM) keeps mojibake and
    disguised binaries out; anything else fails with a readable reason
    instead of decoding garbage. Control characters other than the usual
    line and tab marks mean the bytes are not text. The whole text is
    materialised here because the download is already byte-capped, so the
    full character count is always known.
    """
    if data.startswith(b"\xef\xbb\xbf"):
        text = data[3:].decode("utf-8")
    elif data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        text = data.decode("utf-16")
    else:
        text = data.decode("utf-8")
    if _BINARY_TEXT.search(text):
        # C0 bytes outside the usual line marks, and the whole C1 range:
        # whatever they encode, they are not the plain text this file
        # claimed to be.
        raise ValueError("the file is not plain text (binary content)")
    # Capped before the defang, so the defang's work is bounded by the
    # budget, not the file; the defang keeps the length either way.
    text, truncated, characters = _cap_text(_normalize_text(text), int(settings.document_max_chars))
    return _defang_markers(text), truncated, characters


class DocumentTooLarge(ValueError):
    """A downloaded document exceeded the caller's optional byte bound."""


class DocumentDownloadUnavailable(RuntimeError):
    """A bounded download could not be performed safely by the available client."""


async def _stream_http_document(client, request, url: str, timeout: float, max_bytes: int) -> bytes:
    """Read a remote document in bounded raw chunks, never buffering past ``max_bytes``."""
    headers = {"Accept-Encoding": "identity"}
    user_agent = getattr(request, "USER_AGENT", None)
    if isinstance(user_agent, str) and user_agent:
        headers["User-Agent"] = user_agent
    buffer = bytearray()
    async with client.stream("GET", url, headers=headers, timeout=httpx.Timeout(timeout)) as response:
        response.raise_for_status()
        response_headers = getattr(response, "headers", None)
        encoding = response_headers.get("content-encoding") if hasattr(response_headers, "get") else None
        if isinstance(encoding, str) and encoding.strip() and encoding.strip().lower() != "identity":
            raise DocumentDownloadUnavailable("compressed responses cannot be bounded")
        declared = response_headers.get("content-length") if hasattr(response_headers, "get") else None
        if isinstance(declared, str) and declared.isdigit() and int(declared) > max_bytes:
            raise DocumentTooLarge("document exceeds the byte limit")
        async for chunk in response.aiter_raw():
            if not chunk:
                continue
            if len(buffer) + len(chunk) > max_bytes:
                raise DocumentTooLarge("document exceeds the byte limit")
            buffer.extend(chunk)
    return bytes(buffer)


async def download_document(document, *, timeout: float = 30.0, max_bytes: int | None = None) -> bytes:
    file = await document.get_file(read_timeout=timeout, connect_timeout=timeout)
    if max_bytes is None:
        return bytes(await file.download_as_bytearray())
    return await download_telegram_file(file, timeout=timeout, max_bytes=max_bytes)


async def download_telegram_file(file, *, timeout: float = 30.0, max_bytes: int) -> bytes:
    """Download a resolved Telegram file with a hard byte limit."""
    server_size = getattr(file, "file_size", None)
    if type(server_size) is int and server_size > max_bytes:
        raise DocumentTooLarge("document exceeds the byte limit")
    # Bounded downloads must never fall back to an unbounded whole-file read.
    # Production telegram.File objects carry the bot's HTTPXRequest client and
    # full file URL; stream them so an understated/absent declared size cannot
    # make the bot buffer an entire file before rejecting it.
    file_path = getattr(file, "file_path", None)
    if not isinstance(file_path, str) or not file_path or getattr(file, "_credentials", None) is not None:
        raise DocumentDownloadUnavailable("bounded download is unavailable for this file")
    encoded = getattr(file, "_get_encoded_url", None)
    url = None
    if callable(encoded):
        try:
            url = encoded()
        except Exception:
            url = None
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        get_bot = getattr(file, "get_bot", None)
        bot = get_bot() if callable(get_bot) else None
        request = getattr(bot, "request", None)
        client = getattr(request, "_client", None)
        if client is None:
            raise DocumentDownloadUnavailable("bounded download is unavailable for this file")
        return await _stream_http_document(client, request, url, timeout, max_bytes)
    limit = max_bytes + 1

    def read_local() -> bytes:
        with open(file_path, "rb") as handle:
            return handle.read(limit)

    data = await asyncio.to_thread(read_local)
    if len(data) > max_bytes:
        raise DocumentTooLarge("document exceeds the byte limit")
    return data


def _megabytes(limit: int) -> str:
    return f"{max(1, limit // (1024 * 1024))} MB"


async def _load_one(record: dict, message, settings) -> None:
    """Download and extract one document, recording any failure in place."""
    document = getattr(message, "document", None)
    if document is None:
        record.update(status="failed", error="document missing")
        return
    limit = int(settings.document_max_bytes)
    measured = record.get("measured_size")
    if measured is not None and measured > limit:
        record.update(status="failed", error="too large")
        return
    declared = record.get("size") or 0
    if measured is None and declared > limit:
        record.update(status="failed", error=f"larger than {_megabytes(limit)}")
        return
    try:
        data = await download_document(document)
    except StoreStopped:
        raise  # A stopped store stops the turn, as anywhere; not a failed download.
    except Exception as error:
        logger.warning("Could not download a document: %s", error)
        record.update(status="failed", error="download failed")
        return
    # Downloaded, so measured, also when it is empty or too large: its size
    # for every version since (``document_inputs``).
    record["measured_size"] = len(data)
    if not data:
        record.update(status="failed", error="empty download")
        return
    record["size"] = len(data)
    if len(data) > limit:
        record.update(status="failed", error="too large")
        return
    fmt = record.get("format")
    try:
        if fmt == "pdf":
            # The slot is taken here, without holding a thread while it
            # waits, and the worker thread gives it back when it finishes —
            # also when this await is cancelled by the load timeout.
            await _acquire_pdf_slot()
            # Shielded: a cancellation that lands while the job still waits
            # for an executor thread would otherwise drop the job, and with
            # it the only release of the slot. The job always runs (the
            # worker has its own timeout); only this await is abandoned.
            job = asyncio.ensure_future(asyncio.to_thread(_in_slot, _extract_pdf, data, settings))
            job.add_done_callback(_consume_abandoned)
            total, extracted, text, truncated, characters = await asyncio.shield(job)
            record["pages"] = total
            record["pages_extracted"] = extracted
        elif fmt == "docx":
            text, truncated, characters = await asyncio.to_thread(_read_docx, data, settings)
        else:
            text, truncated, characters = await asyncio.to_thread(_read_text, data, settings)
    except UnicodeDecodeError:
        record.update(status="failed", error="not valid text encoding")
        return
    except Exception as error:
        logger.warning("Could not extract document text: %s", error)
        fallback = {"pdf": "could not read the PDF", "docx": "could not read the DOCX"}.get(fmt, "could not be read")
        detail = str(error) if isinstance(error, ValueError) and str(error) else fallback
        record.update(status="failed", error=detail)
        return
    record.update(status="extracted", characters=characters, text=text, fence=secrets.token_hex(8))
    if truncated:
        record["truncated"] = True


async def load_documents(messages, settings, *, measured=()) -> list[dict]:
    """Download and extract every supported document, recording failures in place.

    The whole call is bounded by ``DOCUMENT_LOAD_TIMEOUT``, so a stalled
    download cannot hold the conversation lock indefinitely; unfinished
    records are marked failed, never left looking pending. One record is
    produced per message that has a document, and an unsupported file is
    recorded without any download. ``measured``: per message, the size an
    earlier load of the same file downloaded, if one did; it decides the size
    limit, whatever the message declares.
    """
    records = []
    targets = []
    for message, known in zip_longest(messages or [], measured):
        record = document_record(message)
        if record is None:
            continue
        skill_import = is_skill_import_document(message)
        if known is not None and not skill_import:
            record["measured_size"] = known
            record["size"] = known or record.get("size")
        records.append(record)
        if record.get("status") != "unsupported" and not skill_import:
            targets.append((record, message))
    try:
        async with asyncio.timeout(DOCUMENT_LOAD_TIMEOUT):
            for record, message in targets:
                try:
                    await _load_one(record, message, settings)
                except StoreStopped:
                    raise
                except Exception as error:
                    # Only this file failed: the others keep what they loaded.
                    record.update(status="failed", error=unexpected_error_reason(error))
    except TimeoutError:
        logger.warning("Document loading hit its %.0fs overall bound", DOCUMENT_LOAD_TIMEOUT)
    for record in records:
        # An unfinished record (the bound hit mid-download) must not render as
        # an ordinary attachment.
        if record.get("status") == "pending":
            record["status"] = "failed"
            record.setdefault("error", "document load timed out")
    return records


def is_image_document(record: dict) -> bool:
    """A candidate for image editing, with no document text extraction."""
    return record.get("status") == "unsupported" and (
        record.get("mime_type", "").lower() in {"image/png", "image/jpeg", "image/webp"}
        or record.get("file_name", "").lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    )


def document_marker(record: dict, *, image_editing=False) -> str:
    """One stable text line per document; it changes only when its state does."""
    name = safe_filename(record.get("file_name") or str(record.get("format", "document")).upper())
    fmt = record.get("format")
    status = record.get("status")
    if status == "extracted":
        text = record.get("text")
        if not isinstance(text, str) or not text:
            if fmt == "pdf":
                pages = record.get("pages")
                detail = f", {pages} page{'s' if pages != 1 else ''}" if type(pages) is int and pages else ""
                return f"[document: {name}{detail}: no extractable text (possibly a scanned image)]"
            return f"[document: {name}: no extractable text]"
        characters = record.get("characters")
        known = type(characters) is int and characters > len(text)
        if fmt == "pdf":
            pages = record.get("pages")
            fields = []
            if type(pages) is int and pages:
                fields.append(f"{pages} page{'s' if pages != 1 else ''}")
                extracted = record.get("pages_extracted")
                if type(extracted) is int and 0 < extracted < pages:
                    fields.append(f"first {extracted} extracted")
            if record.get("truncated"):
                # The budget counts raw pdfium characters, so a truncated
                # PDF never knows its full length; text files are the ones
                # that can report "X characters, first Y extracted".
                fields.append(f"first {len(text):,} characters")
            detail = ", ".join(fields)
            return f"[document: {name}, {detail}]" if detail else f"[document: {name}]"
        if record.get("truncated"):
            if known:
                return f"[document: {name}, {characters:,} characters, first {len(text):,} extracted]"
            return f"[document: {name}, first {len(text):,} characters]"
        count = characters if type(characters) is int and characters > 0 else len(text)
        return f"[document: {name}, {count:,} characters]"
    if status == "failed":
        return f"[document: {name}: could not be read ({record.get('error') or 'unknown error'})]"
    if status == "unsupported":
        if image_editing and is_image_document(record):
            if record.get("has_protected_content"):
                return f"[document: {name}: protected image; editing unavailable]"
            return f"[document: {name}: image file for editing; no text extracted]"
        return f"[document: {name}: file type not supported]"
    return f"[document: {name}: contents not extracted yet]"


def document_markers(records, *, image_editing=False) -> list[str]:
    """One marker line per document."""
    return [document_marker(record, image_editing=image_editing) for record in records or []]


#: A record's fence tag: 16 lowercase hex digits.
_FENCE_TAG = re.compile(r"[0-9a-f]{16}")
#: An opening fence line, as rendered by ``document_text_blocks``.
FENCE_OPENER = re.compile(r"^\[extracted text from (.+) #([0-9a-f]{16})\]$", re.MULTILINE)


def fence_tag(record: dict, name: str, text: str) -> str:
    """The record's random fence tag; a record without one gets a digest.

    A digest of the text cannot be forged by that text either (it would
    have to contain its own hash), and it keeps a legacy record's rendering
    stable across turns.
    """
    tag = record.get("fence")
    if isinstance(tag, str) and _FENCE_TAG.fullmatch(tag):
        return tag
    return hashlib.sha256(f"{name}\0{text}".encode("utf-8", "surrogatepass")).hexdigest()[:16]


def fence_closer(name: str, tag: str) -> str:
    """The line that ends the extracted text opened with ``tag``."""
    return f"[end of extracted text from {name} #{tag}]"


def document_text_blocks(records) -> str:
    """The extracted text of every attached document, labelled and fenced.

    Rendered after the message content, so the caption the user actually
    wrote stays first and engagement clipping cannot cut it off behind a
    long document. Both fence lines carry the record's random tag: text in
    the file cannot end its own block early, because it cannot know the tag.
    """
    blocks = []
    for record in records or []:
        text = record.get("text")
        if record.get("status") == "extracted" and isinstance(text, str) and text:
            name = safe_filename(record.get("file_name") or str(record.get("format", "document")).upper())
            tag = fence_tag(record, name, text)
            # Re-applied here: a record built before the defang existed, or
            # by anything other than the extractors, cannot forge either.
            blocks.append(f"[extracted text from {name} #{tag}]\n{_defang_markers(text)}\n{fence_closer(name, tag)}")
    return "\n".join(blocks)


def document_summary(record: dict) -> str:
    """One journal line per document; the extracted text itself is not logged."""
    name = safe_filename(record.get("file_name") or "document")
    status = record.get("status")
    if status == "unsupported":
        return f"{name}, file type not supported"
    if status == "failed":
        return f"{name}, not readable ({record.get('error') or 'unknown error'})"
    if status == "extracted":
        text = record.get("text")
        if not isinstance(text, str) or not text:
            return f"{name}, no extractable text"
        parts = []
        pages = record.get("pages")
        if type(pages) is int and pages:
            parts.append(f"{pages} page{'s' if pages != 1 else ''}")
        parts.append(f"{len(text):,} characters extracted")
        if record.get("truncated"):
            parts.append("truncated")
        return f"{name}, {', '.join(parts)}"
    return f"{name}, not extracted"


async def handle_document(update, context) -> None:
    """Route a document into the agent; GIF documents keep the animation path."""
    from .agent import run_agent
    from .images import album_group, handle_album_item

    message = update.effective_message
    if is_skill_import_document(message):
        # A SKILL.md is a pending skill draft, never ordinary document text:
        # intercept it before album collection or extraction can ingest it.
        from .skills import handle_skill_import

        await handle_skill_import(update, context)
        return
    if album_group(message):
        # Files sent together are one message with every caption (rule 6), a
        # GIF sent as a file among them included.
        await handle_album_item(update, context)
        return
    if message_animation(message) is not None:
        from .gifs import handle_animation

        await handle_animation(update, context)
        return
    await run_agent(update, context, documents=[message], debounce=True)
