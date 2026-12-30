"""Keep credentials out of the logs and report unexpected errors generically.

The Telegram token is part of every Telegram URL, and ``httpx`` logs those URLs
at INFO:

    HTTP Request: POST https://api.telegram.org/bot<id>:<token>/getMe "HTTP/1.1 200 OK"

``telegram.Bot`` is no better: its ``__repr__`` renders ``Bot[token=<id>:<token>]``
verbatim. Model backends can echo an ``Authorization`` header in an error body,
and ``SecretStr`` does not protect exception strings. Redaction happens on the
finished string, in a ``Formatter``, rather than by rewriting log records:
tracebacks are assembled inside ``format()``, so a credential in an ``httpx``
error message only exists at that point.

The log level is left alone; the request lines are still useful, only the
credential is removed.
"""

import json
import logging
import re
import secrets as secrets_module
import threading
import warnings
from collections.abc import Iterable
from contextlib import contextmanager
from urllib.parse import quote, unquote, urlsplit

from .settings import Settings
from .tools import ARTIFACT_SOURCE_KEYS

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# A Telegram token is "<bot id>:<35 characters>". Thirty is a low enough floor to
# catch a pasted URL while staying far away from ordinary prose.
#: File downloads put the token in the URL path percent-encoded ("%3A" for the
#: colon), and httpx logs that URL as is, so both forms must match.
TOKEN_IN_URL = re.compile(r"bot\d+(?::|%3A)[A-Za-z0-9_-]{30,}", re.IGNORECASE)
COMFY_VIEW_QUERY = re.compile(r"""/view\?[^"'\s]+""")

# Credentials registered after startup, kept for the process lifetime so a
# rotated key does not make the previous one loggable again.
_REGISTERED_SECRETS: set[str] = set()

CREDENTIAL_HEADER_WORDS = ("auth", "key", "token", "secret", "cookie")


def settings_secrets(settings: Settings | None) -> set[str]:
    """Every credential in ``settings`` that must not reach a log."""
    if settings is None:
        return set()

    secrets = {
        settings.telegram_bot_token.get_secret_value(),
        settings.openai_api_key.get_secret_value(),
        settings.image_generation_api_key.get_secret_value(),
        settings.transcription_api_key.get_secret_value(),
        settings.speech_api_key.get_secret_value(),
        settings.database_url.get_secret_value(),
    }
    try:
        password = urlsplit(settings.database_url.get_secret_value()).password
    except ValueError:
        password = None
    if password:
        secrets.add(unquote(password))
    for name, value in settings.llm_headers.items():
        if any(word in name.lower() for word in CREDENTIAL_HEADER_WORDS):
            if value.lower().startswith("bearer "):
                value = value.split(None, 1)[1]
            secrets.add(value)
    # These keys are sent stripped. Redact both forms of a pasted secret.
    for key in (settings.transcription_api_key, settings.speech_api_key, settings.image_generation_api_key):
        secrets.add(key.get_secret_value().strip())
    # An explicitly configured key is redacted even when it is short; only
    # empty values are ignored.
    return {secret for secret in secrets if secret}


def register_secrets(settings: Settings | None) -> None:
    """Teach the log formatter about credentials that appear after startup."""
    _REGISTERED_SECRETS.update(settings_secrets(settings))


def register_secret_values(values: Iterable[str]) -> None:
    """Register credentials resolved from trusted MCP environment references."""
    _REGISTERED_SECRETS.update(value for value in values if value)


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace token-shaped URLs and any configured secret in ``text``."""
    text = TOKEN_IN_URL.sub("bot<redacted>", text)
    # Longest first, so a short key that prefixes a longer one cannot leave the
    # rest of the longer credential visible.
    for secret in sorted(secrets, key=len, reverse=True):
        if secret:
            # A credential inside a URL may be percent-encoded.
            for form in {secret, quote(secret, safe=""), quote(secret)}:
                text = text.replace(form, "<redacted>")
    return text


def redact_token(text: str, token: str) -> str:
    """Replace the configured token and any token-shaped URL segment in ``text``."""
    return redact_secrets(text, [token])


def _redact_log(text: str, secrets: set[str]) -> str:
    # Unstructured log records can contain nested serialized JSON.
    # Bound expansion by the actual record length.
    pending = set(secrets)
    while pending:
        variants = {
            json.dumps(secret, ensure_ascii=ascii_only)[1:-1] for secret in pending for ascii_only in (True, False)
        }
        pending = {value for value in variants if value not in secrets and len(value) <= len(text)}
        secrets.update(pending)
    return redact_secrets(text, secrets)


_JSON_START = re.compile(r"[\[{]")
_JSON_DECODER = json.JSONDecoder()
_OMITTED_EXCERPT = "[truncated excerpt omitted from log]"
_SANITIZED_PROMPT_LOG = "sector_ai_sanitized_prompt_log"


def _secret_crosses(text: str, boundary: int, secrets: set[str]) -> bool:
    for secret in secrets:
        reach = len(secret) - 1
        # A match must start before the boundary and end after it. Search
        # only that window, without replacing any JSON syntax.
        if reach > 0 and text.find(secret, max(0, boundary - reach), boundary + reach) != -1:
            return True
    return False


def _scrub_prompt_text(text: str, secrets: set[str], depth: int) -> str:
    """Scrub JSON embedded in a string, including receipts wrapped in prose."""
    stripped = text.lstrip()
    if stripped.startswith('"'):
        # A nested payload may be a JSON string itself. Don't interpret
        # arbitrary quoted spans in prose as JSON: a credential can span them.
        try:
            value, end = _JSON_DECODER.raw_decode(stripped)
        except ValueError:
            pass
        else:
            if not stripped[end:].strip():
                if stripped[:end] in secrets:
                    return redact_secrets(text, secrets)
                scrubbed = _scrub_prompt_value(value, secrets, depth + 1)
                if scrubbed != value:
                    return text[: len(text) - len(stripped)] + json.dumps(scrubbed, ensure_ascii=False) + stripped[end:]
                return text
    pieces = []
    cursor = tail = 0
    # Bound work on arbitrary text with many invalid JSON-looking starts.
    for _ in range(512):
        start = _JSON_START.search(text, cursor)
        if start is None:
            break
        beginning = start.start()
        try:
            value, cursor = _JSON_DECODER.raw_decode(text, beginning)
        except (ValueError, RecursionError):
            cursor = start.end()
            continue
        original = text[beginning:cursor]
        if original in secrets or _secret_crosses(text, beginning, secrets) or _secret_crosses(text, cursor, secrets):
            # Leave this fragment in the contiguous text so the normal scrub
            # masks the whole credential instead of redacting its pieces.
            continue
        pieces.append(redact_secrets(text[tail:beginning], secrets))
        scrubbed = _scrub_prompt_value(value, secrets, depth + 1)
        pieces.append(original if scrubbed == value else json.dumps(scrubbed, ensure_ascii=False))
        tail = cursor
    pieces.append(_redact_log(text[tail:], set(secrets)))
    return "".join(pieces)


def _scrub_prompt_value(value, secrets: set[str], depth: int = 0):
    if depth >= 24:
        return "[deeply nested log value omitted]"
    if isinstance(value, str):
        return _scrub_prompt_text(value, secrets, depth)
    if isinstance(value, dict):
        # A clipped value may include only the start of a registered secret.
        # Its full text is not part of the prompt, so don't log that fragment.
        kind = value.get("kind")
        source_key = ARTIFACT_SOURCE_KEYS.get(kind) if isinstance(kind, str) else None
        omitted = set()
        if source_key is not None and value.get("source_truncated") is True:
            omitted.add(source_key)
        if value.get("truncated") is True:
            omitted.add("result")
        return {
            redact_secrets(str(key), secrets): (
                _OMITTED_EXCERPT if key in omitted else _scrub_prompt_value(item, secrets, depth + 1)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_scrub_prompt_value(item, secrets, depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return "<redacted>" if str(value) in secrets else value
    return "[non-JSON value]"


def log_prompt(log: logging.Logger, settings: Settings, label: str, prompt) -> None:
    """Log prompt content without Python repr or media bytes, when enabled."""
    if not settings.log_prompts or not log.isEnabledFor(logging.INFO):
        return
    payload = prompt
    if not isinstance(prompt, str):
        payload = []
        for message in prompt:
            content = message.content
            if (
                message.type == "ai"
                and (message.additional_kwargs.get("telegram") or {}).get("source_truncated")
                and isinstance(content, str)
                and "\n\n" in content
            ):
                content = content.split("\n\n", 1)[0] + "\n\n" + _OMITTED_EXCERPT
            if isinstance(content, list):
                content = [
                    {"type": block["type"], "omitted": "media payload"}
                    if isinstance(block, dict) and block.get("type") in {"image", "image_url"}
                    else block
                    for block in content
                ]
            entry = {"role": message.type, "content": content}
            for name in ("name", "tool_calls", "tool_call_id"):
                if value := getattr(message, name, None):
                    entry[name] = value
            payload.append(entry)
    # Redact only the log projection, before serialization. The formatter must
    # not run string replacement on JSON punctuation a second time.
    secrets = settings_secrets(settings) | _REGISTERED_SECRETS
    serialized = json.dumps(_scrub_prompt_value(payload, secrets), ensure_ascii=False)
    log.info("%s prompt: %s", label, serialized, extra={_SANITIZED_PROMPT_LOG: True})


logger = logging.getLogger(__name__)

#: How a failure the chat should not see in detail starts.
GENERIC_ERROR = "Something went wrong"


def user_error_text(error: BaseException, *, log_traceback: bool = True) -> str:
    """What a chat participant sees for ``error``.

    Only :class:`UserFacingError` is written for a chat participant, so its text
    is shown verbatim. Anything else, including a plain ``ValueError`` from a
    library, can name internal hosts, URLs or file paths, so the chat gets a
    short reference and the full error is logged under it.
    """
    from .errors import UserFacingError

    if isinstance(error, TimeoutError):
        return "The request timed out."
    if isinstance(error, UserFacingError) and str(error).strip():
        return str(error)
    reference = log_error_reference(error, log_traceback=log_traceback)
    return f"{GENERIC_ERROR} (reference {reference})."


def log_error_reference(error: BaseException, *, log_traceback: bool = True) -> str:
    """Log ``error`` in full under a new short reference, and return the reference.

    What the chat sees names only the reference: the error itself can name
    internal hosts, URLs or file paths.
    """
    reference = secrets_module.token_hex(3)
    logger.error(
        "Error reference %s: %s: %s",
        reference,
        type(error).__name__,
        error,
        exc_info=error if log_traceback else None,
    )
    return reference


def unexpected_error_reason(error: BaseException) -> str:
    """Why an attachment could not be loaded, as its failure marker says: the error is logged under a reference."""
    return f"unexpected error, reference {log_error_reference(error)}"


class TokenRedactingFormatter(logging.Formatter):
    """A formatter that scrubs credentials after formatting the whole record.

    Formatting first matters: ``Formatter.format`` appends the traceback, which
    is where an exception carrying the request URL or an echoed header would
    otherwise escape. Registered secrets are read on every call, so a key that
    rotates while the bot runs is covered without a restart.
    """

    def __init__(self, *args, token: str = "", secrets: Iterable[str] = (), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._secrets = {token, *secrets}

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if getattr(record, _SANITIZED_PROMPT_LOG, False):
            return text
        # ComfyUI output filenames and subfolders can include prompt text.
        text = COMFY_VIEW_QUERY.sub("/view?<redacted>", text)
        return _redact_log(text, self._secrets | _REGISTERED_SECRETS)


# Pydantic serializes malformed provider chunks with a UserWarning whose
# message can quote raw tool arguments. Keep that payload-bearing diagnostic
# out of stderr while preserving other warnings.
_SERIALIZATION_WARNING_MESSAGE = r"Pydantic serializer warnings:"
# Distinct pattern so the scoped filter never deduplicates/removes the
# persistent one installed by configure_logging.
_SERIALIZATION_WARNING_SCOPE_MESSAGE = r"Pydantic serializer warnings:.*"
_SERIALIZATION_WARNING_MODULE = r"pydantic(\..*)?"
_WARNING_FILTER_LOCK = threading.Lock()
_QUIET_SERIALIZATION_ACTIVE = 0
_QUIET_SERIALIZATION_ENTRY = None


@contextmanager
def quiet_serialization_warnings():
    """Suppress payload-bearing Pydantic serializer warnings in this scope.

    ``warnings.catch_warnings`` replaces the whole process-global filter list,
    so overlapping async streams restore each other's stale snapshots. Keep
    one shared filter entry with a reference count instead; the last active
    scope removes only that entry, preserving every other warning policy.
    """
    global _QUIET_SERIALIZATION_ACTIVE, _QUIET_SERIALIZATION_ENTRY
    with _WARNING_FILTER_LOCK:
        if _QUIET_SERIALIZATION_ACTIVE == 0:
            # Insert directly instead of warnings.filterwarnings(): that
            # helper deduplicates identical filters, which would remove a
            # pre-existing equivalent policy installed by an embedding host.
            entry = (
                "ignore",
                re.compile(_SERIALIZATION_WARNING_SCOPE_MESSAGE, re.IGNORECASE),
                UserWarning,
                re.compile(_SERIALIZATION_WARNING_MODULE),
                0,
            )
            warnings.filters.insert(0, entry)
            warnings._filters_mutated()
            _QUIET_SERIALIZATION_ENTRY = entry
        _QUIET_SERIALIZATION_ACTIVE += 1
    try:
        yield
    finally:
        with _WARNING_FILTER_LOCK:
            _QUIET_SERIALIZATION_ACTIVE -= 1
            if _QUIET_SERIALIZATION_ACTIVE == 0:
                owned = _QUIET_SERIALIZATION_ENTRY
                for index, entry in enumerate(warnings.filters):
                    if entry is owned:
                        del warnings.filters[index]
                        break
                _QUIET_SERIALIZATION_ENTRY = None
                warnings._filters_mutated()


def configure_logging(settings: Settings) -> None:
    """Install the redacting formatter on the root handler(s).

    ``basicConfig`` creates the stderr handler when the process owns logging. An
    embedding host or a test run may already have handlers, so the level and the
    formatter are applied to whatever the root logger has.
    """
    logging.basicConfig(format=LOG_FORMAT, level=settings.log_level)

    root = logging.getLogger()
    root.setLevel(settings.log_level)
    # python-telegram-bot logs complete Bot API payloads and every incoming
    # update at DEBUG. Approval cards contain unapproved skill drafts, and
    # replies or updates can quote them, so never let the library's payload
    # loggers run below INFO even when the application log level is DEBUG.
    # Pillow also logs EXIF fields (including camera and artist data) at DEBUG.
    # HTTP transport traces include Content-Disposition filenames, which
    # ComfyUI workflows can derive from the prompt.
    for name in ("telegram", "PIL", "httpcore"):
        library = logging.getLogger(name)
        if library.getEffectiveLevel() < logging.INFO:
            library.setLevel(logging.INFO)
    # A child logger with an explicit DEBUG level does not inherit the parent's
    # INFO cap, so raise existing child loggers below INFO too.
    for name, logger_obj in list(logging.root.manager.loggerDict.items()):
        if (
            isinstance(logger_obj, logging.Logger)
            and name.startswith(("telegram.", "PIL.", "httpcore."))
            and logger_obj.getEffectiveLevel() < logging.INFO
        ):
            logger_obj.setLevel(logging.INFO)

    warnings.filterwarnings(
        "ignore",
        message=_SERIALIZATION_WARNING_MESSAGE,
        category=UserWarning,
        module=_SERIALIZATION_WARNING_MODULE,
    )
    register_secrets(settings)
    formatter = TokenRedactingFormatter(
        LOG_FORMAT,
        token=settings.telegram_bot_token.get_secret_value(),
        secrets=settings_secrets(settings),
    )
    for handler in root.handlers:
        handler.setFormatter(formatter)
