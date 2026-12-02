"""Keep credentials out of the logs and user-facing errors.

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
from collections.abc import Iterable
from urllib.parse import quote

from .settings import Settings

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# A Telegram token is "<bot id>:<35 characters>". Thirty is a low enough floor to
# catch a pasted URL while staying far away from ordinary prose.
#: File downloads put the token in the URL path percent-encoded ("%3A" for the
#: colon), and httpx logs that URL as is, so both forms must match.
TOKEN_IN_URL = re.compile(r"bot\d+(?::|%3A)[A-Za-z0-9_-]{30,}", re.IGNORECASE)

# Credentials registered after startup, kept for the process lifetime so a
# rotated key does not make the previous one loggable again.
_REGISTERED_SECRETS: set[str] = set()

CREDENTIAL_HEADER_WORDS = ("auth", "key", "token", "secret", "cookie")


def settings_secrets(settings: Settings | None) -> set[str]:
    """Every credential in ``settings`` that must not reach a log or a reply."""
    if settings is None:
        return set()

    secrets = {
        settings.telegram_bot_token.get_secret_value(),
        settings.openai_api_key.get_secret_value(),
        settings.transcription_api_key.get_secret_value(),
        settings.speech_api_key.get_secret_value(),
    }
    for name, value in settings.llm_headers.items():
        if any(word in name.lower() for word in CREDENTIAL_HEADER_WORDS):
            if value.lower().startswith("bearer "):
                value = value.split(None, 1)[1]
            secrets.add(value)
    # The transcription key is sent stripped, so a value with stray whitespace
    # (a copied secret with a trailing newline) must be redacted in that form
    # too, or the key goes out while only the padded version is masked.
    transcription_key = settings.transcription_api_key.get_secret_value().strip()
    if transcription_key:
        secrets.add(transcription_key)
    # The speech key is sent stripped too, so both forms must be redacted.
    speech_key = settings.speech_api_key.get_secret_value().strip()
    if speech_key:
        secrets.add(speech_key)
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


def redact_for_user(text: str, settings: Settings | None, *, json_escaped: bool = False) -> str:
    """Redact configured secrets before showing an error to a chat participant."""
    secrets = settings_secrets(settings) | _REGISTERED_SECRETS
    if json_escaped:
        # MCP text blocks may already contain serialized JSON, including JSON
        # nested in another JSON string. Scrub those representations before
        # outer result encoding. Bound expansion by the actual input length.
        pending = set(secrets)
        while pending:
            variants = {
                json.dumps(secret, ensure_ascii=ascii_only)[1:-1] for secret in pending for ascii_only in (True, False)
            }
            pending = {value for value in variants if value not in secrets and len(value) <= len(text)}
            secrets.update(pending)
    return redact_secrets(text, secrets)


logger = logging.getLogger(__name__)

#: How a failure the chat should not see in detail starts.
GENERIC_ERROR = "Something went wrong"


def user_error_text(error: BaseException, settings: Settings | None, *, log_traceback: bool = True) -> str:
    """What a chat participant sees for ``error``.

    Only :class:`UserFacingError` is written for a chat participant, so its text
    is shown, redacted. Anything else, including a plain ``ValueError`` from a
    library, can name internal hosts, URLs or file paths, so the chat gets a
    short reference and the full error is logged under it.
    """
    from .errors import UserFacingError

    if isinstance(error, TimeoutError):
        return "The request timed out."
    if isinstance(error, UserFacingError) and str(error).strip():
        return redact_for_user(str(error), settings)
    reference = secrets_module.token_hex(3)
    logger.error(
        "Error reference %s: %s: %s",
        reference,
        type(error).__name__,
        error,
        exc_info=error if log_traceback else None,
    )
    return f"{GENERIC_ERROR} (reference {reference})."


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
        return redact_secrets(super().format(record), self._secrets | _REGISTERED_SECRETS)


def configure_logging(settings: Settings) -> None:
    """Install the redacting formatter on the root handler(s).

    ``basicConfig`` creates the stderr handler when the process owns logging. An
    embedding host or a test run may already have handlers, so the level and the
    formatter are applied to whatever the root logger has.
    """
    logging.basicConfig(format=LOG_FORMAT, level=settings.log_level)

    root = logging.getLogger()
    root.setLevel(settings.log_level)

    register_secrets(settings)
    formatter = TokenRedactingFormatter(
        LOG_FORMAT,
        token=settings.telegram_bot_token.get_secret_value(),
        secrets=settings_secrets(settings),
    )
    for handler in root.handlers:
        handler.setFormatter(formatter)
