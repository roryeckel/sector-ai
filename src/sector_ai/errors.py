"""Errors this bot raises on purpose to explain a refusal to the user."""

from collections.abc import Mapping


class UserFacingError(ValueError):
    """A refusal written for the chat participant, safe to show as is.

    Anything else that fails a turn is logged and shown as a reference, so a
    backend URL, hostname or file path in a library's error stays out of chat.
    """


class StoreStopped(RuntimeError):
    """Chat persistence stopped (another process took over, or a write failed).

    Nothing more is said in Telegram for the update that hit it: the process is
    stopping, and another one may already own the chat. Handlers that turn
    other failures into a reply or a tool result re-raise this one.
    """


class ModelResponseError(RuntimeError):
    """A model-stream failure with its provider exception text discarded.

    Provider parsing/validation errors can quote raw unapproved tool arguments.
    This replacement has a fixed message and is raised without chaining the
    original exception; ``uncertain`` marks malformed-response failures where a
    reliable skill-proposal classification was impossible, so any partial
    response must be excluded conservatively.
    """

    def __init__(self, *, uncertain: bool = False):
        super().__init__("The model response could not be processed safely.")
        self.uncertain = uncertain


_PROVIDER_PARSE_MARKERS = (
    "propose_skill_change",
    "tool_use_failed",
    "tool_use_error",
    "malformed_tool",
    "invalid_tool",
    "failed_generation",
    "invalid tool",
    "malformed tool",
    "invalid function",
    "malformed function call",
    "malformed tool call",
    "malformed function_call",
    "invalid tool arguments",
    "invalid function arguments",
    "arguments are not valid json",
    "arguments is not valid json",
    "arguments must be valid json",
    "failed to call a function",
    "error parsing",
    "parsing error",
    "parse error",
    "failed to parse",
    "could not parse",
    "invalid json",
    "json decode",
    "tool_call_failed",
    "function_call_failed",
    "invalid_function_call",
    "function call failed",
    "malformed_function_call",
    "function_call_error",
    "tool call failed",
    "tool call error",
    "failed tool call",
    "tool_call failed",
    "tool_call_error",
    "failed_tool_call",
)


_PROVIDER_ERROR_ATTRIBUTES = (
    "body",
    "code",
    "type",
    "param",
    "message",
    "error",
    "reason",
    "detail",
    "metadata",
)
_PROVIDER_INSPECTION_MAX_DEPTH = 8
_PROVIDER_INSPECTION_MAX_ITEMS = 128
_PROVIDER_INSPECTION_MAX_CHARS = 65536


def _is_parser_exception(error: BaseException) -> bool:
    if isinstance(error, (UserFacingError, ModelResponseError)):
        return False
    from json import JSONDecodeError

    from langchain_core.exceptions import OutputParserException
    from pydantic import ValidationError

    return isinstance(
        error,
        (ValidationError, OutputParserException, JSONDecodeError, ValueError, TypeError, KeyError, AttributeError),
    )


class _ProviderErrorInspection:
    """Bounded, cycle-safe traversal of provider error metadata.

    One shared traversal and character budget covers the whole exception graph
    (including ``args``, ``__cause__`` and ``__context__``), so many small
    containers or strings cannot bypass the limits. Exhausting a bound marks
    the result uncertain conservatively and stops immediately.
    """

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.seen: set[int] = set()
        self.items = 0
        self.chars = 0
        self.exhausted = False
        self.failed_generation = False
        self.parser_error = False

    def _text(self, value: str) -> None:
        if not value or self.exhausted:
            return
        remaining = _PROVIDER_INSPECTION_MAX_CHARS - self.chars
        if remaining <= 0:
            self.exhausted = True
            return
        if len(value) > remaining:
            self.parts.append(value[:remaining])
            self.chars = _PROVIDER_INSPECTION_MAX_CHARS
            self.exhausted = True
            return
        self.parts.append(value)
        self.chars += len(value)

    def _enter(self, value) -> bool:
        self.items += 1
        if self.items > _PROVIDER_INSPECTION_MAX_ITEMS:
            self.exhausted = True
            return False
        identity = id(value)
        if identity in self.seen:
            return False
        self.seen.add(identity)
        return True

    def visit(self, value, depth: int = 0) -> None:
        if self.exhausted:
            return
        if depth > _PROVIDER_INSPECTION_MAX_DEPTH:
            self.exhausted = True
            return
        self.items += 1
        if self.items > _PROVIDER_INSPECTION_MAX_ITEMS:
            self.exhausted = True
            return
        if isinstance(value, str):
            self._text(value)
            return
        if isinstance(value, bytes):
            remaining = _PROVIDER_INSPECTION_MAX_CHARS - self.chars
            if remaining <= 0:
                self.exhausted = True
                return
            if len(value) > remaining:
                self._text(value[:remaining].decode("utf-8", errors="ignore"))
                self.exhausted = True
                return
            self._text(value.decode("utf-8", errors="ignore"))
            return
        if isinstance(value, BaseException):
            if not self._enter(value):
                return
            if _is_parser_exception(value):
                self.parser_error = True
            self._text(type(value).__name__)
            sentinel = object()
            try:
                if getattr(value, "failed_generation", sentinel) is not sentinel:
                    self.failed_generation = True
            except Exception:
                pass
            try:
                state = vars(value)
            except TypeError:
                state = None
            if isinstance(state, dict):
                self.visit(state, depth + 1)
                for attribute in _PROVIDER_ERROR_ATTRIBUTES:
                    if self.exhausted:
                        return
                    if attribute in state:
                        continue
                    try:
                        item = getattr(value, attribute, None)
                    except Exception:
                        continue
                    self.visit(item, depth + 1)
            else:
                for attribute in _PROVIDER_ERROR_ATTRIBUTES:
                    if self.exhausted:
                        return
                    try:
                        item = getattr(value, attribute, None)
                    except Exception:
                        continue
                    self.visit(item, depth + 1)
            if self.exhausted:
                return
            self.visit(getattr(value, "args", ()), depth + 1)
            if self.exhausted:
                return
            self.visit(getattr(value, "__cause__", None), depth + 1)
            if self.exhausted:
                return
            self.visit(getattr(value, "__context__", None), depth + 1)
            return
        if isinstance(value, Mapping):
            if not self._enter(value):
                return
            if "failed_generation" in value:
                self.failed_generation = True
            for key, item in value.items():
                if self.exhausted:
                    return
                if isinstance(key, str):
                    self.items += 1
                    if self.items > _PROVIDER_INSPECTION_MAX_ITEMS:
                        self.exhausted = True
                        return
                    self._text(key)
                    if self.exhausted:
                        return
                self.visit(item, depth + 1)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            if not self._enter(value):
                return
            for item in value:
                if self.exhausted:
                    return
                self.visit(item, depth + 1)
            return
        if value is None or isinstance(value, (int, float, bool, complex)):
            return
        if isinstance(value, type):
            return
        # Provider SDK models/custom response bodies may be plain objects
        # rather than dicts; inspect their state and common payload fields too.
        try:
            state = vars(value)
        except TypeError:
            state = None
        if isinstance(state, dict) and state:
            if not self._enter(value):
                return
            for key, item in state.items():
                if self.exhausted:
                    return
                if isinstance(key, str):
                    self.items += 1
                    if self.items > _PROVIDER_INSPECTION_MAX_ITEMS:
                        self.exhausted = True
                        return
                    self._text(key)
                    if self.exhausted:
                        return
                self.visit(item, depth + 1)
            return
        for attribute in _PROVIDER_ERROR_ATTRIBUTES:
            if self.exhausted:
                return
            try:
                item = getattr(value, attribute, None)
            except Exception:
                continue
            if item is None or item is value or callable(item):
                continue
            self.visit(item, depth + 1)


def _inspect_provider_error(error: BaseException) -> tuple[str, bool, bool, bool]:
    inspection = _ProviderErrorInspection()
    inspection._text(type(error).__name__)
    inspection.visit(error)
    return (
        " ".join(inspection.parts).lower(),
        inspection.parser_error,
        inspection.failed_generation,
        inspection.exhausted,
    )


def is_model_parse_error(error: BaseException) -> bool:
    """Whether a provider stream error may hide malformed tool-call data."""
    if isinstance(error, (UserFacingError, ModelResponseError)):
        return False
    # Parse/shape exception classes count anywhere in the inspected cause or
    # context chain, not only at the outermost wrapper.
    text, parser_error, failed_generation, exhausted = _inspect_provider_error(error)
    if parser_error or failed_generation or exhausted:
        # There is more provider metadata than was inspected, an upstream
        # parser exception/failed_generation payload was found, or a wrapped
        # parser error is present; classify conservatively rather than leaving
        # draft-bearing partial prose.
        return True
    return any(marker in text for marker in _PROVIDER_PARSE_MARKERS)
