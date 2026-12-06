"""Small common tool contract; native capabilities do not need an MCP server."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .logging_utils import redact_for_user


def canonical_schema(value):
    """Sort object keys so discovery order cannot churn the tool prefix."""
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            item = value[key]
            if key == "required" and isinstance(item, list) and all(isinstance(entry, str) for entry in item):
                item = sorted(item)
            result[key] = canonical_schema(item)
        return result
    if isinstance(value, list):
        return [canonical_schema(item) for item in value]
    return value


@dataclass
class AgentTool:
    name: str
    description: str
    parameters: dict
    invoke: Callable[[dict], Awaitable[dict]]
    timeout: float
    #: The tool sets ``conversation_data["side_effect_started"]`` to the active
    #: call ID right before its side effect, so a timeout earlier than that is
    #: known to have changed nothing.
    marks_side_effects: bool = False
    #: False for tools whose result depends on mutable state rather than only
    #: on their arguments: an identical second call must execute again.
    cacheable: bool = True

    @property
    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": canonical_schema(self.parameters),
            },
        }


def result_content(result: dict, settings) -> str:
    """Bound external output without leaving invalid JSON or leaking credentials."""

    def redact_text(value):
        return redact_for_user(value, settings, json_escaped=True)

    def redact_value(value):
        # Redact before JSON escaping: a quote, backslash or newline in a
        # credential otherwise prevents matching its registered plaintext.
        if isinstance(value, str):
            return redact_text(value)
        if isinstance(value, dict):
            return {redact_text(str(key)): redact_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [redact_value(item) for item in value]
        if value is None or isinstance(value, (int, float, bool)):
            return value
        return redact_text(str(value))

    redacted = redact_value(result)
    text = json.dumps(redacted, ensure_ascii=False)
    limit = settings.tool_result_max_chars
    if len(text) <= limit:
        return text
    kind = redacted.get("kind")
    key = ARTIFACT_SOURCE_KEYS.get(kind) if isinstance(kind, str) else None
    if key is not None and isinstance(redacted.get(key), str):
        return _fit_artifact_receipt(redacted, key, result.get("source_chars", len(result[key])), limit)
    # Keep the short fields that say what happened (the delivery note, the
    # Telegram IDs, the error) intact, and cut only the bulky rest. They are
    # added in priority order and each one only if the budget allows, so a
    # small limit keeps the note instead of dropping every field.
    budget = limit // 2
    kept = {}
    for key in RECEIPT_KEYS:
        if not isinstance(redacted, dict) or key not in redacted or key == "status":
            continue
        value = redacted[key]
        if key == "telegram" and isinstance(value, dict):
            value = {name: text[:120] if isinstance(text, str) else text for name, text in value.items()}
        if len(json.dumps({**kept, key: value}, ensure_ascii=False)) > budget:
            continue
        kept[key] = value
    content = {"status": redacted.get("status", "success"), "truncated": True, **kept, "result": text[:budget]}
    text = json.dumps(content, ensure_ascii=False)
    # Escaping can expand arbitrary external strings to six characters each.
    while len(text) > limit and content["result"]:
        content["result"] = content["result"][: len(content["result"]) // 2]
        text = json.dumps(content, ensure_ascii=False)
    return text


def _fit_artifact_receipt(receipt: dict, key: str, source_chars: int, limit: int) -> str:
    """Fit a redacted source excerpt against the actual JSON size."""
    excerpt = receipt[key]
    content = {name: value for name, value in receipt.items() if name != key}
    content.update(truncated=True, source_truncated=True, source_chars=source_chars)
    if len(json.dumps(content, ensure_ascii=False)) > limit:
        content = {
            "status": receipt.get("status", "success"),
            "truncated": True,
            "source_truncated": True,
            "source_chars": source_chars,
        }
        for name in ("kind", "filename", "telegram", "note", "error"):
            if name in receipt and len(json.dumps({**content, name: receipt[name]}, ensure_ascii=False)) <= limit:
                content[name] = receipt[name]
    fitted = json.dumps(content, ensure_ascii=False)
    low, high = 1, len(excerpt)
    while low <= high:
        size = (low + high) // 2
        candidate = json.dumps({**content, key: excerpt[:size]}, ensure_ascii=False)
        if len(candidate) <= limit:
            fitted = candidate
            low = size + 1
        else:
            high = size - 1
    return fitted


ARTIFACT_SOURCE_KEYS = {"html": "html", "svg": "svg", "sticker": "source"}


#: Receipt fields that survive truncation of a long tool result.
RECEIPT_KEYS = (
    "kind",
    "telegram",
    "note",
    "error",
    "filename",
    "source_truncated",
    "source_chars",
    "target",
    "emoji",
    "message_id",
)
