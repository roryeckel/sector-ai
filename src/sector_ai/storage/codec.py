"""The durable part of SectorContext. No pickle, Telegram objects or graph state."""

import json
import re

from langchain_core.messages import messages_from_dict

from ..artifacts import ARTIFACT_SOURCE, ArtifactSource
from ..chat_metadata import CODE_ARTIFACT_KIND
from ..reactions import clean_own_reactions
from ..tools import ARTIFACT_SOURCE_KEYS

CHAT_FIELDS = (
    "chat_metadata",
    "chat_labels_seen",
    "bot_membership",
    "image_membership_version",
    "image_membership_lost",
    "image_visibility_lost",
    "chat_event_sequence",
    "svg_size",
    "draft_message_ids",
)
TOPIC_FIELDS = (
    "system_prompt",
    "autoreply_mode",
    "topic_metadata",
    "context_summary",
    "context_compaction",
    "artifact_compaction_pending",
    "stored_chat_sequences",
    "shared_events_after",
    "clear_epoch",
    "interaction_generation",
    "sent_message_ids",
    "ingested_messages",
    "image_history_start",
    "group_image_history_start",
    "latest_media_id",
    "last_image_outputs",
    "unconfirmed_image_delivery",
    "unhandled_media_id",
    "processed_updates",
    "album_expiries",
    # Write-ahead markers, used only to close incomplete tool groups on recovery.
    # The finer in-memory flags (marked_tool_call_ids, side_effect_started,
    # interrupted_delivery) are deliberately not saved: side_effect_started is set
    # right before a send without a write, so after a crash a saved "marked" ID
    # could report a call that did send as not executed. Recovery therefore
    # reports every started call as execution_uncertain.
    "started_tool_call_ids",
)


def pack(value):
    # ASCII-only output escapes lone surrogates (and NUL), so every payload is
    # valid UTF-8 text that PostgreSQL accepts. Non-Latin text grows 2-3x in
    # storage; retained images, already ASCII base64, dominate the size anyway.
    # Messages reach here through model_dump(mode="json"), which already turns
    # non-finite floats into null, so allow_nan=False only guards our own fields.
    return json.dumps({"v": 1, "data": value}, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def unpack(text):
    # A future shape change bumps "v" and either rewrites stored bodies in an
    # Alembic data migration or upgrades older versions here when reading.
    payload = json.loads(text)
    if payload["v"] != 1:
        raise ValueError("Unsupported chat payload version")
    return payload["data"]


def encode_message(message):
    return {"type": message.type, "data": message.model_dump(mode="json")}


def decode_message(record):
    kwargs = record["data"].get("additional_kwargs", {})
    if ARTIFACT_SOURCE in kwargs:
        kwargs[ARTIFACT_SOURCE] = ArtifactSource(**kwargs[ARTIFACT_SOURCE])
    return messages_from_dict([record])[0]


def remove_artifact_source(message):
    """Apply the source opt-out to both copies, including receipts whose attachment was evicted."""
    extra = message.additional_kwargs
    changed = extra.pop(ARTIFACT_SOURCE, None) is not None
    metadata = extra.get("telegram", {})
    if metadata.get("kind") == CODE_ARTIFACT_KIND:
        filename = metadata.get("filename")
        receipt = f"Delivered as {filename}." if filename else "Code was delivered in this chat."
        # Older source-free file receipts have no separate filename field.
        # When source was retained, truncated excerpts always had a header
        # and a blank line; untruncated inline code can itself look like a receipt.
        if (
            not filename
            and not changed
            and metadata.get("source_truncated")
            and re.fullmatch(r"Delivered as [A-Za-z0-9][A-Za-z0-9 ._-]*\.", message.content)
        ):
            return False
        if message.content != receipt:
            message.content = receipt
            metadata["source_truncated"] = True
            changed = True
    elif message.type == "tool" and message.name in {"generate_svg", "generate_html", "generate_sticker"}:
        receipt = json.loads(message.content)
        key = ARTIFACT_SOURCE_KEYS[message.name.removeprefix("generate_")]
        if key in receipt:
            excerpt = receipt.pop(key)
            receipt.setdefault("source_chars", len(excerpt))
            receipt["source_truncated"] = True
            message.content = json.dumps(receipt, ensure_ascii=False)
            changed = True
    return changed


def encode_chat(data):
    result = {key: data[key] for key in CHAT_FIELDS if key in data}
    # JSON objects stringify int keys; order also matters for bounded eviction.
    result["message_routes"] = list(data.get("message_routes", {}).items())
    # The bot's own reactions, which Telegram never reports back. Validated both
    # ways: a stored body must not put arbitrary text into a receipt.
    own_reactions = clean_own_reactions(data.get("own_reactions") or ())
    if own_reactions:
        result["own_reactions"] = list(own_reactions.items())
    result["shared_chat_events"] = [encode_message(item) for item in data.get("shared_chat_events", ())]
    return pack(result)


def decode_chat(text):
    data = unpack(text)
    data["message_routes"] = dict(data["message_routes"])
    if "own_reactions" in data:
        data["own_reactions"] = clean_own_reactions(data["own_reactions"])
    data["shared_chat_events"] = [decode_message(item) for item in data["shared_chat_events"]]
    return data


def encode_topic(data):
    result = {key: data[key] for key in TOPIC_FIELDS if key in data}
    for key in ("message_edits", "reaction_count_state"):
        if key in data:
            result[key] = list(data[key].items())
    # The live deferred event references the mutable poll registry entry.
    # Rebind by poll ID rather than persisting a second copy of the origin.
    if data.get("deferred_poll_events"):
        result["deferred_poll_events"] = [
            {"event": entry["event"], "source": entry["source"]} for entry in data["deferred_poll_events"]
        ]
    return pack(result)


def decode_topic(text, polls):
    data = unpack(text)
    for key in ("message_edits", "reaction_count_state"):
        if key in data:
            data[key] = dict(data[key])
    if "processed_updates" in data:
        data["processed_updates"] = [tuple(key) for key in data["processed_updates"]]
    for entry in data.get("deferred_poll_events", []):
        entry["origin"] = polls.get(entry["event"]["poll_id"], {})
    return data
