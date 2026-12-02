"""Stickers as cheap metadata, inbound and outbound.

A Telegram sticker carries no text and its artwork is not read by the chat
model. Instead, a message keeps one metadata record per sticker and every text
projection renders a short marker, for example::

    [sticker: 😹, set "CatPack", static, 512x512]

No sticker image is downloaded by default: markers keep history, engagement,
compaction and token estimates cheap. Outbound tools replay a sticker observed
in the same conversation or build a static one from the SVG generator.

A record holds ``type`` (always ``sticker``), ``id`` (Telegram's unique ID),
``file_id``, ``chat_id`` (the conversation that observed it), ``sticker_type``
(``static``, ``animated`` or ``video``), ``emoji``, ``set_name`` and the
dimensions Telegram reported. The ``file_id`` is what an outbound send reuses;
it is never accepted from model arguments.
"""

import logging
from io import BytesIO

logger = logging.getLogger(__name__)

STICKER_MARKER_WORD = "sticker"
#: Telegram's static-sticker limits. Animated/video stickers have their own
#: format, but generated stickers are always static images.
MAX_STICKER_SIDE = 512
MAX_STICKER_BYTES = 512 * 1024
MAX_STICKER_EMOJI_CHARS = 16
MAX_STICKER_SET_CHARS = 64
STICKER_TYPES = ("static", "animated", "video")


def _positive_int(value) -> int:
    return value if type(value) is int and value > 0 else 0


def _text(value, limit: int) -> str:
    """Flatten sender-facing text so it cannot forge another marker line."""
    if not isinstance(value, str):
        return ""
    cleaned = "".join(" " if (ord(character) < 32 or character in "[]\r\n") else character for character in value)
    return " ".join(cleaned.split())[:limit]


def _identifiable(media) -> bool:
    """A real Telegram sticker object, not an arbitrary attribute on a mock."""
    return any(isinstance(getattr(media, attribute, None), str) for attribute in ("file_id", "file_unique_id"))


def message_sticker(message):
    """The sticker attached to a message, if any."""
    sticker = getattr(message, "sticker", None)
    if sticker is not None and _identifiable(sticker):
        return sticker
    return None


def sticker_type(sticker) -> str:
    """The sticker's format, never its Bot API kind (regular, mask, custom)."""
    if getattr(sticker, "is_video", None) is True:
        return "video"
    if getattr(sticker, "is_animated", None) is True:
        return "animated"
    return "static"


def sticker_media_record(sticker, *, chat_id=None) -> dict | None:
    """A metadata-only record, enough to render a marker and re-send later."""
    if sticker is None or not _identifiable(sticker):
        return None
    record = {"type": "sticker"}
    identifier = getattr(sticker, "file_unique_id", None) or getattr(sticker, "file_id", None)
    if isinstance(identifier, str) and identifier:
        record["id"] = identifier
    file_id = getattr(sticker, "file_id", None)
    if isinstance(file_id, str) and file_id:
        record["file_id"] = file_id
    emoji = _text(getattr(sticker, "emoji", None), MAX_STICKER_EMOJI_CHARS)
    if emoji:
        record["emoji"] = emoji
    set_name = _text(getattr(sticker, "set_name", None), MAX_STICKER_SET_CHARS)
    if set_name:
        record["set_name"] = set_name
    width = _positive_int(getattr(sticker, "width", None))
    height = _positive_int(getattr(sticker, "height", None))
    if width:
        record["width"] = width
    if height:
        record["height"] = height
    if type(chat_id) is int:
        record["chat_id"] = chat_id
    record["sticker_type"] = sticker_type(sticker)
    return record


def sticker_record(message) -> dict | None:
    """The metadata-only record for a message's sticker, if it has one."""
    sticker = message_sticker(message)
    if sticker is None:
        return None
    chat = getattr(message, "chat", None)
    return sticker_media_record(sticker, chat_id=getattr(chat, "id", None))


def message_sticker_records(message) -> list[dict]:
    """The sticker records attached to a stored message, if any."""
    records = getattr(message, "additional_kwargs", {}).get("stickers") or []
    return [record for record in records if isinstance(record, dict)] if isinstance(records, list) else []


def sticker_marker(record: dict) -> str:
    """One stable text line per sticker, for every text projection.

    Missing emoji or set names are omitted rather than shown as ``None``, and
    dimensions Telegram did not report become ``unknown size``. Stored values
    are flattened again: history is data, and a crafted label must not be able
    to break out of the marker.
    """
    if not isinstance(record, dict):
        record = {}
    emoji = _text(record.get("emoji"), MAX_STICKER_EMOJI_CHARS)
    set_name = _text(record.get("set_name"), MAX_STICKER_SET_CHARS)
    kind = record.get("sticker_type")
    if kind not in STICKER_TYPES:
        kind = "static"
    width = _positive_int(record.get("width"))
    height = _positive_int(record.get("height"))
    size = f"{width}x{height}" if width and height else "unknown size"
    fields = []
    if emoji:
        fields.append(emoji)
    if set_name:
        fields.append(f'set "{set_name}"')
    fields.extend((kind, size))
    return f"[{STICKER_MARKER_WORD}: {', '.join(fields)}]"


def sticker_markers(records) -> list[str]:
    """One marker line per sticker, in message order."""
    return [sticker_marker(record) for record in records or []]


def sticker_reply_metadata(message) -> dict:
    """Fields a message_metadata reply target carries for a replied sticker."""
    record = sticker_record(message)
    if record is None:
        return {}
    target = {"sticker": True}
    for source, key in (("emoji", "sticker_emoji"), ("set_name", "sticker_set"), ("file_id", "sticker_file_id")):
        value = record.get(source)
        if isinstance(value, str) and value:
            target[key] = value
    return target


def _other_chat(context, message) -> bool:
    """Whether Telegram says this message belongs to a different chat."""
    chat_id = getattr(getattr(message, "chat", None), "id", None)
    bound = getattr(context, "_chat_id", None)
    return type(chat_id) is int and type(bound) is int and chat_id != bound and chat_id != 0


def resolve_sticker(context, update, message_id: int) -> tuple[dict | None, str | None]:
    """Find an observed sticker by message ID, within this conversation only.

    The replied-to message is checked first because Telegram includes it even
    when the original was compacted out of retained history. An external reply
    names another chat and is always refused, whatever its sticker object says.
    """
    message = getattr(update, "effective_message", None)
    external = getattr(message, "external_reply", None)
    if external is not None and getattr(external, "message_id", None) == message_id:
        return None, "That sticker belongs to another chat and cannot be sent here."
    reply = getattr(message, "reply_to_message", None)
    if reply is not None and getattr(reply, "message_id", None) == message_id:
        if _other_chat(context, reply):
            return None, "That sticker belongs to another chat and cannot be sent here."
        record = sticker_record(reply)
        if record is None:
            return None, f"Message {message_id} is not a sticker in this conversation."
        return record, None
    for item in reversed(getattr(context, "chat_message_history", []) or []):
        metadata = getattr(item, "additional_kwargs", {}).get("telegram") or {}
        if metadata.get("message_id") != message_id or metadata.get("kind") == "chat_event":
            continue
        records = message_sticker_records(item)
        if not records:
            return None, f"Message {message_id} is not a sticker in this conversation."
        record = records[0]
        record_chat = record.get("chat_id")
        if type(record_chat) is int and not _same_chat_id(context, record_chat):
            return None, "That sticker belongs to another chat and cannot be sent here."
        return record, None
    return None, f"No message with ID {message_id} was found in this conversation."


def _same_chat_id(context, chat_id: int) -> bool:
    bound = getattr(context, "_chat_id", None)
    return type(bound) is not int or bound == chat_id or chat_id == 0


def sticker_image(image: BytesIO) -> BytesIO:
    """Fit a rendered sticker inside Telegram's static-sticker limits.

    The longer side becomes exactly ``MAX_STICKER_SIDE`` and the other stays at
    or below it. The result is a lossless WebP when it fits under 512 KB; a
    lossy pass is attempted before giving up. A failure raises ``ValueError``;
    the caller validates before any Telegram send, so nothing is delivered.
    """
    from PIL import Image

    try:
        image.seek(0)
        with Image.open(image) as source:
            source.load()
            width, height = source.size
            if not _positive_int(width) or not _positive_int(height):
                raise ValueError("The rendered sticker has no pixels.")
            scale = MAX_STICKER_SIDE / max(width, height)
            target = (max(1, round(width * scale)), max(1, round(height * scale)))
            rendered = source.convert("RGBA")
            if rendered.size != target:
                rendered = rendered.resize(target, Image.Resampling.LANCZOS)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("The rendered sticker could not be read as an image.") from error
    for options in (
        {"lossless": True, "method": 6},
        {"quality": 92, "method": 6},
        {"quality": 80, "method": 6},
        {"quality": 65, "method": 6},
    ):
        output = BytesIO()
        try:
            rendered.save(output, format="WEBP", **options)
        except Exception as error:
            raise ValueError("The rendered sticker could not be encoded.") from error
        data = output.getvalue()
        if len(data) <= MAX_STICKER_BYTES:
            output.seek(0)
            return output
    raise ValueError("The rendered sticker exceeds Telegram's 512 KB limit.")


async def handle_sticker(update, context) -> None:
    """Route a sticker into the normal agent turn; no image is downloaded."""
    from .agent import run_agent

    await run_agent(update, context, stickers=[update.effective_message], debounce=True)
