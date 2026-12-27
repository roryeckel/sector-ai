"""Resolve editable Telegram media within the bound conversation."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import wraps

from telegram.constants import ChatType, MessageAttachmentType
from telegram.error import TelegramError

from .chat_metadata import IMAGE_REFERENCE, receipt_matches, utc_timestamp
from .debounce import saved_together
from .documents import DocumentTooLarge, document_record, download_telegram_file, is_image_document
from .history import conversation_event
from .image_generation import MAX_IMAGE_BYTES, ImageGenerationError
from .images import image_record, message_photos, remember_incoming_media

NO_IMAGE = "Reply to the image you want to edit or send it again."
AMBIGUOUS = "There are multiple images. Reply to the one you want to edit."
UNCONFIRMED = "Image delivery was uncertain. Reply to the version you want to edit."
CHANGED = "That message has changed. Reply to the updated image."
PROTECTED = "I can’t send a protected image to the image editor."
LIMITED_VISIBILITY = "Reply to the image you want to edit. I may not see every message in this group."


def track_image_access_changes(handler):
    """Announce message edits and bot membership changes before any SQL or lock wait."""

    @wraps(handler)
    async def wrapped(update, context):
        if not context.settings.image_edit_enabled:
            return await handler(update, context)
        # Membership updates load the root topic, which can be cold even
        # while a forum topic is active. Use the chat's shared, transient map.
        pending = context.chat_data.setdefault("pending_image_access_changes", {})
        token = object()
        pending[token] = update
        try:
            return await handler(update, context)
        finally:
            del pending[token]

    return wrapped


@conversation_event
async def record_unhandled_media(update, context):
    """Remember only the ID, in arrival order. No caption, media, or agent turn."""
    if context.accept_update(update):
        remember_incoming_media(context, update.effective_message)


@dataclass(frozen=True)
class ImageSource:
    message_id: int
    file_id: str
    # A replacement can arrive while any source is waiting for a slot or downloading.
    check_access: Callable[[], Awaitable[None]] | None = field(default=None, compare=False, repr=False)

    async def download(self, bot) -> bytes:
        try:
            file = await bot.get_file(self.file_id, read_timeout=30, connect_timeout=30)
            return await download_telegram_file(file, max_bytes=MAX_IMAGE_BYTES)
        except DocumentTooLarge:
            raise ImageGenerationError("The source image exceeds 20 MiB.") from None
        except Exception:
            # A Telegram exception can include a file URL with the bot token.
            raise ImageGenerationError("Could not retrieve that image from Telegram. Please send it again.") from None


def _live_image(message, *, reply: bool = False) -> dict | None:
    photos = message_photos(message)
    if photos:
        return image_record(photos[-1], message)
    document = document_record(message)
    if document and is_image_document(document):
        return document
    # A spoken request can describe an edit. A reply to someone else's
    # recording, or to any other unsupported attachment, cannot select a photo.
    if not reply and (getattr(message, "voice", None) or getattr(message, "audio", None)):
        return None
    if any(getattr(message, kind, None) for kind in MessageAttachmentType):
        raise ImageGenerationError("Provide a still PNG, JPEG or WebP image.")
    return None


def _delivered_image(entry, *, implicit: bool) -> dict | None:
    """New deliveries keep file IDs outside model-visible text. Accept older complete tool receipts too."""
    reference = entry.additional_kwargs.get(IMAGE_REFERENCE)
    if reference:
        return reference
    if (
        entry.type == "tool"
        and entry.name in {"generate_image", "edit_image", "generate_svg"}
        and isinstance(entry.content, str)
    ):
        try:
            receipt = json.loads(entry.content)
        except ValueError:
            return None
        if not isinstance(receipt, dict):
            return None
        if implicit and receipt.get("status") in {"delivery_uncertain", "execution_uncertain"}:
            raise ImageGenerationError(UNCONFIRMED)
        if receipt.get("status") == "delivered" and receipt.get("kind") == (
            "svg" if entry.name == "generate_svg" else "image"
        ):
            if not isinstance(receipt.get("telegram"), dict) or not receipt["telegram"].get("message_id"):
                if implicit:
                    raise ImageGenerationError(NO_IMAGE)
                return None
            if receipt.get("truncated"):
                # A shortened file ID isn't usable. Still mark the delivery so
                # an implicit edit cannot fall back to the original input.
                return {"message_id": receipt["telegram"].get("message_id")}
            return receipt["telegram"]
    return None


def has_image_delivery(context, message_id: int) -> bool:
    """Include command deliveries and tool receipts, even those predating private file references."""
    if message_id in context.conversation_data.get("last_image_outputs", ()):
        return True  # Compaction can drop the receipt for the most recent output.
    for entry in context.chat_message_history:
        if entry.type in {"ai", "tool"}:
            reference = _delivered_image(entry, implicit=False)
            if reference and reference.get("message_id") == message_id:
                return True
    return False


def _history_images(entry, *, implicit: bool) -> dict[int, dict]:
    extra = entry.additional_kwargs
    if entry.type in {"ai", "tool"}:
        ref = _delivered_image(entry, implicit=implicit)
        return {ref["message_id"]: ref} if ref and type(ref.get("message_id")) is int else {}
    meta = extra.get("telegram", {})
    if entry.type != "human" or meta.get("kind") == "chat_event":
        return {}
    ids = extra.get("album_message_ids") or [meta.get("message_id")]
    # Mixed albums store their records in separate lists, each in member order.
    # Older records with missing slots cannot be safely attributed by index.
    slots = extra.get("album_media") or ["images" if extra.get("images") else "documents"] * len(ids)
    if len(slots) != len(ids):
        return {}
    result = {}
    for kind in ("images", "documents"):
        records = extra.get(kind, [])
        member_ids = [mid for mid, slot in zip(ids, slots, strict=True) if slot == kind]
        if len(member_ids) != len(records):
            continue
        for mid, record in zip(member_ids, records, strict=True):
            if kind == "images" and not record.get("type") and record.get("still_photo") is True:
                result[mid] = record
            elif kind == "documents" and is_image_document(record):
                result[mid] = record
    return result


def _source(context, message_id, record: dict, *, check_history=None, group_history=False) -> ImageSource:
    if record.get("has_protected_content"):
        raise ImageGenerationError(PROTECTED)
    file_id = record.get("file_id")
    if type(message_id) is not int or message_id <= 0 or not isinstance(file_id, str) or not file_id:
        raise ImageGenerationError(NO_IMAGE)
    membership = context.image_membership_version()

    def check_state():
        if membership != context.image_membership_version():
            raise ImageGenerationError(NO_IMAGE)
        # Once accepted, the saved version governs selection, including for
        # an agent restarted by the very handler that registered this edit.
        for change in context.chat_data.get("pending_image_access_changes", {}).values():
            if getattr(change, "my_chat_member", None) is not None:
                raise ImageGenerationError(NO_IMAGE)
            if change.effective_message.message_id == message_id and not context.is_processed(change):
                raise ImageGenerationError(CHANGED)
        if check_history is not None:
            check_history()

    async def check_access():
        check_state()
        if group_history and not await context.verify_group_image_visibility():
            raise ImageGenerationError(LIMITED_VISIBILITY)
        try:
            chat = await context.bot.get_chat(context._chat_id)
        except TelegramError:
            # Exceptions can contain a Telegram file URL or bot token.
            raise ImageGenerationError("Could not verify chat protection with Telegram. Try again later.") from None
        if chat.id != context._chat_id:
            raise ImageGenerationError("Could not verify chat protection with Telegram. Try again later.")
        if chat.has_protected_content:
            context.retire_image_history_through(message_id)
            raise ImageGenerationError(PROTECTED)
        # A membership change or replacement may have arrived during either lookup.
        check_state()

    check_state()
    return ImageSource(message_id, file_id, check_access)


def _live_source(context, message, record, requested_id) -> ImageSource:
    identifier = getattr(message, "message_id", None)
    if requested_id is not None and requested_id != identifier:
        raise ImageGenerationError(
            "The selected image conflicts with the reply or attachment. Ask which image to edit."
        )
    return _source(context, identifier, record)


def _request_time(update):
    return utc_timestamp(getattr(update, "original_message_date", getattr(update.effective_message, "date", None)))


def _check_version(context, update, message_id: int) -> None:
    """A queued replacement keeps the original ID even if sent after the edit request."""
    receipt = context.conversation_data.get("message_edits", {}).get(message_id)
    if not receipt:
        return
    requested = _request_time(update)
    edited = receipt.get("at")
    if requested and edited:
        if edited < requested:
            return
        # Telegram dates have one-second precision. Only a known ordering
        # within that second establishes that the requester saw this version.
        sequence, request_id = receipt.get("sequence"), getattr(update, "update_id", None)
        # A tap's update ID orders the tap, never the creation of its keyboard.
        if (
            edited == requested
            and not getattr(update, "callback_query", None)
            and type(sequence) is int
            and type(request_id) is int
            and 0 <= sequence < request_id
        ):
            return
    raise ImageGenerationError(CHANGED)


def _check_reply_version(context, update, reply) -> None:
    """An edited instruction may carry a newer reply snapshot than the original request."""
    receipt = context.conversation_data.get("message_edits", {}).get(reply.message_id)
    edited = utc_timestamp(getattr(reply, "edit_date", None))
    requested = _request_time(update)
    if receipt and not receipt_matches(receipt, reply):
        # A live reply can prove an edit we missed only between two known times.
        known = receipt.get("at")
        if not (known and edited and requested and known < edited < requested):
            raise ImageGenerationError(CHANGED)
    if edited and (not requested or edited >= requested):
        # Only a matching receipt has a sequence to break a timestamp tie.
        if not receipt or edited != requested or receipt.get("at") != edited:
            raise ImageGenerationError(CHANGED)
    _check_version(context, update, reply.message_id)


def _history_source(context, update, message_id: int, record: dict) -> ImageSource:
    """Freeze the file for sibling variants, but recheck access after any wait."""
    chat = getattr(update, "effective_chat", None)
    group = getattr(chat, "type", None) in {ChatType.GROUP, ChatType.SUPERGROUP}

    def check_history():
        if group and not context.group_images_visible():
            raise ImageGenerationError(LIMITED_VISIBILITY)
        start = context.image_history_start(group=group)
        if not start or message_id < start or message_id <= context.conversation_data.get("unhandled_media_id", 0):
            raise ImageGenerationError(NO_IMAGE)
        _check_version(context, update, message_id)

    return _source(context, message_id, record, check_history=check_history, group_history=group)


def resolve_image(
    context, update, message_id: int | None = None, *, image_outputs: dict[int, dict] | None = None
) -> ImageSource:
    """Prefer a live reply or attachment. Only resolve IDs from trusted records in this topic."""
    if message_id is not None and (type(message_id) is not int or message_id <= 0):
        raise ImageGenerationError("message_id must be a positive integer.")
    if getattr(update.effective_message, "has_protected_content", None) is True:
        raise ImageGenerationError(PROTECTED)
    # A callback's message belongs to the bot. Its reply and any reply a
    # superseded turn left in reply_target are context, not user selections.
    message = None if getattr(update, "callback_query", None) else update.effective_message
    if getattr(message, "external_reply", None) is not None or getattr(message, "reply_to_story", None) is not None:
        raise ImageGenerationError("Please send the image in this conversation.")
    current_id = getattr(update.effective_message, "message_id", None)
    if message_id is not None and image_outputs and message_id in image_outputs:
        return _source(context, message_id, image_outputs[message_id])
    reply = getattr(message, "reply_to_message", None)
    if getattr(reply, "forum_topic_created", None) and reply.message_id == context._message_thread_id:
        reply = None  # Telegram's automatic topic anchor.
    if reply is not None:
        if not context.in_conversation(reply):
            raise ImageGenerationError("Please send the image in this conversation.")
        _check_reply_version(context, update, reply)
        if record := _live_image(reply, reply=True):
            return _live_source(context, reply, record, message_id)
    if group := getattr(message, "media_group_id", None):
        if message_id is None:
            raise ImageGenerationError(AMBIGUOUS)
        for member in getattr(message, "album_messages", None) or [message]:
            if member.message_id == message_id and (record := _live_image(member)):
                if message_id != current_id:
                    _check_version(context, update, message_id)
                return _live_source(context, member, record, message_id)
        # A late caption can refer to a sibling that was flushed separately.
        if saved_together(context, group, current_id, message_id):
            for entry in reversed(context.chat_message_history):
                if entry.type == "human" and (record := _history_images(entry, implicit=False).get(message_id)):
                    return _history_source(context, update, message_id, record)
        raise ImageGenerationError("Select an image from the attached album.")
    if record := _live_image(message):
        return _live_source(context, message, record, message_id)
    # A button press has no message ID of its own. The keyboard's creation
    # is the latest point at which we can prove an image was already visible.
    if message is None:
        if message_id is None or type(current_id) is not int or message_id > current_id:
            raise ImageGenerationError(NO_IMAGE)
    elif reply is not None and message_id is None:
        raise ImageGenerationError(NO_IMAGE)
    elif message_id is not None and type(current_id) is int and message_id >= current_id:
        # A previous turn may have delivered after this request arrived.
        raise ImageGenerationError(NO_IMAGE)
    if message_id is None and context.conversation_data.get("unconfirmed_image_delivery"):
        raise ImageGenerationError(UNCONFIRMED)
    candidates = {}
    for entry in reversed(context.chat_message_history):
        images = _history_images(entry, implicit=message_id is None)
        if message_id is not None:
            if message_id in images:
                # Vision can restore a smaller rendition under the same ID.
                # Prefer a confirmed delivery over that preview.
                if entry.type in {"ai", "tool"} and images[message_id].get("file_id"):
                    return _history_source(context, update, message_id, images[message_id])
                candidates.setdefault(message_id, images[message_id])
            continue
        # A restarted request can see a newer participant's attachment as
        # well as later deliveries. Neither was present when the user asked.
        if type(current_id) is int and any(type(mid) is int and mid >= current_id for mid in images):
            raise ImageGenerationError(NO_IMAGE)
        if entry.type == "human":
            extra = entry.additional_kwargs
            meta = extra.get("telegram", {})
            if meta.get("kind") == "chat_event" and not extra.get("interaction"):
                continue
            # The output of the last edit takes precedence over its input.
            if not candidates:
                # A late album member may have been saved in its own entry.
                if extra.get("album_item") or extra.get("album_message_ids"):
                    raise ImageGenerationError(AMBIGUOUS)
                candidates.update(images)
            if images or meta.get("message_id") != current_id:
                break
        else:
            candidates.update(images)
    if len(candidates) > 1:
        raise ImageGenerationError(AMBIGUOUS)
    if candidates:
        source = _history_source(context, update, *next(iter(candidates.items())))
        if message_id is None:
            if source.message_id < context.conversation_data.get("latest_media_id", 0):
                raise ImageGenerationError(NO_IMAGE)
            # Compaction can keep a pending input or just the last variant
            # while evicting earlier tool receipts. IDs alone cannot fetch
            # pixels, but they tell us when this apparent choice is unsafe.
            outputs = context.conversation_data.get("last_image_outputs", ())
            if outputs and source.message_id <= max(outputs):
                if len(outputs) > 1:
                    raise ImageGenerationError(AMBIGUOUS)
                if source.message_id != outputs[0]:
                    raise ImageGenerationError(NO_IMAGE)
        return source
    raise ImageGenerationError(NO_IMAGE)
