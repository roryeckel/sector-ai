"""Resolve editable Telegram media within the bound conversation."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import wraps

from telegram.constants import ChatType, MessageAttachmentType
from telegram.error import TelegramError

from .chat_metadata import IMAGE_REFERENCE, receipt_matches, utc_now, utc_timestamp
from .debounce import batch_members, saved_together
from .documents import DocumentTooLarge, document_record, download_telegram_file, is_image_document
from .errors import StoreStopped
from .history import conversation_event
from .image_generation import MAX_IMAGE_BYTES, ImageGenerationError
from .images import has_visual_media, image_record, message_photos, remember_incoming_media

NO_IMAGE = "Reply to the image you want to edit or send it again."
AMBIGUOUS = "There are multiple images. Reply to the one you want to edit."
UNCONFIRMED = "Image delivery was uncertain. Reply to the version you want to edit."
CHANGED = "That message has changed. Reply to the updated image."
PROTECTED = "I can’t send a protected image to the image editor."
LIMITED_VISIBILITY = "Reply to the image you want to edit. I may not see every message in this group."
MEMBERSHIP_UNKNOWN = "I couldn’t verify my membership in this chat. Please try again later."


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
        except BaseException:
            # A cancelled or failed observation must not release an older
            # source when its pending marker goes away. Startup rechecks access.
            if not context.is_processed(update):
                context.chat_data["image_access_failed"] = True
                context.bot_data["incomplete_media_updates"] = True
            raise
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
        except StoreStopped:
            raise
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


def _active_member(status, is_member) -> bool:
    return status in {"member", "administrator", "creator"} or (status == "restricted" and is_member is True)


def _inactive_since(context, version):
    lost = context.chat_data.get("image_membership_lost")
    if isinstance(lost, dict) and lost["membership"] == version:
        return lost["at"]
    saved = context.chat_data.get("bot_membership", {})
    if saved and [saved.get("changed_at", ""), saved.get("sequence", -1)] == version:
        if not _active_member(saved.get("status"), saved.get("permissions", {}).get("is_member")):
            return saved["changed_at"]
    return None


async def _check_membership(context, version):
    try:
        member = await context.bot.get_chat_member(context._chat_id, context.bot.id)
    except TelegramError:
        raise ImageGenerationError(MEMBERSHIP_UNKNOWN) from None
    if member.user.id != context.bot.id:
        raise ImageGenerationError(MEMBERSHIP_UNKNOWN)
    if not _active_member(member.status, getattr(member, "is_member", None)):
        if version == context.image_membership_version():
            # A subsequent successful lookup alone cannot account for the gap.
            context.chat_data["image_membership_lost"] = {"membership": version, "at": utc_now()}
        raise ImageGenerationError(MEMBERSHIP_UNKNOWN)


def _source(
    context, update, message_id, record: dict, *, live=False, check_history=None, group_history=False
) -> ImageSource:
    if record.get("has_protected_content"):
        raise ImageGenerationError(PROTECTED)
    file_id = record.get("file_id")
    if type(message_id) is not int or message_id <= 0 or not isinstance(file_id, str) or not file_id:
        raise ImageGenerationError(NO_IMAGE)
    membership = context.image_membership_version()
    requested = _request_time(update)
    sequence = getattr(update, "update_id", None)
    recovering = _inactive_since(context, membership)
    if recovering and not live:
        raise ImageGenerationError(NO_IMAGE)
    if recovering and (not requested or requested <= recovering):
        raise ImageGenerationError(MEMBERSHIP_UNKNOWN)
    # Arrival tickets cover in-flight handlers. Telegram ordering also covers
    # an older request redelivered after the membership update was persisted.
    same_request = type(sequence) is int and membership == [requested, sequence]
    if membership[0] and not same_request and not _before_request(update, *membership):
        raise ImageGenerationError(NO_IMAGE)
    chat_type = getattr(getattr(update, "effective_chat", None), "type", None)

    def check_state():
        store = context.bot_data.get("chat_store")
        if store is not None:
            store.check()
        if membership != context.image_membership_version() or context.image_request_predates_membership():
            raise ImageGenerationError(NO_IMAGE)
        if context.chat_data.get("image_access_failed") or _inactive_since(context, membership) != recovering:
            raise ImageGenerationError(MEMBERSHIP_UNKNOWN)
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
        nonlocal membership, recovering
        check_state()
        if group_history and not await context.verify_group_image_visibility():
            raise ImageGenerationError(LIMITED_VISIBILITY)
        if chat_type in {ChatType.GROUP, ChatType.SUPERGROUP, ChatType.CHANNEL}:
            await _check_membership(context, membership)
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
        # A membership change or replacement may have arrived during the lookups.
        check_state()
        if recovering:
            # Telegram may have expired the rejoin update. Only a fresh live
            # request, verified above, can start a new range across all topics.
            group = chat_type in {ChatType.GROUP, ChatType.SUPERGROUP}
            context.mark_image_membership_change(requested, sequence, group=group, resumed_by_request=True)
            membership = context.image_membership_version()
            recovering = None
            if group:
                await context.verify_group_image_visibility(membership=membership)
            check_state()

    check_state()
    return ImageSource(message_id, file_id, check_access)


def _live_source(context, update, message, record, requested_id) -> ImageSource:
    identifier = getattr(message, "message_id", None)
    if requested_id is not None and requested_id != identifier:
        raise ImageGenerationError(
            "The selected image conflicts with the reply or attachment. Ask which image to edit."
        )
    return _source(context, update, identifier, record, live=True)


def _request_time(update):
    return utc_timestamp(getattr(update, "original_message_date", getattr(update.effective_message, "date", None)))


def _before_request(update, at, sequence=None) -> bool:
    """Telegram dates have second precision; a tap orders the tap, never its keyboard."""
    requested = _request_time(update)
    if not requested or not at:
        return False
    if at != requested:
        return at < requested
    request_id = getattr(update, "update_id", None)
    return (
        not getattr(update, "callback_query", None)
        and type(sequence) is int
        and type(request_id) is int
        and 0 <= sequence < request_id
    )


def _check_version(context, update, message_id: int, *, edited_at=None) -> None:
    """A queued replacement keeps the original ID even if sent after the edit request."""
    receipt = context.conversation_data.get("message_edits", {}).get(message_id)
    if receipt and not _before_request(update, receipt.get("at"), receipt.get("sequence")):
        raise ImageGenerationError(CHANGED)
    # Restored replies and album members can outlive the bounded receipt.
    if edited_at and (not receipt or edited_at > receipt["at"]) and not _before_request(update, edited_at):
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
    # A clarification can take over an unanswered request while someone
    # else's photo enters history. Earlier selections constrain history;
    # only a fresh reply or attachment can override them.
    for turn in batch_members(context):
        previous = getattr(turn.filed_update, "effective_message", None)
        target = getattr(previous, "reply_to_message", None)
        if has_visual_media(target):
            if target.message_id != message_id:
                raise ImageGenerationError(AMBIGUOUS)
        elif has_visual_media(previous) and message_id not in turn.message_ids:
            raise ImageGenerationError(AMBIGUOUS)
    chat = getattr(update, "effective_chat", None)
    group = getattr(chat, "type", None) in {ChatType.GROUP, ChatType.SUPERGROUP}
    if group:
        # Telegram may omit other bots' posts and edits even with privacy
        # mode off. Include the source: restoring a preview from a reply
        # doesn't establish that we receive updates for the original post.
        current = getattr(update.effective_message, "message_id", None)
        if type(current) is not int:
            raise ImageGenerationError(NO_IMAGE)
        observed = {
            mid
            for key in ("ingested_messages", "sent_message_ids")
            for mid in context.conversation_data.get(key, ())
            if message_id <= mid < current
        }
        if len(observed) != current - message_id:
            raise ImageGenerationError(LIMITED_VISIBILITY)

    def check_history():
        if group and not context.group_images_visible():
            raise ImageGenerationError(LIMITED_VISIBILITY)
        start = context.image_history_start(group=group)
        if not start or message_id < start or message_id <= context.conversation_data.get("unhandled_media_id", 0):
            raise ImageGenerationError(NO_IMAGE)
        _check_version(context, update, message_id, edited_at=record.get("edited_at"))

    return _source(context, update, message_id, record, check_history=check_history, group_history=group)


@dataclass(frozen=True)
class ImageHistory:
    """What was known when the request began, before a sibling tool can send another image."""

    latest_input: int
    outputs: tuple[int, ...]
    unconfirmed: bool

    @classmethod
    def capture(cls, context):
        data = context.conversation_data
        return cls(
            data.get("latest_media_id", 0),
            tuple(data.get("last_image_outputs", ())),
            bool(data.get("unconfirmed_image_delivery")),
        )


def _selected_image(context, message_id: int, history: ImageHistory) -> dict:
    """A model-selected ID can name an older image only with the newer context intact."""
    latest = history.latest_input
    missing_input = latest > message_id
    outputs = history.outputs
    # A single surviving variant can look like the only result. Require the
    # whole set of receipts before selecting one of them or an earlier input.
    missing_outputs = set(outputs) if outputs and message_id <= max(outputs) else set()
    selected = None
    for entry in reversed(context.chat_message_history):
        if entry.type in {"ai", "tool"}:
            ref = _delivered_image(entry, implicit=False)
            if ref and ref.get("file_id"):
                missing_outputs.discard(ref.get("message_id"))
                if ref.get("message_id") == message_id:
                    # Prefer the delivery over a smaller restored vision preview.
                    selected = ref
        elif entry.type == "human":
            extra = entry.additional_kwargs
            meta = extra.get("telegram", {})
            if meta.get("kind") == "chat_event":
                continue
            ids = extra.get("album_message_ids") or [meta.get("message_id")]
            if latest in ids:
                missing_input = False
            if selected is None and message_id in ids:
                selected = _history_images(entry, implicit=False).get(message_id)
    if missing_input or missing_outputs or not selected:
        raise ImageGenerationError(NO_IMAGE)
    return selected


def resolve_image(
    context,
    update,
    message_id: int | None = None,
    *,
    image_outputs: dict[int, dict] | None = None,
    history: ImageHistory | None = None,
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
        return _source(context, update, message_id, image_outputs[message_id])
    reply = getattr(message, "reply_to_message", None)
    original_reply_id = getattr(update, "original_reply_id", None)
    if original_reply_id is not None and original_reply_id != getattr(reply, "message_id", None):
        # A corrected instruction can omit a deleted or inaccessible target.
        # Its original snapshot cannot establish which version is current.
        raise ImageGenerationError(CHANGED)
    if getattr(reply, "forum_topic_created", None) and reply.message_id == context._message_thread_id:
        reply = None  # Telegram's automatic topic anchor.
    if reply is not None:
        if not context.in_conversation(reply):
            raise ImageGenerationError("Please send the image in this conversation.")
        _check_reply_version(context, update, reply)
        if record := _live_image(reply, reply=True):
            return _live_source(context, update, reply, record, message_id)
    if group := getattr(message, "media_group_id", None):
        if message_id is None:
            raise ImageGenerationError(AMBIGUOUS)
        for member in getattr(message, "album_messages", None) or [message]:
            if member.message_id == message_id and (record := _live_image(member)):
                if message_id != current_id:
                    _check_version(context, update, message_id)
                return _live_source(context, update, member, record, message_id)
        # A late caption can refer to a sibling that was flushed separately.
        if saved_together(context, group, current_id, message_id):
            for entry in reversed(context.chat_message_history):
                if entry.type == "human" and (record := _history_images(entry, implicit=False).get(message_id)):
                    return _history_source(context, update, message_id, record)
        raise ImageGenerationError("Select an image from the attached album.")
    if record := _live_image(message):
        return _live_source(context, update, message, record, message_id)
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
    # A model guessing an ID cannot disambiguate a lost Telegram acknowledgment.
    history = history or ImageHistory.capture(context)
    if history.unconfirmed or context.conversation_data.get("unconfirmed_image_delivery"):
        raise ImageGenerationError(UNCONFIRMED)
    if message_id is not None:
        return _history_source(context, update, message_id, _selected_image(context, message_id, history))
    candidates = {}
    for entry in reversed(context.chat_message_history):
        images = _history_images(entry, implicit=True)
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
        if source.message_id < history.latest_input:
            raise ImageGenerationError(NO_IMAGE)
        outputs = history.outputs
        if outputs and source.message_id <= max(outputs):
            if len(outputs) > 1:
                raise ImageGenerationError(AMBIGUOUS)
            if source.message_id != outputs[0]:
                raise ImageGenerationError(NO_IMAGE)
        return source
    raise ImageGenerationError(NO_IMAGE)
