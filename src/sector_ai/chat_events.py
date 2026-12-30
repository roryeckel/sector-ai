"""Observe selected service messages without starting autonomous agent turns."""

import asyncio
import json
import logging
from functools import partial
from hashlib import sha256

from langchain_core.messages import HumanMessage
from telegram.constants import ChatType
from telegram.ext import filters

from .audio import audio_record, message_audio_records
from .chat_metadata import (
    DRAFT_TEXT_OMITTED,
    actor_metadata,
    chat_metadata,
    edit_text_and_digest,
    is_skill_draft_message,
    message_excerpt,
    message_metadata,
    receipt_matches,
    text_value,
    transcript_excerpt,
    user_authored_text,
    utc_now,
    utc_timestamp,
)
from .debounce import (
    AlbumMessage,
    addressed_to_bot,
    album_item_turns,
    before_a_queued_clear,
    chain_restarts,
    count_edit,
    leave,
    mark_stored,
    pending_watermarks_through,
    register_place,
    replies_to_bot,
    restart_of,
    retry_released,
    saved_album_version,
    saved_turns_for_message,
    supersede,
    take_over_again,
    turn_for_message,
    unstored_turn_for_message,
    update_album_version,
    wait_for_earlier,
)
from .documents import document_record, is_skill_import_document, message_document_records
from .history import conversation_event, in_place
from .image_editing import has_image_delivery, track_image_access_changes
from .images import album_group, message_photos, remember_incoming_media
from .media import load_items, loads_as, media_version, unloaded_record
from .poll_tracking import (
    MAX_POLL_OPTIONS,
    correct_option_ids,
    plain_int,
    poll_type,
    poll_vote_correct,
    poll_vote_labels,
)
from .sector_context import SectorContext, album_slot
from .stickers import message_sticker_records, sticker_record
from .storage.hooks import bind_update, changing, chat_admission, load_topic

logger = logging.getLogger(__name__)

# Live locations arrive as a stream of edits; none of them changes what was said.
MESSAGE_EDIT_FILTER = (filters.UpdateType.EDITED_MESSAGE | filters.UpdateType.EDITED_CHANNEL_POST) & ~(
    filters.LOCATION | filters.VENUE
)

CHAT_EVENT_FILTER = (
    filters.StatusUpdate.NEW_CHAT_MEMBERS
    | filters.StatusUpdate.LEFT_CHAT_MEMBER
    | filters.StatusUpdate.NEW_CHAT_TITLE
    | filters.StatusUpdate.PINNED_MESSAGE
    | filters.StatusUpdate.FORUM_TOPIC_CREATED
    | filters.StatusUpdate.FORUM_TOPIC_EDITED
    | filters.StatusUpdate.FORUM_TOPIC_CLOSED
    | filters.StatusUpdate.FORUM_TOPIC_REOPENED
)

#: Users may set multiple reactions; bound malformed or future payloads rather
#: than copying an unbounded list into history.
MAX_REACTIONS_IN_EVENT = 8

#: Count updates are absolute snapshots; one state per message is enough.
MAX_REACTION_COUNT_STATES = 512

#: A reaction event repeats the target briefly; the message itself is normally
#: still in the same transcript.
MAX_REACTION_TARGET_EXCERPT = 200


@conversation_event
async def handle_chat_event(update, context):
    message = update.effective_message
    event = None
    members = getattr(message, "new_chat_members", None)
    left = getattr(message, "left_chat_member", None)
    title = text_value(getattr(message, "new_chat_title", None))
    pinned = getattr(message, "pinned_message", None)
    created = getattr(message, "forum_topic_created", None)
    edited = getattr(message, "forum_topic_edited", None)
    if isinstance(members, (tuple, list)) and members:
        event = {"event": "members_joined", "members": [actor_metadata(user) for user in members[:20]]}
        if len(members) > 20:
            event["omitted_members"] = len(members) - 20
    elif left:
        event = {"event": "member_left", "member": actor_metadata(left)}
    elif title:
        event = {"event": "chat_title_changed", "title": title}
    elif pinned:
        excluded_ids = context.draft_message_ids()
        target = message_metadata(pinned, include_reply=False, excluded_reply_ids=excluded_ids)
        excerpt = message_excerpt(pinned, 600, excluded_ids=excluded_ids)
        if excerpt:
            target["excerpt"] = excerpt
        event = {"event": "message_pinned", "message": target}
    elif created:
        event = {"event": "topic_created", "name": text_value(created.name)}
    elif edited:
        event = {"event": "topic_edited"}
        name = text_value(getattr(edited, "name", None))
        if name:
            event["name"] = name
    elif getattr(message, "forum_topic_closed", None):
        event = {"event": "topic_closed"}
    elif getattr(message, "forum_topic_reopened", None):
        event = {"event": "topic_reopened"}
    # accept_update records a new title like any other label, unless a newer update already did.
    if event is None or not context.accept_update(update):
        return
    if event["event"].startswith("topic_"):
        topic = context.conversation_data.setdefault("topic_metadata", {})
        if event.get("name"):
            topic["name"] = event["name"]
        if event["event"] in {"topic_closed", "topic_reopened", "topic_created"}:
            topic["closed"] = event["event"] == "topic_closed"
    metadata = {"kind": "chat_event", **message_metadata(message, excluded_reply_ids=context.draft_message_ids())}
    context.chat_message_history.append(
        HumanMessage(
            name="telegram_event",
            content="Telegram service event (observed data): " + json.dumps(event, ensure_ascii=False),
            additional_kwargs={"telegram": metadata},
        )
    )
    context._enforce_history_cap()


#: Starts an observed event's entry; JSON of the event follows.
EVENT_PREFIX = "Telegram event (observed data): "
#: An edit event's text when the edit left the message none.
NO_EDITED_TEXT = "[non-text message edited]"
#: Replaces one edited draft caption (other album captions stay).
DRAFT_CAPTION_OMITTED = DRAFT_TEXT_OMITTED


def observed_event(event: dict, metadata: dict, extra: dict | None = None):
    additional_kwargs = {"telegram": {"kind": "chat_event", **metadata}}
    if extra:
        additional_kwargs.update(extra)
    return HumanMessage(
        name="telegram_event",
        content=EVENT_PREFIX + json.dumps(event, ensure_ascii=False),
        additional_kwargs=additional_kwargs,
    )


def _edit_version(update, context=None) -> dict | None:
    """When the edit was made, its update order and a digest of the edited content."""
    message = update.effective_message
    if type(getattr(message, "message_id", None)) is not int:
        return None
    if context is not None and (is_skill_draft_message(message) or message.message_id in context.draft_message_ids()):
        # A draft edit receipt stores only a hash; hash the omitted marker so
        # the digest cannot be used to confirm a guessed draft after /clear.
        message = _DraftOmittedMessage(message, DRAFT_CAPTION_OMITTED)
    metadata = message_metadata(message)
    text, digest = edit_text_and_digest(message)
    update_id = getattr(update, "update_id", None)
    return {
        "at": metadata.get("edited_at") or utc_now(),
        "sequence": update_id if type(update_id) is int else -1,
        "digest": digest,
        "text": text,
    }


def edit_changes_message(update, context, *, waiting=None) -> bool:
    """Whether this edit is new, not stale, and not a redelivery. Never awaits."""
    return _edit_status(update, context, _edit_version(update, context), waiting=waiting) == "changed"


def _stored_version(context, message) -> dict | None:
    """A receipt of the saved version of ``message``, for a message with none yet: an unanswered turn's, or an album item's.

    No edit of it was recorded since (each records a receipt), so the turn
    holds the version history holds (``Turn.filed_update``). It comes before
    every edit of the message: its first snapshot repeating it is unchanged,
    as any later one is, and spends no restart (rules 3, 5). An album item's
    own turn may have finished (decided against) while another item's answer
    is unsent, which an edit of any item restarts: its version is kept with
    the album (``debounce.saved_album_version``).
    """
    message_id = message.message_id
    for holder in saved_turns_for_message(context, message_id, owing=False):
        saved = getattr(holder.filed_update, "effective_message", None)
        items = saved.album_messages if isinstance(saved, AlbumMessage) else [saved]
        for item in items:
            if getattr(item, "message_id", None) == message_id:
                return {"at": "", "sequence": -1, "digest": edit_text_and_digest(item)[1]}
    group = _album_in_conversation(context, message)
    digest = saved_album_version(context, group, message_id) if group is not None else None
    return {"at": "", "sequence": -1, "digest": digest} if digest is not None else None


def _edit_status(update, context, version, *, waiting=None):
    """Distinguish a content change from an unchanged snapshot that advances the update sequence."""
    if version is None or context.is_processed(update):
        return "ignored"
    message = update.effective_message
    previous = waiting.edit_versions.get(message.message_id) if waiting is not None else None
    if previous is None:
        previous = context.conversation_data.get("message_edits", {}).get(message.message_id)
    if previous is None and waiting is None:
        previous = _stored_version(context, message)
    if previous:
        at, sequence = version["at"], version["sequence"]
        if at < previous["at"] or (at == previous["at"] and sequence < previous["sequence"]):
            return "ignored"
        held = _held_record(context, message.message_id, waiting)
        # Imported SKILL.md documents store omission-normalized receipts; compare
        # against the same normalized message so identical snapshots advance
        # instead of creating duplicate corrections. Other draft edits keep
        # their existing raw comparison behavior.
        receipt_message = (
            _DraftOmittedMessage(message, DRAFT_CAPTION_OMITTED) if is_skill_import_document(message) else message
        )
        if receipt_matches(previous, receipt_message) and loads_as(held, message, context.settings):
            # The same content, whatever its timestamp, changes nothing: a later
            # snapshot of it only advances the recorded version (rules 3, 5).
            # The receipt tells the text and the file; the record, how the file
            # was loaded (a MIME type or a GIF's preview corrected is a change).
            return "advance" if (at, sequence) > (previous["at"], previous["sequence"]) else "ignored"
    if (
        waiting is None
        and not version["text"]
        and not message_photos(message, context.settings)
        and not _in_history(context, message.message_id)
        and message.message_id not in context.conversation_data.get("ingested_messages", ())
        and not (context.settings.image_edit_enabled and has_image_delivery(context, message.message_id))
    ):
        # A textless edit of something never stored (a live location, a
        # sticker, an inline keyboard) changes nothing the transcript holds.
        # A stored message that lost its caption still counts, also once the
        # history cap or compaction dropped its entry.
        return "ignored"
    return "changed"


def _held_record(context, message_id: int, waiting) -> dict | None:
    """The record an edit's attachment is compared with: the message's own, as stored, or as queued for its turn.

    None if history no longer holds the message, or does not say which
    record of its album's entry is this item's.
    """
    if waiting is not None:
        queued = waiting.edits.get(message_id)
        return unloaded_record(queued, context.settings) if queued is not None else None
    for entry in context.chat_message_history:
        kwargs = entry.additional_kwargs
        telegram = kwargs.get("telegram", {})
        album_ids = kwargs.get("album_message_ids") or []
        if telegram.get("kind") == "chat_event" or message_id not in (album_ids or [telegram.get("message_id")]):
            continue
        lists = _album_lists(entry)
        if not album_ids:
            return next((record for records in lists.values() for record in records), None)
        position = album_ids.index(message_id)
        slots = _album_slots(entry, album_ids)
        if slots is None:
            # A legacy album without per-item slots still maps one-to-one when
            # exactly one media list has a record per member (for example an
            # all-document album), matching ``_edited_records``' position fallback.
            candidates = [records for records in lists.values() if records]
            if len(candidates) == 1 and len(candidates[0]) == len(album_ids):
                return candidates[0][position]
            return None
        return lists[slots[position]][slots[:position].count(slots[position])]
    return None


async def _edited_item(message, settings, stored, kinds, *, retained=()):
    """``message``'s attachment as edited, from its stored record where that still holds; None if not of ``kinds``.

    The reuse a loading turn makes (``media.load_items``). If loading it
    raises, a failure marker stands in its place, as at ingestion: the edit
    is applied with its caption, and an answer it restarts goes on. A stopped
    store stops the edit, as anywhere.
    """
    version = media_version(message, settings)
    if version is None or version.kind not in kinds:
        return None
    (item,) = await load_items([message], settings, [stored], retained=retained, hold_renditions=True)
    return item


async def _edited_images(message, settings, images, album_ids):
    """Just the edited image replaced, sibling slots and their byte budget kept; and whether it was replaced."""
    if album_ids and len(images) != len(album_ids):
        return images, False  # This older album entry has no reliable per-member positions.
    position = album_ids.index(message.message_id) if message.message_id in album_ids else 0
    siblings = images[:position] + images[position + 1 :]
    old = images[position] if position < len(images) else None
    # A record kept as it is keeps its state too: a caption-only edit must
    # not reattach evicted pixels.
    item = await _edited_item(message, settings, old, ("photo", "gif"), retained=siblings)
    if item is not None:
        return [*images[:position], item.record, *images[position + 1 :]], item.replaced
    # Only albums need a slot when an edit removes the image; a late item
    # of one, stored on its own, only if it holds one (a video: a file or
    # an audio file is no picture, ``SectorContext.make_user_message``).
    holds_slot = album_group(message) and not (document_record(message) or audio_record(message))
    updated = [{"type": "non_image"}] if album_ids or holds_slot else []
    result = [*images[:position], *updated, *images[position + 1 :]]
    return result, result != images


async def _edited_records(message, settings, stored, kind, album_ids=()):
    """The same file's text kept on a caption edit, only a changed attachment loaded; and whether it was replaced.

    ``kind``: the records' own, ``document`` or ``audio``. ``album_ids``: the
    items whose records ``stored`` holds, in item order (every item of an
    album of files, or those of its kind: ``album_media``): only the edited
    item's record changes; every other item keeps its own.
    """
    if not album_ids:
        item = await _edited_item(message, settings, stored[0] if stored else None, (kind,))
        return ([], bool(stored)) if item is None else ([item.record], item.replaced)
    if len(stored) != len(album_ids) or message.message_id not in album_ids:
        # No per-item positions (an entry stored before items' places
        # were kept): a file this edit brought in is kept beside what is there.
        version = media_version(message, settings)
        if version is not None and any(record.get("id") == version.record.get("id") for record in stored):
            return stored, False
        item = await _edited_item(message, settings, None, (kind,))
        return (stored, False) if item is None else ([*stored, item.record], True)
    position = album_ids.index(message.message_id)
    item = await _edited_item(message, settings, stored[position], (kind,))
    if item is None:
        return stored, False  # A file item cannot lose its file; keep its slot.
    return [*stored[:position], item.record, *stored[position + 1 :]], item.replaced


_ALBUM_LISTS = ("images", "documents", "audio")


def _album_lists(entry) -> dict:
    """An album entry's record lists, by name (``album_media``'s values)."""
    return {
        "images": list(entry.additional_kwargs.get("images") or []),
        "documents": message_document_records(entry),
        "audio": message_audio_records(entry),
    }


def _album_slots(entry, album_ids) -> list[str] | None:
    """Which list holds each album item's record (``album_media``), if the entry knows and its lists match.

    An entry stored before items' places were kept has none: its edits use
    the older fallbacks (positions only in an album of one kind of item).
    """
    slots = entry.additional_kwargs.get("album_media")
    if not isinstance(slots, list) or len(slots) != len(album_ids) or any(slot not in _ALBUM_LISTS for slot in slots):
        return None
    lists = _album_lists(entry)
    if any(slots.count(name) != len(lists[name]) for name in _ALBUM_LISTS):
        return None
    return list(slots)


async def _edited_album_item(message, settings, entry, album_ids, slots):
    """An album's records with only ``message``'s item changed, wherever its record is; its slots; the lists replaced in.

    Its record is replaced in its own list, at its own place, whatever the
    other items are. An edit that changed what the item is (a file replaced
    by a GIF sent as a file) moves its record to the list that holds such
    items, at its place in item order.
    """
    lists = _album_lists(entry)
    position = album_ids.index(message.message_id)
    old, new = slots[position], album_slot(message, settings)
    if old == new:
        same = [identifier for identifier, slot in zip(album_ids, slots, strict=True) if slot == new]
        if new == "images":
            lists[new], replaced = await _edited_images(message, settings, lists[new], same)
        else:
            kind = "document" if new == "documents" else "audio"
            lists[new], replaced = await _edited_records(message, settings, lists[new], kind, same)
        return lists, slots, {new} if replaced else set()
    del lists[old][slots[:position].count(old)]
    updated = [*slots[:position], new, *slots[position + 1 :]]
    (item,) = await load_items([message], settings, retained=lists["images"] if new == "images" else ())
    index = updated[:position].count(new)
    lists[new].insert(index, item.record if item is not None else {"type": "non_image"})
    return lists, updated, {old, new}


def _in_history(context, message_id: int) -> bool:
    """Whether the transcript still holds this message (or an album holding it).

    Its own saved entry only: an event about it (an edit of it, made after a
    /clear forgot it) is not the message.
    """
    for item in context.chat_message_history:
        telegram = item.additional_kwargs.get("telegram", {})
        if telegram.get("kind") == "chat_event":
            continue
        if telegram.get("message_id") == message_id:
            return True
        if message_id in (item.additional_kwargs.get("album_message_ids") or []):
            return True
    return False


def _album_in_conversation(context, message) -> str | None:
    """The album (group) an edited message is an item of, while the conversation holds it.

    None for a message no album holds, or one before a reset: the
    conversation's ingested messages (``ingested_messages``, every album item
    included) are only those after the last reset that cleared, and one before
    a reset still queued is before its line. So the group names the album sent
    after that line (``debounce.turn_for_message``), never an earlier one
    Telegram gave the same group. An item stays in the conversation once the
    history cap or compaction has dropped its entry.
    """
    group = album_group(message)
    message_id = getattr(message, "message_id", None)
    if (
        group is None
        or (
            not _in_history(context, message_id)
            and message_id not in context.conversation_data.get("ingested_messages", ())
        )
        or before_a_queued_clear(context, message_id)
    ):
        return None
    return group


class _DraftOmittedMessage:
    """A message proxy whose draft text/caption is replaced with an omission marker.

    Media, reply links, IDs and all other Telegram attributes stay delegated,
    so an edit queued during ingestion keeps its attachment and metadata while
    its draft caption/text never enters history, prompts or logs.
    """

    def __init__(self, message, omitted: str):
        self._message = message
        original_text = getattr(message, "text", None)
        original_caption = getattr(message, "caption", None)
        self.text = omitted if isinstance(original_text, str) and original_text else original_text
        self.caption = omitted if isinstance(original_caption, str) and original_caption else original_caption

    def __getattr__(self, name):
        return getattr(self._message, name)


def _queue_unstored_edit(update, context, version, waiting):
    """Let the collector store this edit with its input and commit their receipts together."""
    if update in waiting.edit_updates:
        return
    status = _edit_status(update, context, version, waiting=waiting)
    if status == "ignored":
        return
    message = update.effective_message
    if is_skill_draft_message(message) or message.message_id in context.draft_message_ids():
        context.remember_draft_message(message.message_id)
        message = _DraftOmittedMessage(message, DRAFT_CAPTION_OMITTED)
        version = {**version, "text": DRAFT_CAPTION_OMITTED}
    if status == "changed":
        waiting.edits[message.message_id] = message
        count_edit(waiting, message.message_id)
        logger.info("Edit of message %s will be stored before its turn answers", message.message_id)
    waiting.edit_versions[message.message_id] = version
    waiting.edit_updates.append(update)
    del waiting.edit_updates[:-512]


async def _edit_after_resets(update, context, version, pending, resets, place):
    """Return the edit to ingestion if its resets leave the original input live.

    It keeps its place in line meanwhile: it queues on the lock once every
    turn before it (that input's own included) is stored.
    """
    message_id = update.effective_message.message_id
    task = asyncio.current_task()
    with context.waiting_edit(update, version) as edit:

        def collect_if_unstored():
            if edit.ready.is_set() or pending.discarded or context.is_processed(pending.update):
                return
            waiting = unstored_turn_for_message(context, message_id)
            if waiting is not None:
                _queue_unstored_edit(update, context, version, waiting)
                edit.ready.set()

        def reset_finished(reset):
            if reset in resets:
                resets.remove(reset)
                if not resets and not task.cancelling():
                    collect_if_unstored()

        edit.on_reset_finished = reset_finished
        await wait_for_earlier(context, place)
        async with changing(context):
            mark_stored(place)
            # An input without a collector when the reset finished may since
            # have been retried. Otherwise apply the edit in its FIFO place.
            collect_if_unstored()
            if not edit.ready.is_set():
                await _apply_edit(update, context, version)


def _behind(target, place):
    """What an edit announced to ``target``, an edit restart that has not run, waits for before the lock.

    Every turn before its own place (``place``) except ``target`` and what
    comes after ``target``: those wait for ``target``, which waits for this
    edit (``agent._changing_turn``). So: what is ahead of ``target``, the
    restart's own edit (its place, ``target``'s sequence), and the edits
    announced to ``target`` before this one, each in its place.
    """

    def ahead(item):
        if item is target or item.sequence >= place.sequence:
            return False
        if item.sequence <= target.sequence:
            return True
        return item.command and any(item.filed_update is edit for edit in target.edit_updates)

    return ahead


def _remember_draft_edit(context, update) -> None:
    """Register a structurally recognized draft edit before any reset/lock wait.

    Another topic can quote the edited message while this edit waits for the
    conversation lock; its draft must already be excluded from excerpts.
    """
    message = update.effective_message
    if is_skill_draft_message(message):
        context.remember_draft_message(message)


@track_image_access_changes
async def handle_edited_message(update, context):
    """Apply an edit; if it changes a message the bot is still silently working on, restart that turn."""
    await bind_update(context, update)
    _remember_draft_edit(context, update)
    # The reset barrier: an edit made while a reset is queued is handled
    # after it, so it can neither restart nor join a batch the reset forgets.
    version = _edit_version(update, context)
    if not await context.wait_for_resets(update, edit_version=version, answers=True):
        return  # A /clear sent after it arrived while it waited, forgetting it.
    if version is None:
        return
    # Its place in line, taken as it passes the barrier (no await between),
    # and held through every wait of its own (an earlier edit's snapshot,
    # earlier turns) until it holds the lock or its edit is handed to an
    # earlier turn's input: nothing sent after it overtakes it.
    place = register_place(update, context, answers=False)
    try:
        await _edit_in_place(update, context, version, place)
    finally:
        leave(context, place)


async def _edit_in_place(update, context, version, place):
    message = update.effective_message
    message_id = getattr(message, "message_id", None)
    limit = context.settings.debounce_max_restarts
    pending = context.chat_data.get("pending_message_routes", {}).get(message_id)
    waiting = unstored_turn_for_message(context, message_id)
    if pending is not None and (pending.discarded or (waiting is not None and context.is_processed(pending.update))):
        # /clear retired this input; neither it nor its retry can store the edit.
        await _apply_bound_edit(update, context, version, place)
        return
    if waiting is not None:
        if pending is not None and (resets := context.pending_resets_for(message_id)):
            await _edit_after_resets(update, context, version, pending, resets, place)
        else:
            # Part of that earlier turn's input now, stored with it: its place
            # is that turn's, so it leaves its own.
            _queue_unstored_edit(update, context, version, waiting)
            leave(context, place)
            # Its takeover is tried again now, on the edited text (a mention
            # added), while the answer before it may still be unsent: that
            # answer holds the lock, so the turn itself would only look again
            # once it was sent (rules 5 and 7). A mention withdrawn releases
            # what only it combined, even once the turn was taken over itself;
            # a later message of a released one's sender combines with it now.
            await take_over_again(context, waiting)
            await retry_released(context)
        return
    turn = await _turn_for_edit(context, update, version, place)
    if turn is not None and not turn.ingests and not turn.stored:
        # Announce the edit before waiting: the replacement may already be
        # ahead of this handler in the lock queue. Only an applied correction
        # becomes its trigger; /clear and other handlers keep their FIFO place.
        if not context.is_processed(update):
            turn.edit_updates.append(update)
            try:
                await _apply_bound_edit(update, context, version, place, replacement=turn, ahead=_behind(turn, place))
            finally:
                turn.edit_updates.remove(update)
        return
    # Only a real change restarts a turn: a redelivered, stale or unchanged
    # edit must not cost a restart or a model call.
    # Once stored, a turn can also be superseded during its ingestion commit,
    # before the graph task exists. Its engagement node observes superseded.
    if (
        turn is None
        or turn.engaged is False
        or (restarts := chain_restarts(turn, context.conversation_data.get("clear_epoch", 0))) >= limit
        or _edit_status(update, context, version) != "changed"
    ):
        await _apply_bound_edit(update, context, version, place)
        return
    supersede([turn])
    # Registered in this edit's place (its sequence, right after it), so it
    # keeps the edit's place in arrival order however long the edit waited.
    # It answers what the restarted turn answered, from what it saved and
    # decided; the edit below updates that (``debounce.restart_of``).
    replacement = restart_of(update, context, turn, restarts=restarts + 1, place=place)
    logger.info("Edit of message %s restarted its unanswered turn", message_id)
    try:
        applied = await _apply_bound_edit(update, context, version, place, replacement=replacement)
    except BaseException:
        if replacement is not None:
            leave(context, replacement)
        raise
    if not applied:
        if replacement is not None:
            leave(context, replacement)
        return
    from .agent import run_agent

    await run_agent(
        update,
        context,
        ingest=False,
        debounce=True,
        engage=turn.engaged,
        edited=True,
        restarts=restarts + 1,
        turn=replacement,
        topic_bound=True,
    )


@track_image_access_changes
async def handle_message_edit(update, context) -> bool:
    """Apply a passive correction without starting or restarting a turn."""
    await bind_update(context, update)
    _remember_draft_edit(context, update)
    version = _edit_version(update, context)
    if not await context.wait_for_resets(update, edit_version=version, answers=True):
        return False  # A /clear sent after it arrived while it waited, forgetting it.
    if version is None:
        return False
    # Its place in line, held until it holds the lock (see handle_edited_message).
    place = register_place(update, context, answers=False)
    try:
        return await _apply_bound_edit(update, context, version, place)
    finally:
        leave(context, place)


async def _turn_for_edit(context, update, version, place):
    # A running answer owns the lock. Don't cancel it based on an older edit
    # while a newer unchanged snapshot is waiting for that same lock.
    message_id = update.effective_message.message_id
    order = version["at"], version["sequence"]
    while True:
        # An item of an album restarts the album's unsent answer, wherever it
        # is held ahead of this edit: a turn sent after it (that took a late
        # item over meanwhile, say) waits behind it and reads it applied, and
        # waiting on it here would wait on what waits for this edit.
        album = _album_in_conversation(context, update.effective_message)
        if (turn := turn_for_message(context, message_id, album=album, before=place.sequence)) is None:
            return None
        if turn.ingests and not turn.stored and turn_for_message(context, message_id, before=place.sequence) is None:
            # Reached through its album only, and still storing its own message
            # (a late item downloading): restarting it now would cancel that.
            # Wait until it stored (then restart it) or left, and look again.
            with context.waiting_edit(update, version):
                await turn.stored_event.wait()
            continue
        # A snapshot waits on the turn it found: this one, or one it took over
        # since (a newer message took over the edited message's unsent answer).
        watermarks = pending_watermarks_through(turn)
        if not watermarks or _edit_status(update, context, version) != "changed":
            return turn
        for settled, (identifier, at, sequence, owner) in watermarks.items():
            # Only a snapshot sent before this edit: one sent after it waits
            # for this edit's place, so it cannot hold this edit back.
            if identifier == message_id and owner < place.sequence and order <= (at, sequence):
                break
        else:
            return turn
        # This edit keeps its place meanwhile: what was sent after it waits.
        with context.waiting_edit(update, version):
            await settled.wait()


async def _apply_bound_edit(update, context, version, place, *, replacement=None, ahead=None):
    """Apply an edit in its place in line (``place``): once every update sent before it is stored.

    ``ahead``: what it waits for instead (an edit of a restart that has not
    run: ``_behind``). The place is stored once it holds the lock.
    """
    if version is None:
        return False
    message_id = update.effective_message.message_id
    album = _album_in_conversation(context, update.effective_message)
    turn = turn_for_message(context, message_id, album=album, before=place.sequence)
    done = None
    if turn is not None and turn.stored and _edit_status(update, context, version) == "advance":
        done = asyncio.Event()
        turn.pending_watermarks[done] = (message_id, version["at"], version["sequence"], place.sequence)
    try:
        # A reset arriving while it waits outside the lock finds it in its
        # snapshot (``waiting_edits``), as one that arrived before it.
        with context.waiting_edit(update, version):
            await wait_for_earlier(context, place, ahead=ahead)
        async with changing(context):
            mark_stored(place)
            applied = await _apply_edit(update, context, version)
            from .agent import with_edit

            if applied and replacement is not None:
                replacement.latest_edit = update
                filed = replacement.filed_update
                if filed is None and replacement.replaced:
                    # Registered before the restarted turn saved its message.
                    filed = replacement.replaced[0].filed_update
                if filed is not None:
                    replacement.filed_update = with_edit(filed, update)
            if applied:
                for holder in saved_turns_for_message(context, message_id, owing=False):
                    if holder.filed_update is not None:
                        # The message it saved, as edited now, whether or not
                        # history still holds its entry: what a decision on its
                        # batch reads if the entry is gone (rule 5).
                        holder.filed_update = with_edit(holder.filed_update, update)
            if applied and (holders := saved_turns_for_message(context, message_id)):
                # A saved message counts only in its edited form, for every
                # unanswered turn that holds it: a decision on an earlier
                # version no longer counts (debounce.settle_takeover).
                addressed = await addressed_to_bot(update, context)
                for holder in holders:
                    count_edit(holder, message_id)
                    (holder.addressed_ids.add if addressed else holder.addressed_ids.discard)(message_id)
            if applied and album is not None:
                # An album is one message (rule 6): an edit of any item of it
                # in the conversation is an edit of the album, for every
                # unanswered turn holding its own turn or a late item of it
                # judged as a message of its own. A decision on either judged
                # the album: it is stale, and the bot decides again on the
                # album as edited.
                update_album_version(context, album, update.effective_message)
                for holder in album_item_turns(context, album):
                    if message_id not in holder.message_ids:
                        for identifier in holder.message_ids:
                            count_edit(holder, identifier)
            return applied
    finally:
        if done is not None:
            del turn.pending_watermarks[done]
            done.set()


def accept_queued_edits(context, turn, album_updates=None):
    """Publish edit receipts only alongside the version actually stored by ingestion."""
    if turn is not None:
        retained = (
            {member.effective_message.message_id for member in album_updates} if album_updates else turn.message_ids
        )
        for update in turn.edit_updates:
            if update.effective_message.message_id in retained:
                context.accept_update(update)
        for message_id, version in turn.edit_versions.items():
            if message_id in retained:
                context.record_edit_version(message_id, version)


async def _apply_edit(update, context, version) -> bool:
    """Update retained text and append a correction, never rerun the command.

    Returns whether the edit was applied.
    """
    message = update.effective_message
    status = _edit_status(update, context, version)
    if status == "ignored":
        return False
    message_id = message.message_id
    if status == "advance":
        # An unchanged snapshot only advances the update order. (No reset sent
        # after an edit can have cleared before it gets here: that reset waits
        # for the edit's place in line.)
        context.accept_update(update)
        context.record_edit_version(message_id, version)
        return False
    was_draft_message = is_skill_draft_message(message)
    if was_draft_message:
        # Remember even an ordinary message edited into a draft command or
        # SKILL.md upload, so a later edit removing the marker still cannot
        # restore the draft content.
        context.remember_draft_message(message_id)
    excluded_ids = context.draft_message_ids()
    draft_edit = was_draft_message or message_id in excluded_ids
    metadata = message_metadata(message, excluded_reply_ids=excluded_ids)
    edited_at = version["at"]
    text = version["text"]
    event = {
        "event": "message_edited",
        "message_id": message_id,
        "edited_at": edited_at,
        "prior_actions_reexecuted": False,
    }
    found = False
    for index, item in enumerate(context.chat_message_history):
        original = item.additional_kwargs.get("telegram", {})
        if not isinstance(item, HumanMessage) or original.get("kind") == "chat_event":
            continue
        album_ids = item.additional_kwargs.get("album_message_ids") or []
        if original.get("message_id") != message_id and message_id not in album_ids:
            continue
        # An edit arriving late must not replace a newer version. The entry's
        # edited_at belongs to the member it is keyed by; another album member
        # is ordered by its own receipt, checked in _edit_status above.
        if original.get("message_id") == message_id and original.get("edited_at", "") > edited_at:
            return False
        found = True
        stored_images = item.additional_kwargs.get("images") or []
        stored_documents = message_document_records(item)
        stored_audios = message_audio_records(item)
        # An album keeps one record per item: only this item's changes.
        slots = _album_slots(item, album_ids) if album_ids and message_id in album_ids else None
        if slots is not None:
            lists, edited_slots, replaced = await _edited_album_item(message, context.settings, item, album_ids, slots)
            images, documents, audios = lists["images"], lists["documents"], lists["audio"]
        else:
            # An entry without items' places (or not an album).
            edited_slots = None
            images, new_image = await _edited_images(message, context.settings, stored_images, album_ids)
            documents, new_document = await _edited_records(
                message, context.settings, stored_documents, "document", album_ids
            )
            audios, _ = await _edited_records(message, context.settings, stored_audios, "audio", album_ids)
            replaced = {name for name, new in (("images", new_image), ("documents", new_document)) if new}
        if "images" in replaced:
            event["photo_replaced"] = True
        if "documents" in replaced:
            event["document_replaced"] = True
        if original.get("message_id") != message_id:
            # Another item of an album: the entry holds every caption, so only
            # this item's changes; the edit event below says what changed.
            event["album_message_id"] = original.get("message_id")
            updated = context.with_album_caption(item, message, caption=DRAFT_CAPTION_OMITTED if draft_edit else None)
            changed = {}
            if images != stored_images:
                changed["images"] = images
            if documents != stored_documents:
                changed["documents"] = documents
            if audios != stored_audios:
                changed["audio"] = audios
            if edited_slots is not None and edited_slots != slots:
                changed["album_media"] = edited_slots
            if changed:
                updated = updated.model_copy(update={"additional_kwargs": {**updated.additional_kwargs, **changed}})
            context.chat_message_history[index] = updated
            break
        if not draft_edit:
            previous = user_authored_text(item)
            if previous:
                event["previous_excerpt"] = previous[:600]
        replacement = context.make_user_message(message, include_command=True, audios=audios, documents=documents)
        if replacement is None:
            sender = actor_metadata(getattr(message, "from_user", None))
            replacement = HumanMessage(
                name=sender.get("username") or f"user_{sender.get('id', 'unknown')}",
                content="[message edited; no text or caption is available]",
                additional_kwargs={"telegram": metadata},
            )
        stored_stickers = message_sticker_records(item)
        fresh_sticker = sticker_record(message)
        if stored_stickers and fresh_sticker is None:
            # The edit replaced or removed the sticker; the rebuilt entry no
            # longer carries the old marker, and the event says why.
            event["sticker_replaced"] = True
        elif fresh_sticker is not None and (
            not stored_stickers or fresh_sticker.get("id") != stored_stickers[0].get("id")
        ):
            event["sticker_replaced"] = True
        if images:
            # A caption edit keeps the photos (and any album) already stored,
            # including whether a reply has already released their pixels.
            replacement.additional_kwargs.update(
                images=images, media_pending=item.additional_kwargs.get("media_pending", True)
            )
        if album_ids:
            replacement.additional_kwargs["album_message_ids"] = album_ids
            if edited_slots is not None:
                replacement.additional_kwargs["album_media"] = edited_slots
            # Rebuilt from this item alone: put back every other caption (an
            # entry stored before every caption was kept is upgraded).
            replacement.additional_kwargs["album_captions"] = context.album_captions_of(item)
            replacement = context.with_album_caption(
                replacement, message, caption=DRAFT_CAPTION_OMITTED if draft_edit else None
            )
            telegram = replacement.additional_kwargs.get("telegram", {})
            if original.get("reply_to") is not None and telegram.get("reply_to") is None:
                # The album's reply may be another item's; an edit cannot change
                # what any item replies to, so the album keeps it.
                replacement.additional_kwargs["telegram"] = {**telegram, "reply_to": original["reply_to"]}
            if item.additional_kwargs.get("replies_to_bot"):
                replacement.additional_kwargs["replies_to_bot"] = True
        if draft_edit and not album_ids:
            replacement = replacement.model_copy(update={"content": DRAFT_CAPTION_OMITTED})
        elif draft_edit and not isinstance(replacement.additional_kwargs.get("album_captions"), list):
            # An album entry without per-item captions could not apply the
            # single-caption override: omit the whole edited content safely.
            replacement = replacement.model_copy(update={"content": DRAFT_CAPTION_OMITTED})
        context.chat_message_history[index] = replacement
        break
    event["original_in_recent_history"] = found
    context.accept_update(update)
    remember_incoming_media(context, message)
    if context.settings.image_edit_enabled and has_image_delivery(context, message_id):
        # A channel admin can replace a delivered photo or document without
        # changing its ID. The receipt describes what we sent, not the current
        # media. Keep the boundary even after edit receipts are evicted.
        context.retire_image_history_through(message_id)
    if draft_edit:
        event["draft_omitted"] = True
    else:
        event["new_excerpt" if found else "new_content"] = (text or NO_EDITED_TEXT)[: 600 if found else 4096]
    context.record_edit_version(message_id, version)
    # Beside the event, for an album item's correction read as its caption
    # once history dropped its entry (``engagement._album_texts``): its whole
    # text (the excerpt may end mid-word), and whether it replies to the bot
    # directly (``replies_to_bot``; the envelope's ``reply_to`` may be an
    # external reply's origin). Never copy an unapproved draft here.
    extra = {"edited_text": text} if text and not draft_edit else {}
    if replies_to_bot(message, context.bot.id):
        extra["replies_to_bot"] = True
    context.chat_message_history.append(observed_event(event, metadata, extra or None))
    context._enforce_history_cap()
    context._enforce_image_cap()
    return True


def poll_voter(answer) -> dict:
    """Identify the voter, whether a user or an anonymous voter chat."""
    user = getattr(answer, "user", None)
    if user is not None:
        return actor_metadata(user)
    # Bot API 9.6 renamed this field; older payloads still arrive as "voter".
    raw = (getattr(answer, "api_kwargs", None) or {}).get("voter")
    if isinstance(raw, dict):
        result = {}
        if type(raw.get("id")) is int:
            result["id"] = raw["id"]
        for key, attribute in (("username", "username"), ("display_name", "first_name")):
            value = text_value(raw.get(attribute), 256)
            if value:
                result[key] = value
        if type(raw.get("is_bot")) is bool:
            result["is_bot"] = raw["is_bot"]
        return result
    chat = getattr(answer, "voter_chat", None)
    if chat is None:
        return {}
    result = {}
    identifier = getattr(chat, "id", None)
    if type(identifier) is int:
        result["id"] = identifier
    for key, attribute in (("username", "username"), ("display_name", "title")):
        value = text_value(getattr(chat, attribute, None))
        if value:
            result[key] = value
    return result


async def handle_poll_answer(update, context):
    """Record votes only for polls this bot sent; Telegram sends no read API."""
    answer = getattr(update, "poll_answer", None)
    if answer is None:
        return
    registry = context.bot_data.get("tracked_polls", {})
    origin = registry.get(answer.poll_id)
    if origin is None:
        return
    target = SectorContext(context.application, chat_id=origin["chat_id"])
    await load_topic(target, origin.get("thread_id") or 0)
    target.bind_topic(origin.get("thread_id") or 0)
    if registry.get(answer.poll_id) is not origin:
        return  # A /clear, or bounded registry eviction, while loading.
    # The reset barrier, then its place in line: recorded after what was sent
    # before it, and before what was sent after it, a reset included, which
    # then forgets it with the conversation (arrival order).
    await target.wait_for_resets(update, queues_on_lock=True)
    async with in_place(target, register_place(update, target, answers=False)):
        if registry.get(answer.poll_id) is not origin:
            # A /clear before it, or bounded registry eviction, while waiting.
            return
        if not target.accept_update(update):
            return
        labels = poll_vote_labels(origin, answer)
        event = {
            "event": "poll_vote" if labels else "poll_vote_retracted",
            "poll_id": answer.poll_id,
            "question": origin.get("question"),
            "voter": poll_voter(answer),
            "options": labels,
        }
        correct = poll_vote_correct(origin, answer)
        if correct is not None and labels:
            event["correct"] = correct
        target.chat_message_history.append(
            observed_event(
                event,
                {
                    "at": utc_now(),
                    "source": "telegram_poll_update",
                },
            )
        )
        target._enforce_history_cap()


def poll_closed_event(poll, origin) -> dict:
    """A bounded final snapshot of one closed poll, including quiz correctness."""
    option_list = (getattr(poll, "options", None) or [])[:MAX_POLL_OPTIONS]
    correct_ids = [identifier for identifier in correct_option_ids(poll) if 0 <= identifier < len(option_list)]
    options = []
    for index, option in enumerate(option_list):
        # Keep one entry per option so correct ids keep indexing the list.
        entry = {
            "text": text_value(getattr(option, "text", None), 100) or "",
            "voter_count": plain_int(getattr(option, "voter_count", None)) or 0,
        }
        if index in correct_ids:
            entry["correct"] = True
        options.append(entry)
    poll_id = text_value(getattr(poll, "id", None), 128)
    return {
        "event": "poll_closed",
        "poll_id": poll_id,
        "message_id": origin.get("message_id"),
        "question": text_value(getattr(poll, "question", None), 300),
        "type": poll_type(poll),
        "total_voter_count": plain_int(getattr(poll, "total_voter_count", None)) or 0,
        "is_anonymous": bool(getattr(poll, "is_anonymous", False)),
        "allows_multiple_answers": bool(getattr(poll, "allows_multiple_answers", False)),
        "options": options,
        **({"correct_option_ids": correct_ids} if correct_ids else {}),
        **({"explanation": value} if (value := text_value(getattr(poll, "explanation", None), 200)) else {}),
        **({"description": value} if (value := text_value(getattr(poll, "description", None), 1024)) else {}),
    }


def record_poll_closed(context, poll, origin, *, source="telegram_poll_update", defer=False) -> dict | None:
    """Record one final poll snapshot in history; None when it was already recorded.

    Used by the poll update handler and by the stop-poll tool, so a poll that
    was closed through the tool is recorded exactly once even when Telegram
    later delivers its own closed update.

    With ``defer`` the event is staged instead of appended, so it can be
    flushed after the calling tool's result message: a tool call, its result
    and anything recorded in between must not split the transaction. The
    registry entry is marked closed at once; only the dedupe signature waits
    for the flush, so if it never runs, the later Telegram update still
    records the event.
    """
    event = poll_closed_event(poll, origin)
    if origin.get("final_signature"):
        # The poll already has a final snapshot on record; later closed
        # updates with slightly different totals are duplicates, not news.
        return None
    if defer:
        # The caller confirmed the close; only the history entry waits.
        origin["is_closed"] = True
        staged = context.conversation_data.setdefault("deferred_poll_events", [])
        staged.append({"event": event, "source": source, "origin": origin})
        return event
    _append_poll_closed(context, event, source, origin)
    return event


def _append_poll_closed(context, event, source, origin) -> None:
    context.chat_message_history.append(observed_event(event, {"at": utc_now(), "source": source}))
    origin["final_signature"] = sha256(json.dumps(event, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    origin["is_closed"] = True
    context._enforce_history_cap()


def flush_deferred_poll_events(context) -> None:
    """Append poll-closed events staged by tools, after their tool results.

    A staged event whose poll was recorded in the meantime (the Telegram
    closed update can arrive while the tool result was still pending) is
    dropped rather than recorded twice. Each entry is dropped after one
    attempt; a failed append must not lose the remaining events or fail the
    turn that already confirmed the close.
    """
    staged = context.conversation_data.get("deferred_poll_events")
    while staged:
        entry = staged.pop(0)
        if entry["origin"].get("final_signature"):
            continue
        try:
            _append_poll_closed(context, entry["event"], entry["source"], entry["origin"])
        except Exception:
            logger.exception("Recording the closed poll failed")
    if not staged:
        context.conversation_data.pop("deferred_poll_events", None)


async def handle_poll_result(update, context):
    """Poll updates have no chat ID: only trust an origin registered at send time."""
    poll = getattr(update, "poll", None)
    if poll is None or not poll.is_closed:
        return
    registry = context.bot_data.get("tracked_polls", {})
    origin = registry.get(poll.id)
    if origin is None:
        return
    target = SectorContext(context.application, chat_id=origin["chat_id"])
    await load_topic(target, origin["thread_id"])
    target.bind_topic(origin["thread_id"])
    if registry.get(poll.id) is not origin:
        return  # A /clear, or bounded registry eviction, while loading.
    # The reset barrier, then its place in line: recorded after what was sent
    # before it, and before what was sent after it, a reset included, which
    # then forgets it with the conversation (arrival order).
    await target.wait_for_resets(update, queues_on_lock=True)
    async with in_place(target, register_place(update, target, answers=False)):
        if registry.get(poll.id) is not origin:
            return  # A /clear before it, or bounded registry eviction, while waiting.
        if not target.accept_update(update):
            return
        record_poll_closed(target, poll, origin)


def _reaction_record(reaction) -> dict | None:
    """Normalize one Telegram reaction type to bounded, JSON-safe fields."""
    kind = getattr(reaction, "type", None)
    if kind == "emoji":
        emoji = text_value(getattr(reaction, "emoji", None), 32)
        return {"type": "emoji", "emoji": emoji} if emoji else None
    if kind == "custom_emoji":
        identifier = text_value(getattr(reaction, "custom_emoji_id", None), 128)
        return {"type": "custom_emoji", "custom_emoji_id": identifier} if identifier else None
    if kind == "paid":
        return {"type": "paid"}
    label = text_value(kind, 32)
    if label:
        # A newer Telegram reaction type is still identified rather than
        # silently misreported as a removal.
        return {"type": label}
    return None


def _reaction_records(reactions) -> list[dict]:
    records = []
    for reaction in reactions or ():
        record = _reaction_record(reaction)
        if record is not None:
            records.append(record)
    return records


def _reaction_count_records(reactions) -> list[dict]:
    records = []
    for item in reactions or ():
        record = _reaction_record(getattr(item, "type", None))
        count = getattr(item, "total_count", None)
        if record is None or type(count) is not int or count < 0:
            continue
        records.append({**record, "count": count})
    return records


def _reaction_identity(record: dict) -> tuple:
    """Compare reaction sets without depending on Telegram's list order."""
    return (record.get("type", ""), record.get("emoji") or record.get("custom_emoji_id") or "")


def reaction_target(context, message_id: int) -> dict:
    """The retained message a reaction names, or its ID when it scrolled away."""
    target = {"message_id": message_id, "in_recent_history": False}
    for item in reversed(context.chat_message_history):
        metadata = item.additional_kwargs.get("telegram") or {}
        if metadata.get("kind") == "chat_event":
            continue
        album_ids = item.additional_kwargs.get("album_message_ids") or []
        if metadata.get("message_id") != message_id and message_id not in album_ids:
            continue
        sender = metadata.get("sender")
        if isinstance(sender, dict) and sender:
            target["sender"] = sender
        sent_at = metadata.get("sent_at")
        if sent_at:
            target["sent_at"] = sent_at
        excerpt = transcript_excerpt(item, MAX_REACTION_TARGET_EXCERPT)
        if excerpt:
            target["excerpt"] = excerpt
        if metadata.get("message_id") != message_id:
            target["album_message_id"] = metadata.get("message_id")
        target["in_recent_history"] = True
        break
    if context.sent_by_bot(message_id):
        target["own_message"] = True
        target.setdefault("sender", {"is_bot": True})
    return target


def _direct_reaction_event(reaction, message_id: int) -> dict | None:
    user = getattr(reaction, "user", None)
    actor_chat = getattr(reaction, "actor_chat", None)
    if user is not None:
        actor = actor_metadata(user)
        anonymous = False
    elif actor_chat is not None:
        actor = chat_metadata(actor_chat)
        anonymous = True
    else:
        return None
    if not actor:
        return None
    old_all = _reaction_records(getattr(reaction, "old_reaction", None))
    new_all = _reaction_records(getattr(reaction, "new_reaction", None))
    if sorted(map(_reaction_identity, old_all)) == sorted(map(_reaction_identity, new_all)):
        return None
    if not old_all:
        change = "added"
    elif not new_all:
        change = "removed"
    else:
        change = "changed"
    old = old_all[:MAX_REACTIONS_IN_EVENT]
    new = new_all[:MAX_REACTIONS_IN_EVENT]
    event = {
        "event": "message_reaction",
        "message_id": message_id,
        "change": change,
        "actor": actor,
        "anonymous": anonymous,
        "old_reaction": old,
        "new_reaction": new,
        "added": [record for record in new if record not in old],
        "removed": [record for record in old if record not in new],
    }
    omitted = max(len(old_all), len(new_all)) - MAX_REACTIONS_IN_EVENT
    if omitted > 0:
        event["omitted_reactions"] = omitted
    return event


def _reaction_event_index(context, key: str) -> int | None:
    for index in range(len(context.chat_message_history) - 1, -1, -1):
        if context.chat_message_history[index].additional_kwargs.get("reaction_key") == key:
            return index
    return None


def _record_reaction_counts(context, counts, message_id: int, at: str, source: str, sequence: int) -> bool:
    raw = list(getattr(counts, "reactions", None) or ())
    total = 0
    for item in raw:
        count = getattr(item, "total_count", None)
        if type(count) is int and count >= 0:
            total += count
    records = _reaction_count_records(raw)
    key = f"counts:{message_id}"
    state = context.conversation_data.setdefault("reaction_count_state", {})
    previous = state.get(message_id)
    index = None
    scanned = False
    if not isinstance(previous, dict):
        # State can be evicted while its event remains in history; use that
        # event's own timestamp so a delayed older snapshot still cannot win.
        index = _reaction_event_index(context, key)
        scanned = True
        if index is not None:
            additional = context.chat_message_history[index].additional_kwargs
            metadata = additional.get("telegram") or {}
            previous = {
                "at": metadata.get("at", ""),
                "sequence": additional.get("reaction_sequence", -1),
                "signature": additional.get("reaction_signature"),
            }
    if isinstance(previous, dict) and (at, sequence) < (previous.get("at", ""), previous.get("sequence", -1)):
        return False
    signature = sha256(
        json.dumps(
            {
                "reactions": sorted(records[:MAX_REACTIONS_IN_EVENT], key=_reaction_identity),
                "total_count": total,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    if not scanned:
        index = _reaction_event_index(context, key)
    if isinstance(previous, dict) and previous.get("signature") == signature and index is not None:
        # A newer identical snapshot still advances the ordering watermark, so
        # a delayed older change cannot regress the totals afterwards.
        state.pop(message_id, None)
        state[message_id] = {"signature": signature, "at": at, "sequence": sequence}
        # Keep the event's own watermark current too: state can be evicted
        # while the event remains, and the event is then the fallback source.
        item = context.chat_message_history[index]
        metadata = dict(item.additional_kwargs.get("telegram") or {})
        metadata["at"] = at
        context.chat_message_history[index] = item.model_copy(
            update={
                "additional_kwargs": {
                    **item.additional_kwargs,
                    "telegram": metadata,
                    "reaction_sequence": sequence,
                }
            }
        )
        return False
    event = {
        "event": "message_reaction_counts",
        "message_id": message_id,
        "reactions": records[:MAX_REACTIONS_IN_EVENT],
        "total_count": total,
        "target": reaction_target(context, message_id),
    }
    listed_total = sum(record["count"] for record in event["reactions"])
    if total > listed_total:
        # Counts of malformed or capped-out reaction records still matter to
        # the aggregate, so keep them explicit rather than letting the listed
        # reactions disagree with total_count.
        event["other_count"] = total - listed_total
    omitted = len(records) - MAX_REACTIONS_IN_EVENT
    if omitted > 0:
        event["omitted_reactions"] = omitted
    message = observed_event(
        event,
        {"at": at, "source": source},
        extra={"reaction_key": key, "reaction_sequence": sequence, "reaction_signature": signature},
    )
    # Counts are absolute snapshots; move the one evolving line for this
    # message to the current end rather than appending every grouped update.
    if index is not None:
        context.chat_message_history.pop(index)
    context.chat_message_history.append(message)
    state.pop(message_id, None)
    state[message_id] = {"signature": signature, "at": at, "sequence": sequence}
    while len(state) > MAX_REACTION_COUNT_STATES:
        state.pop(next(iter(state)))
    return True


async def handle_message_reaction(update, context):
    """Record reaction updates as context, never as a turn.

    Telegram sends reaction updates only in chats where the bot is an
    administrator, and never for reactions set by bots. The update names the
    chat and message but not a forum topic, so the target message's retained
    route decides which conversation receives the event.
    """
    reaction = getattr(update, "message_reaction", None)
    counts = getattr(update, "message_reaction_count", None)
    if reaction is None and counts is None:
        return
    chat = getattr(update, "effective_chat", None)
    chat_id = getattr(chat, "id", None)
    if type(chat_id) is not int:
        return
    if reaction is not None:
        if not context.settings.observe_reactions:
            return
        message_id = getattr(reaction, "message_id", None)
        at = utc_timestamp(getattr(reaction, "date", None)) or utc_now()
        source = "telegram_reaction_update"
    else:
        if not context.settings.observe_reaction_counts:
            return
        message_id = getattr(counts, "message_id", None)
        at = utc_timestamp(getattr(counts, "date", None)) or utc_now()
        source = "telegram_reaction_count_update"
    if type(message_id) is not int:
        return
    target = SectorContext(context.application, chat_id=chat_id)
    store = target.bot_data.get("chat_store")
    # Its topic is its message's: retained, still being handled, or (a new
    # message) waiting at a reset barrier; the store is the fallback for an
    # evicted route. The root load, route lookup and routed load hold one
    # place in the chat's load order, so a handler for the routed topic that
    # arrived after this reaction cannot load that topic first. Nothing here
    # waits on a conversation lock.
    async with chat_admission(target):
        await load_topic(target, 0, admitted=True)
        # Chat labels are recorded by accept_update below: a redelivered reaction
        # must not copy its older chat title over a later rename.
        route = target.message_route(message_id)
        routes = target.chat_data.get("pending_message_routes", {})
        pending = routes.get(message_id)
        waiting = None if route is not None or pending is not None else target.message_at_reset_barrier(message_id)
        if route is None and pending is None and waiting is None and store is not None:
            route = await store.route(chat_id, message_id)
        topic = route if route is not None else pending.topic if pending is not None else waiting
        if topic is not None and store is not None:
            # Loaded already unless it was found in the store (a pending or
            # waiting message's topic always is): then this loads it.
            await load_topic(target, topic, admitted=True)
            if route is not None:
                # Recheck against loaded state: /clear could have run during the SQL lookup.
                route = target.message_route(message_id)
                if route is None:
                    topic = pending = None
    if topic is None:
        # Guessing would put a forum reaction in the root conversation.
        logger.debug("Ignoring reaction for message %s with no retained route", message_id)
        return
    # From the admission's release to its place in line below nothing awaits:
    # a handler woken by that release takes its place behind this reaction.
    target.bind_topic(topic)
    # Read before the next await: a clear from now on forgets a message
    # already stored. Ordinary trimming or route eviction does not bump it.
    epoch = target.conversation_data.get("clear_epoch", 0)
    # The reset barrier: behind whatever was sent before it, its own message
    # included if that is still waiting there. A reaction adds to the
    # conversation: a reset after it waits for it, then forgets it.
    await target.wait_for_resets(update, queues_on_lock=True)
    if route is None and pending is None:
        # Its message passed the barrier just before it, and registered.
        pending = routes.get(message_id)
        if pending is None:
            logger.debug("Ignoring reaction for message %s forgotten before it was stored", message_id)
            return
    sequence = getattr(update, "update_id", None)
    sequence = sequence if type(sequence) is int else -1
    # Its place in line, held from here: what was sent after it waits for it.
    place = register_place(update, target, answers=False)
    try:
        if pending is not None:
            # Its message is accepted (its route recorded) or forgotten: its
            # handler may still be outside the lock (an album collecting, an
            # engagement decision), and goes first.
            await pending.ready.wait()
        # Recorded once every earlier turn (its message's included) is stored.
        async with in_place(target, place):
            # /clear takes this lock and bumps the epoch. A reaction must not
            # repopulate a conversation cleared since its message was stored
            # (or, for a message stored already, since the reaction arrived):
            # its message was retired by /clear, given up by its handler, or
            # accepted before a /clear that has run since.
            stored_in = epoch if pending is None else pending.accepted_epoch
            if stored_in is None or target.conversation_data.get("clear_epoch", 0) != stored_in:
                logger.debug("Ignoring reaction for message %s cleared before it was recorded", message_id)
                return
            if not target.accept_update(update):
                return
            if reaction is not None:
                event = _direct_reaction_event(reaction, message_id)
                if event is None:
                    return
                event["target"] = reaction_target(target, message_id)
                target.chat_message_history.append(observed_event(event, {"at": at, "source": source}))
            elif not _record_reaction_counts(target, counts, message_id, at, source, sequence):
                return
            target._enforce_history_cap()
    finally:
        leave(target, place)


def membership_state(member):
    raw = member.to_dict()
    result = {
        "status": member.status,
        "permissions": {
            key: value
            for key, value in raw.items()
            if type(value) is bool and (key.startswith("can_") or key in {"is_member", "is_anonymous"})
        },
    }
    until = getattr(member, "until_date", None)
    timestamp = utc_timestamp(until)
    if timestamp:
        result["until_date"] = "indefinite" if until.timestamp() == 0 else timestamp
    return result


def _admit_membership(update, context):
    change = getattr(update, "my_chat_member", None)
    if change is None or change.new_chat_member.user.id != context.bot.id or not context.settings.image_edit_enabled:
        return
    if membership_state(change.old_chat_member) != membership_state(change.new_chat_member):
        context.mark_image_membership_change(
            utc_timestamp(change.date) or utc_now(),
            getattr(update, "update_id", None),
            group=change.chat.type in {ChatType.GROUP, ChatType.SUPERGROUP},
        )


_membership_event = partial(conversation_event, after_bind=_admit_membership)


@track_image_access_changes
@_membership_event
async def handle_bot_membership(update, context):
    change = getattr(update, "my_chat_member", None)
    if change is None or change.new_chat_member.user.id != context.bot.id:
        return
    old, new = membership_state(change.old_chat_member), membership_state(change.new_chat_member)
    if old == new:
        return
    at = utc_timestamp(change.date) or utc_now()
    current = context.chat_data.get("bot_membership", {})
    update_id = getattr(update, "update_id", None)
    sequence = update_id if type(update_id) is int else -1
    if (at, sequence) < (current.get("changed_at", ""), current.get("sequence", -1)):
        return
    if not context.accept_update(update):
        return
    names = old["permissions"].keys() | new["permissions"].keys()
    event = {
        "event": "bot_membership_changed",
        "old_status": old["status"],
        "new_status": new["status"],
        "actor": actor_metadata(change.from_user),
        "permissions_changed": {
            name: {"old": old["permissions"].get(name), "new": new["permissions"].get(name)}
            for name in sorted(names)
            if old["permissions"].get(name) != new["permissions"].get(name)
        },
    }
    if old.get("until_date") != new.get("until_date"):
        event["restriction_until_changed"] = {"old": old.get("until_date"), "new": new.get("until_date")}
    context.chat_data["bot_membership"] = {**new, "changed_at": at, "sequence": sequence}
    context.record_shared_chat_event(observed_event(event, {"at": at, "source": "my_chat_member"}))
    if (
        context.settings.image_edit_enabled
        and change.chat.type in {ChatType.GROUP, ChatType.SUPERGROUP}
        and new["status"] not in {"left", "kicked"}
    ):
        await context.verify_group_image_visibility(membership=[at, sequence])
