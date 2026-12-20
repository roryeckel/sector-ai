"""Bounded, text-only engagement context. No tools or history mutation."""

import json
from copy import deepcopy

from langchain_core.messages import HumanMessage, SystemMessage

from .chat_metadata import metadata_pair, render_metadata, render_prompt_message
from .documents import FENCE_OPENER, fence_closer
from .history import plain_history
from .message_text import message_text

LATEST_PREFIX = "Latest incoming message (decide about this):\n"
#: A combined batch is judged as one input: its earlier messages come first,
#: each marked as part of it, then the latest.
BATCH_PREFIX = "Incoming message, part of the same batch as the latest (decide about them together):\n"
BATCH_LATEST_PREFIX = "Latest incoming message of the batch (decide about the whole batch):\n"
#: An album is one message (rule 6): a late item of it is decided about with
#: the album's other items, as history holds them now.
ALBUM_PREFIX = "Other items of the same album as the latest (an album is one message; decide about it whole):\n"
#: Another album, which a message of the batch (not the latest) is a late item of.
BATCH_ALBUM_PREFIX = (
    "Other items of an album that a message of this batch belongs to (album {number}; an album is one message):\n"
)
#: An album whose answer has started (``debounce.album_answer_started``): that
#: answer covered it, so it is shown, apart, as context only, never as a part
#: of the decision to answer again.
ANSWERED_ALBUM_PREFIX = (
    "Items of an album already answered (album {number}; context only, not part of this decision):\n"
)
#: The batch's latest message, when it is itself an item of an answered album
#: (``debounce.album_mention_spent``): the batch is decided on its others.
ANSWERED_LATEST_PREFIX = (
    "Latest incoming message of the batch, an item of an album already answered "
    "(context only; decide about the batch's other messages):\n"
)
#: What a stored media record keeps only to show it: the decision is text only.
_PIXELS = {"data", "frames"}


def clip_message(message, budget: int, estimate):
    text = message_text(message)
    if estimate([message]) <= budget:
        return message
    suffix = "\n[truncated for engagement]"
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        candidate = message.model_copy(update={"content": text[:middle] + suffix})
        if estimate([candidate]) <= budget:
            low = middle
        else:
            high = middle - 1
    # Every clip (the latest message, recent history, the summary) recloses
    # the document fences it cut.
    return _reclose_document_fences(message.model_copy(update={"content": text[:low] + suffix}))


def without_metadata(message):
    kwargs = dict(message.additional_kwargs)
    kwargs.pop("telegram", None)
    kwargs.pop("telegram_rendered", None)
    return message.model_copy(update={"additional_kwargs": kwargs})


def with_metadata(message, metadata):
    kwargs = dict(message.additional_kwargs)
    kwargs.pop("telegram_rendered", None)
    if metadata is None:
        kwargs.pop("telegram", None)
        return message.model_copy(update={"additional_kwargs": kwargs})
    kwargs["telegram"] = metadata
    return render_metadata(message.model_copy(update={"additional_kwargs": kwargs}))


def clip_metadata(value, limit: int):
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, dict):
        return {key: clip_metadata(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [clip_metadata(item, limit) for item in value]
    return value


def metadata_variants(metadata):
    """Richest to smallest envelopes that still keep the latest body intact."""
    if not isinstance(metadata, dict) or not metadata:
        return []
    variants = [deepcopy(metadata)]
    reply = metadata.get("reply_to")
    if isinstance(reply, dict):
        without_excerpt = deepcopy(metadata)
        without_excerpt["reply_to"].pop("excerpt", None)
        variants.append(without_excerpt)
        without_reply = deepcopy(metadata)
        without_reply.pop("reply_to", None)
        variants.append(without_reply)
    for limit in (160, 48):
        variants.append(clip_metadata(metadata, limit))
        without_reply = clip_metadata(metadata, limit)
        without_reply.pop("reply_to", None)
        variants.append(without_reply)
    minimal = {key: metadata[key] for key in ("message_id", "sent_at", "edited_at") if key in metadata}
    sender = metadata.get("sender")
    if isinstance(sender, dict):
        minimal["sender"] = {key: sender[key] for key in ("id", "is_bot") if key in sender}
    variants.append(minimal)
    return variants


def transcript_trim(message, keep: int):
    """A copy whose transcripts are shortened to ``keep`` characters.

    A long transcript is part of the marker line, so leaving it out would hide
    the words from the decision while the token estimate still counted them.
    Shortening keeps the marker valid and the estimate honest.
    """
    records = message.additional_kwargs.get("audio")
    if not isinstance(records, list) or not records:
        return message
    trimmed = []
    for record in records:
        text = record.get("transcript") if isinstance(record, dict) else None
        if isinstance(text, str) and len(text) > keep:
            if keep <= 1:
                shortened = f"[{len(text)} characters omitted]"
            else:
                head = max(1, keep // 2)
                shortened = f"{text[:head]} … [{len(text) - keep} characters omitted] … {text[-head:]}"
            record = {**record, "transcript": shortened}
        trimmed.append(record)
    return message.model_copy(update={"additional_kwargs": {**message.additional_kwargs, "audio": trimmed}})


def latest_message(message, text: str, budget: int, estimate, prefix: str = LATEST_PREFIX):
    """Reserve raw incoming text first; sender identity stays optional metadata."""
    body = without_metadata(message)
    body = body.model_copy(update={"content": prefix + text})
    variants = metadata_variants(message.additional_kwargs.get("telegram")) or [None]
    fallback = body
    # The media markers are rendered after the text was measured, so a long
    # transcript can make every variant overflow. Shorten it step by step
    # rather than losing the marker (and with it the words) entirely.
    keeps = (None, 1000, 400, 160, 0) if message.additional_kwargs.get("audio") else (None,)
    for keep in keeps:
        candidate = body if keep is None else transcript_trim(body, keep)
        for metadata in variants:
            # ``with_metadata`` only renders the telegram envelope; a message
            # without one still needs its media markers.
            rendered = render_metadata(candidate) if metadata is None else with_metadata(candidate, metadata)
            if estimate([rendered]) <= budget:
                return rendered
            fallback = rendered
    # Even the marker alone overflowed: shorten the text around it rather than
    # returning a body the decision cannot see through.
    return clip_message(fallback, budget, estimate)


def _reclose_document_fences(message):
    """Re-append closing fence lines a clip cut off.

    A clipped extracted-text block must not look unterminated: the closing
    line is what tells the model that the text after it is no longer the
    file's content. A closer is appended only for an opener that survived
    the clip, and is about that opener's length, so a message overshoots its
    clip budget by at most one opener line per block; the final whole-prompt
    check in ``engagement_messages`` drops history entries if the total
    still runs over.
    """
    content = message.content
    if not isinstance(content, str) or "[extracted text from" not in content:
        return message
    missing = []
    for opener in FENCE_OPENER.finditer(content):
        closer = fence_closer(opener.group(1), opener.group(2))
        # Only a whole closing line after its opener counts; the tag makes
        # it unforgeable, so text in the file cannot pretend it is closed.
        lines = content[opener.end() :].split("\n")
        if closer not in lines:
            missing.append(closer)
    if not missing:
        return message
    return message.model_copy(update={"content": content + "\n" + "\n".join(missing)})


def _holds(entry, identifiers) -> bool:
    """Whether a history entry is keyed by one of ``identifiers``, or is an album holding one of them."""
    kwargs = getattr(entry, "additional_kwargs", {})
    metadata = kwargs.get("telegram") or {}
    return metadata.get("message_id") in identifiers or bool(set(kwargs.get("album_message_ids") or ()) & identifiers)


def stored_records(context, message) -> tuple[list[dict] | None, list[dict] | None]:
    """The voice/audio and document records already stored for this message.

    Ingestion runs before the engagement decision, so the just-stored entry
    carries the transcript and the extracted document text; building the
    decision's latest message from them keeps the model from deciding about
    words it cannot see. ``None`` means no stored entry was found (a
    standalone call), and a metadata-only record is derived instead. An
    album's entry is found by any of its items (``_holds``): it stays keyed by
    the item it was stored under when an edit moves its caption-bearing item.
    """
    item = _stored_entry(context, message)
    if item is None:
        return None, None
    audio = getattr(item, "additional_kwargs", {}).get("audio")
    audio_records = (
        [record for record in audio if isinstance(record, dict)] if isinstance(audio, list) and audio else None
    )
    documents = getattr(item, "additional_kwargs", {}).get("documents")
    document_records = (
        [record for record in documents if isinstance(record, dict)]
        if isinstance(documents, list) and documents
        else None
    )
    return audio_records, document_records


def stored_images(context, message) -> list[dict] | None:
    """The photo and GIF records stored for this message, without their pixels: what its markers say.

    A photo or GIF that failed to load is marked as failed (rule 5: the model
    sees a failed attachment as failed), one that loaded as itself; the
    decision is text only, so no record carries its pixels into it. ``None``
    when no stored entry holds it, or it holds no picture: then the message's
    own metadata-only record is derived, as before.
    """
    item = _stored_entry(context, message)
    images = getattr(item, "additional_kwargs", {}).get("images") if item is not None else None
    if not isinstance(images, list) or not images:
        return None
    return [_record_without_pixels(record) for record in images if isinstance(record, dict)]


def _record_without_pixels(record: dict) -> dict:
    return {key: value for key, value in record.items() if key not in _PIXELS}


def _without_pixels(message):
    """``message`` with its pictures' records but not their pixels: the decision is text only, so none is "attached"."""
    images = getattr(message, "additional_kwargs", {}).get("images")
    if not isinstance(images, list) or not any(
        isinstance(record, dict) and _PIXELS & record.keys() for record in images
    ):
        return message
    stripped = [_record_without_pixels(record) if isinstance(record, dict) else record for record in images]
    return message.model_copy(update={"additional_kwargs": {**message.additional_kwargs, "images": stripped}})


def _stored_entry(context, message):
    """The entry ingestion stored for ``message`` (an album's, found by any of its items), or None."""
    from .debounce import judged_ids

    identifiers = set(judged_ids(message))
    if not identifiers:
        return None
    for item in reversed(context.chat_message_history):
        metadata = getattr(item, "additional_kwargs", {}).get("telegram") or {}
        # An edit event carries the edited message's id; the real entry with
        # the transcript sits earlier.
        if metadata.get("kind") == "chat_event":
            continue
        if _holds(item, identifiers):
            return item
    return None


def _edit_event(entry) -> dict | None:
    """The edit an entry of history records, when it is an edit event (``chat_events.observed_event``)."""
    from .chat_events import EVENT_PREFIX

    kwargs = getattr(entry, "additional_kwargs", {})
    content = getattr(entry, "content", None)
    if (kwargs.get("telegram") or {}).get("kind") != "chat_event" or not isinstance(content, str):
        return None
    if not content.startswith(EVENT_PREFIX):
        return None
    try:
        event = json.loads(content[len(EVENT_PREFIX) :])
    except ValueError:
        return None
    return event if isinstance(event, dict) and event.get("event") == "message_edited" else None


def _album_item_history(history, items: set, own: set, taken: list) -> list:
    """The entries of history holding album ``items`` as it holds them now, in order (rule 6).

    Each item's own entry (an album's entry holds each item's caption, as
    edited), and for an item whose entry history dropped (the history cap,
    compaction) the edit event of its latest correction, if history still
    holds one. Entries of ``own`` (the latest message's) and ``taken`` (the
    batch's, another album's) are left out.
    """
    stored = set().union(
        *(
            {(item.additional_kwargs.get("telegram") or {}).get("message_id")}
            | set(item.additional_kwargs.get("album_message_ids") or ())
            for item in history
            if item.type == "human" and (item.additional_kwargs.get("telegram") or {}).get("kind") != "chat_event"
        )
    )
    corrections = {}
    for item in history:
        identifier = (item.additional_kwargs.get("telegram") or {}).get("message_id")
        if identifier in items and identifier not in stored and _edit_event(item) is not None:
            corrections[identifier] = item  # Its latest correction.
    return [
        item
        for item in history
        if item.type == "human"
        and all(item is not entry for entry in taken)
        and (
            any(item is correction for correction in corrections.values())
            or (
                (item.additional_kwargs.get("telegram") or {}).get("kind") != "chat_event"
                and _holds(item, items)
                and not _holds(item, own)
            )
        )
    ]


def album_entries(context, message, batch: list) -> list[tuple[str, object]]:
    """Late album items' albums, as history holds them now: their other items' entries, captions as edited (rule 6).

    An album is one message, so a decision about any item of it (a late one
    judged as a message of its own, the album's own turn, or a batch holding
    either) is a decision about the album: its other items are part of what is
    decided about, whatever the optional recent history keeps. They are every
    item of it that saved, its own and each late item before this one
    (``debounce.album_items``: its own turn's record, else the IDs persisted
    with its straggler window, after a restart), and, for an edit restart
    (however many led to it), the album item whose edit restarted it, in its
    own album (the one holding it). Each is shown as history holds
    it now (``_album_item_history``: its entry, or once the cap dropped that,
    its latest correction). ``batch``'s entries, and ``message``'s own, are
    left out.

    Returns (label, entry) pairs, kept apart per album: the latest message's
    own album first, when the latest is a late item of it, as the same album
    as the latest (``ALBUM_PREFIX``); then each other album a message of the
    batch is a late item of, numbered (``BATCH_ALBUM_PREFIX``). An album whose
    answer has started, the latest's own or another, is numbered among them
    as context only (``ANSWERED_ALBUM_PREFIX``): that answer covered it, and
    the decision is not asked to answer it again.
    """
    return [(label, entry) for label, entries, _ in _album_groups(context, message, batch) for entry in entries]


def _album_groups(context, message, batch: list) -> list[tuple[str, list, object]]:
    """``album_entries`` per album: each album's label, its entries, and the album (``debounce._album_of``)."""
    from .debounce import _album_of, album_answer_started, album_items, judged_ids, survivors

    turn = getattr(context, "_turn", None)
    if turn is None or turn.command:
        return []
    epoch = context.conversation_data.get("clear_epoch", 0)
    lineage = [turn, *survivors(turn, epoch)]

    def holds_album(item) -> bool:
        # Only an item that saved its message is in the batch's input and
        # brings its album in; one whose saving failed counts for nothing (rule 5).
        return item.album_group is not None and item.saved_epoch is not None

    if not any(holds_album(item) for item in lineage):
        return []
    own = set(judged_ids(message))
    # The batch's own messages: what its turns saved. An edit restart among
    # them saved none of its own: what it holds beyond the turn it restarted
    # is an album item an edit reached, which is the album's (below).
    held = set().union(*(item.message_ids for item in lineage[1:] if item.ingests))
    albums = []  # [album, whether it is the latest message's own, its items]

    def album_of(item, latest: bool) -> set:
        identity = _album_of(item)
        found = next((entry for entry in albums if identity is not None and entry[0] is identity), None)
        if found is None:
            found = [identity, latest, set()]
            albums.append(found)
        found[2] |= album_items(identity)
        return found[2]

    if holds_album(turn):
        album_of(turn, True)
    for item in lineage[1:]:
        if holds_album(item):
            album_of(item, False)
    if reached := {
        identifier for item in lineage if not item.ingests for identifier in item.message_ids - item.retired_ids
    }:
        # An edit restart: the album item whose edit restarted it (reached
        # through its album) is in the album whose own turn holds it, whichever
        # that is. Only one no album is known to hold is the latest's own
        # album's, or the batch's only album's, else one album of their own.
        fallback = next((entry for entry in albums if entry[1]), None) or (albums[0] if len(albums) == 1 else None)
        for identifier in sorted(reached - held - own):
            home = next((entry for entry in albums if identifier in entry[2]), None) or fallback
            if home is None:
                home = fallback = [None, False, set()]
                albums.append(home)
            home[2].add(identifier)
    history = list(context.chat_message_history)
    groups, taken, number = [], [*batch], 0
    for album, latest, items in sorted(albums, key=lambda entry: not entry[1]):
        items = items - held - own
        entries = _album_item_history(history, items, own, taken) if items else []
        if not entries:
            continue
        answered = album_answer_started(context, album)
        if answered or not latest:
            number += 1
        if answered:
            label = ANSWERED_ALBUM_PREFIX.format(number=number)
        else:
            label = ALBUM_PREFIX if latest else BATCH_ALBUM_PREFIX.format(number=number)
        groups.append((label, entries, album))
        taken.extend(entries)
    return groups


def _correction_text(entry, event: dict) -> str | None:
    """A correction's edited text, whole: never its excerpt, which may end mid-word (a mention it never made).

    The event keeps the whole text beside its content (``edited_text``),
    as the user wrote it, whatever it reads (even the marker below); an older
    one without it has it whole only as ``new_content`` (written when history
    no longer held the message), else not at all. Only the marker in an event
    whose edit left no text (``NO_EDITED_TEXT``, no ``edited_text``) is none.
    """
    from .chat_events import NO_EDITED_TEXT

    text = entry.additional_kwargs.get("edited_text")
    if isinstance(text, str):
        return text or None
    text = event.get("new_content")
    return text if isinstance(text, str) and text and text != NO_EDITED_TEXT else None


def _album_texts(entry) -> list[str]:
    """What an album entry says: each caption of an album's entry, an item's own text, or a correction's edited text."""
    from .sector_context import SectorContext

    event = _edit_event(entry)
    if event is not None:
        text = _correction_text(entry, event)
        return [text] if text is not None else []
    captions = SectorContext.album_captions_of(entry)
    return captions if captions is not None else [SectorContext.entry_text(entry)]


def _whole_correction(entry):
    """An album item's correction as its caption reads now: its whole edited text in place of an excerpt (rule 6)."""
    from .chat_events import EVENT_PREFIX

    event = _edit_event(entry)
    text = _correction_text(entry, event) if event is not None else None
    if text is None or "new_excerpt" not in event:
        return entry
    whole = {key: value for key, value in event.items() if key != "new_excerpt"} | {"new_content": text}
    return entry.model_copy(update={"content": EVENT_PREFIX + json.dumps(whole, ensure_ascii=False)})


def whole_corrections(messages: list, history=None) -> list:
    """``messages`` with the latest correction of each message ``history`` no longer holds, whole (rules 5, 6).

    An edit event shows an excerpt of the edited text: the message's own
    entry, as edited, holds all of it. Once that entry is gone (the history
    cap, compaction) the correction is all that is left of the message, so it
    is shown whole. ``history`` defaults to ``messages``. One that fits its
    excerpt stays as it is, as does every entry of a message still there, and
    a correction a later one in ``history`` replaced.
    """
    history = messages if history is None else history
    latest = {}
    for item in history:
        if _edit_event(item) is not None:
            latest[(item.additional_kwargs.get("telegram") or {}).get("message_id")] = item
    if not latest:
        return messages
    for item in history:
        kwargs = item.additional_kwargs
        telegram = kwargs.get("telegram") or {}
        if item.type == "human" and telegram.get("kind") != "chat_event":
            for identifier in (telegram.get("message_id"), *(kwargs.get("album_message_ids") or ())):
                latest.pop(identifier, None)
    cut = {
        id(item)
        for item in latest.values()
        if (event := _edit_event(item)).get("new_excerpt") not in (None, _correction_text(item, event))
    }
    return [_whole_correction(item) if id(item) in cut else item for item in messages] if cut else messages


async def album_addresses_bot(update, context) -> bool:
    """Whether a caption of an album the batch holds an item of, as history holds it now, mentions or replies to the bot (rules 6, 7).

    An album is one message: a late item judged as a message of its own (or a
    batch holding an item) is addressed if any caption of its album is, whichever
    item carries it, whether written so or edited since, before the late item
    arrived or after, and whoever's message took it over (``album_entries``).
    Judged as an ordinary mention is (``debounce.mentions_bot``): under the
    autoreply mode in force now, a mention counting only while autoreply is
    on, a direct reply to the bot always (``replies_to_bot``, recorded when the
    entry was built: never an external reply's origin). An album whose answer
    has started (``debounce.album_answer_started``) addresses nothing: that
    answer covered its mention, and its captions are context only, so a batch
    holding a late item of it is decided as usual.
    """
    from .debounce import album_answer_started, text_mentions_bot

    groups = [group for group in _album_groups(context, update.effective_message, []) if group[1]]
    groups = [(entries, album) for _, entries, album in groups if not album_answer_started(context, album)]
    if not groups:
        return False
    username = await context.get_username() if context.chat_autoreply_mode else None
    for entries, _ in groups:
        for entry in entries:
            if entry.additional_kwargs.get("replies_to_bot"):
                return True
            if any(text_mentions_bot(text, context, username) for text in _album_texts(entry)):
                return True
    return False


def album_decidable(context, message) -> bool:
    """Whether a late album item's album, as history holds it, has something a decision can judge (rule 6).

    Text (a caption, as edited), a photo or a GIF, a sticker or a voice note,
    as ``autoreply._decidable`` asks of a message: a captionless late item (a
    video) is judged with its album's captions, not ruled out without them.
    Never an album whose answer has started (``debounce.album_answer_started``),
    as for ``album_addresses_bot``: its captions are context only, and a batch
    holding a late item of it is decidable only on its other messages.
    """
    from .debounce import album_answer_started

    groups = _album_groups(context, message, [])
    for entry in (
        entry for _, entries, album in groups if not album_answer_started(context, album) for entry in entries
    ):
        kwargs = entry.additional_kwargs
        pictures = [record for record in kwargs.get("images") or () if isinstance(record, dict)]
        if any(text.strip() for text in _album_texts(entry)) or kwargs.get("audio") or kwargs.get("stickers"):
            return True
        if any(record.get("type") != "non_image" for record in pictures):
            return True
    return False


def batch_entries(context, message) -> list:
    """The earlier messages of the batch the running turn decides about, oldest first.

    A combined batch (a takeover, or an edit restart's) is judged as one input
    (rule 3): its earlier messages are part of what is decided about, not
    optional history, so they come from the batch's own turns, whatever the
    retained history still holds. Each is its stored entry while history
    keeps it (with its transcript or extracted text), else rebuilt from the
    message the turn saved, as edited (``Turn.filed_update``). ``message``'s
    own items are left out, as is a message its turn never saved (its saving
    failed): it is in no input (rule 5), so the decision is never asked about it.
    An edit restart among them adds none: the turn it restarted is in the batch
    too, and an album item its edit reached is shown with its album
    (``album_entries``).
    """
    from .debounce import AlbumMessage, batch_members, judged_ids

    own = set(judged_ids(message))
    history = [
        item
        for item in context.chat_message_history
        if item.type == "human" and (item.additional_kwargs.get("telegram") or {}).get("kind") != "chat_event"
    ]
    entries = []
    for member in batch_members(context):
        identifiers = (member.message_ids - member.retired_ids) - own
        if not identifiers or not member.ingests or member.saved_epoch is None:
            continue
        stored = next(
            (
                item
                for item in history
                if (item.additional_kwargs.get("telegram") or {}).get("message_id") in identifiers
                or set(item.additional_kwargs.get("album_message_ids") or ()) & identifiers
            ),
            None,
        )
        if stored is None and member.filed_update is not None:
            saved = member.filed_update.effective_message
            album = list(saved.album_messages) if isinstance(saved, AlbumMessage) else None
            stored = context.make_user_message(saved, album=album)
        if stored is not None and all(stored is not entry for entry in entries):
            entries.append(stored)
    return entries


def _batch_labels(context, message, batch: list) -> list[str]:
    """The label of each of ``batch`` (``batch_entries``): part of what is decided about (``BATCH_PREFIX``), but for the late-item rule.

    Any item of an album whose answer has started (``debounce.answered_albums``:
    its own items or a late item, whichever turn of the batch holds it) is
    context only, never asked about: it is labelled as that album's items are
    (``ANSWERED_ALBUM_PREFIX``, under its number in ``album_entries``, else a
    number of its own).
    """
    from .debounce import answered_albums, batch_members

    turn = getattr(context, "_turn", None)
    albums = answered_albums(context, [turn, *batch_members(context)]) if turn is not None and batch else []
    if not albums:
        return [BATCH_PREFIX] * len(batch)
    groups = _album_groups(context, message, batch)
    numbered = sum(label != ALBUM_PREFIX for label, _, _ in groups)
    labels = []
    for entry in batch:
        album = next((album for album, identifiers in albums if _holds(entry, identifiers)), None)
        label = BATCH_PREFIX if album is None else next((label for label, _, known in groups if known is album), None)
        if label is None:
            numbered += 1
            label = ANSWERED_ALBUM_PREFIX.format(number=numbered)
            groups.append((label, [], album))
        labels.append(label)
    return labels


async def engagement_messages(update, context, instructions: str):
    estimate = context._estimate_token_count
    budget = min(context.settings.autoreply_context_tokens, int(await context.get_context_budget() * 0.75))
    messages = [SystemMessage(content=instructions)]
    static, dynamic = metadata_pair(context)
    if static is not None:
        messages.append(static)
    tail = [dynamic] if dynamic is not None else []
    remaining = budget - estimate([*messages, *tail])
    if remaining < 64:
        raise ValueError("The engagement instructions and metadata do not fit the context budget.")
    from .debounce import AlbumMessage, album_mention_spent, judged_ids

    audios, documents = stored_records(context, update.effective_message)
    # Its pictures as stored: a failed one is decided about as failed.
    images = stored_images(context, update.effective_message)
    message = update.effective_message
    # An album is one message (rule 6): built from every item, not only the
    # one it is read through (a captionless album's first item may be a video).
    album = list(message.album_messages) if isinstance(message, AlbumMessage) else None
    latest = context.make_user_message(message, album=album, images=images, audios=audios, documents=documents)
    if latest is None:
        raise ValueError("There is no incoming message to decide about.")
    # Use the already-sanitized stored body as the latest text, never
    # Telegram's raw copy of a draft caption/command.
    from .sector_context import SectorContext

    incoming = SectorContext.entry_text(latest)
    batch = batch_entries(context, update.effective_message)
    albums = album_entries(context, update.effective_message, batch)
    turn = getattr(context, "_turn", None)
    if batch and turn is not None and album_mention_spent(context, turn):
        prefix = ANSWERED_LATEST_PREFIX
    else:
        prefix = BATCH_LATEST_PREFIX if batch else LATEST_PREFIX
    latest = latest_message(latest, incoming, max(48, remaining // 2), estimate, prefix)
    remaining -= estimate([latest])
    # The batch's earlier messages, and its late album items' albums, are part
    # of what is decided about: kept whole where they fit, before any optional
    # history, never left out. Every entry is shown without its pixels (none go
    # with the decision), as is everything else in it.
    earlier = []
    labels = _batch_labels(context, update.effective_message, batch)
    raw_parts = [*((entry, label) for label, entry in albums), *zip(batch, labels, strict=True)]
    parts = []
    for entry, label in raw_parts:
        projected = context.project_history([_whole_correction(entry)])
        if projected:
            parts.append((projected[0], label))
    share = max(48, (remaining * 2 // 3) // len(parts)) if parts else 0
    for entry, label in parts:
        rendered = render_prompt_message(_without_pixels(entry))
        item = rendered.model_copy(update={"content": label + message_text(rendered)})
        item = clip_message(item, share, estimate)
        earlier.append(item)
        remaining -= estimate([item])
    summary = []
    if context.context_summary and remaining > 64:
        item = HumanMessage(
            name="conversation_summary", content="Earlier conversation summary (data):\n" + context.context_summary
        )
        item = clip_message(item, min(remaining // 3, 256), estimate)
        summary.append(item)
        remaining -= estimate([item])
    history = [
        item
        for item in context.chat_message_history
        if all(item is not entry for entry in (*batch, *(entry for _, entry in albums)))
    ]
    # The graph has already ingested the incoming message. Do not include it a
    # second time, but also support standalone should_respond calls.
    current = context.make_user_message(message, album=album, images=images, audios=audios, documents=documents)
    # Its items' IDs: an album's entry stays keyed by the item it was stored
    # under, whichever item carries its caption now.
    own = set(judged_ids(message))
    # An edit event carries the edited message's id but is not the stored entry:
    # drop it first, so the entry below — with its transcript — is the one
    # deduplicated instead of being left in `recent` beside `latest`.
    if history and history[-1].type == "human" and own:
        trailing = history[-1].additional_kwargs.get("telegram") or {}
        if trailing.get("kind") == "chat_event" and trailing.get("message_id") in own:
            history.pop()
    if history and history[-1].type == "human":
        previous_meta = history[-1].additional_kwargs.get("telegram") or {}
        previous_id = previous_meta.get("message_id")
        # Matching IDs suffice: an album's ingested entry carries every photo,
        # so its content differs from the single update being decided about.
        if (own and _holds(history[-1], own)) or (
            not own
            and previous_id is None
            and history[-1].content == current.content
            and current.additional_kwargs.get("telegram") == previous_meta
        ):
            history.pop()
    recent = []
    count = context.settings.autoreply_history_messages
    visible = context.project_history([*history, *context.shared_chat_events()])
    candidates = plain_history(visible[-count:]) if count else []
    for item in reversed(candidates):
        if remaining < 32:
            break
        item = clip_message(render_prompt_message(_without_pixels(item)), min(remaining, 320), estimate)
        recent.append(item)
        remaining -= estimate([item])
    result = [*messages, *summary, *reversed(recent), *tail, *earlier, latest]
    # Per-message estimates round independently. Account for separators and
    # rounding again over the actual complete prompt before any model call.
    while recent and estimate(result) > budget:
        recent.pop()
        result = [*messages, *summary, *reversed(recent), *tail, *earlier, latest]
    if estimate(result) > budget:
        raise ValueError("The engagement prompt exceeds its context budget.")
    return result
