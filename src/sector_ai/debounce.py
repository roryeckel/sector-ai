"""Restart a turn that has not said anything yet when a newer relevant message arrives.

A turn is *committed* from the moment it starts its first Telegram write or
tool execution. Until then it has no visible effect, so a newer relevant
message (or an edit of the message it answers) can cancel it and answer
everything at once. A committed turn is never cancelled: newer messages queue
behind it as usual.

Turns are tracked per conversation in ``conversation_data["turns"]`` in arrival
order. A turn waiting for the conversation lock is tracked too, so a burst of
messages collapses into one answer to the newest of them. A turn only ever
supersedes turns that arrived before it, and it waits until every earlier turn
has stored its message before it takes the lock, so history keeps arrival
order and an answer always reads what it supersedes.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

TURNS = "turns"
SEQUENCE = "turn_sequence"


class Superseded(asyncio.CancelledError):
    """Raised instead of a Telegram write or tool call once a newer message took over."""


@dataclass(eq=False)
class Turn:
    message_ids: set[int]
    sender_id: int | None
    sequence: int = 0
    restarts: int = 0
    #: True once an answer is promised; False for explicit context-only turns.
    #: None lets the engagement decision consider the current message.
    engaged: bool | None = None
    #: Its caller asked for an answer, whatever its messages say.
    owns_engagement: bool = False
    #: The clear_epoch in which it saved its input to history; None if it never
    #: did (cancelled, or retired before it could). Unsaved input owes nothing.
    saved_epoch: int | None = None
    #: Its saved messages, as last edited, that mention or reply to the bot
    #: (any caption of an album). Never recorded for context-only turns.
    addressed_ids: set[int] = field(default_factory=set, repr=False)
    #: A decision that it is relevant, its takeover's or its own under the
    #: lock: the clear_epoch of the history it read (-1 if it read both sides
    #: of a /clear), the message it judged, and how many edits the turn had
    #: then. Edited since, it no longer counts.
    decided_epoch: int | None = None
    decided_on: int | None = None
    decided_edits: int = 0
    #: Changed edits of its input, before it saved it or after, until answered.
    edit_count: int = 0
    #: Its message IDs whose input a /clear retired.
    retired_ids: set[int] = field(default_factory=set, repr=False)
    #: The turn started a Telegram write or a tool; it can no longer be cancelled.
    committed: bool = False
    #: A newer message took over; this turn only records its message.
    superseded: bool = False
    done: bool = False
    #: Its message is in history (or it never will be: a duplicate, or it left).
    stored: bool = False
    #: It stores its own message. An edit restart does not: the edit handler
    #: has already written the edited text into history.
    ingests: bool = True
    #: Most recent applied update for an edit replacement waiting to run.
    latest_edit: object | None = field(default=None, repr=False)
    #: An album, as one message (``AlbumMessage``) in its latest version: what
    #: it is judged by and replies to, whichever member's edit restarts it.
    filed_update: object | None = field(default=None, repr=False)
    clear_epoch: int = 0
    task: asyncio.Task | None = field(default=None, repr=False)
    #: Older turns this one took over.
    replaced: list["Turn"] = field(default_factory=list, repr=False)
    #: Edits that arrived before the message was stored, by message ID. The
    #: turn stores these versions instead of the originals.
    edits: dict = field(default_factory=dict, repr=False)
    edit_versions: dict = field(default_factory=dict, repr=False)
    #: On ingestion these are the edits to acknowledge with the stored input;
    #: on an edit replacement they are corrections still waiting to commit.
    edit_updates: list = field(default_factory=list, repr=False)
    #: Unchanged snapshots waiting for a running turn's lock. An intervening
    #: edit cannot decide whether to cancel the answer until its watermark commits or is withdrawn.
    pending_watermarks: dict[asyncio.Event, tuple[int, str, int]] = field(default_factory=dict, repr=False)
    #: The media message this turn's user replied to, if any. Carried across
    #: takeovers and edit restarts so compaction cannot lose it.
    reply_target: object | None = field(default=None, repr=False)
    #: The turn whose own message replied to ``reply_target``.
    reply_target_owner: "Turn | None" = field(default=None, repr=False)
    stored_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def live(self) -> bool:
        return not (self.committed or self.superseded or self.done)

    def replied_itself(self) -> bool:
        return self.reply_target is not None and self.reply_target_owner is self


def message_text(message) -> str:
    text = getattr(message, "text", None) or getattr(message, "caption", None) or ""
    return text if isinstance(text, str) else ""


class AlbumMessage:
    """An album as one message: its caption-bearing item, with every caption.

    Everything else is read from the caption-bearing item (``primary``). The
    reply is its reply, else the first among the other items. Judging,
    storing and answering an album all go through this view, so every caption
    counts and the model sees them all.
    """

    def __init__(self, primary, members):
        self._primary = primary
        self.album_messages = list(members)
        self.caption = "\n".join(text for member in self.album_messages if (text := message_text(member)).strip())
        self.text = None
        self.reply_to_message = getattr(primary, "reply_to_message", None) or next(
            (reply for member in self.album_messages if (reply := getattr(member, "reply_to_message", None))),
            None,
        )

    def __getattr__(self, name):
        if name.startswith("__") or name == "_primary":
            raise AttributeError(name)
        return getattr(self._primary, name)


def _sender_id(message) -> int | None:
    identifier = getattr(getattr(message, "from_user", None), "id", None)
    if type(identifier) is int:
        return identifier
    identifier = getattr(getattr(message, "sender_chat", None), "id", None)
    return identifier if type(identifier) is int else None


def message_ids(update, photos=None) -> set[int]:
    messages = list(photos or []) or [update.effective_message]
    return {item.message_id for item in messages if type(getattr(item, "message_id", None)) is int}


def try_commit(context) -> bool:
    """Claim the turn's first visible effect; False once a newer message took over.

    Called right before every outgoing Telegram call and tool execution. Commit
    and supersede both run on the event loop without awaiting in between, so
    exactly one of them wins.
    """
    turn = getattr(context, "_turn", None)
    if turn is None:
        return True
    if turn.superseded:
        return False
    turn.committed = True
    return True


def commit_or_stop(context) -> None:
    if not try_commit(context):
        raise Superseded()


def live_turns(context, before: "Turn") -> list[Turn]:
    """Uncommitted turns that arrived before ``before``."""
    return [turn for turn in context.conversation_data.get(TURNS, []) if turn.sequence < before.sequence and turn.live]


async def addressed_to_bot(update, context) -> bool:
    """A reply to the bot, or an @mention while autoreply is on."""
    username = await context.get_username() if context.chat_autoreply_mode else None
    return mentions_bot(update.effective_message, context, username)


def mentions_bot(message, context, username: str | None) -> bool:
    """``addressed_to_bot`` without awaiting; ``username`` is needed while autoreply is on.

    An album is addressed by any of its items.
    """
    if isinstance(message, AlbumMessage):
        return any(mentions_bot(member, context, username) for member in message.album_messages)
    reply = getattr(message, "reply_to_message", None)
    if reply and getattr(getattr(reply, "from_user", None), "id", None) == context.bot.id:
        return True
    if context.chat_autoreply_mode and username:
        body = message.text or getattr(message, "caption", None) or ""
        if isinstance(body, str) and re.search(rf"(?<!\w)@{re.escape(username)}(?!\w)", body, re.IGNORECASE):
            return True
    return False


async def _relevance(update, context, targets: list[Turn]) -> str | None:
    """Why this message is relevant to the turns it would take over, if it is.

    Fast paths first; otherwise the normal engagement decision, on a history snapshot.
    """
    if await addressed_to_bot(update, context):
        return "addressed"
    sender = _sender_id(update.effective_message)
    if sender is not None and any(turn.engaged and turn.sender_id == sender for turn in targets):
        return "same sender"
    from .autoreply import should_respond

    # The message is not in history yet; engagement treats it as the latest.
    return "decided" if await should_respond(update, context) else None


def register(update, context, *, photos=None, restarts: int = 0, edited: bool = False) -> Turn | None:
    """Track this message's turn. Synchronous, so the caller can clean it up in ``finally``.

    Returns ``None`` for a duplicate delivery, which must never take over the
    turn it duplicates.
    """
    data = context.conversation_data
    turns = data.setdefault(TURNS, [])
    identifiers = message_ids(update, photos)
    if not edited and context.is_processed(update):
        return None
    # An edit restart re-registers the message of the turn it superseded. Any
    # other overlap is a redelivery, even of a superseded turn that has not
    # stored its message yet.
    if any(turn.message_ids & identifiers for turn in turns if not (edited and turn.superseded)):
        return None
    sequence = data.get(SEQUENCE, 0) + 1
    data[SEQUENCE] = sequence
    turn = Turn(
        message_ids=identifiers,
        sender_id=_sender_id(update.effective_message),
        sequence=sequence,
        restarts=restarts,
        ingests=not edited,
        clear_epoch=data.get("clear_epoch", 0),
    )
    turns.append(turn)
    return turn


async def take_over(update, context, turn: Turn) -> bool:
    """Supersede older unanswered turns if this message is relevant.

    Returns whether it did, in which case the turn answers without deciding
    again, unless a /clear touched the takeover (``settle_takeover``). An
    album's ``update`` is the album as one message (``AlbumMessage``).
    """
    limit = context.settings.debounce_max_restarts
    if turn.superseded:
        # Taken over while it waited (an album collecting its photos).
        return False
    targets = live_turns(context, turn)
    if limit <= 0 or not targets or max(item.restarts for item in targets) >= limit:
        return False
    epoch = context.conversation_data.get("clear_epoch", 0)
    edits = turn.edit_count
    try:
        # A /clear can run while the decision waits; what counts is the
        # history it read.
        with context.history_reads() as epochs:
            reason = await _relevance(update, context, targets)
    except Exception as error:
        logger.warning("Debounce relevance check failed: %s", error)
        return False
    if reason is None or turn.superseded:
        return False
    # Re-check: a turn may have committed while the decision ran.
    targets = live_turns(context, turn)
    if not targets:
        return False
    supersede(targets)
    if reason == "decided":
        # History read on both sides of a /clear decides nothing.
        turn.decided_epoch = -1 if len(epochs) > 1 else next(iter(epochs), epoch)
        turn.decided_on = getattr(update.effective_message, "message_id", None)
        turn.decided_edits = edits
    turn.replaced.extend(targets)
    turn.restarts = max(turn.restarts, *(item.restarts + 1 for item in targets))
    logger.info(
        "Message %s superseded %d unanswered turn(s); restart %d",
        sorted(turn.message_ids),
        len(targets),
        turn.restarts,
    )
    return True


def _retired(turn: Turn, epoch: int) -> bool:
    # An edit restart holds no pending input; like its own check in _run_turn,
    # any /clear after it registered retires it. An album keeps the members
    # that arrived after the /clear.
    if not turn.ingests:
        return turn.clear_epoch != epoch
    return bool(turn.retired_ids) and turn.message_ids <= turn.retired_ids


def retire_lineage(turn: Turn) -> None:
    """At a /clear, retire what a retired turn took over that has already left.

    It arrived before that turn, so before the /clear. A turn still running was
    in the /clear's own snapshot; an album among them may keep collecting
    photos after it, and those stay.
    """
    for item in turn.replaced:
        if item.done:
            item.retired_ids |= item.message_ids
        retire_lineage(item)


def survivors(turn: Turn, epoch: int):
    """Turns it took over, directly or not, that a /clear left standing.

    A turn retired with its input is skipped, not what it took over (an album
    collecting after the /clear; see ``retire_lineage``). An edit restart
    retired by epoch ends the walk: what it restarted is not in the snapshot.
    """
    for item in turn.replaced:
        retired = _retired(item, epoch)
        if not retired:
            yield item
        if item.ingests or not retired:
            yield from survivors(item, epoch)


def inherit_reply_target(turn: Turn, epoch: int) -> None:
    """A takeover's reply target: the latest one a surviving turn's own message replied to.

    Under the lock, the turns it took over have stored their messages and
    learned their own reply targets; nothing from retired input is kept.
    """
    replied = [item for item in survivors(turn, epoch) if item.replied_itself()]
    owner = max(replied, key=lambda item: item.sequence, default=None)
    turn.reply_target, turn.reply_target_owner = (owner.reply_target, owner) if owner else (None, None)


def _lineage(turn: Turn):
    for item in turn.replaced:
        yield item
        yield from _lineage(item)


def _touched_by_clear(turn: Turn, epoch: int) -> bool:
    """Whether a /clear falls inside this takeover, or ran after one of its decisions.

    The line falls inside it if a /clear retired any of its input, even part
    of an album. A /clear that ran before every message of it, retiring
    nothing it rests on, leaves it as it would be without the /clear.
    """
    return any(
        item.retired_ids or _retired(item, epoch) or (item.decided_epoch is not None and item.decided_epoch != epoch)
        for item in (turn, *_lineage(turn))
    )


def _owed(turn: Turn, epoch: int) -> bool:
    """Whether this turn is owed an answer on the conversation as it is now, judged on what it saved.

    Its caller asked for an answer; its message, as edited, mentions or
    replies to the bot; or a decision (its takeover's, or its own under the
    lock) judged it relevant on this history, with no edit of it since.
    """
    if turn.saved_epoch is None or _retired(turn, epoch):
        return False
    if turn.owns_engagement or turn.addressed_ids - turn.retired_ids:
        return True
    return (
        turn.decided_epoch == epoch
        and turn.decided_on not in turn.retired_ids
        and turn.decided_edits == turn.edit_count
    )


def settle_takeover(turn: Turn, epoch: int) -> bool:
    """Whether a takeover still answers, once it saved its own input; under the lock.

    Without a /clear inside it, it answers as before. Otherwise combining stops
    at the /clear: what the /clear retired is dropped, and the takeover answers
    only if it or a turn it took over that the /clear kept is owed an answer.
    Else it decides for itself, on the conversation it replies from.
    """
    if not _touched_by_clear(turn, epoch):
        return True
    return any(_owed(item, epoch) for item in (turn, *survivors(turn, epoch)))


async def wait_for_earlier(context, turn: Turn) -> None:
    """Store messages in arrival order: wait until every earlier turn stored its own.

    This covers turns this one took over and turns it did not (an earlier
    message still being checked, while this one was judged irrelevant to it).
    Earlier turns never wait on a later one, so this cannot deadlock.
    """
    while True:
        pending = [
            item
            for item in context.conversation_data.get(TURNS, [])
            if item.sequence < turn.sequence and not item.stored
        ]
        if not pending:
            return
        await pending[0].stored_event.wait()


def mark_stored(turn: Turn | None) -> None:
    if turn is not None:
        turn.stored = True
        turn.stored_event.set()


def supersede(turns: list[Turn]) -> None:
    for item in turns:
        item.superseded = True
        if item.task is not None and not item.task.done():
            item.task.cancel()


def leave(context, turn: Turn) -> None:
    turn.done = True
    mark_stored(turn)
    turns = context.conversation_data.get(TURNS)
    if turns is not None and turn in turns:
        turns.remove(turn)


def turn_for_message(context, message_id: int) -> Turn | None:
    """The live turn answering ``message_id``, if any."""
    for turn in context.conversation_data.get(TURNS, []):
        if turn.live and message_id in turn.message_ids:
            return turn
    return None


def saved_turns_for_message(context, message_id: int) -> list[Turn]:
    """Turns that saved ``message_id`` and may still be owed an answer for it.

    Registered turns and every turn in their lineage, superseded ones
    included: a turn that takes one over owes what its messages say as
    edited (``settle_takeover``). Context-only turns (``engaged`` False) owe nothing.
    """
    found = []
    for turn in context.conversation_data.get(TURNS, []):
        for item in (turn, *_lineage(turn)):
            if (
                item.saved_epoch is not None
                and item.engaged is not False
                and message_id in item.message_ids
                and all(item is not other for other in found)
            ):
                found.append(item)
    return found


def unstored_turn_for_message(context, message_id: int) -> Turn | None:
    """A turn, superseded or not, that will still store ``message_id``.

    A turn that does not ingest (an edit restart) is excluded: handing it an
    edit would lose it, because it never reads ``turn.edits``.
    """
    for turn in context.conversation_data.get(TURNS, []):
        if not turn.stored and turn.ingests and message_id in turn.message_ids:
            return turn
    return None
