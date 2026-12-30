"""Restart a turn that has not said anything yet when a newer message combines with it.

A turn is *committed* from the moment it starts its first Telegram write or
tool execution. Until then it has no visible effect, so a newer message that
combines with it (it mentions or replies to the bot, or comes from the same
sender: ``_combines``, never the model) or an edit of the message it answers
can cancel it and answer everything at once. A committed turn is never
cancelled: newer messages queue behind it as usual. Whether a message is
worth answering is decided only under the conversation lock.

Turns are tracked per conversation in ``conversation_data["turns"]`` in arrival
order. A turn waiting for the conversation lock is tracked too, so one
person's burst of messages collapses into one answer to the newest of them
(and a mention of the bot collapses everything waiting before it). A turn only ever supersedes turns that arrived before it, and it waits
until every earlier turn has stored its message before it takes the lock, so
history keeps arrival order and an answer always reads what it supersedes.
"""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from .errors import StoreStopped

logger = logging.getLogger(__name__)

#: A message that waited longer than this before its turn engaged is not answered.
STALE_AFTER = timedelta(minutes=2)

TURNS = "turns"
#: A topic's own sequence counter, for a context without the chat's arrival
#: counter (``SectorContext.next_arrival``): only bare test contexts.
SEQUENCE = "turn_sequence"
#: Queued /clear commands, which clear once they run (not redeliveries, nor a
#: /characterize that may not): for each, the message IDs pending at its
#: arrival and the last arrival number before it. Both are before its line.
CLEAR_LINES = "pending_clear_lines"


def arrival_number(update, context) -> int:
    """A turn's sequence: its update's arrival number (its reset-barrier ticket), or a new one.

    So turns are ordered by when their updates arrived, not by when they
    registered: one that waited at the reset barrier still comes before a
    reset that arrived after it, and the reset waits for it.
    """
    ticket = context.reset_ticket(update) if hasattr(context, "reset_ticket") else None
    if ticket is not None:
        return ticket
    if hasattr(context, "next_arrival"):
        return context.next_arrival()
    data = context.conversation_data
    data[SEQUENCE] = data.get(SEQUENCE, 0) + 1
    return data[SEQUENCE]


def before_a_queued_clear(context, message_id) -> bool:
    """Whether a queued /clear arrived after this message: it will be retired."""
    return any(message_id in identifiers for identifiers, _ in context.conversation_data.get(CLEAR_LINES, {}).values())


def queued_clear_after(context, sequence: int) -> bool:
    """Whether a /clear queued now arrived after the turn registered with ``sequence``."""
    return any(sequence <= arrival for _, arrival in context.conversation_data.get(CLEAR_LINES, {}).values())


class Superseded(asyncio.CancelledError):
    """Raised instead of a Telegram write or tool call once a newer message took over."""


@dataclass(eq=False)
class Turn:
    message_ids: set[int]
    sender_id: int | None
    #: The ingested user entry a content command (``/skill``, ``/chat``, ...)
    #: must keep in context while its answer runs. Command turns never take
    #: part in takeover, so their input is protected separately.
    command_input_ids: set[int] = field(default_factory=set, repr=False)
    sequence: int = 0
    restarts: int = 0
    #: The restarts it was registered with (an edit restart's): what its
    #: takeovers charge comes on top of, and what undoing them returns to.
    base_restarts: int = 0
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
    #: Its relevance decision (``should_respond``), made under the lock: the
    #: clear_epoch of the history it read, the message it judged (an album's
    #: caption-bearing item), every item it judged (and every message of what
    #: it took over: the combined input), and how many edits they had then.
    #: Once one of them is edited or retired by a reset it no longer counts.
    #: Engagement passed along is not a decision. ``decided_spent``: those of
    #: them that were items of an answered album then (``spent_ids``), shown as
    #: context only; once another is (its album answered since), it no longer
    #: counts either. An edit restart does not take it over: the edit that
    #: made it already makes the decision it copies stale (``decided_edits``).
    decided_epoch: int | None = None
    decided_on: int | None = None
    decided_ids: frozenset = frozenset()
    decided_edits: int = 0
    decided_spent: frozenset = frozenset()
    #: Its takeover was put off: a settings control after something it would
    #: take over, and before it, had not applied yet
    #: (``across_pending_settings``). It is tried once that control applied
    #: (``take_over_put_off``), on what is then still unanswered.
    deferred: bool = False
    #: A settings control's place (``history.settings_control``): it may change
    #: the autoreply mode a takeover reads, or what a decision reads.
    changes_settings: bool = False
    #: Its message, as edited, addressed the bot when its takeover was last
    #: checked (``take_over``): what keeps another person's message it, or
    #: anything it took over, combined (``_release_withdrawn``).
    addresses: bool = False
    #: Tries its takeover again, on its message as edited now, with the given
    #: context (``agent.run_agent`` sets it for a turn that may combine).
    retake: Callable[[object], Awaitable[None]] | None = field(default=None, repr=False)
    #: Changed edits of each of its messages (and of messages in what it took
    #: over), by message ID, before they were saved or after, until answered.
    edit_counts: dict = field(default_factory=dict, repr=False)
    #: An album collector still collecting its photos: its flush has not
    #: started. A /clear arriving meanwhile does not cancel it (without the
    #: reset barrier, photos sent after the /clear may still join it); it never
    #: ingests a photo before the /clear's line.
    collecting: bool = False
    #: A flushed album's items, as its flush passed them to its turn, while a
    #: late item may still join them: until the turn reads them, under the
    #: lock (``agent._run_turn``), or leaves. None otherwise.
    album_members: list | None = field(default=None, repr=False)
    #: Its message IDs whose input a /clear retired.
    retired_ids: set[int] = field(default_factory=set, repr=False)
    #: Its update's place at the reset barrier (``SectorContext.wait_for_resets``).
    ticket: int | None = None
    #: A correction can restart a request, but cannot renew access granted to its original message.
    original_ticket: int | None = None
    #: A place in line, not a message's turn (``register_place``): a command's
    #: or a button press's answer, or a control's, event's, edit's or reset's place. It holds no
    #: message, never takes over, is never taken over or restarted by an edit.
    command: bool = False
    #: The turn started a Telegram write or a tool; it can no longer be cancelled.
    committed: bool = False
    #: An answer covering its message started: its own (``committed``) or
    #: that of a turn that took it over, directly or not (``try_commit``).
    #: Never for a message it did not save: no answer covers that.
    answered: bool = False
    #: The album (Telegram media group) whose answer its answer is: an
    #: album's own turn, an edit restart of it, or a late item of one judged
    #: as a message of its own. Once an answer covering it (and holding an
    #: item of it that was saved) starts, the album counts as answered, in
    #: memory and in its persisted straggler window (``_commit_saved_first``).
    album_group: str | None = None
    #: A late item of an album, judged as a message of its own (or an edit
    #: restart of one): under the lock it checks again whether another answer
    #: covered its album while it waited (``album_answered_meanwhile``).
    late_album_item: bool = False
    #: A late album item's album, or an edit restart's of an album's own turn:
    #: that album's own turn (for a late item, None after a restart, when only
    #: its persisted window is known). An edit restart of it checks, as a late
    #: item does, whether another answer covered the album while it waited.
    #: An album is marked answered by identity, never by its group alone:
    #: Telegram keeps a group's ID across a /clear, so an album before the
    #: line and one after can share it.
    album_turn: "Turn | None" = field(default=None, repr=False)
    #: An album's own turn: every item of the album that saved, its own and
    #: each late item's (``record_album_items``), so a late item is judged
    #: with its whole album (rule 6). Persisted with its straggler window
    #: (``album_expiries[group]["message_ids"]``) for after a restart.
    album_item_ids: set[int] = field(default_factory=set, repr=False)
    #: An album's own turn: the version each of those items was saved in, as
    #: edited since, by message ID (``edit_text_and_digest``). An item's turn
    #: may have finished (decided against) while another item's answer is still
    #: unsent: a snapshot repeating that version is still no edit
    #: (``chat_events._stored_version``). Persisted as the window's ``digests``.
    album_item_digests: dict[int, str] = field(default_factory=dict, repr=False)
    #: A late item stored as context only, its album answered before it came:
    #: that album (its own turn or, after a restart, its window). It answers
    #: nothing of the album (no ``album_group``), but what it saves is an item
    #: of it, covered by that answer (``record_album_items``).
    context_album: object | None = field(default=None, repr=False)
    #: An album's own turn that saved nothing (saving it failed): the
    #: clear_epoch in which a late item of it saved its message instead
    #: (``agent._run_turn``). The album is in history through that item: it
    #: keeps its group, and later items are judged by it (``images.album_epoch``).
    late_saved_epoch: int | None = None
    #: A late album item's straggler window, when only that is known (after a
    #: restart): the one it was admitted with. Its checks and marks go through
    #: it, so a prune of the window afterwards changes nothing it decided.
    album_window: dict | None = field(default=None, repr=False)
    #: Straggler windows it marked answered and is saving before its commit
    #: (``_commit_saved_first``). Until it commits they count as unanswered
    #: (``window_answer_started``): it may still be stopped, and they are then
    #: taken back (``_take_back``).
    saving_windows: list = field(default_factory=list, repr=False)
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
    #: The update it answers, as saved and then edited (an album as one
    #: ``AlbumMessage``): what an edit restart is judged by and replies to,
    #: whichever message of the batch was edited.
    filed_update: object | None = field(default=None, repr=False)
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
    #: Unchanged snapshots waiting for a running turn's lock: message ID, edit
    #: order (``at``, update sequence), and the snapshot's place in line. An
    #: intervening edit sent after it cannot decide whether to cancel the
    #: answer until its watermark commits or is withdrawn.
    pending_watermarks: dict[asyncio.Event, tuple[int, str, int, int]] = field(default_factory=dict, repr=False)
    #: The media message this turn's user replied to, if any. Carried across
    #: takeovers and edit restarts so compaction cannot lose it.
    reply_target: object | None = field(default=None, repr=False)
    #: The turn whose own message replied to ``reply_target``.
    reply_target_owner: "Turn | None" = field(default=None, repr=False)
    stored_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    #: Set while it is superseded (``supersede``; cleared by ``unsupersede``):
    #: a reset waiting for it stops waiting then (``SectorContext.wait_in_reset_place``).
    superseded_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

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


def _sent_at(update, turn) -> list:
    """When the messages ``update`` holds were sent (an album: each item), and the edit an edit restart answers."""
    message = update.effective_message
    items = message.album_messages if isinstance(message, AlbumMessage) else [message]
    moments = [getattr(item, "date", None) for item in items]
    if turn is not None and not turn.ingests and turn.latest_edit is not None:
        moments.append(getattr(turn.latest_edit.effective_message, "edit_date", None))
    return moments


def waited_too_long(update, turn, epoch: int | None = None) -> bool:
    """Whether the freshest message this turn answers has waited past the staleness cutoff.

    It is measured from when each message was sent (an album, judged as one
    message: its newest item); for an edit restart, from the edit that
    restarted it, the user's latest word on the batch. With ``epoch``, under
    the lock, what the turn took over and no reset retired counts too: a batch
    is as fresh as its freshest message, so a delayed message that took a
    fresh one over never makes the fresh one go unanswered (rule 7). Before a
    takeover, only the message itself counts: one already past the cutoff
    takes nothing over.
    """
    moments = _sent_at(update, turn)
    if turn is not None and epoch is not None:
        for item in survivors(turn, epoch):
            if item.filed_update is not None:
                moments.extend(_sent_at(item.filed_update, item))
    moments = [moment for moment in moments if isinstance(moment, datetime)]
    return bool(moments) and datetime.now(UTC) - max(moments) > STALE_AFTER


def _sender_id(message) -> int | None:
    """Who sent ``message``: the chat it was sent on behalf of (a channel, an anonymous admin's group), else the user.

    Posts on behalf of different channels share one placeholder ``from_user``
    (Telegram's compatibility user), so the chat comes first.
    """
    identifier = getattr(getattr(message, "sender_chat", None), "id", None)
    if type(identifier) is int:
        return identifier
    identifier = getattr(getattr(message, "from_user", None), "id", None)
    return identifier if type(identifier) is int else None


def message_ids(update, photos=None) -> set[int]:
    messages = list(photos or []) or [update.effective_message]
    return {item.message_id for item in messages if type(getattr(item, "message_id", None)) is int}


def judged_ids(message) -> frozenset:
    """The messages a decision on ``message`` judges: every item of an album."""
    items = message.album_messages if isinstance(message, AlbumMessage) else [message]
    return frozenset(item.message_id for item in items if type(getattr(item, "message_id", None)) is int)


def edits_of(turn: "Turn", identifiers) -> int:
    return sum(turn.edit_counts.get(identifier, 0) for identifier in identifiers)


def batch_edits(turn: "Turn", identifiers) -> int:
    """How many edits ``identifiers`` had, each counted by whichever turn of ``turn``'s batch holds it.

    An edit of a message a turn took over is counted on the turn that saved
    it (``saved_turns_for_message``), not on the one that took it over.
    """
    holders = (turn, *_lineage(turn))
    return sum(max(item.edit_counts.get(identifier, 0) for item in holders) for identifier in identifiers)


def count_edit(turn: "Turn", message_id: int) -> None:
    turn.edit_counts[message_id] = turn.edit_counts.get(message_id, 0) + 1


def adopt_saved(turn: "Turn", restarted: "Turn") -> None:
    """An edit restart takes what the turn it restarted saved, and decided, as it stands now."""
    turn.saved_epoch = restarted.saved_epoch
    turn.addressed_ids = set(restarted.addressed_ids)
    turn.decided_epoch, turn.decided_on = restarted.decided_epoch, restarted.decided_on
    turn.decided_ids, turn.decided_edits = restarted.decided_ids, restarted.decided_edits
    turn.edit_counts = dict(restarted.edit_counts)


def record_decision(turn: "Turn", message, epoch: int) -> None:
    """A relevance decision, under the lock, judged ``message`` (as edited now) on the history of ``epoch``.

    A turn that took others over judged their messages too (the combined
    input, all in that history): an edit of any of them makes it stale. So
    does an album's answer starting since for any of them: it judged that
    album's items as ones to decide about, not as context (``decided_spent``,
    read as ``settle_takeover`` reads it: under the lock, without the context).
    """
    turn.decided_epoch = epoch
    turn.decided_on = getattr(message, "message_id", None)
    batch = {identifier for item in survivors(turn, epoch) for identifier in item.message_ids - item.retired_ids}
    turn.decided_ids = judged_ids(message) | frozenset(batch)
    turn.decided_edits = batch_edits(turn, turn.decided_ids)
    turn.decided_spent = frozenset(spent_ids(None, (turn, *survivors(turn, epoch))) & turn.decided_ids)


def pending_settings_before(context, turn: "Turn") -> bool:
    """Whether a settings control sent before ``turn`` has not applied yet.

    A takeover is judged under the settings in force at the newer message's
    place in line (whether a mention counts depends on the autoreply mode).
    Until every settings control sent before it applied, they are not known,
    wherever the control is: between the turns it would take over and it
    (taking them over would also cancel an answer owed under the old
    settings), or before all of them. The message waits in its place instead
    (``Turn.deferred``) and is checked once the control applied.
    """
    return any(
        item.changes_settings and not item.stored and item.sequence < turn.sequence
        for item in context.conversation_data.get(TURNS, [])
    )


async def take_over_again(context, turn: "Turn") -> bool:
    """Try a waiting turn's takeover again, now, on its message as edited now (``Turn.retake``).

    Run by the edit handler as soon as an edit reaches the turn while it
    waits: its message may now mention or reply to the bot while the answer
    before it is still unsent (that answer holds the lock, so the turn would
    only reach the lock once it was sent). Its reasons are instant
    (``_combines``): a second call meanwhile finds what the first took over
    no longer live, so nothing is taken over twice. A turn itself taken over
    (by its sender's next message, or by another mention) is checked too: an
    edit that withdrew its mention releases what only that mention combined
    (``_release_withdrawn``), and one that added a mention takes what is
    unanswered before it over for its batch (``_take_over_for_batch``).
    Returns whether it tried.
    """
    if turn.retake is None:
        return False
    turn.deferred = False
    await turn.retake(context)
    return True


async def take_over_put_off(context, turn: "Turn") -> bool:
    """Try a takeover put off (``Turn.deferred``), once no settings control before it is pending.

    Put off for a settings control, or because a withdrawn mention released a
    message of its sender before it (``_release_withdrawn``). Tried while
    something before it is live, or while it holds what it took over (an edit
    may have withdrawn its mention meanwhile). Run by the turn itself, before
    it queues on the lock: the control's place counts as stored only once its
    change applied (``history.in_place``).
    """
    if not turn.deferred:
        return False
    if not (live_turns(context, turn) or turn.replaced) or pending_settings_before(context, turn):
        return False
    return await take_over_again(context, turn)


async def retry_put_off(context, after: int) -> None:
    """A settings control (arrival number ``after``) applied: try the takeovers put off for it again, now.

    Run by the control once its change applied, so a message sent after it
    combines with what is still unanswered at once, judged under the new
    settings, not only once everything before it was stored (an answer still
    preparing would be sent by then).
    """
    for item in list(context.conversation_data.get(TURNS, [])):
        if item.deferred and item.sequence > after:
            await take_over_put_off(context, item)


def album_key(context, group) -> tuple:
    """What the bot's records of an album in flight are kept under (``flushed_album_turns``): its chat, group and topic.

    Each topic is a conversation of its own, so a group ID seen in two topics
    is two albums.
    """
    return getattr(context, "_chat_id", None), group, getattr(context, "_message_thread_id", 0)


def try_commit(context) -> bool:
    """Claim the turn's first visible effect; False once a newer message took over.

    Called by ``_commit_saved_first`` right before every outgoing Telegram
    call and external tool, once what must outlast a restart is saved. Commit
    and supersede both run on the event loop without awaiting in between, so
    exactly one of them wins.
    """
    turn = getattr(context, "_turn", None)
    if turn is None:
        return True
    if turn.superseded:
        return False
    if not turn.committed:
        turn.committed = True
        # Everything it answers is being answered: a late album item of any
        # of them is context from now on (``images.handle_album_item``). Only
        # what it actually answers: a turn a /clear retired is before the
        # line, and one that never saved its message (saving it failed, or
        # was cancelled) is not in what it answers.
        epoch = context.conversation_data.get("clear_epoch", 0)
        for item in (turn, *_lineage(turn)):
            if item.saved_epoch is None:
                continue
            item.answered = True
            if item.album_group is not None and not _retired(item, epoch):
                (item.album_turn or item).answered = True
        # The windows it marked and saved now hold an answer that started.
        turn.saving_windows = []
    return True


def _album_windows(context, turn: Turn) -> list[dict]:
    """The straggler windows of the albums an answer by ``turn`` covers, not marked answered yet.

    The albums it answers: its own turn, an edit restart of it, or a late
    item of one judged as a message of its own, anywhere in what it answers
    that a /clear did not retire and that saved its message (an item never
    saved is not in the answer). A late item admitted after a restart uses the window it was
    admitted with (``Turn.album_window``), whatever a prune did since. Else an
    album is matched by identity, never by its group alone (Telegram keeps a
    group's ID across a /clear): its window, kept by group, only while that
    album still holds the group (no newer album of it flushed since).
    """
    epoch = context.conversation_data.get("clear_epoch", 0)
    flushed = getattr(context, "bot_data", {}).get("flushed_album_turns", {})
    expiries = context.conversation_data.get("album_expiries", {})
    windows: list[dict] = []
    for item in (turn, *_lineage(turn)):
        if item.album_group is None or item.saved_epoch is None or _retired(item, epoch):
            continue
        if item.album_window is not None:
            window = item.album_window
        else:
            current = flushed.get(album_key(context, item.album_group))
            if current is not None and current is not (item.album_turn or item):
                continue
            window = expiries.get(item.album_group)
        if isinstance(window, dict) and not window.get("answered") and all(window is not other for other in windows):
            windows.append(window)
    return windows


def window_answer_started(context, window) -> bool:
    """Whether a straggler window says an answer covering its album started: a committed one.

    Its saved value, except that a window a turn marked and is still saving
    before its commit (``Turn.saving_windows``) counts as unanswered here: that
    turn has sent nothing, and may still be stopped and take its mark back. A
    late item arriving meanwhile is judged as usual (it may take that unsent
    answer over). After a restart the saved value stands.
    """
    from .images import window_answered

    if window is None or not window_answered(window):
        return False
    return not any(
        window is saving for item in context.conversation_data.get(TURNS, []) for saving in item.saving_windows
    )


def _saved(context, window) -> bool:
    """Whether ``window`` is in the topic's saved straggler windows (a pruned one is not)."""
    return any(window is kept for kept in context.conversation_data.get("album_expiries", {}).values())


async def _persist(context) -> None:
    from .storage.hooks import persist

    await persist(context)


async def _commit_saved_first(context, *, save: bool) -> bool:
    """Commit the running turn once what must outlast a restart is saved; False once it was taken over.

    An answer covering an album marks the album's straggler window answered
    (``Turn.saving_windows``) and saves it first, while the turn can still be
    cancelled, so once its effect has started a restart never lets a late item
    of the album get a second answer. ``save``: save the turn's state even
    with no album to mark (an external tool's write-ahead record). Then the
    turn is checked again and committed, with nothing awaited between that and
    the effect its caller starts next (rule 1: a /clear or a newer message that
    arrived during the save stops it here). A turn stopped during or after the
    save sent nothing: its marks are taken back, and that is saved too
    (``_take_back``). A window no longer saved (pruned since its late item was
    admitted) needs no save.
    """
    turn = getattr(context, "_turn", None)
    if turn is None or turn.committed:
        if save:
            await _persist(context)
        return True
    if turn.superseded:
        return False
    while True:
        marked = _album_windows(context, turn)
        for window in marked:
            window["answered"] = True
            turn.saving_windows.append(window)
        if not (save or any(_saved(context, window) for window in marked)):
            break
        save = False
        try:
            await _persist(context)
        except BaseException as error:
            await _take_back(context, turn, error)
            raise
        if turn.superseded:
            await _take_back(context, turn)
            return False
    return try_commit(context)


async def _take_back(context, turn: Turn, error: BaseException | None = None) -> None:
    """A turn stopped before its commit takes back the album marks it saved, and saves that (rules 5, 7).

    It sent nothing, so its albums are not answered: a fresh mention of one is
    judged as usual, after a restart too. Stopped by a cancellation (the bot
    stopping), the save still runs, shielded, and the cancellation goes on. A
    save that fails is logged and the turn ends anyway; a crash before it
    leaves the album saved as answered (the stop-time limit).
    """
    marked, turn.saving_windows = turn.saving_windows, []
    for window in marked:
        window["answered"] = False
    if isinstance(error, StoreStopped) or not any(_saved(context, window) for window in marked):
        return
    try:
        await asyncio.shield(_persist(context))
    except asyncio.CancelledError:
        if error is None:
            raise
        # Cancelled again: the shielded save goes on, and the first error is raised.
    except StoreStopped:
        pass  # The store stopped, and said so.
    except Exception as failure:
        logger.warning("Could not save that an album was not answered after all: %s", failure)


async def try_commit_durably(context) -> bool:
    """``try_commit`` right before a Telegram write, once what must outlast a restart is saved (``_commit_saved_first``)."""
    return await _commit_saved_first(context, save=False)


async def commit_durably(context) -> None:
    """Commit the running turn right before a Telegram write, or stop it (``Superseded``)."""
    if not await try_commit_durably(context):
        raise Superseded()


async def commit_before_external_effect(context) -> None:
    """Commit the running turn right before an external tool starts, or stop it (``Superseded``).

    One save holds the call's write-ahead record and the album windows its
    answer marks; then the turn is checked and committed, and its caller starts
    the tool with nothing awaited between. So the tool never starts for a turn
    a /clear or a newer message took over during that save, and once it has
    started its album counts as answered after a restart too: a late item of
    it never runs the tool again.
    """
    if not await _commit_saved_first(context, save=True):
        raise Superseded()


def album_answered_meanwhile(context, turn: Turn, epoch: int) -> bool:
    """Whether an album was answered while a turn answering it waited, its batch holding nothing else; under the lock.

    A late item judged as a message of its own (``Turn.late_album_item``; an
    edit restart of one carries it), or an edit restart of an album's own
    turn (its ``Turn.album_turn`` is the turn it restarted), checks where it
    would answer: another late item of the album, or an answer that took the
    album over, may have answered it meanwhile (it waited behind a settings
    control, the restart cap, or an answer still running). Then it is
    context, as any late item of an answered album, unless its batch holds
    more than the album's items: the album gets one answer. (An answer ahead
    of an edit restart of its album never pre-empts it: it yields to the
    restart, ``album_restart_after``, so the edit counts, rule 5.) The album is its own
    turn's (``Turn.album_turn``) or, after a restart, the window it was
    admitted with (``Turn.album_window``), answered by a committed answer
    (``window_answer_started``). Its caller then makes it context only
    (``answered_as_context``).
    """
    if not (turn.late_album_item or turn.album_turn is not None):
        return False
    if turn.album_turn is not None:
        answered = turn.album_turn.answered
    else:
        window = turn.album_window
        if window is None:
            window = context.conversation_data.get("album_expiries", {}).get(turn.album_group)
        answered = window_answer_started(context, window)
    return answered and all(item.album_group == turn.album_group for item in survivors(turn, epoch))


def answered_as_context(context, turn: Turn, epoch: int) -> None:
    """A turn made context only under the lock, its album answered meanwhile: it owes nothing, nor does its batch (rule 6).

    Its batch is the album's items, all answered by that answer. A turn that
    took it over while it waited (its sender's next message, say) inherits no
    answer from it: it leaves that turn's batch, which then decides on its
    own (``settle_takeover``), with the restart it charged given back. So its
    saved mention is no longer one (``Turn.addressed_ids``, never recorded for
    a context-only turn).
    """
    turn.addressed_ids = set()
    path = _ancestors(context, turn)
    if not path:
        return
    holder = path[-1]
    holder.replaced = [item for item in holder.replaced if item is not turn]
    for item in (holder, *reversed(path[:-1])):
        item.restarts = max(item.base_restarts, restarts_through(item.replaced, epoch))
    if not holder.replaced and not holder.owns_engagement:
        holder.engaged = None
    logger.info(
        "Message(s) %s, context only (their album was answered), left the batch of %s",
        sorted(turn.message_ids),
        sorted(holder.message_ids),
    )


def _album_of(turn: Turn):
    """Which album ``turn``'s answer is, by identity: the album's own turn, or, known only by its window (after a restart), that window."""
    if turn.album_group is None:
        return None
    if turn.album_turn is not None:
        return turn.album_turn
    if turn.album_window is not None:
        return turn.album_window
    return turn


def album_items(album) -> set[int]:
    """The items of ``album`` (``_album_of``) that saved, its own and its late items (rule 6).

    Its own turn's record while this process knows it, else the IDs persisted
    with the straggler window it is known by (after a restart; an older window
    holds none). Only what ``record_album_items`` recorded: never an item
    registered but never saved (its saving failed), whose edit is no caption
    of the album.
    """
    if isinstance(album, Turn):
        return set(album.album_item_ids)
    if isinstance(album, dict):
        return {identifier for identifier in album.get("message_ids") or () if type(identifier) is int}
    return set()


def album_answer_started(context, album) -> bool:
    """Whether an answer covering ``album`` (``_album_of``) has started, as ``album_answered_meanwhile`` checks it.

    Its own turn's mark while this process knows it, else its straggler
    window's (``window_answer_started``). Without ``context`` (``_owed``,
    under the lock, where no answer is between marking a window and
    committing: ``_commit_saved_first`` runs in the turn holding it), the
    window's saved mark.
    """
    from .images import window_answered

    if isinstance(album, Turn):
        return album.answered
    if not isinstance(album, dict):
        return False
    return window_answer_started(context, album) if context is not None else window_answered(album)


def album_mention_spent(context, turn: Turn) -> bool:
    """Whether ``turn``'s own message is an album's whose answer has started (rule 6).

    A late item of the album, its own turn, or an edit restart of either. The
    late-item rule (docs/agent.md, Albums): every item of such an album counts
    only as context, for every purpose; this is its check for the message a
    turn is about, as ``spent_ids`` is for every item.
    Its own mention or reply is a caption of that album, which that answer
    covered, so it addresses nothing (``agent.decide``), is no reason to
    combine (``take_over``: only a same-sender burst still combines it), is
    owed nothing however its message is edited, whichever turn holds it
    (``spent_ids``, wherever a takeover is settled), its caption or
    attachment makes no batch decidable (``autoreply.should_respond``), and a
    decision is never asked about it (``engagement.engagement_messages``).
    Only its own signals are void: a decision under the lock on its batch
    still counts, as any, if it was made once the album's answer had started.
    Its album's captions are context only too (``engagement.album_addresses_bot``,
    ``album_decidable``).
    """
    return turn.album_group is not None and album_answer_started(context, _album_of(turn))


def answered_albums(context, items) -> list[tuple[object, set[int]]]:
    """Each album whose answer has started that ``items`` hold an item of, with every saved item of it (rule 6).

    An album is reached through an item of it among ``items``: its own turn,
    an edit restart of it, or a late item (``_album_of``). Its items are what
    it recorded (``album_items``: its own and its late items, each once it
    saved, ``record_album_items``), never a turn's other messages: an edit
    restart of a late item for an edit of its batch's text answers that text
    too, whose mention is the text's own.
    """
    found: list[tuple[object, set[int]]] = []
    for item in items:
        album = _album_of(item)
        if album is None or any(album is known for known, _ in found) or not album_answer_started(context, album):
            continue
        found.append((album, album_items(album)))
    return found


def spent_ids(context, items) -> set[int]:
    """The late-item rule's set: the saved items of every album whose answer has started that ``items`` hold (``answered_albums``).

    Whichever turn holds one (its own, a text's that took it over, or that
    text's edit restart), its mention or reply is owed nothing (``_owed``),
    and a decision is never asked about it (``engagement._batch_labels``).
    """
    return set().union(*(identifiers for _, identifiers in answered_albums(context, items)))


def answered_in_batch(context, turn: Turn, epoch: int) -> tuple[list[int], list[int]]:
    """The items of already answered albums that ``turn``'s batch reaches, and its batch's other messages (rule 6).

    For the answer's own prompt (``prompts.answered_album_instruction``),
    under the lock and before the turn commits, so an album this answer is the
    first to cover is never among them. Whatever route led to this answer, it
    then answers only the rest: an album's request is never acted on twice.
    """
    batch = (turn, *survivors(turn, epoch))
    spent = spent_ids(context, batch)
    if not spent:
        return [], []
    held = {
        identifier
        for item in batch
        if item.ingests and item.saved_epoch is not None
        for identifier in item.message_ids - item.retired_ids
    }
    return sorted(spent), sorted(held - spent)


def _items_of(message) -> list:
    return message.album_messages if isinstance(message, AlbumMessage) else [message]


def record_album_items(context, turn: Turn, message) -> None:
    """The items of an album that ``turn`` saved (``message``) join what is known of the album (rule 6).

    An album's own turn records its items, a late item its own, one stored as
    context only included (``Turn.context_album``): in memory on the album's
    own turn (``Turn.album_item_ids``) and in its persisted straggler window
    (``album_expiries[group]["message_ids"]``), the window being the album's
    only while no newer album of the group flushed since. A late item known
    only by its window (after a restart) records there. Each item's version
    is kept with it (``album_item_digests``, the window's ``digests``).
    """
    from .chat_metadata import edit_text_and_digest

    album = turn.context_album if turn.context_album is not None else _album_of(turn)
    digests = {
        item.message_id: edit_text_and_digest(item)[1]
        for item in _items_of(message)
        if type(getattr(item, "message_id", None)) is int
    }
    if album is None or not digests:
        return
    window = album
    if isinstance(album, Turn):
        album.album_item_ids |= digests.keys()
        album.album_item_digests.update(digests)
        group = turn.album_group or album.album_group
        current = getattr(context, "bot_data", {}).get("flushed_album_turns", {}).get(album_key(context, group))
        window = context.conversation_data.get("album_expiries", {}).get(group) if current is album else None
    if isinstance(window, dict):
        window["message_ids"] = sorted(album_items(window) | digests.keys())
        for identifier, digest in digests.items():
            _keep_album_version(window, identifier, digest)


def _keep_album_version(album, message_id: int, digest: str) -> None:
    if isinstance(album, Turn):
        album.album_item_digests[message_id] = digest
    else:
        # Saved as JSON, which keeps only string keys.
        album.setdefault("digests", {})[str(message_id)] = digest


def _album_version(album, message_id: int) -> str | None:
    """The saved version of an item of ``album`` (``_album_of``), as a digest; an older window holds none."""
    if isinstance(album, Turn):
        return album.album_item_digests.get(message_id)
    digests = album.get("digests") if isinstance(album, dict) else None
    digest = digests.get(str(message_id)) if isinstance(digests, dict) else None
    return digest if isinstance(digest, str) else None


def _albums_of_group(context, group: str) -> list:
    """Every record this conversation has of an album of ``group``: turns holding an item of it, its own turn, its window."""
    albums = [
        _album_of(item)
        for turn in context.conversation_data.get(TURNS, [])
        for item in (turn, *_lineage(turn))
        if item.album_group == group
    ]
    albums.append(getattr(context, "bot_data", {}).get("flushed_album_turns", {}).get(album_key(context, group)))
    albums.append(context.conversation_data.get("album_expiries", {}).get(group))
    return albums


def saved_together(context, group: str, first: int, second: int) -> bool:
    """Both items must belong to one saved album, even if its group ID was reused."""
    return any({first, second} <= album_items(album) for album in _albums_of_group(context, group))


def saved_album_version(context, group: str, message_id: int) -> str | None:
    """The digest of the version of an album item the conversation holds, whether or not its turn has finished."""
    for album in _albums_of_group(context, group):
        if (digest := _album_version(album, message_id)) is not None:
            return digest
    return None


def update_album_version(context, group: str, message) -> None:
    """An album item was edited: its saved version is the edited one now (``saved_album_version``)."""
    from .chat_metadata import edit_text_and_digest

    for album in _albums_of_group(context, group):
        if _album_version(album, message.message_id) is not None:
            _keep_album_version(album, message.message_id, edit_text_and_digest(message)[1])


def album_restart_after(context, turn: Turn, epoch: int) -> Turn | None:
    """A later edit restart of an album that ``turn``'s answer would cover, still waiting; under the lock.

    An edit of an album's item before any reply restarted the album's unsent
    answer (or a late item's) in the edit's place. A turn ahead of that
    restart whose batch holds an item of the same album (a late item judged
    as a message of its own, waiting behind a settings control, say) would
    otherwise answer the album from history as it stood before the edit, and
    the restart would find it answered: the edit, sent before any reply,
    would never count (rule 5). The album is matched by identity
    (``_album_of``: its own turn, or after a restart the window kept),
    anywhere in the restart's batch: the restart of a text message that took
    the album over holds it too. Only a restart whose allowance permits taking
    ``turn`` over (``DEBOUNCE_MAX_RESTARTS``, counted as any takeover is):
    beyond the cap, ``turn`` answers in its own place, as any edit beyond the
    cap leaves the answer it would restart. A restart holding nothing but
    the album's items then finds the album answered and is context
    (``album_answered_meanwhile``); one that also holds other messages (a
    text that took the album over) gets its own decision on them (rule 3),
    and its answer may cover the album, as edited.
    """
    albums = [album for item in (turn, *survivors(turn, epoch)) if (album := _album_of(item)) is not None]
    if not albums:
        return None
    for item in context.conversation_data.get(TURNS, []):
        if (
            item.sequence > turn.sequence
            and not item.ingests
            and not item.command
            and item.live
            and not _retired(item, epoch)
            and any(_album_of(held) is album for held in (item, *survivors(item, epoch)) for album in albums)
        ):
            within = _folded_restarts(item, turn, epoch) <= context.settings.debounce_max_restarts
            return item if within else None
    return None


def _folded_restarts(restart: Turn, turn: Turn, epoch: int) -> int:
    """The restart count ``restart`` would have once it took ``turn`` over (``fold_into_album_restart``)."""
    return max(restart.restarts, restarts_through([*restart.replaced, turn], epoch))


def fold_into_album_restart(context, turn: Turn, restart: Turn, epoch: int) -> None:
    """``turn`` yields to a later edit restart of its album (``album_restart_after``): the restart takes it over (rules 5, 6).

    Under the lock, ``turn`` has saved its message and sends nothing: it is
    context for the restart's answer, which answers it and its batch with the
    album, as edited, as one answer. The restart answers on that takeover
    while anything in its batch is owed (``agent._run_turn``: an edit
    restart holding more than the turn it restarted). Nothing else adds to an
    edit restart's batch: a takeover is only ever an ingesting turn's.
    """
    restarts = _folded_restarts(restart, turn, epoch)
    supersede([turn])
    restart.replaced.append(turn)
    restart.restarts = restarts
    logger.info(
        "Message(s) %s yielded to the edit restart of their album: it answers both",
        sorted(turn.message_ids),
    )


def stop_if_superseded(context) -> None:
    """Stop a turn that a newer message or a /clear took over, without committing it.

    Starting a built-in tool is not a visible effect: it commits the turn right
    before its first Telegram write (``commit_durably``), so a /clear arriving
    while it still generates cancels it (rule 1).
    """
    turn = getattr(context, "_turn", None)
    if turn is not None and turn.superseded:
        raise Superseded()


def live_turns(context, before: "Turn") -> list[Turn]:
    """Uncommitted turns that arrived before ``before``: what it may take over.

    Never a command's answer, nor a context-only turn (``engaged`` False: a
    late item of an answered album): it is owed no answer and stores its
    message as context anyway, so a takeover gains nothing from it and must
    not spend a restart of the allowance on it (rule 3).
    """
    return [
        turn
        for turn in context.conversation_data.get(TURNS, [])
        if turn.sequence < before.sequence and turn.live and not turn.command and turn.engaged is not False
    ]


def batch_members(context) -> list[Turn]:
    """The earlier messages of the batch the running turn answers, oldest first.

    What it took over, directly or not, that no reset retired: a decision
    under the lock judges these with its own message, as one input (rule 3).
    An edit restart's include the turn it restarted, whose message it answers.
    """
    turn = getattr(context, "_turn", None)
    if turn is None or turn.command:
        return []
    epoch = context.conversation_data.get("clear_epoch", 0)
    return sorted(survivors(turn, epoch), key=lambda item: item.sequence)


def pending_input_ids(context) -> set[int]:
    """The messages a turn not done yet holds: its own and its batch's (what it took over that no reset retired).

    Its decision and its answer read them from history, so the history cap
    keeps their entries until it is done (``SectorContext._enforce_history_cap``).
    """
    epoch = context.conversation_data.get("clear_epoch", 0)
    identifiers: set[int] = set()
    for turn in context.conversation_data.get(TURNS, []):
        if turn.done:
            continue
        identifiers |= turn.command_input_ids - turn.retired_ids
        if turn.command:
            continue
        for item in (turn, *survivors(turn, epoch)):
            identifiers |= item.message_ids - item.retired_ids
    identifier = active_reply_target_id(context)
    if identifier is not None:
        identifiers.add(identifier)
    return identifiers


def active_reply_target_id(context) -> int | None:
    """The message ID of the live turn's replied-to media, if any.

    Restoring or refreshing that entry makes it essential input for the current
    answer, including when it is an album member matched via
    ``album_message_ids``. Compaction and trimming protect it independently of
    unrelated history between it and the current request.
    """
    current = getattr(context, "_turn", None)
    if current is None or current.done or current.superseded:
        return None
    reply = context.conversation_data.get("reply_target")
    identifier = getattr(reply, "message_id", None)
    return identifier if type(identifier) is int else None


def holds_place(context, update) -> bool:
    """Whether a delivery of this update already holds a place among the topic's turns (it is a redelivery in flight)."""
    identifier = getattr(update, "update_id", None)
    if identifier is None:
        return False
    return any(
        item.command and getattr(item.filed_update, "update_id", None) == identifier
        for item in context.conversation_data.get(TURNS, [])
    )


def register_place(update, context, *, answers: bool, changes_settings: bool = False) -> Turn:
    """Hold an update's place in line among the topic's turns, once it has passed the reset barrier.

    For an update that is not a message's turn: a content command's or button
    press's answer (``answers``), or a control, chat event, poll update,
    reaction, Delete receipt, edit or reset. Its sequence is the update's
    arrival number (``arrival_number``). Later turns, and later places, wait until it is
    stored (``wait_for_earlier``): for an answer, once it saved its input; for
    the rest, once it holds the conversation lock. It holds no message, so
    nothing takes it over or restarts it. A /clear arriving before an answer
    has sent anything cancels it (rule 1); the rest is committed from the
    start, and never cancelled. ``changes_settings``: a settings control's
    place, which no message takes over across before it applied
    (``across_pending_settings``). Synchronous: the caller leaves it in ``finally``.
    """
    data = context.conversation_data
    turns = data.setdefault(TURNS, [])
    sequence = arrival_number(update, context)
    message = getattr(update, "effective_message", None)
    turn = Turn(
        message_ids=set(),
        sender_id=_sender_id(message) if message is not None else None,
        sequence=sequence,
        committed=not answers,
        command=True,
        changes_settings=changes_settings,
        ticket=context.reset_ticket(update) if hasattr(context, "reset_ticket") else None,
        # The update it holds the place of (an answer replaces it once it saved its input).
        filed_update=update,
    )
    turns.append(turn)
    return turn


class _GatedMessage:
    """A message whose replies first claim the answering turn's first visible effect.

    A content command (``/code``, ``/emoji``, ...) sends through its message's
    ``reply_*`` shortcuts. Each claims the turn (``commit_durably``) first, so a
    /clear that cancelled it before it sent anything stops it there (rule 1).
    The typing indicator is not an answer.
    """

    def __init__(self, message, context):
        self._message, self._context = message, context

    def __getattr__(self, name):
        value = getattr(self._message, name)
        if name.startswith("reply_") and name != "reply_chat_action" and callable(value):

            async def claimed(*args, **kwargs):
                await commit_durably(self._context)
                return await value(*args, **kwargs)

            return claimed
        return value


class _GatedUpdate:
    """An update whose message is a ``_GatedMessage``; everything else is the update's."""

    def __init__(self, update, context):
        self._update = update
        message = getattr(update, "effective_message", None)
        self._message = _GatedMessage(message, context) if message is not None else None

    @property
    def message(self):
        return self._message if getattr(self._update, "message", None) is not None else None

    @property
    def effective_message(self):
        return self._message

    def __getattr__(self, name):
        return getattr(self._update, name)


def gated_update(update, context):
    """``update`` as a content command answers it: its replies claim the turn first (``_GatedMessage``)."""
    return _GatedUpdate(update, context)


async def addressed_to_bot(update, context) -> bool:
    """A reply to the bot, or an @mention while autoreply is on."""
    username = await context.get_username() if context.chat_autoreply_mode else None
    return mentions_bot(update.effective_message, context, username)


async def batch_addresses_bot(context, turn: "Turn", epoch: int) -> bool:
    """Whether an earlier message of ``turn``'s batch, as edited now, mentions or replies to the bot (rules 3, 5, 7).

    For a batch not owed an answer when it was combined: an edit may have
    added a mention to any message of it since. Judged as the latest message
    is (``addressed_to_bot``), under the autoreply mode in force now. Never by
    a message a reset retired, or an item of an answered album (``spent_ids``).
    """
    batch = [item for item in survivors(turn, epoch) if item.ingests and item.saved_epoch is not None]
    if not batch:
        return False
    username = await context.get_username() if context.chat_autoreply_mode else None
    spent = spent_ids(context, (turn, *survivors(turn, epoch)))
    return any(
        message.message_id not in spent | item.retired_ids and mentions_bot(message, context, username)
        for item in batch
        if item.filed_update is not None
        for message in _items_of(item.filed_update.effective_message)
    )


def mentions_bot(message, context, username: str | None) -> bool:
    """``addressed_to_bot`` without awaiting; ``username`` is needed while autoreply is on.

    An album is addressed by any of its items.
    """
    if isinstance(message, AlbumMessage):
        return any(mentions_bot(member, context, username) for member in message.album_messages)
    if replies_to_bot(message, context.bot.id):
        return True
    return text_mentions_bot(message.text or getattr(message, "caption", None) or "", context, username)


def replies_to_bot(message, bot_id) -> bool:
    """Whether ``message`` is a direct reply to the bot (``reply_to_message``): an external reply's origin is not."""
    reply = getattr(message, "reply_to_message", None)
    return bool(reply) and getattr(getattr(reply, "from_user", None), "id", None) == bot_id


def text_mentions_bot(text, context, username: str | None) -> bool:
    """Whether ``text`` @mentions the bot, counted only while autoreply is on (``username`` is then known)."""
    return bool(
        context.chat_autoreply_mode
        and username
        and isinstance(text, str)
        and re.search(rf"(?<!\w)@{re.escape(username)}(?!\w)", text, re.IGNORECASE)
    )


def _combines(update, targets: list[Turn], addressed: bool) -> tuple[str, list[Turn]] | None:
    """Why this message combines with unanswered turns before it, and with which: instant reasons only.

    It mentions or replies to the bot (``addressed``: a mention counts only
    while autoreply is on, as for any message): every one of them. Or its
    sender has unanswered messages among them, decided yet or not: those
    (a same-person burst always gets one answer; another member's message
    that does not address the bot keeps its own decision). The model is never
    asked here: whether the combined input is worth answering is decided
    under the lock, on the stored messages as edited and the settings then in
    force (``agent.decide``), unless something in it is owed an answer
    (``settle_takeover``); a message that combines with nothing gets its own
    decision after the answer before it (rule 3's exception).
    """
    if addressed:
        return "addressed", targets
    sender = _sender_id(update.effective_message)
    own = [turn for turn in targets if sender is not None and turn.sender_id == sender]
    return ("same sender", own) if own else None


def register(update, context, *, photos=None, restarts: int = 0, edited: bool = False, place=None) -> Turn | None:
    """Track this message's turn. Synchronous, so the caller can clean it up in ``finally``.

    Returns ``None`` for a duplicate delivery, which must never take over the
    turn it duplicates. ``place``: the edit's place in line (``register_place``)
    that an edit restart answers from. The restart takes its sequence, right
    after it, so it keeps the edit's place in arrival order however long the
    edit waited before restarting.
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
    if place is not None and place in turns:
        sequence = place.sequence
    else:
        place = None
        sequence = arrival_number(update, context)
    turn = Turn(
        message_ids=identifiers,
        sender_id=_sender_id(update.effective_message),
        sequence=sequence,
        restarts=restarts,
        base_restarts=restarts,
        ingests=not edited,
        ticket=context.reset_ticket(update) if hasattr(context, "reset_ticket") else None,
    )
    if place is not None:
        turns.insert(turns.index(place) + 1, turn)
    else:
        turns.append(turn)
    return turn


def restart_of(update, context, turn: Turn, *, restarts: int, place=None) -> Turn | None:
    """Register an edit restart of ``turn`` in the edit's ``place``: a turn that answers what ``turn`` answered.

    Used by ``chat_events.handle_edited_message``. It stores nothing: it
    takes what ``turn`` saved and decided, as it stands now, and answers it.
    """
    replacement = register(update, context, restarts=restarts, edited=True, place=place)
    if replacement is None:
        return None
    replacement.engaged, replacement.owns_engagement = turn.engaged, turn.owns_engagement
    replacement.original_ticket = turn.original_ticket or turn.ticket
    # It answers the restarted turn's message, whoever edited which message
    # of the batch: a follow-up from that sender may take it over.
    replacement.sender_id = turn.sender_id
    # The restarted turn stored its message, so its reply target is settled.
    replacement.reply_target, replacement.reply_target_owner = turn.reply_target, replacement
    # It answers everything the restarted turn did (never an album member
    # /clear retired: ingestion dropped those): an edit of another member
    # must update or restart it, not wait as a correction. Through the
    # restarted turn, its answer also covers what that turn took over,
    # where the edited message may be (rule 5).
    replacement.message_ids |= turn.message_ids
    replacement.replaced = [turn]
    # What the restarted turn saved and decided; an edit updates it. A turn
    # still waiting to save its own message passes it on when it does
    # (agent._run_turn reads it from the restarted turn).
    replacement.filed_update, replacement.saved_epoch = turn.filed_update, turn.saved_epoch
    replacement.addressed_ids = set(turn.addressed_ids)
    replacement.decided_epoch, replacement.decided_on = turn.decided_epoch, turn.decided_on
    replacement.decided_ids, replacement.decided_edits = turn.decided_ids, turn.decided_edits
    replacement.edit_counts = dict(turn.edit_counts)
    if turn.album_group is not None:
        # An album's answer (its own turn's, or a late item's): the restart's
        # answer is that album's, and marks the same album. Under the lock it
        # still checks whether another answer covered the album meanwhile, so
        # the album keeps one answer (``album_answered_meanwhile``), and an
        # answer ahead of it covering the album yields to it, so an edit
        # counts as edited (``album_restart_after``). The album's own turn is
        # the one it restarted.
        replacement.late_album_item = turn.late_album_item
        replacement.album_group, replacement.album_window = turn.album_group, turn.album_window
        replacement.album_turn = turn.album_turn or (None if turn.late_album_item else turn)
    return replacement


def _covers(holder: Turn, item: Turn) -> bool:
    """Whether ``holder``'s reason to combine reaches ``item`` (``_combines``).

    It addresses the bot (a mention takes everything unanswered before it), or
    it is the same person's message (a burst always combines).
    """
    return holder.addresses or (holder.sender_id is not None and holder.sender_id == item.sender_id)


def _before_a_reset(context, turn: Turn) -> bool:
    """Whether a reset retired, or a queued /clear will retire, any of this turn's input."""
    return bool(turn.retired_ids) or any(before_a_queued_clear(context, identifier) for identifier in turn.message_ids)


def _release_under(context, turn: Turn, above: tuple, released: list, epoch: int) -> bool:
    """Release what nothing above it still combines, in ``turn``'s takeover tree; whether anything changed.

    ``above``: the turns that took ``turn`` over, directly or not, up to the
    tree's root. A turn it took over is released if it has not saved its
    message yet (it is still waiting for the lock, or storing it) and none of
    them, nor ``turn``, still covers it (``_covers``): it then decides for
    itself, in its place, with its own handler. One already saved into the
    combined batch stays in it (the documented limit). What a released turn
    took over is then judged by its own reason alone, every level down. The
    restarts the undone combining charged are taken back along the way.
    """
    path = (*above, turn)
    kept, changed = [], False
    for item in turn.replaced:
        if not item.stored and not _before_a_reset(context, item) and not any(_covers(holder, item) for holder in path):
            unsupersede(item)
            released.append(item)
            _release_under(context, item, (), released, epoch)
            changed = True
        else:
            kept.append(item)
            changed = _release_under(context, item, path, released, epoch) or changed
    if changed:
        turn.replaced = kept
        turn.restarts = max(turn.base_restarts, restarts_through(kept, epoch))
        if not kept and not turn.owns_engagement:
            turn.engaged = None
    return changed


def _release_withdrawn(context, epoch: int) -> list[Turn]:
    """Undo what only a withdrawn mention combined, at every level, while it can be (rules 3 and 5).

    Run once an edit withdrew a mention (``Turn.addresses`` cleared). A
    message from another person that does not address the bot combines only
    by a mention or reply (``_combines``), so each turn is checked against
    every turn above it in its takeover tree, from the root that answers for
    all of it: one that none of them still covers is released. The edited
    turn may have been taken over itself (by its sender's next message, or by
    another mention, withdrawn too): what its mention brought in is released
    all the same. The documented limit: only a message not saved yet is
    released; once a taken-over message was saved into the combined batch (or
    its answer was cancelled, which only happens after it was saved), the
    combining stands and one combined answer covers it. A tree whose root a
    /clear cancelled releases nothing: all of it is before that line.

    A message of the same person sent after a released one, still waiting,
    combines with it now (a burst always combines): its takeover is tried
    again (``Turn.deferred``, ``retry_released``).
    """
    turns = context.conversation_data.get(TURNS, [])
    taken = {id(item) for turn in turns for item in turn.replaced}
    released: list[Turn] = []
    for root in turns:
        if id(root) not in taken and not (root.superseded or root.command):
            _release_under(context, root, (), released, epoch)
    for item in released:
        for later in turns:
            if (
                later.sequence > item.sequence
                and later.live
                and not later.command
                and later.sender_id is not None
                and later.sender_id == item.sender_id
            ):
                later.deferred = True
    if released:
        logger.info(
            "A withdrawn mention no longer combines message(s) %s: released to decide for themselves",
            sorted(identifier for item in released for identifier in item.message_ids),
        )
    return released


def _ancestors(context, turn: Turn) -> list[Turn]:
    """The turns that took ``turn`` over, from the root of its takeover tree down to the one that took it; empty if none did."""
    turns = context.conversation_data.get(TURNS, [])
    taken = {id(item) for other in turns for item in other.replaced}

    def path_to(node: Turn, path: list[Turn]) -> list[Turn] | None:
        for item in node.replaced:
            if item is turn:
                return [*path, node]
            if (found := path_to(item, [*path, node])) is not None:
                return found
        return None

    for root in turns:
        if id(root) not in taken and (found := path_to(root, [])) is not None:
            return found
    return []


def _take_over_for_batch(update, context, turn: Turn, epoch: int, limit: int) -> None:
    """A message already taken over now addresses the bot (an edit added a mention): it takes over what is unanswered before it, for its batch.

    A mention combines every unanswered message before it (rule 3's
    exception), whichever turn of its batch answers. Those still uncommitted
    are taken over by this turn, inside the tree whose root answers the
    batch, while that root has not stored its message nor sent anything; the
    restart cap counts the whole chain to the root. Messages between it and
    the root that it did not combine stay as they were.
    """
    path = _ancestors(context, turn)
    if not path or not path[0].live or path[0].stored:
        # Taken over by a /clear, not a message, or its batch is already answering.
        return
    if waited_too_long(update, turn):
        return
    targets = live_turns(context, turn)
    if not targets or restarts_through(targets, epoch) + len(path) > limit:
        return
    supersede(targets)
    turn.replaced.extend(targets)
    for item in (turn, *reversed(path)):
        item.restarts = max(item.base_restarts, restarts_through(item.replaced, epoch))
    logger.info(
        "Message %s, taken over, now addresses the bot: its batch took over %d unanswered turn(s); restart %d",
        sorted(turn.message_ids),
        len(targets),
        path[0].restarts,
    )


async def retry_released(context) -> None:
    """Try again, now, the takeovers a withdrawn mention left something to combine with (``_release_withdrawn``).

    Run by the edit handler once it has left its place, as ``retry_put_off``
    is by a settings control: a turn still blocked by a pending settings
    control is tried once that applied.
    """
    for item in list(context.conversation_data.get(TURNS, [])):
        if item.deferred:
            await take_over_put_off(context, item)


async def take_over(update, context, turn: Turn) -> bool:
    """Supersede older unanswered turns if this message combines with them, for an instant reason (``_combines``).

    Returns whether it did, in which case the turn answers without deciding,
    while what made it combine is still owed (``settle_takeover``). An
    album's ``update`` is the album as one message (``AlbumMessage``). It
    awaits only the bot's username (``addressed_to_bot``); all else is read
    after that, without awaiting, so nothing it reads changes under it. A turn
    already taken over records whether its message, as edited now, addresses
    the bot: what it took over may be released, or, a mention added, what is
    unanswered before it is taken over for its batch (``_take_over_for_batch``).
    """
    limit = context.settings.debounce_max_restarts
    if limit <= 0 or not (turn.replaced or live_turns(context, turn)):
        # Nothing to take over, nor a takeover of its own to undo.
        return False
    if pending_settings_before(context, turn):
        # The settings in force at its place are not known yet: tried again
        # once they are (``take_over_put_off``), on what is then unanswered.
        turn.deferred = True
        return False
    edits = edits_of(turn, turn.message_ids)
    try:
        # A late item of an answered album addresses nothing: its mention is
        # no reason to combine (``album_mention_spent``); its sender's burst is.
        addressed = not album_mention_spent(context, turn) and await addressed_to_bot(update, context)
    except Exception as error:
        logger.warning("Debounce combining check failed: %s", error)
        return False
    if edits_of(turn, turn.message_ids) != edits:
        # Edited while it awaited: the check that edit started
        # (``take_over_again``) reads the edited text.
        return False
    epoch = context.conversation_data.get("clear_epoch", 0)
    turn.addresses = addressed
    if not addressed:
        _release_withdrawn(context, epoch)
    if turn.superseded:
        # Taken over, before this check or while it awaited: its batch is
        # answered by what took it over. A mention it carries (one an edit
        # added) still takes what is unanswered before it over, for that batch.
        if addressed:
            _take_over_for_batch(update, context, turn, epoch, limit)
        return False
    if pending_settings_before(context, turn):
        turn.deferred = True
        return False
    if waited_too_long(update, turn):
        # Past the staleness cutoff it will not be answered (rule 7): it must
        # not silence an answer still owed to what it would take over.
        return False
    targets = live_turns(context, turn)
    combined = _combines(update, targets, addressed) if targets else None
    if combined is None:
        return False
    reason, targets = combined
    if restarts_through(targets, epoch) > limit:
        return False
    supersede(targets)
    turn.replaced.extend(targets)
    turn.restarts = max(turn.base_restarts, restarts_through(turn.replaced, epoch))
    logger.info(
        "Message %s superseded %d unanswered turn(s) (%s); restart %d",
        sorted(turn.message_ids),
        len(targets),
        reason,
        turn.restarts,
    )
    return True


def restarts_through(items: list[Turn], epoch: int) -> int:
    """The restart count of combining ``items``: one more than the longest chain among them.

    Counted only through input no reset has retired (rule 2), and that was
    saved (rule 5): a turn a reset retired, or one that left without saving
    its message (saving it failed), passes on no restart allowance of its
    own, only that of what it took over and the reset kept. A reset still
    queued retires nothing yet: it may not clear (rule 3).
    """
    best = 0
    for item in items:
        if not _counts_for_nothing(item, epoch):
            best = max(best, chain_restarts(item, epoch) + 1)
        elif item.ingests:
            best = max(best, restarts_through(item.replaced, epoch))
    return best


def chain_restarts(turn: Turn, epoch: int) -> int:
    """How many takeovers and edit restarts led to ``turn``: as recorded, unless a
    reset has since retired part of what led to it, or part of it never saved
    its message, which then counts for nothing."""
    if any(_counts_for_nothing(item, epoch) for item in _lineage(turn)):
        return restarts_through(turn.replaced, epoch)
    return turn.restarts


def _never_saved(turn: Turn) -> bool:
    """Whether a message's turn left without saving its message: saving it failed or was cancelled, or it was a duplicate.

    Such a message counts for nothing (rule 5): it charges no restart, and
    no answer covers it. One still waiting to save it counts. An attachment
    that fails to load leaves no message unsaved: the message is saved with a
    failure marker in its place (``agent._failed_turn_media``).
    """
    return turn.ingests and not turn.command and turn.stored and turn.saved_epoch is None


def _counts_for_nothing(turn: Turn, epoch: int) -> bool:
    return _retired(turn, epoch) or _never_saved(turn)


def _retired(turn: Turn, epoch: int) -> bool:
    # Retired once all its message IDs are: an album keeps the members that
    # arrived after the reset. An edit restart registered before the reset
    # arrived has all its IDs retired with it (SectorContext.clear_history);
    # one registered after keeps the post-reset input of the batch it answers.
    return bool(turn.retired_ids) and turn.message_ids <= turn.retired_ids


def retired(turn: Turn, context) -> bool:
    """Whether a reset retired all of this turn's input."""
    return _retired(turn, context.conversation_data.get("clear_epoch", 0))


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
    collecting after the /clear; see ``retire_lineage``). A retired edit
    restart ends the walk: it registered before the reset arrived, so all it
    restarted is before the line, though maybe not in the snapshot.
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


def _owed(turn: Turn, epoch: int, spent: set[int]) -> bool:
    """Whether this turn is owed an answer on the conversation as it is now, judged on what it saved.

    Its caller asked for an answer; its message, as edited, mentions or
    replies to the bot; or its own decision under the lock judged it on this
    history, and nothing it judged was retired, edited, or made an item of an
    answered album since. A mention or reply in ``spent`` (``spent_ids``: an
    item of an album whose answer started) is owed nothing, however an edit
    of it reads and whichever turn holds it; a decision on a batch holding it,
    made once it was so, still counts.
    """
    if turn.saved_epoch is None or _retired(turn, epoch):
        return False
    if turn.owns_engagement or turn.addressed_ids - turn.retired_ids - spent:
        return True
    # A decision that saw anything a reset then retired (any item of an album:
    # caption, reply or photo) is stale (rules 1 and 4), as is one on a
    # version of its message since edited (rule 5), or one that judged an
    # album's item as part of its batch before that album was answered by
    # another answer (rule 6: the album gets one answer).
    return (
        turn.decided_epoch == epoch
        and turn.decided_on is not None
        and not turn.decided_ids & turn.retired_ids
        and batch_edits(turn, turn.decided_ids) == turn.decided_edits
        and (turn.decided_ids & spent) <= turn.decided_spent
    )


def settle_takeover(turn: Turn, epoch: int) -> bool:
    """Whether an answer passed along to this turn still stands; under the lock.

    A takeover (once it saved its own input) or an edit restart answers
    without deciding only if it, or a turn it took over that no /clear
    retired, is still owed an answer, judged now, on what was saved as
    edited. Without a /clear or an edit that is every takeover; otherwise
    combining stops at the /clear (rules 2 and 4) and a withdrawn reason
    leaves nothing owed (rule 5). Else it decides for itself. An item of an
    answered album in it owes nothing for its own mention, nor counts for a
    decision made before that album's answer started (``spent_ids``; under the
    lock, without the context: ``album_answer_started``).
    """
    batch = (turn, *survivors(turn, epoch))
    spent = spent_ids(None, batch)
    return any(_owed(item, epoch, spent) for item in batch)


async def wait_for_earlier(context, turn: Turn, *, ahead=None) -> None:
    """Store messages in arrival order: wait until every earlier turn stored its own.

    This covers turns this one took over and turns it did not (an earlier
    message still waiting, which this one did not combine with).
    Earlier turns never wait on a later one, so this cannot deadlock.
    ``ahead``: which turns to wait for instead of every earlier one, for an
    edit that becomes part of an earlier turn's input (it waits for what is
    ahead of that turn, never for what waits behind it).
    """
    while True:
        pending = [
            item
            for item in context.conversation_data.get(TURNS, [])
            if item is not turn
            and not item.stored
            and (ahead(item) if ahead is not None else item.sequence < turn.sequence)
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
        item.superseded_event.set()
        if item.task is not None and not item.task.done():
            item.task.cancel()


def unsupersede(turn: Turn) -> None:
    """Undo a supersede: the turn answers, or is taken over, on its own again."""
    turn.superseded = False
    turn.superseded_event.clear()


def leave(context, turn: Turn) -> None:
    turn.done = True
    mark_stored(turn)
    turns = context.conversation_data.get(TURNS)
    if turns is not None and turn in turns:
        turns.remove(turn)


def turn_for_message(context, message_id: int, *, album: str | None = None, before: int | None = None) -> Turn | None:
    """The live turn answering ``message_id``, if any: its own, or one in the batch it took over.

    An edit of any message in a batch being combined restarts the answer
    (rule 5); a message a /clear retired is in no batch after it. ``album``:
    the group of the album the message is an item of, when it is one in the
    conversation now (its caller checks that history holds it, after any
    reset). An album is one message (rule 6), so an edit of any of its items
    restarts the album's unsent answer wherever it is held, though its turn
    holds another item: a late item of it judged as a message of its own,
    once the album's own turn has finished (decided against), or a batch
    holding such an item. History holds only the items of the album sent
    after the last reset, so the group names that album. An item that left
    without saving its message counts for nothing (``_never_saved``): it
    connects no edit to the batch that took it over. ``before``: the edit's
    place in line; a turn registered after it (one that took over the edited
    message's unsent answer while the edit waited, say) is never reached,
    through its batch or the album: it waits behind the edit, and reads the
    edit applied in its place. The edit's own restart, in its place, is.
    """
    epoch = context.conversation_data.get("clear_epoch", 0)
    turns = [
        turn
        for turn in context.conversation_data.get(TURNS, [])
        if turn.live and (before is None or turn.sequence <= before)
    ]
    for turn in turns:
        if message_id in turn.message_ids:
            return turn
        if any(
            message_id in item.message_ids and message_id not in item.retired_ids for item in survivors(turn, epoch)
        ):
            return turn
    if album is not None:
        for turn in turns:
            if any(
                item.album_group == album and not _retired(item, epoch) and not _never_saved(item)
                for item in (turn, *survivors(turn, epoch))
            ):
                return turn
    return None


def cancel_answers_before_clear(context) -> None:
    """A /clear arrived: cancel every answer to messages sent before it that has sent nothing yet (rule 1).

    An answer already sending finishes. An album still collecting is left to
    collect, but never ingests a photo before the /clear's line, whether its
    flush runs before the /clear or after it (``agent._run_turn``): with the
    reset barrier every photo of it is before that line (one sent after it
    starts an album of its own), and without it a photo sent after it may
    still join. Whatever took it over is before the line too, so it is
    released to answer, or be taken over, on its own again (rule 2).
    """
    turns = context.conversation_data.get(TURNS, [])
    for turn in turns:
        if turn.collecting:
            unsupersede(turn)
    supersede([turn for turn in turns if turn.live and not turn.collecting])


def saved_turns_for_message(context, message_id: int, *, owing: bool = True) -> list[Turn]:
    """Turns that saved ``message_id`` and may still be owed an answer for it.

    Registered turns and every turn in their lineage, superseded ones
    included: a turn that takes one over owes what its messages say as
    edited (``settle_takeover``). Context-only turns (``engaged`` False) owe
    nothing; ``owing=False`` includes them (every turn holding the message).
    """
    found = []
    for turn in context.conversation_data.get(TURNS, []):
        for item in (turn, *_lineage(turn)):
            if (
                item.saved_epoch is not None
                and (not owing or item.engaged is not False)
                and message_id in item.message_ids
                and all(item is not other for other in found)
            ):
                found.append(item)
    return found


def album_item_turns(context, album: str) -> list[Turn]:
    """Turns that saved items of album ``album`` (its own, or a late item's) and may still be owed an answer.

    Registered turns and every turn in their lineage, as ``saved_turns_for_message``.
    """
    found = []
    for turn in context.conversation_data.get(TURNS, []):
        for item in (turn, *_lineage(turn)):
            if (
                item.ingests
                and item.album_group == album
                and item.saved_epoch is not None
                and item.engaged is not False
                and all(item is not other for other in found)
            ):
                found.append(item)
    return found


def pending_watermarks_through(turn: Turn) -> dict:
    """The unchanged snapshots waiting to record their version on ``turn``'s batch: on it, or on a turn it took over.

    A snapshot waits on the turn it found (``chat_events._apply_bound_edit``),
    which a newer message may have taken over since.
    """
    found = {}
    for item in (turn, *_lineage(turn)):
        found.update(item.pending_watermarks)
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
