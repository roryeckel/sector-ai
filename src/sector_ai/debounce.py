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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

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
#: A topic's settings version (in memory): bumped whenever a settings control
#: (/autoreply, /system, ...) changes what a relevance decision reads.
SETTINGS_VERSION = "settings_version"
#: What a relevance decision reads besides the history: those settings. A
#: control that may change them is a settings control
#: (``history.settings_control``): no message takes over across it before it
#: applied (``Turn.changes_settings``).
DECISION_SETTINGS = ("autoreply_mode", "system_prompt")


def settings_version(context) -> int:
    return context.conversation_data.get(SETTINGS_VERSION, 0)


def topic_settings(context) -> tuple:
    """The topic's settings a decision reads, to tell whether a control changed them."""
    return tuple(context.conversation_data.get(key) for key in DECISION_SETTINGS)


def settings_changed(context) -> None:
    """A settings control changed what decisions read: every decision made before now is stale."""
    context.conversation_data[SETTINGS_VERSION] = settings_version(context) + 1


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
    #: A relevance decision (``should_respond``), its takeover's or its own
    #: under the lock: the clear_epoch of the history it read (-1 if it read
    #: both sides of a /clear), the message it judged (an album's
    #: caption-bearing item), every item it judged, and how many edits they
    #: had then. Once one of them is edited or retired by a reset it no longer
    #: counts. Engagement passed along is not a decision.
    decided_epoch: int | None = None
    decided_on: int | None = None
    decided_ids: frozenset = frozenset()
    decided_edits: int = 0
    #: The topic's settings version that decision read (``SETTINGS_VERSION``).
    decided_settings: int | None = None
    #: A takeover decision made outside the lock that declined: the clear_epoch
    #: of the history it read, the settings version, what it judged and how
    #: many edits that had. If any of that changes while something before it
    #: is still unanswered, it is decided again (``reconsider_declined``).
    declined: tuple | None = field(default=None, repr=False)
    #: Its takeover was put off, undecided: a settings control after something
    #: it would take over, and before it, had not applied yet
    #: (``across_pending_settings``). It is decided once that control applied
    #: (``reconsider_declined``), on what is then still unanswered.
    deferred: bool = False
    #: A settings control's place (``history.settings_control``): it may change
    #: what a relevance decision reads (``DECISION_SETTINGS``).
    changes_settings: bool = False
    #: Decides its takeover again, on its message as edited now, with the
    #: given context (``agent.run_agent`` sets it for a turn that may combine).
    reconsider: Callable[[object], Awaitable[None]] | None = field(default=None, repr=False)
    #: Changed edits of each of its messages (and of messages in what it took
    #: over), by message ID, before they were saved or after, until answered.
    edit_counts: dict = field(default_factory=dict, repr=False)
    #: An album collector still collecting its photos: its flush has not
    #: started. A /clear arriving meanwhile does not cancel it (without the
    #: reset barrier, photos sent after the /clear may still join it); it never
    #: ingests a photo before the /clear's line.
    collecting: bool = False
    #: Its message IDs whose input a /clear retired.
    retired_ids: set[int] = field(default_factory=set, repr=False)
    #: Its update's place at the reset barrier (``SectorContext.wait_for_resets``).
    ticket: int | None = None
    #: A place in line, not a message's turn (``register_place``): a command's
    #: or a button press's answer, or a control's, event's, edit's or reset's place. It holds no
    #: message, never takes over, is never taken over or restarted by an edit.
    command: bool = False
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


def waited_too_long(update, turn) -> bool:
    """Whether the newest message this turn answers has waited past the staleness cutoff.

    It is measured from when the message was sent (an album, judged as one
    message: its newest item); for an edit restart, from the edit that
    restarted it, the user's latest word on the batch.
    """
    message = update.effective_message
    items = message.album_messages if isinstance(message, AlbumMessage) else [message]
    moments = [getattr(item, "date", None) for item in items]
    if turn is not None and not turn.ingests and turn.latest_edit is not None:
        moments.append(getattr(turn.latest_edit.effective_message, "edit_date", None))
    moments = [moment for moment in moments if isinstance(moment, datetime)]
    return bool(moments) and datetime.now(UTC) - max(moments) > STALE_AFTER


def _sender_id(message) -> int | None:
    identifier = getattr(getattr(message, "from_user", None), "id", None)
    if type(identifier) is int:
        return identifier
    identifier = getattr(getattr(message, "sender_chat", None), "id", None)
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


def count_edit(turn: "Turn", message_id: int) -> None:
    turn.edit_counts[message_id] = turn.edit_counts.get(message_id, 0) + 1


def adopt_saved(turn: "Turn", restarted: "Turn") -> None:
    """An edit restart takes what the turn it restarted saved, and decided, as it stands now."""
    turn.saved_epoch = restarted.saved_epoch
    turn.addressed_ids = set(restarted.addressed_ids)
    turn.decided_epoch, turn.decided_on = restarted.decided_epoch, restarted.decided_on
    turn.decided_ids, turn.decided_edits = restarted.decided_ids, restarted.decided_edits
    turn.decided_settings = restarted.decided_settings
    turn.edit_counts = dict(restarted.edit_counts)


def record_decision(turn: "Turn", message, epoch: int, counts: dict | None = None, settings: int | None = None) -> None:
    """A relevance decision judged ``message`` on the history of ``epoch`` (-1: both sides of a /clear).

    ``counts`` are the turn's edit counts, and ``settings`` the topic's
    settings version, when the decision started: an edit, or a settings
    control, that ran while it did already makes it stale.
    """
    turn.decided_epoch = epoch
    turn.decided_on = getattr(message, "message_id", None)
    turn.decided_ids = judged_ids(message)
    counts = turn.edit_counts if counts is None else counts
    turn.decided_edits = sum(counts.get(identifier, 0) for identifier in turn.decided_ids)
    turn.decided_settings = settings


def declined_is_stale(context, turn: "Turn") -> bool:
    """Whether a takeover this turn declined outside the lock must be decided again.

    It is, if the conversation it read was cleared since, a settings control
    changed what it read, or what it judged was edited since (a negative
    decision on a withdrawn or added mention is as stale as a positive one),
    while there is still something unanswered before it to take over.
    """
    if turn.declined is None or turn.superseded:
        return False
    epoch, settings, identifiers, edits = turn.declined
    changed = (
        epoch != context.conversation_data.get("clear_epoch", 0)
        or settings != settings_version(context)
        or edits_of(turn, identifiers) != edits
    )
    return changed and bool(live_turns(context, turn))


def across_pending_settings(context, turn: "Turn", targets: list["Turn"]) -> bool:
    """Whether a settings control between ``targets`` and ``turn`` has not applied yet.

    A takeover across it would judge ``turn`` on settings that control is
    about to change, and cancel an answer owed to what was sent before it:
    ``turn`` waits in its place instead, and decides once the control applied
    (``Turn.deferred``). A control before every target is not crossed: what it
    would take over has not saved anything yet, and is settled under the new
    settings (``settle_takeover``).
    """
    first = min(item.sequence for item in targets)
    return any(
        item.changes_settings and not item.stored and first < item.sequence < turn.sequence
        for item in context.conversation_data.get(TURNS, [])
    )


def _deferral_over(context, turn: "Turn") -> bool:
    """Whether a takeover put off for a settings control (``Turn.deferred``) can be decided now."""
    if not turn.deferred or turn.superseded:
        return False
    targets = live_turns(context, turn)
    return bool(targets) and not across_pending_settings(context, turn, targets)


async def reconsider_declined(context, turn: "Turn") -> bool:
    """Decide a takeover again, now, if a declined decision is stale (``declined_is_stale``) or one was put off.

    Run by the turn itself before it queues on the lock, and by whatever made
    it stale while the turn waits for the lock: an edit of its message, which
    may now mention the bot while the answer before it is still unsent (that
    answer holds the lock, so the turn would only reach the lock once it was
    sent). A takeover put off for a settings control (``Turn.deferred``) is
    decided once the control applied. It clears the record synchronously
    before each decision, so only one caller decides; another finds nothing
    to decide. It decides again while what it read went stale during the
    decision (an edit that arrived meanwhile, whose handler found nothing to
    decide). Returns whether it decided.
    """
    decided = False
    while turn.reconsider is not None and (_deferral_over(context, turn) or declined_is_stale(context, turn)):
        turn.declined, turn.deferred = None, False
        await turn.reconsider(context)
        decided = True
    return decided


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
    """Uncommitted turns that arrived before ``before``: what it may take over (never a command's answer)."""
    return [
        turn
        for turn in context.conversation_data.get(TURNS, [])
        if turn.sequence < before.sequence and turn.live and not turn.command
    ]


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
    ``reply_*`` shortcuts. Each claims the turn (``commit_or_stop``) first, so a
    /clear that cancelled it before it sent anything stops it there (rule 1).
    The typing indicator is not an answer.
    """

    def __init__(self, message, context):
        self._message, self._context = message, context

    def __getattr__(self, name):
        value = getattr(self._message, name)
        if name.startswith("reply_") and name != "reply_chat_action" and callable(value):

            async def claimed(*args, **kwargs):
                commit_or_stop(self._context)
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
        ingests=not edited,
        ticket=context.reset_ticket(update) if hasattr(context, "reset_ticket") else None,
    )
    if place is not None:
        turns.insert(turns.index(place) + 1, turn)
    else:
        turns.append(turn)
    return turn


async def take_over(update, context, turn: Turn) -> bool:
    """Supersede older unanswered turns if this message is relevant.

    Returns whether it did, in which case the turn answers without deciding
    again, while what made it relevant is still owed (``settle_takeover``). An
    album's ``update`` is the album as one message (``AlbumMessage``).
    """
    limit = context.settings.debounce_max_restarts
    if turn.superseded:
        # Taken over while it waited (an album collecting its photos).
        return False
    if waited_too_long(update, turn):
        # Past the staleness cutoff it will not be answered (rule 7): it must
        # not silence an answer still owed to what it would take over.
        return False
    targets = live_turns(context, turn)
    epoch = context.conversation_data.get("clear_epoch", 0)
    if limit <= 0 or not targets:
        return False
    if across_pending_settings(context, turn, targets):
        # Not across a settings control that has not applied: decided once it
        # has, on what is then still unanswered (``reconsider_declined``).
        turn.declined, turn.deferred = None, True
        return False
    if restarts_through(targets, epoch) > limit:
        return False
    # The state it decides on, read before it awaits: what changes while it
    # decides already makes its verdict stale.
    edits = dict(turn.edit_counts)
    settings = settings_version(context)
    judged = judged_ids(update.effective_message)
    try:
        # A /clear can run while the decision waits; what counts is the
        # history it read.
        with context.history_reads() as epochs:
            reason = await _relevance(update, context, targets)
    except Exception as error:
        logger.warning("Debounce relevance check failed: %s", error)
        return False
    # History read on both sides of a /clear decides nothing.
    read = -1 if len(epochs) > 1 else next(iter(epochs), epoch)
    if reason is None:
        # Declined, on this state: decided again if it changes while something
        # before the turn is still unanswered (``reconsider_declined``).
        turn.declined = (read, settings, judged, sum(edits.get(identifier, 0) for identifier in judged))
        return False
    turn.declined = None
    if turn.superseded or waited_too_long(update, turn):
        # Taken over meanwhile, or the decision ran past the staleness cutoff.
        return False
    # Re-check: a turn may have committed while the decision ran.
    targets = live_turns(context, turn)
    if not targets:
        return False
    if across_pending_settings(context, turn, targets):
        turn.deferred = True
        return False
    supersede(targets)
    if reason == "decided":
        record_decision(turn, update.effective_message, read, counts=edits, settings=settings)
    turn.replaced.extend(targets)
    turn.restarts = max(turn.restarts, restarts_through(targets, epoch))
    logger.info(
        "Message %s superseded %d unanswered turn(s); restart %d",
        sorted(turn.message_ids),
        len(targets),
        turn.restarts,
    )
    return True


def restarts_through(items: list[Turn], epoch: int) -> int:
    """The restart count of combining ``items``: one more than the longest chain among them.

    Counted only through input no reset has retired (rule 2): a turn a reset
    retired passes on no restart allowance of its own, only that of what it
    took over and the reset kept. A reset still queued retires nothing yet: it
    may not clear (rule 3).
    """
    best = 0
    for item in items:
        if not _retired(item, epoch):
            best = max(best, chain_restarts(item, epoch) + 1)
        elif item.ingests:
            best = max(best, restarts_through(item.replaced, epoch))
    return best


def chain_restarts(turn: Turn, epoch: int) -> int:
    """How many takeovers and edit restarts led to ``turn``: as recorded, unless a
    reset has since retired part of what led to it, which then counts for nothing."""
    if any(_retired(item, epoch) for item in _lineage(turn)):
        return restarts_through(turn.replaced, epoch)
    return turn.restarts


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


def _owed(turn: Turn, epoch: int, settings: int | None = None) -> bool:
    """Whether this turn is owed an answer on the conversation as it is now, judged on what it saved.

    Its caller asked for an answer; its message, as edited, mentions or
    replies to the bot; or a relevance decision judged it on this history,
    and nothing it judged was retired or edited since, nor the settings it
    read changed (``settings``: the topic's settings version now).
    """
    if turn.saved_epoch is None or _retired(turn, epoch):
        return False
    if turn.owns_engagement or turn.addressed_ids - turn.retired_ids:
        return True
    # A decision that saw anything a reset then retired (any item of an album:
    # caption, reply or photo) is stale (rules 1 and 4), as is one made before
    # a settings control sent before this turn changed what it read.
    return (
        turn.decided_epoch == epoch
        and turn.decided_on is not None
        and not turn.decided_ids & turn.retired_ids
        and edits_of(turn, turn.decided_ids) == turn.decided_edits
        and (settings is None or turn.decided_settings in (None, settings))
    )


def settle_takeover(turn: Turn, epoch: int, settings: int | None = None) -> bool:
    """Whether an answer passed along to this turn still stands; under the lock.

    A takeover (once it saved its own input) or an edit restart answers
    without deciding only if it, or a turn it took over that no /clear
    retired, is still owed an answer, judged now, on what was saved as
    edited, under the settings in force now. Without a /clear, an edit or a
    settings change that is every takeover, as before; otherwise combining
    stops at the /clear (rules 2 and 4) and a withdrawn reason leaves nothing
    owed (rule 5). Else it decides for itself.
    """
    return any(_owed(item, epoch, settings) for item in (turn, *survivors(turn, epoch)))


async def wait_for_earlier(context, turn: Turn, *, ahead=None) -> None:
    """Store messages in arrival order: wait until every earlier turn stored its own.

    This covers turns this one took over and turns it did not (an earlier
    message still being checked, while this one was judged irrelevant to it).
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
        if item.task is not None and not item.task.done():
            item.task.cancel()


def leave(context, turn: Turn) -> None:
    turn.done = True
    mark_stored(turn)
    turns = context.conversation_data.get(TURNS)
    if turns is not None and turn in turns:
        turns.remove(turn)


def turn_for_message(context, message_id: int) -> Turn | None:
    """The live turn answering ``message_id``, if any: its own, or one in the batch it took over.

    An edit of any message in a batch being combined restarts the answer
    (rule 5); a message a /clear retired is in no batch after it.
    """
    epoch = context.conversation_data.get("clear_epoch", 0)
    for turn in context.conversation_data.get(TURNS, []):
        if not turn.live:
            continue
        if message_id in turn.message_ids:
            return turn
        if any(
            message_id in item.message_ids and message_id not in item.retired_ids for item in survivors(turn, epoch)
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
            turn.superseded = False
    supersede([turn for turn in turns if turn.live and not turn.collecting])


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
