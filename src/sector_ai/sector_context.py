import asyncio
import dataclasses
import json
import logging
import math
import re
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from time import monotonic, time
from typing import Optional
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ChatMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate
from langchain_ollama.chat_models import ChatOllama
from langchain_openai import ChatOpenAI
from telegram import Chat, Message
from telegram.constants import ChatType, MessageLimit
from telegram.error import BadRequest, NetworkError, TelegramError
from telegram.ext import Application, CallbackContext

from .arrival import (
    ARRIVAL,
    ARRIVAL_RUN,
    ARRIVALS,
    CHAT_ARRIVAL,
    HIDDEN_IN,
    SHOWN_IN,
    TOPIC_CLEARS,
    HistoryList,
    produced_before,
)
from .artifacts import ARTIFACT_SOURCE, ArtifactSource, with_reply_artifact
from .audio import audio_record, duration_text
from .chat_metadata import (
    DRAFT_TEXT_OMITTED,
    IMAGE_REFERENCE,
    actor_metadata,
    context_message,
    context_messages,
    is_message_edit,
    is_unapproved_skill_draft,
    message_metadata,
    receipt_matches,
    render_prompt_message,
    strip_internal_envelope,
    text_value,
    utc_now,
    utc_timestamp,
)
from .debounce import (
    CLEAR_LINES,
    TURNS,
    Turn,
    active_reply_target_id,
    cancel_answers_before_clear,
    pending_input_ids,
    replies_to_bot,
    retire_lineage,
    unsupersede,
)
from .debounce import message_text as debounce_message_text
from .documents import document_record, document_summary
from .engagement import whole_corrections
from .errors import UserFacingError
from .generation import GenerationRequest
from .gifs import animation_record, is_gif, record_data
from .history import history_groups, history_text, plain_history, prompt_history_text, safe_cut
from .images import (
    album_group,
    attach_images,
    attached_count,
    describe_pending_images,
    detach_images,
    has_image_blocks,
    has_visual_media,
    image_mode,
    image_signature,
    message_image_tokens,
    message_images,
    photo_records,
    remember_incoming_media,
    with_images,
)
from .logging_utils import register_secrets
from .message_text import message_refused, message_text, output_was_truncated
from .prompts import agent_system_prompt
from .settings import GenerationSurface, Settings
from .stickers import message_sticker_records, sticker_marker, sticker_record
from .usage import record_usage, trace_finish_reason

logger = logging.getLogger(__name__)

# Used when neither the settings nor the server can provide a context window.
DEFAULT_CONTEXT_LENGTH = 8192
#: Button metadata is untrusted and bounded before it enters history.
MAX_BUTTON_PROMPT_CHARS = 500
MAX_BUTTON_REPLY_CHARS = 1200

# Placeholders awaiting cleanup. Old ones are dropped rather than retried forever.
MAX_ABANDONED_PLACEHOLDERS = 16

# Reaction updates carry no forum-topic ID; this bounded chat-wide map remembers
# which conversation saw a message so the event lands in the right topic.
MAX_MESSAGE_ROUTES = 2048
MAX_COMPACTION_SPLITS = 3
# Full artifact sources are not in normal prompts, so token pressure cannot
# bound their memory use.
MAX_RETAINED_ARTIFACT_CHARS = 1_000_000
# Telegram retains pending updates for at most a day. After a silent
# interval that long the transcript alone cannot establish continuity.
IMAGE_HISTORY_IDLE_LIMIT = 24 * 60 * 60


#: Per label field, the update that last set it: ``{field: {"at", "sequence"}}``.
CHAT_LABELS_SEEN = "chat_labels_seen"
#: The chat labels the snapshot shows, each ordered on its own.
LABEL_FIELDS = ("title", "type", "username")
#: Updates without a message that carry a chat and the time Telegram saw it.
_DATED_EVENTS = ("message_reaction", "message_reaction_count", "my_chat_member", "chat_member", "chat_join_request")
_EDITS = ("edited_message", "edited_channel_post", "edited_business_message")


def _event_time(update) -> str | None:
    """Telegram's time (seconds) for the event an update reports, or None if it carries none of its own.

    A callback query's message is the keyboard's, sent before the tap; poll
    answers and poll results have no date; an edit without ``edit_date`` has
    only its original send time.
    """
    if getattr(update, "callback_query", None) is not None:
        return None
    message = getattr(update, "effective_message", None)
    if message is not None:
        if any(getattr(update, kind, None) is message for kind in _EDITS):
            return utc_timestamp(getattr(message, "edit_date", None))
        return utc_timestamp(getattr(message, "date", None))
    events = (getattr(update, name, None) for name in _DATED_EVENTS)
    return utc_timestamp(getattr(next((event for event in events if event is not None), None), "date", None))


@dataclasses.dataclass
class PendingMessage:
    update: object
    topic: int
    turn: Turn | None
    ready: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    accepted_epoch: int | None = None
    discarded: bool = False
    edit_version: dict | None = None
    on_reset_finished: Callable[[object], None] | None = None
    #: The update's place at the reset barrier (``SectorContext.wait_for_resets``).
    ticket: int | None = None
    #: A settings or report control's own update (/system, /autoreply, /usage,
    #: ...) or a reset's: a reset forgets what adds to the conversation, never
    #: such a control, so no reset's snapshot includes it.
    command: bool = False


class ResetSnapshot(list):
    """A reset's arrival boundary: (pending input, update keys, edit receipt) for each
    input pending then, ``arrival``, the last arrival number before it (every
    turn with a sequence up to it is before its line), ``ticket``, the reset's
    own arrival number, ``reset``, its key at the reset barrier, and
    ``forgotten``, the updates still waiting at the barrier that a /clear
    forgot at arrival (``BarrierWaiter.forgotten``)."""

    arrival: int = 0
    ticket: int | None = None
    reset: object = None
    forgotten: tuple = ()


#: conversation_data key of the topic's ``ResetBarrier`` (never persisted).
RESET_BARRIER = "reset_barrier"
#: chat_data key: message ID → the topic of a new message waiting at a reset barrier.
MESSAGES_AT_RESET_BARRIER = "messages_at_reset_barrier"


@dataclasses.dataclass(eq=False)
class BarrierWaiter:
    """An update holding its place at a reset barrier."""

    update: object
    #: Its edit receipt, if it is an edit: kept if a reset forgets it.
    edit_version: dict | None = None
    #: It only queues on the conversation lock (a control, a chat event, a
    #: poll vote, a reaction, a Delete receipt, a content command): it waits
    #: here only behind the updates waiting before it, not for a reset. It
    #: waits for that reset in its place in line (the reset holds one too).
    queues_on_lock: bool = False
    #: It would be answered (a message, a photo, an edit, a content command,
    #: a button press): a /clear arriving while it waits here cancels that
    #: answer at once, as for an answer already registered (rule 1).
    answers: bool = False
    #: A /clear that arrived after it forgot it: its handler stops as it passes.
    forgotten: bool = False
    #: Its handler waits here now. One that took its place first and is still
    #: doing its own work (a Telegram acknowledgement) holds everyone behind it.
    ready: bool = False
    #: Set when it may go on.
    go: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    #: Set once it has gone on (registration follows without awaiting).
    passed: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)


@dataclasses.dataclass
class ResetBarrier:
    """A topic's reset barrier: updates arriving while a reset is queued wait for it.

    Resets and updates take tickets, their arrival numbers, from the chat's
    one counter (``SectorContext.next_arrival``). An update that registers
    input waits here for every reset with an earlier ticket; one that only
    queues on the conversation lock waits only behind the updates already
    waiting here, and for a reset in its place in line. ``release`` lets
    every update nothing is ahead of go, in one synchronous step in ticket
    order, and each goes on only after the one before it, so they resume in
    arrival order. A reset waits for every update with an earlier ticket
    still waiting here before it runs; a /clear forgets, at its arrival, those
    that would be answered (``BarrierWaiter.forgotten``).
    """

    #: Resets that arrived and have not finished: their ticket, by reset.
    resets: dict = dataclasses.field(default_factory=dict)
    #: Updates waiting here, by ticket in arrival order (``BarrierWaiter``).
    waiting: dict = dataclasses.field(default_factory=dict)
    #: The ticket of the latest reset that cleared history.
    cleared: int = 0

    def release(self) -> None:
        """Let every waiting update that nothing is ahead of go, in arrival order."""
        lowest = min(self.resets.values(), default=None)
        for ticket, waiter in self.waiting.items():
            if not waiter.ready:
                break  # Still doing its own work: everyone behind it keeps waiting.
            if not waiter.queues_on_lock and lowest is not None and lowest < ticket:
                break  # This one, and every later one, still waits for that reset.
            waiter.go.set()


class _SummaryOutputLimit(RuntimeError):
    """The model did not finish a compaction chunk."""


def _positive_int(value: object) -> Optional[int]:
    """Return ``value`` as a positive int, or None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value > 0 else None
    if isinstance(value, str):
        try:
            return _positive_int(int(value.strip()))
        except ValueError:
            return None
    return None


_VOLATILE_TIME = re.compile(r'"current_time_utc":"[^"]*"')


#: Placeholders a stored system prompt may use; everything else is literal.
PROMPT_PLACEHOLDERS = ("USERNAME", "MAX_LEN")


def _escape_prompt_braces(template: str) -> str:
    """Escape every brace in a stored prompt except the known placeholders."""
    escaped = template.replace("{", "{{").replace("}", "}}")
    for field in PROMPT_PLACEHOLDERS:
        escaped = escaped.replace("{{" + field + "}}", "{" + field + "}")
    return escaped


def _character_tokens(character: str, *, dense: bool = False) -> float:
    """A cautious per-character token cost, by script.

    ASCII prose runs near four characters per token. Alphabetic scripts such as
    Cyrillic, Greek, Arabic or accented Latin stay at or below one token per
    character on current tokenizers; CJK and Hangul at about one to one and a
    half; emoji and other characters outside the Basic Multilingual Plane can
    take several. Every weight sits above typical rates, so an estimate errs
    high, but not by the fourfold that would fail ordinary non-English chats.
    """
    code = ord(character)
    if dense:
        # Reserve one token per UTF-8 code unit for optional source. Common
        # tokenizers can fall back to individual bytes, including for CJK.
        return 1 if code < 0x80 else 2 if code < 0x800 else 3 if code < 0x10000 else 4
    if code < 128:
        return 0.25
    if code > 0xFFFF or 0x2600 <= code <= 0x27BF:
        return 3.0
    if 0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF:
        return 1.5
    if 0x0370 <= code <= 0x03FF:
        # Greek: uppercase runs are split by byte-fallback tokenizers.
        return 2.0
    if (
        0x00C0 <= code <= 0x024F  # Latin extended
        or 0x0400 <= code <= 0x04FF  # Cyrillic
        or 0x0600 <= code <= 0x06FF  # Arabic
        or 0x0750 <= code <= 0x077F  # Arabic supplement
        or 0x08A0 <= code <= 0x08FF  # Arabic extended
    ):
        return 1.25
    if 0x0590 <= code <= 0x05FF:
        # Hebrew with vowel points is tokenized poorly.
        return 1.75
    # Everything else (Indic, Thai, Lao, Myanmar, Khmer, rare scripts, symbols)
    # is byte-fallback territory for several tokenizers: two to three tokens
    # per character. Overestimating here only costs an exact count.
    return 2.5


def _estimate_text_tokens(text: str, *, dense: bool = False) -> int:
    """A cautious character-based bound; see ``_character_tokens``.

    Overestimating only costs an exact count; underestimating would let an
    oversized prompt through.
    """
    if not text:
        return 0
    return max(1, math.ceil(sum(_character_tokens(character, dense=dense) for character in text)))


def album_slot(member, settings) -> str:
    """Which list of an album's entry holds this item's record (``album_media``).

    ``images`` for a photo, a GIF (one sent as a file included) or a video's
    placeholder slot; else ``audio`` or ``documents``. The same order as the
    loader's (``agent._load_turn_media``) and the entry's own derivation.
    """
    if photo_records([member], settings) or animation_record(member):
        return "images"
    if audio_record(member):
        return "audio"
    if document_record(member):
        return "documents"
    return "images"


def _holds_input(entry, identifiers: set[int]) -> bool:
    """Whether a history entry is the stored message of one of ``identifiers`` (an album: any of its items)."""
    if getattr(entry, "type", None) != "human":
        return False
    kwargs = entry.additional_kwargs
    telegram = kwargs.get("telegram") or {}
    if telegram.get("kind") == "chat_event":
        return False
    return telegram.get("message_id") in identifiers or bool(set(kwargs.get("album_message_ids") or ()) & identifiers)


def _retained_source_chars(messages) -> int:
    return sum(
        len(artifact.source)
        for message in messages
        if isinstance(artifact := message.additional_kwargs.get(ARTIFACT_SOURCE), ArtifactSource)
    )


def _split_text(text: str, limit: int) -> list[str]:
    """Split text into pieces that each estimate at or below ``limit`` tokens."""
    pieces = []
    start = 0
    tokens = 0.0
    for index, character in enumerate(text):
        cost = _character_tokens(character)
        if tokens + cost > limit and index > start:
            pieces.append(text[start:index])
            start = index
            tokens = 0.0
        tokens += cost
    if start < len(text):
        pieces.append(text[start:])
    return pieces or [""]


class SectorContext(CallbackContext):
    def __init__(self, application: Application, chat_id: Optional[int] = None, user_id: Optional[int] = None):
        super().__init__(application=application, chat_id=chat_id, user_id=user_id)
        self._username = None
        self._message_thread_id = 0
        self._request_model = None
        self._request_model_name = None
        self._context_time = None
        # The debounced turn this context is running, if any.
        self._turn = None
        # Each update's ticket at the reset barrier, by id: (update, ticket).
        self._reset_tickets = {}
        self._image_observed_at = None

    @staticmethod
    def update_topic(update) -> int:
        return SectorContext._message_topic(update.effective_message)

    @staticmethod
    def _message_topic(message) -> int:
        # Replies in ordinary supergroups carry a thread ID too, naming the
        # reply chain. Only a forum (or private-chat) topic is a conversation.
        thread = getattr(message, "message_thread_id", None)
        return thread if type(thread) is int and getattr(message, "is_topic_message", False) is True else 0

    def in_conversation(self, message) -> bool:
        """Check a quoted message before importing its media into this topic."""
        return (
            getattr(message, "chat_id", self._chat_id) == self._chat_id
            and self._message_topic(message) == self._message_thread_id
        )

    def bind_update(self, update) -> None:
        self.bind_topic(self.update_topic(update))
        self._observe_chat_labels(update)

    def _observe_chat_labels(self, update) -> None:
        # Each label is ordered by Telegram's time for the event of the update
        # that carried it, then its update ID (time first, as for edit
        # receipts: Telegram restarts update IDs at a random value after a week
        # without updates). An update handled after a newer one, because it
        # waited for a lock or was redelivered after a restart, cannot bring
        # back a label the newer one replaced; a rename is just another update
        # in this order. Only the fields an update carries take part, so one
        # without a username cannot hold back a newer username from another.
        # An update without a time of its own (a tap, a poll answer or result,
        # an undated edit) sets nothing: when it is handled says nothing about
        # when the chat looked like that. The next dated update refreshes them.
        at = _event_time(update)
        if at is None:
            return
        message = getattr(update, "effective_message", None)
        chat = getattr(update, "effective_chat", None) or getattr(message, "chat", None)
        carried = self._carried_labels(chat, message)
        if not carried:
            return
        sequence = getattr(update, "update_id", None)
        sequence = sequence if type(sequence) is int else -1
        markers = self._label_markers()
        metadata = self.chat_data.setdefault("chat_metadata", {})
        identifier = getattr(chat, "id", None)
        if type(identifier) is int:
            metadata["id"] = identifier
        for field, value in carried.items():
            marker = markers.get(field)
            if marker is not None and (at, sequence) < (marker["at"], marker["sequence"]):
                continue
            markers[field] = {"at": at, "sequence": sequence}
            if value is None:
                metadata.pop(field, None)
            else:
                metadata[field] = value

    def _carried_labels(self, chat, message) -> dict:
        """The label fields an update carries; None means it shows the field is gone."""
        carried = {field: value for field in LABEL_FIELDS if (value := text_value(getattr(chat, field, None)))}
        # Telegram sends this chat's whole Chat in an update: no username there
        # means it has none now. Other objects carry only what they have.
        if isinstance(chat, Chat) and chat.id == self._chat_id and "username" not in carried:
            carried["username"] = None
        new_title = text_value(getattr(message, "new_chat_title", None))
        if new_title:
            carried["title"] = new_title
        return carried

    def _label_markers(self) -> dict:
        markers = self.chat_data.get(CHAT_LABELS_SEEN)
        if not isinstance(markers, dict):
            markers = {}
        elif "at" in markers:
            # One marker for the whole chat, as first stored: it ordered every field.
            seen = {"at": markers.get("at", ""), "sequence": markers.get("sequence", -1)}
            markers = {field: dict(seen) for field in LABEL_FIELDS}
        self.chat_data[CHAT_LABELS_SEEN] = markers
        return markers

    def observe_update(self, update) -> None:
        """Publish observed metadata only after a handler accepts this update."""
        self._observe_chat_labels(update)
        message = getattr(update, "effective_message", None)
        reply = getattr(message, "reply_to_message", None)
        if self.settings.image_edit_enabled and reply is not None and self.in_conversation(reply):
            # A reply can be our first evidence that Telegram protected or
            # replaced an image. The vision cache may still hold the old file.
            if getattr(reply, "has_protected_content", None) is True:
                self.retire_image_history_through(reply.message_id)
            elif (edited := utc_timestamp(getattr(reply, "edit_date", None))) and has_visual_media(reply):
                receipt = self.conversation_data.get("message_edits", {}).get(reply.message_id)
                if not receipt or (edited >= receipt["at"] and not receipt_matches(receipt, reply)):
                    self.retire_image_history_through(reply.message_id)
        if not is_message_edit(update):
            # An edit of a message sent before /clear must not recreate a route
            # that /clear removed. An applied correction remains findable in
            # history; an unstored, textless edit changes nothing.
            self.remember_message_route(getattr(getattr(update, "effective_message", None), "message_id", None))

    def _reset_barrier(self) -> ResetBarrier:
        barrier = self.conversation_data.get(RESET_BARRIER)
        if barrier is None:
            barrier = self.conversation_data[RESET_BARRIER] = ResetBarrier()
        return barrier

    def next_arrival(self) -> int:
        """A new arrival number from the chat's counter (one counter for all its topics)."""
        number = self.chat_data.get(ARRIVALS, 0) + 1
        self.chat_data[ARRIVALS] = number
        return number

    def _take_arrival(self, update) -> int:
        """``update``'s arrival number, now: also the number of everything this task writes for it."""
        ticket = self.next_arrival()
        self._reset_tickets[id(update)] = (update, ticket)
        ARRIVAL.set(ticket)
        if self.settings.image_edit_enabled:
            # Never extend the observation window by time spent in the update
            # queue, waiting for a lock, or finishing a job during shutdown.
            date = getattr(getattr(update, "effective_message", None), "date", None)
            self._image_observed_at = min(time(), date.timestamp()) if isinstance(date, datetime) else time()
        return ticket

    def take_place(self, update, *, edit_version=None, queues_on_lock=False, answers=False) -> bool:
        """Take ``update``'s place in line at the topic's reset barrier now, without waiting.

        Its ticket, its arrival number, fixes its place in arrival order: the
        sequence of the turn or place it registers, and the number of what it
        writes to history (``arrival.ARRIVAL``). Returns True when nothing is
        ahead of it (no reset it must wait for, no update waiting before it):
        it has passed, and may register at once. Otherwise it holds an entry
        in ``waiting`` that keeps everything behind it waiting until its
        handler calls ``wait_for_resets`` (or ``abandon_place``): a handler that
        must first do its own work (acknowledge a button press) takes its place
        before it, and keeps it. Once per update; the arguments are those of
        ``wait_for_resets``.
        """
        barrier = self._reset_barrier()
        ticket = self.reset_ticket(update)
        if ticket is not None:
            return ticket not in barrier.waiting
        ticket = self._take_arrival(update)
        ahead = bool(barrier.waiting) or (
            not queues_on_lock and any(reset_ticket < ticket for reset_ticket in barrier.resets.values())
        )
        if not ahead:
            return True  # No suspension follows, so nothing can overtake it.
        barrier.waiting[ticket] = BarrierWaiter(update, edit_version, queues_on_lock, answers)
        # A reaction to a new message waiting here finds its topic here
        # (chat-wide, as reactions name no topic; see message_at_reset_barrier).
        message_id = getattr(getattr(update, "message", None), "message_id", None)
        if type(message_id) is int:
            self.chat_data.setdefault(MESSAGES_AT_RESET_BARRIER, {})[message_id] = self._message_thread_id
        return False

    async def wait_for_resets(self, update, *, edit_version=None, queues_on_lock=False, answers=False) -> bool:
        """The reset barrier: wait until every reset that arrived in this topic before ``update`` has finished.

        Called by a handler once the update is bound to its topic and before it
        registers anything for it (a pending route, a turn, an album slot, a
        queued edit, a place among the turns), so the update is handled as if
        it had arrived just after those resets: succeeded, failed or cancelled.
        Waiters pass in arrival order, each after the one before it. Takes the
        update's place first, unless ``take_place`` already did. Never called
        by a reset, or by anything that holds the conversation lock or has
        already registered, so it cannot deadlock: what it waits for (a reset,
        or an update waiting before it) waits only for the lock, for updates
        with a lower ticket, or for its own Telegram call.

        ``queues_on_lock``: the handler only queues on the conversation lock (a
        control, a content command, a chat event, a poll vote, a reaction, a
        Delete receipt). It waits here only behind the updates already waiting,
        to keep its place after them, and for a reset before it in its place in
        line (``debounce.wait_for_earlier``): that reset holds a place too.

        Returns False when a /clear that arrived after ``update`` forgot it,
        which happens only to an update that would be answered (``answers``) and
        was still waiting here when that /clear arrived: that /clear cancels
        its answer at its arrival, as for one already registered (rule 1), and
        the handler stops. ``edit_version`` is an edit's receipt, kept then.
        """
        if self.take_place(update, edit_version=edit_version, queues_on_lock=queues_on_lock, answers=answers):
            return True
        barrier = self._reset_barrier()
        ticket = self.reset_ticket(update)
        waiter = barrier.waiting[ticket]
        waiter.ready = True
        barrier.release()
        try:
            await waiter.go.wait()
            # Let go with every update before it: go on only once the one just
            # before it has (it waits for its own predecessor the same way).
            ahead = [item for key, item in barrier.waiting.items() if key < ticket]
            if ahead:
                await ahead[-1].passed.wait()
        finally:
            self._leave_barrier(barrier, ticket, waiter)
        return not waiter.forgotten

    def abandon_place(self, update) -> None:
        """Give up a place ``take_place`` took, for an update whose handler stops before waiting."""
        barrier = self.conversation_data.get(RESET_BARRIER)
        ticket = self.reset_ticket(update)
        if barrier is not None and ticket in barrier.waiting:
            self._leave_barrier(barrier, ticket, barrier.waiting[ticket])

    def _leave_barrier(self, barrier, ticket, waiter) -> None:
        # Registration follows without awaiting, before the next waiter (or a
        # reaction to this message) resumes.
        del barrier.waiting[ticket]
        message_id = getattr(getattr(waiter.update, "message", None), "message_id", None)
        arriving = self.chat_data.get(MESSAGES_AT_RESET_BARRIER, {})
        if type(message_id) is int and not any(
            getattr(getattr(item.update, "message", None), "message_id", None) == message_id
            for item in barrier.waiting.values()
        ):
            arriving.pop(message_id, None)
        waiter.go.set()
        waiter.passed.set()
        # One that left while it held others up (cancelled, or abandoned) must not strand them.
        barrier.release()

    def finish_reset(self, inputs) -> None:
        """Open the barrier ``inputs``' reset closed, once it has run, however it ended.

        A reset's control calls it while still holding the conversation lock,
        so what waited for the reset resumes ahead of whatever queued for the
        lock behind it, as if sent just after the reset. Its arrival context
        manager calls it again on exit (a reset cancelled before it ran).
        """
        barrier = self.conversation_data.get(RESET_BARRIER)
        if barrier is not None and barrier.resets.pop(getattr(inputs, "reset", None), None) is not None:
            barrier.release()

    async def wait_in_reset_place(self, place, *, cancelled) -> None:
        """A reset's wait in its place in line (``place``): everything that arrived before it is handled first.

        It waits until no update with a lower ticket is still at this topic's
        barrier (a /clear forgot those that would be answered: they stop as
        they pass; the rest register as they pass), then until every turn and
        place with a lower sequence is stored, except those ``cancelled`` says
        this reset cancelled at its arrival: their input is before its line,
        and it retires them. Those it waits for wait only for lower ticket
        numbers, for the lock, or for their own Telegram call, never for this
        reset (it holds nothing yet), so no cycle forms. Each wait is on an
        event its holder sets on every exit path (``passed``, ``stored_event``),
        or, for a turn, on its being superseded meanwhile (``superseded_event``:
        a turn taken over after the reset arrived is waited for no longer,
        whatever turn it waits on first).
        """
        barrier = self._reset_barrier()
        while True:
            earlier = [waiter for ticket, waiter in barrier.waiting.items() if ticket < place.sequence]
            if earlier:
                await earlier[0].passed.wait()
                continue
            pending = [
                turn
                for turn in self.conversation_data.get(TURNS, ())
                if turn is not place and turn.sequence < place.sequence and not turn.stored and not cancelled(turn)
            ]
            if not pending:
                return
            waits = [
                asyncio.ensure_future(event.wait()) for event in (pending[0].stored_event, pending[0].superseded_event)
            ]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for wait in waits:
                    wait.cancel()

    def message_at_reset_barrier(self, message_id) -> int | None:
        """The topic of a new message waiting at a reset barrier, if one is waiting."""
        return self.chat_data.get(MESSAGES_AT_RESET_BARRIER, {}).get(message_id)

    def reset_ticket(self, update) -> int | None:
        """``update``'s place at the reset barrier, once it has reached it."""
        entry = self._reset_tickets.get(id(update))
        return entry[1] if entry is not None and entry[0] is update else None

    @contextmanager
    def pending_message_routes(self, updates, *, turn=None, command=False):
        """Let reactions wait for queued messages without checkpointing unaccepted routes.

        ``command``: a settings or report control's own update, which no reset forgets.
        """
        pending = self.chat_data.setdefault("pending_message_routes", {})
        claimed = []
        try:
            for update in updates:
                message_id = getattr(update.effective_message, "message_id", None)
                if type(message_id) is int and message_id not in pending and not self.is_processed(update):
                    pending[message_id] = PendingMessage(
                        update, self._message_thread_id, turn, ticket=self.reset_ticket(update), command=command
                    )
                    claimed.append(message_id)
            yield
        finally:
            for message_id in claimed:
                pending.pop(message_id).ready.set()

    def _clear_inputs(self, ticket=None):
        """Freeze the edit receipts each pending input owns at the reset's arrival.

        The snapshot also keeps the arrival point (``arrival``: the last
        arrival number before the reset's own ``ticket``, or the last one
        given out, for a clear without one), so an edit restart can be placed
        on either side of the reset's line.
        """
        messages = [
            item
            for item in self.chat_data.get("pending_message_routes", {}).values()
            if item.topic == self._message_thread_id and not item.command
        ]
        inputs = ResetSnapshot()
        inputs.arrival = ticket - 1 if ticket is not None else self.chat_data.get(ARRIVALS, 0)
        for pending in messages + self.conversation_data.get("waiting_edits", []):
            inputs.append(self._reset_input(pending))
        return inputs

    def _reset_input(self, pending):
        """A pending input's entry in a reset's snapshot: it, its update keys, and its edit receipt."""
        keys = [self._update_key(pending.update)]
        version = pending.edit_version
        if pending.turn is not None:
            message_id = pending.update.effective_message.message_id
            keys.extend(
                self._update_key(edit)
                for edit in pending.turn.edit_updates
                if edit.effective_message.message_id == message_id
            )
            if not pending.turn.stored:
                version = pending.turn.edit_versions.get(message_id)
        return pending, keys, version

    @contextmanager
    def pending_history_reset(self, update=None, *, cancels_answers=False):
        """Register a queued reset's arrival boundary: the inputs pending now are before its line.

        ``cancels_answers`` (/clear) also cancels, at arrival, every answer to
        those inputs that has sent nothing yet (rule 1), unless ``update`` is a
        redelivery, which will not clear: answers already registered
        (``cancel_answers_before_clear``), and updates still waiting at the
        barrier that would be answered, which it forgets (``forgotten``). A
        reset that may not clear (/characterize) leaves them running, and they
        answer before it runs. Every reset takes its arrival number first,
        closes the topic's reset barrier until it finishes, however it
        finishes, and then runs in its place in line (``wait_in_reset_place``).
        """
        if update is not None:
            ticket = self.reset_ticket(update)
            if ticket is None:
                ticket = self._take_arrival(update)
        else:
            ticket = self.next_arrival()
            ARRIVAL.set(ticket)
        inputs = self._clear_inputs(ticket)
        # A cancelled collector can be redelivered while the reset is queued.
        # The arrival boundary belongs to its message ID, not its live Turn.
        identifiers = {pending.update.effective_message.message_id for pending, _, _ in inputs}
        resets = self.conversation_data.setdefault("pending_history_resets", {})
        reset = object()
        resets[reset] = identifiers
        key = self._update_key(update) if update is not None else None
        claims = self.conversation_data.setdefault("pending_reset_updates", {})
        duplicate = key is not None and (self.is_processed(update) or key in claims.values())
        lines = self.conversation_data.setdefault(CLEAR_LINES, {})
        barrier = self._reset_barrier()
        if not duplicate:
            if key is not None:
                claims[reset] = key
            if cancels_answers:
                lines[reset] = (identifiers, inputs.arrival)
                cancel_answers_before_clear(self)
                # Those still waiting at the barrier too: nothing of theirs is
                # registered yet, so they stop as they pass, and this reset
                # retires them once it clears.
                inputs.forgotten = [
                    waiter
                    for waiting_ticket, waiter in barrier.waiting.items()
                    if waiting_ticket < ticket and waiter.answers and not waiter.forgotten
                ]
                for waiter in inputs.forgotten:
                    waiter.forgotten = True
        # Closed in the same synchronous step as the snapshot above, and
        # reopened once the reset has run (finish_reset), or in the finally
        # below however the reset ends.
        inputs.ticket, inputs.reset = ticket, reset
        barrier.resets[reset] = inputs.ticket
        try:
            yield inputs
        finally:
            try:
                del resets[reset]
                lines.pop(reset, None)
                claims.pop(reset, None)
                # Synchronous even on cancellation: a flush already in the lock
                # queue must see the returned edits before it chooses its caption.
                for edit in self.conversation_data.get("waiting_edits", ()):
                    if edit.on_reset_finished is not None:
                        edit.on_reset_finished(reset)
            finally:
                self.finish_reset(inputs)

    def pending_resets_for(self, message_id: int) -> set:
        return {
            reset
            for reset, identifiers in self.conversation_data.get("pending_history_resets", {}).items()
            if message_id in identifiers
        }

    @contextmanager
    def waiting_edit(self, update, version):
        """Include an edit waiting outside the lock in a subsequent /clear's arrival snapshot."""
        waiting = self.conversation_data.setdefault("waiting_edits", [])
        pending = PendingMessage(
            update, self._message_thread_id, None, edit_version=version, ticket=self.reset_ticket(update)
        )
        waiting.append(pending)
        try:
            yield pending
        finally:
            pending.on_reset_finished = None
            waiting.remove(pending)

    def remember_message_route(self, message_id) -> None:
        """Remember which conversation saw a message, for reaction updates.

        Reaction updates name a chat and message but no forum topic. The route
        is recorded when a message is first seen, stored or sent.
        """
        if type(message_id) is not int:
            return
        if not (self.settings.observe_reactions or self.settings.observe_reaction_counts):
            return
        self._store_message_route(message_id, self._message_thread_id)
        pending = self.chat_data.get("pending_message_routes", {}).get(message_id)
        if pending is not None:
            pending.accepted_epoch = self.conversation_data.get("clear_epoch", 0)
            pending.ready.set()

    def _store_message_route(self, message_id: int, thread_id: int) -> None:
        routes = self.chat_data.setdefault("message_routes", {})
        routes.pop(message_id, None)
        routes[message_id] = thread_id
        if len(routes) > MAX_MESSAGE_ROUTES:
            routes.pop(next(iter(routes)))

    def message_route(self, message_id) -> int | None:
        """The thread that saw ``message_id``, or None when it was never routed."""
        if type(message_id) is not int:
            return None
        routes = self.chat_data.get("message_routes")
        if isinstance(routes, dict) and message_id in routes:
            thread_id = routes.pop(message_id)
            routes[message_id] = thread_id
            return thread_id
        # A bounded route map can evict a message that is still in a topic's
        # retained history. Message IDs are unique per chat, so an exact scan
        # recovers the topic without guessing.
        return self._route_from_history(message_id)

    def _route_from_history(self, message_id: int) -> int | None:
        topics = self.chat_data.get("topics")
        candidates = [(0, self.chat_data)]
        if isinstance(topics, dict):
            candidates.extend(
                (thread_id, data)
                for thread_id, data in topics.items()
                if type(thread_id) is int and isinstance(data, dict)
            )
        for thread_id, data in candidates:
            for item in data.get("message_history") or []:
                metadata = item.additional_kwargs.get("telegram") or {}
                if metadata.get("message_id") == message_id:
                    self._store_message_route(message_id, thread_id)
                    return thread_id
                if message_id in (item.additional_kwargs.get("album_message_ids") or []):
                    self._store_message_route(message_id, thread_id)
                    return thread_id
        return None

    def bind_topic(self, thread_id=0) -> None:
        """Bind updates such as poll results that have no effective message."""
        self._message_thread_id = thread_id if type(thread_id) is int else 0
        self._context_time = utc_now()
        if self._message_thread_id:
            self.conversation_data.setdefault("topic_metadata", {})["id"] = self._message_thread_id

    def remember_placeholder(self, message) -> None:
        """Track the reply being streamed so a cursor it leaves behind can be cleaned."""
        message_id = getattr(message, "message_id", None)
        if type(message_id) is int and type(self._chat_id) is int:
            previous = self.conversation_data.get("pending_placeholder")
            if self._unsettled(previous):
                # An earlier reply in this turn still shows a cursor. A later
                # reply must not take over its slot and forget it.
                self._track_abandoned(previous)
            self.conversation_data["pending_placeholder"] = {
                "message_id": message_id,
                "chat_id": self._chat_id,
            }
            self.conversation_data.pop("placeholder_unsettled", None)

    def _unsettled(self, pending) -> bool:
        """Whether ``pending`` is the message whose final edit failed."""
        return isinstance(pending, dict) and self.conversation_data.get("placeholder_unsettled") == pending.get(
            "message_id"
        )

    def settle_placeholder(self, message) -> None:
        """Record that the final edit of ``message`` replaced its streaming cursor."""
        if self.conversation_data.get("placeholder_unsettled") == getattr(message, "message_id", None):
            self.conversation_data.pop("placeholder_unsettled", None)

    def mark_placeholder_unsettled(self, message) -> None:
        """The final edit of ``message`` failed, so it may still show the cursor.

        Only that message is cleaned up later. A delivered reply, or a failure
        before any message existed, never marks anything.
        """
        message_id = getattr(message, "message_id", None)
        if type(message_id) is not int:
            return
        pending = self.conversation_data.get("pending_placeholder")
        if isinstance(pending, dict) and pending.get("message_id") == message_id:
            self.conversation_data["placeholder_unsettled"] = message_id
            return
        chat_id = getattr(message, "chat_id", None)
        chat_id = chat_id if type(chat_id) is int else self._chat_id
        if type(chat_id) is int:
            # Not the tracked reply (an already posted message passed in), so
            # it gets its own cleanup slot.
            self._track_abandoned({"message_id": message_id, "chat_id": chat_id})

    def _track_abandoned(self, pending: dict) -> None:
        """Queue one placeholder for cleanup at the next turn, keeping a few."""
        abandoned = self.conversation_data.setdefault("abandoned_placeholders", [])
        abandoned.append(pending)
        del abandoned[:-MAX_ABANDONED_PLACEHOLDERS]

    def finish_placeholder(self) -> None:
        """Forget the tracked reply unless its final edit left a cursor behind."""
        if self._unsettled(self.conversation_data.get("pending_placeholder")):
            # Keep pending_placeholder so the next turn removes the artifact.
            return
        self.clear_pending_placeholder()

    def clear_pending_placeholder(self) -> None:
        self.conversation_data.pop("pending_placeholder", None)
        self.conversation_data.pop("placeholder_unsettled", None)

    async def remove_pending_placeholder(self) -> None:
        """Remove placeholders abandoned by earlier failed deliveries."""
        abandoned = self.conversation_data.get("abandoned_placeholders") or []
        kept = [item for item in abandoned if not await self._delete_placeholder(item)]
        if kept:
            self.conversation_data["abandoned_placeholders"] = kept
        else:
            self.conversation_data.pop("abandoned_placeholders", None)
        pending = self.conversation_data.get("pending_placeholder")
        if not isinstance(pending, dict):
            return
        if await self._delete_placeholder(pending):
            self.clear_pending_placeholder()

    async def _delete_placeholder(self, pending) -> bool:
        """Delete one placeholder; False only when it is worth trying again later."""
        if not isinstance(pending, dict):
            return True
        message_id = pending.get("message_id")
        chat_id = pending.get("chat_id")
        if type(message_id) is not int or type(chat_id) is not int:
            return True
        try:
            await self.bot.delete_message(chat_id=chat_id, message_id=message_id)
            logger.info("Removed an abandoned processing placeholder")
        except NetworkError as error:
            if isinstance(error, BadRequest):
                # Already gone, or too old to delete. Do not retry forever.
                pass
            else:
                # Timed out or flood control: worth trying again later.
                logger.debug("Could not remove an abandoned processing placeholder yet: %s", error)
                return False
        except Exception as error:
            # Forbidden, InvalidToken and anything else will not succeed on a
            # later turn, so forget the entry instead of retrying forever.
            logger.warning("Giving up on an abandoned placeholder: %s", error)
        return True

    def context_metadata_messages(self):
        """The static trust note and the volatile snapshot, in that order."""
        if self._context_time is None:
            return None, None
        return context_messages(
            self._context_time,
            dict(self.chat_data.get("chat_metadata", {})),
            dict(self.conversation_data.get("topic_metadata", {})),
            self.chat_data.get("bot_membership"),
        )

    def context_metadata_message(self):
        if self._context_time is None:
            return None
        return context_message(
            self._context_time,
            dict(self.chat_data.get("chat_metadata", {})),
            dict(self.conversation_data.get("topic_metadata", {})),
            self.chat_data.get("bot_membership"),
        )

    def arrival_run(self) -> str:
        """This process's run: arrival numbers compare only within it (they start again after a restart)."""
        return self.bot_data.setdefault(ARRIVAL_RUN, uuid4().hex)

    def shared_chat_events(self) -> list:
        """Recent chat-wide changes, without duplicating this transcript's events.

        Only those sent after this topic's last reset that cleared (rule 1),
        whenever they were recorded (``_shows_shared_event``).
        """
        after = self.conversation_data.get("shared_events_after", 0)
        cleared, run = self._cleared_at(), self.arrival_run()
        present = {
            item.additional_kwargs.get("telegram", {}).get("chat_sequence") for item in self.chat_message_history
        }
        # Recorded here once, even if compaction has since folded it into the
        # summary: it must not come back as a "recent" event.
        present.update(self.conversation_data.get("stored_chat_sequences", []))
        return [
            item
            for item in self.chat_data.get("shared_chat_events", [])
            if item.additional_kwargs["telegram"]["chat_sequence"] not in present
            and self._shows_shared_event(item, after, cleared, run)
        ][-2:]

    def _clear_shared_events(self, ticket) -> None:
        """At a clear of this topic (arrival number ``ticket``), settle which chat-wide events it shows, durably.

        The cutoff it just moved (``shared_events_after``) hides every event
        recorded so far, so earlier marks for this topic no longer count. An
        event recorded so far that arrived after this clear (while it was
        queued) is sent after its line: it stays visible (``SHOWN_IN``). An
        event that arrived before it and is recorded only later is marked
        then (``record_shared_chat_event``), from ``TOPIC_CLEARS``.
        """
        topic, run = self._message_thread_id, self.arrival_run()
        if ticket is not None:
            self.chat_data.setdefault(TOPIC_CLEARS, {})[topic] = ticket
        for event in self.chat_data.get("shared_chat_events", ()):
            kwargs = event.additional_kwargs
            for key in (HIDDEN_IN, SHOWN_IN):
                if topic in kwargs.get(key, ()):
                    kwargs[key] = [item for item in kwargs[key] if item != topic]
            arrival = kwargs.get(CHAT_ARRIVAL)
            if ticket is not None and arrival is not None and kwargs.get(ARRIVAL_RUN) == run:
                if not produced_before(arrival, ticket):
                    kwargs[SHOWN_IN] = sorted({*kwargs.get(SHOWN_IN, ()), topic})

    def _shows_shared_event(self, item, after, cleared, run) -> bool:
        """Whether this topic shows a chat-wide event: one sent after its last clear, not before.

        In the run that cleared it, by when the event arrived (its arrival
        number) against when that clear did. Otherwise by what is persisted:
        topics the event was recorded too late for (``HIDDEN_IN``: it arrived
        before their clear, which had already run), topics it arrived too
        early for (``SHOWN_IN``: it arrived after their clear, which was still
        queued when it was recorded), and for the rest, when it was recorded,
        against the topic's cutoff (``shared_events_after``): the only rule for
        an event recorded without an arrival number.
        """
        kwargs = item.additional_kwargs
        arrival = kwargs.get(CHAT_ARRIVAL)
        if cleared and arrival is not None and kwargs.get(ARRIVAL_RUN) == run:
            return not produced_before(arrival, cleared)
        topic = self._message_thread_id
        if topic in kwargs.get(HIDDEN_IN, ()):
            return False
        if topic in kwargs.get(SHOWN_IN, ()):
            return True
        return kwargs["telegram"]["chat_sequence"] > after

    def record_shared_chat_event(self, message) -> None:
        sequence = self.chat_data.get("chat_event_sequence", 0) + 1
        self.chat_data["chat_event_sequence"] = sequence
        message.additional_kwargs.setdefault("telegram", {})["chat_sequence"] = sequence
        # When the update that produced it arrived: each topic judges it by
        # its own last clear. Kept out of the rendered ``telegram`` metadata.
        arrival = ARRIVAL.get()
        if arrival is not None:
            message.additional_kwargs[CHAT_ARRIVAL] = arrival
            message.additional_kwargs[ARRIVAL_RUN] = self.arrival_run()
            # A topic whose /clear it arrived before, but which has already run
            # (this event waited behind its own topic's earlier work): that
            # topic never shows it, after a restart too.
            hidden = sorted(
                topic
                for topic, cleared in self.chat_data.get(TOPIC_CLEARS, {}).items()
                if produced_before(arrival, cleared)
            )
            if hidden:
                message.additional_kwargs[HIDDEN_IN] = hidden
        events = self.chat_data.setdefault("shared_chat_events", [])
        # A copy of its own: a later clear marks it per topic (``SHOWN_IN``)
        # without touching this topic's transcript.
        events.append(message.model_copy(deep=True))
        del events[:-16]
        stored = self.conversation_data.setdefault("stored_chat_sequences", [])
        stored.append(sequence)
        del stored[:-16]
        self.chat_message_history.append(message)
        self._enforce_history_cap()

    def make_user_message(
        self, message, *, include_command=False, album=None, images=None, audios=None, documents=None, stickers=None
    ):
        """Build the transcript entry; ``album`` lists its Telegram members in order.

        Ingestion passes the final ordered image records. Other callers only
        need metadata markers.
        Voice/audio records arrive already transcribed (or marked unavailable);
        when none are passed, a metadata-only record with an explicit "not
        transcribed yet" status is derived, so a marker is never silently
        missing. Documents work the same way: without passed records, a
        metadata-only record with an explicit "not extracted yet" status is
        derived (or "file type not supported", which is final). Stickers are
        always metadata only: nothing downloads their artwork. A sticker-only
        message is still a user message and must not be dropped. A command
        turn never ingests, so its derived records are marked failed with
        that reason instead of staying pending forever.
        """
        # Only a text message can be a command; a caption never is (rule 6).
        command_text = False
        excluded_ids = self.draft_message_ids()
        if album and len(album) > 1:
            # An album is one message with every caption, in order. Replace
            # only a draft item's caption; sibling captions stay verbatim.
            captions = []
            for item in album:
                if is_unapproved_skill_draft(item, excluded_ids):
                    self.remember_draft_message(item)
                    captions.append(DRAFT_TEXT_OMITTED)
                else:
                    captions.append(debounce_message_text(item))
            text = "\n".join(caption for caption in captions if caption.strip())
        else:
            text = message.text or getattr(message, "caption", None) or ""
            command_text = isinstance(message.text, str) and bool(message.text)
            if not isinstance(text, str):
                text = ""
            if is_unapproved_skill_draft(message, excluded_ids):
                # Restored reply media or queued edits can carry a Telegram copy
                # of draft text; keep the media/metadata but never the draft.
                self.remember_draft_message(message)
                text = DRAFT_TEXT_OMITTED
        if not isinstance(text, str):
            text = ""
        if not images:
            images = []
            for member in album or [message]:
                photos = photo_records([member], self.settings)
                if photos:
                    images.extend(photos)
                elif animation := animation_record(member):
                    images.append(animation)
                elif (len(album or ()) > 1 or album_group(member)) and not (
                    document_record(member) or audio_record(member)
                ):
                    # A video keeps its slot in a photo album, even as a late
                    # item stored on its own; a file is no picture.
                    images.append({"type": "non_image"})
        if stickers is None:
            derived_sticker = sticker_record(message)
            sticker_records = [derived_sticker] if derived_sticker else []
        else:
            sticker_records = [record for record in stickers if isinstance(record, dict)]
        if documents is None:
            derived = document_record(message)
            # Only a pending record would sit forever; "file type not
            # supported" is already final and stays what it is.
            if derived is not None and include_command and derived.get("status") == "pending":
                # A command turn never ingests documents (the later save is
                # deduped away), so the record must not sit "pending" forever.
                # The reason stays neutral: this branch also rebuilds edited
                # entries, where "sent with a command" would be wrong.
                derived = {**derived, "status": "failed", "error": "not extracted"}
            document_records = [derived] if derived else []
        else:
            document_records = [record for record in documents if isinstance(record, dict)]
        if audios is None:
            # A voice/audio message seen without ingested records (an edit
            # rebuild, a standalone decision): derive metadata only, with an
            # explicit "not transcribed yet" status so the marker stays true.
            derived = audio_record(message)
            audio_records = [{**derived, "status": "unavailable", "error": "not transcribed yet"}] if derived else []
        else:
            audio_records = [record for record in audios if isinstance(record, dict)]
        if not text.strip() and not images and not audio_records and not document_records and not sticker_records:
            return None
        if command_text and text.startswith("/") and not include_command:
            parts = text.split(maxsplit=1)
            if len(parts) < 2 and not images and not audio_records and not document_records and not sticker_records:
                return None
            text = parts[1] if len(parts) > 1 else ""
        name, label = SectorContext._sender_names(message)
        additional_kwargs = {"telegram": message_metadata(message, excluded_reply_ids=self.draft_message_ids())}
        album_ids = [item.message_id for item in album or [] if type(getattr(item, "message_id", None)) is int]
        if len(album_ids) > 1:
            # Every item of an album, in member order, so an edit of any of them
            # can be matched to this entry. Image editing can target a specific member.
            additional_kwargs["album_message_ids"] = album_ids
            if len(album_ids) == len(album):
                # Each item's caption, so an edit of one keeps the others.
                additional_kwargs["album_captions"] = [
                    DRAFT_TEXT_OMITTED if is_unapproved_skill_draft(item, excluded_ids) else debounce_message_text(item)
                    for item in album
                ]
                # Which list holds each item's record, in item order, however
                # it loads (a GIF sent as a file is a picture): an edit that
                # replaces one item's file replaces that record only.
                additional_kwargs["album_media"] = [album_slot(item, self.settings) for item in album]
        if any(isinstance(getattr(item, "media_group_id", None), str) for item in album or [message]):
            # Also on an item stored alone (a late one): Telegram keeps one
            # reaction for the whole album, so the bot records none for its items.
            additional_kwargs["album_item"] = True
        if images:
            additional_kwargs["images"] = images
            # Until a turn that owns this message delivers a reply, the media
            # must not be evicted by a newer message's image budget.
            additional_kwargs["media_pending"] = True
        if audio_records:
            additional_kwargs["audio"] = audio_records
        if document_records:
            additional_kwargs["documents"] = document_records
        if sticker_records:
            additional_kwargs["stickers"] = sticker_records
        if any(replies_to_bot(item, getattr(self.bot, "id", None)) for item in album or [message]):
            # A direct reply to the bot (any item's, as ``debounce.mentions_bot``
            # counts it), told apart from an external reply, whose origin the
            # envelope's ``reply_to`` also names: an album addresses the bot
            # for its late items by it (``engagement.album_addresses_bot``).
            additional_kwargs["replies_to_bot"] = True
        return HumanMessage(
            name=name,
            content=f"{label}: {text}" if text.strip() else f"{label}:",
            additional_kwargs=additional_kwargs,
        )

    @staticmethod
    def _sender_names(message) -> tuple[str, str]:
        """A message entry's name and the label its content starts with."""
        sender = actor_metadata(getattr(message, "from_user", None))
        if not sender:
            sender = actor_metadata(getattr(message, "sender_chat", None))
        name = sender.get("username") or f"user_{sender.get('id', 'unknown')}"
        label = sender.get("username") or sender.get("display_name") or str(sender.get("id", "unknown"))
        return name, label

    @staticmethod
    def album_captions_of(entry) -> list[str] | None:
        """Each item's caption of an album's entry, in member order; None if it is no album's.

        An entry stored before every caption was kept (``album_message_ids``
        without ``album_captions``) holds only its caption-bearing item's
        caption (the entry's ``message_id``): that one, the rest empty. So an
        edit of any item upgrades it and keeps what it had.
        """
        kwargs = entry.additional_kwargs
        ids = kwargs.get("album_message_ids") or []
        if not ids:
            return None
        captions = kwargs.get("album_captions")
        if isinstance(captions, list) and len(captions) == len(ids):
            return list(captions)
        captions = [""] * len(ids)
        primary = kwargs.get("telegram", {}).get("message_id")
        captions[ids.index(primary) if primary in ids else 0] = SectorContext.entry_text(entry)
        return captions

    @staticmethod
    def entry_text(entry) -> str:
        """A stored user entry's text (its captions, as one), without the sender label its content starts with."""
        content = entry.content if isinstance(entry.content, str) else ""
        sender = entry.additional_kwargs.get("telegram", {}).get("sender") or {}
        label = sender.get("username") or sender.get("display_name") or str(sender.get("id", "unknown"))
        if content.startswith(label + ":"):
            text = content[len(label) + 1 :]
        else:
            text = content.partition(":")[2]
        return text.removeprefix(" ")

    def with_album_caption(self, entry, message, *, caption: str | None = None):
        """An album's entry with ``message``'s caption, as edited; every other caption stays.

        ``caption`` overrides the edited item's caption (used to omit an
        unapproved draft) without touching sibling captions.
        """
        ids = entry.additional_kwargs.get("album_message_ids") or []
        captions = self.album_captions_of(entry)
        if message.message_id not in ids or captions is None:
            return entry
        captions[ids.index(message.message_id)] = debounce_message_text(message) if caption is None else caption
        text = "\n".join(part for part in captions if part.strip())
        _, label = SectorContext._sender_names(message)
        return entry.model_copy(
            update={
                "content": f"{label}: {text}" if text.strip() else f"{label}:",
                "additional_kwargs": {**entry.additional_kwargs, "album_captions": captions},
            }
        )

    def save_assistant_message(
        self,
        content: str,
        message=None,
        *,
        artifact: ArtifactSource | None = None,
        image_reference: dict | None = None,
        kind: str | None = None,
        filename: str | None = None,
        source_truncated: bool = False,
    ) -> None:
        metadata = message_metadata(message, excluded_reply_ids=self.draft_message_ids()) if message is not None else {}
        metadata.setdefault("sent_at", utc_now())
        metadata["sender"] = {"is_bot": True}
        if kind is not None:
            metadata["kind"] = kind
        if filename is not None:
            metadata["filename"] = filename
        if source_truncated:
            metadata["source_truncated"] = True
        if message is not None:
            self.remember_message_route(getattr(message, "message_id", None))
        kwargs = {"telegram": metadata}
        if image_reference:
            kwargs[IMAGE_REFERENCE] = image_reference
            self.observe_image_history(message)
            self.conversation_data["last_image_outputs"] = [image_reference["message_id"]]
        if artifact is not None:
            kwargs[ARTIFACT_SOURCE] = artifact
        self.append_history_message(AIMessage(content=content, additional_kwargs=kwargs))

    def append_history_message(self, message: BaseMessage) -> None:
        """Retain a new entry without exceeding the full-source cap between tools."""
        self.chat_message_history.append(message)
        if ARTIFACT_SOURCE in message.additional_kwargs and self._enforce_artifact_history_cap():
            # Receipts remain in place, so compaction can wait until the
            # complete call/result group is available for summarization.
            self.conversation_data["artifact_compaction_pending"] = True

    def save_interaction_event(
        self,
        action: str,
        label: str,
        prompt: str | None = None,
        reply_text: str | None = None,
        message_id: int | None = None,
    ) -> None:
        """Record a button press as observed data, never as a system instruction.

        The turn's actual instruction lives in ``turn_system_suffix`` and is not
        stored, so neither the label nor model-written button guidance gains
        system-level authority or persists into later turns.
        """
        event = {"event": "button_pressed", "action": action, "label": label}
        if type(message_id) is int:
            event["message_id"] = message_id
        if prompt:
            event["prompt"] = prompt[:MAX_BUTTON_PROMPT_CHARS]
        excerpt = (reply_text or "").strip()
        if excerpt:
            event["previous_reply"] = excerpt[:MAX_BUTTON_REPLY_CHARS]
        self.chat_message_history.append(
            HumanMessage(
                name="telegram_event",
                content="Telegram interaction event (observed data): " + json.dumps(event, ensure_ascii=False),
                additional_kwargs={
                    "telegram": {"kind": "chat_event", "at": utc_now()},
                    "interaction": {
                        "action": action,
                        "label": label,
                        "message_id": message_id,
                        "at": utc_now(),
                    },
                },
            )
        )
        self._enforce_history_cap()

    def save_skill_event(
        self,
        *,
        action: str,
        name: str,
        scope_kind: str,
        scope_id: int,
        revision: int | None = None,
        actor_id: int | None = None,
    ) -> None:
        """Record a confirmed skill change as observed data, never as instructions."""
        event = {
            "event": "skill_changed",
            "action": action,
            "name": name,
            "scope_kind": scope_kind,
            "scope_id": scope_id,
        }
        if type(revision) is int:
            event["revision"] = revision
        if type(actor_id) is int:
            event["actor_id"] = actor_id
        self.chat_message_history.append(
            HumanMessage(
                name="telegram_event",
                content="Skill change event (observed data): " + json.dumps(event, ensure_ascii=False),
                additional_kwargs={"telegram": {"kind": "chat_event", "at": utc_now()}},
            )
        )
        self._enforce_history_cap()

    def save_message_deleted(self, message_ids) -> None:
        """Record that the bot's own messages were deleted by a button press."""
        identifiers = [value for value in message_ids if type(value) is int]
        if not identifiers:
            return
        event = HumanMessage(
            name="telegram_event",
            content="Telegram event (observed data): "
            + json.dumps({"event": "message_deleted", "message_ids": identifiers}, ensure_ascii=False),
            additional_kwargs={"telegram": {"kind": "chat_event", "at": utc_now()}},
        )
        self.chat_message_history.append(event)
        self._enforce_history_cap()

    def mark_media_answered(self, message_ids) -> None:
        """Release pending media once a turn that owns those messages replied.

        Images stay protected while the bot has only seen them as background:
        a newer conversation must not evict a GIF nobody has answered yet.
        """
        identifiers = {identifier for identifier in message_ids or () if type(identifier) is int}
        if not identifiers:
            return
        for item in self.chat_message_history:
            if not item.additional_kwargs.get("media_pending"):
                continue
            metadata = item.additional_kwargs.get("telegram") or {}
            owned = set(item.additional_kwargs.get("album_message_ids") or [])
            if type(metadata.get("message_id")) is int:
                owned.add(metadata["message_id"])
            if owned & identifiers:
                item.additional_kwargs["media_pending"] = False

    @property
    def conversation_data(self) -> dict:
        """The canonical in-process graph conversation, isolated by forum topic."""
        if self._message_thread_id:
            return self.chat_data.setdefault("topics", {}).setdefault(self._message_thread_id, {})
        return self.chat_data

    @property
    def conversation_lock(self) -> asyncio.Lock:
        return self.conversation_data.setdefault("lock", asyncio.Lock())

    @staticmethod
    def _update_key(update):
        key = getattr(update, "update_id", None)
        if type(key) is int:
            return ("update", key)
        key = getattr(update.effective_message, "message_id", None)
        return ("message", key) if type(key) is int else None

    def is_processed(self, update) -> bool:
        """Whether ``accept_update`` already took this update, without recording it."""
        key = self._update_key(update)
        if key is not None and key in self.conversation_data.get("processed_updates", []):
            return True
        message = getattr(update, "effective_message", None)
        pending = self.chat_data.get("pending_message_routes", {}).get(getattr(message, "message_id", None))
        return pending is not None and pending.discarded and pending.update is update

    def has_ingested_album_member(self, message_id) -> bool:
        if type(message_id) is not int:
            return False
        return message_id in self.conversation_data.get("ingested_messages", ()) or any(
            message_id in item.additional_kwargs.get("album_message_ids", ())
            for item in self.conversation_data.get("message_history", ())
        )

    def image_membership_version(self):
        membership = self.chat_data.get("bot_membership", {})
        saved = [membership.get("changed_at", ""), membership.get("sequence", -1)]
        return max(saved, self.chat_data.get("image_membership_version", saved))

    def _image_request_arrival(self) -> int | None:
        return (self._turn.original_ticket if self._turn is not None else None) or ARRIVAL.get()

    def image_request_predates_membership(self) -> bool:
        arrival = self._image_request_arrival()
        return arrival is not None and arrival <= self.chat_data.get("image_membership_cutoff", 0)

    def retire_image_history_through(self, message_id: int) -> None:
        """Require a new live selection for this and earlier sources, even after compaction."""
        data = self.conversation_data
        data["unhandled_media_id"] = max(data.get("unhandled_media_id", 0), message_id)

    def mark_image_membership_change(
        self, at: str, sequence: int | None, *, group: bool, resumed_by_request: bool = False
    ) -> None:
        """Invalidate every topic before the membership event waits for the root topic's lock."""
        version = [at, sequence if type(sequence) is int else -1]
        if version > self.image_membership_version():
            self.chat_data["image_membership_version"] = version
            # A verified live selection can establish the first known point
            # after a missed rejoin. Earlier queued requests remain ineligible.
            arrival = self._image_request_arrival() if resumed_by_request else None
            self.chat_data["image_membership_cutoff"] = arrival - 1 if arrival else self.chat_data.get(ARRIVALS, 0)
            if group:
                # No topic may start tracking under the previous cached getMe.
                # Startup also refreshes the profile before accepting updates.
                self.chat_data["image_visibility_pending"] = True

    def group_images_visible(self) -> bool:
        return (
            not self.chat_data.get("image_visibility_pending")
            and self.chat_data.get("image_visibility_lost") != self.image_membership_version()
            and getattr(self.bot, "can_read_all_group_messages", None) is True
        )

    async def verify_group_image_visibility(self, *, membership=None) -> bool:
        """Recheck BotFather privacy mode. Never certify a later membership with an older lookup."""
        version = self.image_membership_version()
        if membership is not None and membership != version:
            return False
        try:
            profile = await self.bot.get_me()
        except TelegramError:
            return False
        if version != self.image_membership_version():
            return False
        if membership is not None:
            self.chat_data.pop("image_visibility_pending", None)
        if getattr(profile, "can_read_all_group_messages", None) is not True:
            # A later global profile change can't fill a gap in this chat.
            self.chat_data["image_visibility_lost"] = version
        return self.group_images_visible()

    def image_history_start(self, *, group: bool) -> int | None:
        key = "group_image_history_start" if group else "image_history_start"
        start = self.conversation_data.get(key)
        if not isinstance(start, dict) or not 0 <= time() - start.get("seen", 0) < IMAGE_HISTORY_IDLE_LIMIT:
            return None
        if start.get("membership") != self.image_membership_version():
            return None
        return start["message_id"]

    def observe_image_history(self, message) -> None:
        """Only select images since the start of uninterrupted media observation."""
        identifier = getattr(message, "message_id", None)
        if type(identifier) is not int or identifier <= 0 or not self.settings.image_edit_enabled:
            return
        group = getattr(getattr(message, "chat", None), "type", None) in {ChatType.GROUP, ChatType.SUPERGROUP}
        key = "group_image_history_start" if group else "image_history_start"
        if group and not self.group_images_visible():
            self.conversation_data.pop(key, None)
            return
        # A photo queued before removal can finish ingestion after the bot
        # rejoins a channel or group. Group privacy is a separate constraint.
        if self.image_request_predates_membership():
            return
        self.conversation_data[key] = {
            "message_id": self.image_history_start(group=group) or identifier,
            "seen": self._image_observed_at if self._image_observed_at is not None else time(),
            "membership": self.image_membership_version(),
        }

    def remember_sent(self, message) -> None:
        """Record a message the bot sent, independent of retained history."""
        identifier = getattr(message, "message_id", None)
        if type(identifier) is not int:
            return
        self.remember_message_route(identifier)
        sent = self.conversation_data.setdefault("sent_message_ids", [])
        if identifier not in sent:
            sent.append(identifier)
            del sent[:-1024]

    def sent_by_bot(self, message_id) -> bool:
        return message_id in self.conversation_data.get("sent_message_ids", [])

    def remember_draft_message(self, message, *, route: bool = True) -> None:
        """Remember a Telegram message whose text contains an unapproved draft.

        Only the numeric ID is stored (durable per chat, never evicted), never
        the text. Replies, pins, reactions and edits matching one of these IDs
        omit its excerpt and quote. Command messages and SKILL.md uploads also
        match structurally, so this list primarily tracks proposal-bearing
        assistant prose and registered uploads/cards. ``route=False`` registers
        only the exclusion before an update is accepted, so a redelivery after
        ``/clear`` cannot restore a reaction route the clear removed.
        """
        identifier = message if type(message) is int else getattr(message, "message_id", None)
        if type(identifier) is not int:
            return
        ids = self.chat_data.get("draft_message_ids")
        if not isinstance(ids, list):
            ids = self.chat_data["draft_message_ids"] = []
        if identifier in ids:
            ids.remove(identifier)
        ids.append(identifier)
        if route:
            self.remember_message_route(identifier)

    def draft_message_ids(self) -> set[int]:
        """Message IDs whose Telegram text must be excluded from excerpts.

        Telegram message IDs are unique per chat, not per forum topic, and a
        reply can target a message from another topic, so this exclusion list
        is chat-wide rather than topic-local. IDs are never evicted: an old
        Telegram message remains replyable indefinitely.
        """
        return {item for item in self.chat_data.get("draft_message_ids", ()) if type(item) is int}

    def _mark_processed_key(self, key) -> bool:
        if key is not None:
            seen = self.conversation_data.setdefault("processed_updates", [])
            if key in seen:
                return False
            seen.append(key)
            del seen[:-512]
        return True

    def mark_processed(self, update) -> bool:
        """Record only the deduplication key, for a handler that observed the update earlier."""
        return self._mark_processed_key(self._update_key(update))

    def accept_update(self, update) -> bool:
        """Deduplicate known Telegram updates, including ones with uncertain sends."""
        if not self.mark_processed(update):
            return False
        self.observe_update(update)
        return True

    def record_edit_version(self, message_id: int, version: dict) -> None:
        """Keep a bounded ordering receipt, without retaining the edited text."""
        versions = self.conversation_data.setdefault("message_edits", {})
        previous = versions.get(message_id)
        if previous and (version["at"], version["sequence"]) < (previous["at"], previous["sequence"]):
            return
        versions.pop(message_id, None)
        versions[message_id] = {key: version[key] for key in ("at", "sequence", "digest")}
        while len(versions) > 512:
            versions.pop(next(iter(versions)))

    # Settings

    @property
    def settings(self) -> Settings:
        return self.bot_data["settings"]

    @settings.setter
    def settings(self, new_settings: Settings) -> None:
        self.bot_data["settings"] = new_settings
        # The log formatter keeps redacting a key rotated at runtime.
        register_secrets(new_settings)

    @property
    def bot_llm(self) -> BaseChatModel:
        if self._request_model is not None:
            return self._request_model
        try:
            self.bot_data["llm"]
        except KeyError:
            return self.load_model()
        # Settings can change in-process (the /models menu swaps the model); make
        # sure every caller sees a client built from the current settings.
        self._refresh_model_if_settings_changed()
        return self.bot_data["llm"]

    # Chat

    # The system prompt and autoreply mode belong to the conversation, like its
    # history: each forum topic has its own, and /clear in one topic resets
    # only that topic.

    @property
    def chat_system_prompt(self) -> str:
        try:
            return self.conversation_data["system_prompt"]
        except KeyError:
            return self.settings.system_prompts.default

    @chat_system_prompt.setter
    def chat_system_prompt(self, new_prompt: str) -> None:
        self.conversation_data["system_prompt"] = new_prompt

    @property
    def chat_autoreply_mode(self) -> bool:
        try:
            return self.conversation_data["autoreply_mode"]
        except KeyError:
            self.conversation_data["autoreply_mode"] = True
            return True

    @chat_autoreply_mode.setter
    def chat_autoreply_mode(self, mode: bool) -> None:
        self.conversation_data["autoreply_mode"] = mode

    @property
    def chat_message_history(self) -> list:
        """The recent transcript, compacted before it can outgrow the server's window.

        A ``HistoryList``: every addition passes its check that the update that
        produced it arrived after the topic's last reset that cleared.
        """
        history = self.conversation_data.get("message_history")
        if type(history) is not HistoryList:
            history = self.conversation_data["message_history"] = HistoryList(history or (), cleared=self._cleared_at())
        return history

    @chat_message_history.setter
    def chat_message_history(self, new_history: list) -> None:
        self.conversation_data["message_history"] = HistoryList(new_history, cleared=self._cleared_at())

    def _cleared_at(self) -> int:
        """The arrival number of the reset that last cleared this topic in this process (0: none)."""
        barrier = self.conversation_data.get(RESET_BARRIER)
        return barrier.cleared if barrier is not None else 0

    @property
    def context_summary(self) -> str:
        """A terse summary of messages that were compacted out of the history."""
        summary = self.conversation_data.get("context_summary")
        return summary if isinstance(summary, str) else ""

    @context_summary.setter
    def context_summary(self, summary: str) -> None:
        if summary:
            self.conversation_data["context_summary"] = summary
        else:
            self.conversation_data.pop("context_summary", None)

    def clear_history(self, *, pending_before_clear=None) -> None:
        """Drop the transcript, its summary, and anything counted from them."""
        # An album can be collecting, or a turn waiting for the lock, outside
        # it. Retire only arrivals preceding the clear, in its own commit.
        inputs = self._clear_inputs() if pending_before_clear is None else pending_before_clear
        ticket = getattr(inputs, "ticket", None)
        if ticket is not None:
            barrier = self._reset_barrier()
            barrier.cleared = max(barrier.cleared, ticket)
            # Nothing that arrived before this reset is still pending, unless
            # it is in its snapshot: it ran in its place in line, after all of
            # it (``wait_in_reset_place``). Input a /clear forgot at its arrival
            # while it waited at the barrier registered nothing: it is retired
            # in this reset's commit (it stopped as it passed).
            for waiter in getattr(inputs, "forgotten", ()):
                self._mark_processed_key(self._update_key(waiter.update))
                if waiter.edit_version is not None:
                    message_id = waiter.update.effective_message.message_id
                    self.record_edit_version(message_id, waiter.edit_version)
        retired = set()
        for pending, keys, version in inputs:
            if pending.discarded:
                continue
            pending.discarded = True
            pending.ready.set()
            for key in keys:
                self._mark_processed_key(key)
            message_id = pending.update.effective_message.message_id
            retired.add(message_id)
            if version is not None:
                self.record_edit_version(message_id, version)
            if pending.turn is not None:
                pending.turn.retired_ids.add(message_id)
                retire_lineage(pending.turn)
        # A takeover must not carry what these turns owe to retired input
        # (debounce.settle_takeover). This includes a retry of a retired
        # message, whose turn its PendingMessage no longer names.
        arrival = getattr(inputs, "arrival", self.chat_data.get(ARRIVALS, 0))
        turns = self.conversation_data.get(TURNS, ())
        for turn in turns:
            turn.retired_ids |= turn.message_ids & retired
            edited_before = turn.ticket is not None and ticket is not None and turn.ticket < ticket
            if not turn.ingests and (turn.sequence <= arrival or edited_before):
                # An edit restart registered before the reset arrived, or for
                # an edit that arrived before it, holds no pending input of its
                # own, and all of its batch is before the line. One for an edit
                # after the reset keeps what came after it.
                turn.retired_ids |= turn.message_ids
        for turn in turns:
            if turn.collecting and turn.superseded:
                # What took a collecting album over is before this line now:
                # its photos sent after the reset must not go unanswered
                # (rules 2 and 7). A /clear already released it at arrival.
                takers = [item for item in turns if turn in item.replaced]
                if all(item.retired_ids and item.message_ids <= item.retired_ids for item in takers):
                    unsupersede(turn)
        # Keep edit ordering receipts alongside processed update IDs: a
        # delayed intermediate snapshot must not recreate cleared content.
        for key in (
            "message_history",
            "image_history_start",
            "group_image_history_start",
            "latest_media_id",
            "last_image_outputs",
            "unconfirmed_image_delivery",
            "unhandled_media_id",
            "context_summary",
            "context_compaction",
            "artifact_compaction_pending",
            "token_count",
            "tool_schemas",
            "active_tool_call_id",
            "started_tool_call_ids",
            "interrupted_delivery",
            "ingested_messages",
            # An album answered before the /clear is forgotten with it; a later
            # photo of it is new conversation.
            "album_expiries",
            "reaction_count_state",
            "deferred_poll_events",
            "turn_system_suffix",
            "skill_catalog_prompt",
            "interaction_source_user_id",
        ):
            self.conversation_data.pop(key, None)
        # Buttons from before a clear must not repopulate the emptied conversation.
        self.conversation_data["interaction_generation"] = self.conversation_data.get("interaction_generation", 0) + 1
        registry = self.bot_data.get("interaction_registry")
        if registry is not None:
            registry.clear_topic(self._chat_id, self._message_thread_id)
        proposal_registry = self.bot_data.get("skill_proposal_registry")
        if proposal_registry is not None:
            proposal_registry.clear_topic(self._chat_id, self._message_thread_id)
        self.conversation_data["shared_events_after"] = self.chat_data.get("chat_event_sequence", 0)
        self._clear_shared_events(ticket)
        # A monotonic marker lets a reaction that arrived before this clear
        # detect it after waiting for the conversation lock. Ordinary history
        # trimming does not bump it.
        self.conversation_data["clear_epoch"] = self.conversation_data.get("clear_epoch", 0) + 1
        for registry_key in ("tracked_polls", "delete_receipts"):
            records = self.bot_data.get(registry_key, {})
            for identifier, origin in list(records.items()):
                if origin["chat_id"] == self._chat_id and origin["thread_id"] == self._message_thread_id:
                    del records[identifier]
        routes = self.chat_data.get("message_routes")
        if isinstance(routes, dict):
            for message_id, thread_id in list(routes.items()):
                if thread_id == self._message_thread_id:
                    routes.pop(message_id, None)

    @property
    def chat_svg_size(self) -> int:
        # Never store the default: the chat body persists svg_size, so a stored
        # default would hide a later change of the configured one.
        return self.chat_data.get("svg_size", self.settings.default_svg_size)

    @chat_svg_size.setter
    def chat_svg_size(self, size: int) -> None:
        self.chat_data["svg_size"] = size

    # Methods

    async def get_username(self) -> str:
        """The bot's @username, read from the profile cached at startup.

        ``Application.initialize`` calls ``get_me`` before polling, so the bot's
        user is already known and this needs no request. Asking Telegram again
        put a network round trip on the engagement path of every message, and a
        connect timeout there failed the turn instead of answering it.
        """
        if self._username:
            return self._username
        bot = self.application.bot
        username = getattr(bot, "username", None)
        if username:
            self._username = username
            return username
        # Only before the application is initialized, or with a stub bot.
        me = await bot.get_me()
        self._username = me.username
        return self._username

    def load_model(self, model_name=None) -> BaseChatModel:
        """Build the chat model for the configured backend.

        The model keeps its own request timeout and headers, and the name is
        stored separately because the two integrations expose it under
        different attributes (``model`` and ``model_name``).
        """
        # In-place credential changes skip the settings setter; the log
        # formatter still needs to learn the new value before it is used.
        name = model_name or self.settings.default_model
        result = self.create_model(name)
        self.bot_data["llm"] = result
        self.bot_data["model_name"] = name
        self.bot_data["llm_config"] = self._model_config(name)
        return result

    def create_model(self, name: str) -> BaseChatModel:
        """Build a request-local client without changing the bot's selected model."""
        register_secrets(self.settings)
        if self.settings.llm_provider == "openai":
            result = ChatOpenAI(
                model=name,
                base_url=self.settings.openai_base_url,
                # Local servers ignore the key, but the client requires one.
                api_key=self.settings.openai_api_key.get_secret_value() or "dummy",
                timeout=self.settings.llm_timeout,
                default_headers=self.settings.llm_headers,
                # This provider is documented as Chat Completions. LangChain
                # otherwise picks Responses for names like "gpt-5-pro" or a
                # server alias ending in "codex", which most gateways reject.
                use_responses_api=False,
                # One slow local request should not double the configured timeout.
                max_retries=0,
                # Off by default: older compatible servers reject stream_options.
                stream_usage=self.settings.stream_usage,
            )
        else:
            result = ChatOllama(
                model=name,
                base_url=self.settings.ollama_url,
                client_kwargs={"timeout": self.settings.llm_timeout, "headers": self.settings.llm_headers},
            )
        return result

    def _model_config(self, name: str) -> tuple:
        provider = self.settings.llm_provider
        endpoint = self.settings.openai_base_url if provider == "openai" else self.settings.ollama_url
        key = self.settings.openai_api_key.get_secret_value() if provider == "openai" else ""
        headers = tuple(sorted(self.settings.llm_headers.items()))
        return (
            provider,
            endpoint.rstrip("/"),
            name,
            self.settings.llm_timeout,
            hash(headers),
            hash(key),
            self.settings.stream_usage,
            self.settings.prompt_cache_mode,
            self.settings.prompt_cache_key_prefix,
            self.settings.prompt_cache_retention,
            self.settings.prompt_cache_ttl,
        )

    def _refresh_model_if_settings_changed(self) -> None:
        """Rebuild the client when settings changed in-process, so probes use it."""
        if self._request_model is not None:
            return
        config = self.bot_data.get("llm_config")
        if config is not None and config != self._model_config(self.get_model()):
            self.load_model(self.get_model())

    def get_model(self) -> str:
        if self._request_model_name is not None:
            return self._request_model_name
        if "model_name" in self.bot_data:
            return self.bot_data["model_name"]
        model = self.bot_data.get("llm")
        for attribute in ("model", "model_name"):
            name = getattr(model, attribute, None)
            if isinstance(name, str):
                return name
        return self.settings.default_model

    @property
    def endpoint_host(self) -> str:
        """The configured host, without credentials or a full path."""
        provider = self.settings.llm_provider
        endpoint = self.settings.openai_base_url if provider == "openai" else self.settings.ollama_url
        return urlsplit(endpoint).hostname or endpoint

    def cache_backend(self) -> str:
        """Which cache controls this endpoint is known to accept.

        Self-hosted OpenAI-compatible servers often do prefix caching on their
        own, but vendor-only request fields can be rejected. ``auto`` therefore
        stays quiet unless the host is recognizable.
        """
        mode = self.settings.prompt_cache_mode
        if mode == "off":
            return "off"
        if self.settings.llm_provider != "openai":
            # The native Ollama client has no fields for these controls.
            return "none"
        if mode in {"openai", "openrouter"}:
            return mode
        host = self.endpoint_host.lower()
        if "openrouter.ai" in host:
            return "openrouter"
        if host == "api.openai.com" or host.endswith(".openai.azure.com"):
            return "openai"
        return "none"

    def cache_setting_warnings(self) -> list[str]:
        """Settings that the resolved cache backend will ignore, for a startup log."""
        backend = self.cache_backend()
        ttl = self.settings.prompt_cache_ttl
        warnings = []
        if ttl == "30m" and backend != "openai":
            warnings.append(f"SECTOR_AI_PROMPT_CACHE_TTL=30m only applies to OpenAI; the cache backend is {backend}")
        if ttl == "1h" and backend != "openrouter":
            warnings.append(f"SECTOR_AI_PROMPT_CACHE_TTL=1h only applies to OpenRouter; the cache backend is {backend}")
        if self.settings.prompt_cache_retention and backend != "openai":
            warnings.append(f"SECTOR_AI_PROMPT_CACHE_RETENTION only applies to OpenAI; the cache backend is {backend}")
        if self.settings.prompt_cache_retention and ttl == "30m":
            warnings.append(
                "SECTOR_AI_PROMPT_CACHE_TTL=30m wins over SECTOR_AI_PROMPT_CACHE_RETENTION; "
                "OpenAI accepts only one of the two, so retention is not sent"
            )
        return warnings

    def cache_request_options(self, workload: str) -> dict:
        """Request-local cache affinity, never credentials or prompt content."""
        backend = self.cache_backend()
        if backend in {"off", "none"}:
            return {}
        prefix = self.settings.prompt_cache_key_prefix.strip() or "sector-ai"
        key = f"{prefix}:{self._chat_id}:{self._message_thread_id}:{workload}"[:64]
        if backend == "openai":
            options = {"prompt_cache_key": key}
            # OpenAI rejects a request that sets both lifetime fields, so the
            # explicit TTL wins and retention is left out (warned at startup).
            if self.settings.prompt_cache_ttl == "30m":
                options["prompt_cache_options"] = {"mode": "implicit", "ttl": "30m"}
            elif self.settings.prompt_cache_retention:
                options["prompt_cache_retention"] = self.settings.prompt_cache_retention
            return options
        if backend == "openrouter":
            # Session affinity keeps a conversation on the provider holding the
            # cache. Top-level cache_control enables automatic caching on
            # Anthropic-style routes and is ignored by providers without it.
            extra = {"session_id": key, "cache_control": {"type": "ephemeral"}}
            if self.settings.prompt_cache_ttl == "1h":
                extra["cache_control"]["ttl"] = "1h"
            return {"extra_body": extra}
        return {}

    def bind_cache(self, model, workload: str):
        """Bind cache affinity to one request without mutating the shared model."""
        options = self.cache_request_options(workload)
        return model.bind(**options) if options else model

    def generation_request(
        self, model, surface: GenerationSurface, *, workload: str | None = None, tool_schemas: list[dict] | None = None
    ) -> GenerationRequest:
        """Apply a surface profile without changing the shared model or cache key."""
        controls = self.settings.generation_for(surface)
        options = self.cache_request_options(workload or surface)
        legacy_options = None
        reasoning = None if controls.reasoning == "default" else controls.reasoning
        cap = controls.max_output_tokens
        if self.settings.llm_provider == "ollama":
            if reasoning is not None:
                options["reasoning"] = {"on": True, "off": False}.get(reasoning, reasoning)
            if cap:
                if isinstance(model, ChatOllama):
                    # Passing an `options` dict would replace Ollama's defaults,
                    # including the temperature set by /temperature.
                    model = model.model_copy(update={"num_predict": cap})
                else:
                    options["options"] = {"num_predict": cap}
        elif reasoning is not None or cap:
            extra = options.setdefault("extra_body", {})
            if reasoning is not None:
                extra["reasoning_effort"] = {"on": "medium", "off": "none"}.get(reasoning, reasoning)
            if cap:
                parameter = self.settings.openai_output_token_parameter
                if parameter == "max_completion_tokens":
                    legacy_options = {**options, "extra_body": {**extra, "max_tokens": cap}}
                extra[parameter] = cap
        if tool_schemas is not None:
            model = model.bind_tools(tool_schemas)
        return GenerationRequest(
            model.bind(**options) if options else model,
            controls,
            model.bind(**legacy_options) if legacy_options is not None else None,
        )

    def generation_input_budget(self, surface: GenerationSurface, window: int) -> int:
        """Leave room in the context window for an explicit generation cap."""
        cap = self.settings.generation_for(surface).max_output_tokens or 0
        if cap >= window:
            raise UserFacingError(f"The {surface} output-token cap leaves no room in the model's context window.")
        return window - cap

    def generation_prompt_tokens(
        self, surface: GenerationSurface, messages: list[BaseMessage], *, include_tools: bool = False
    ) -> int:
        estimate = self._estimate_token_count(messages, include_tools=include_tools)
        if self.settings.generation_for(surface).max_output_tokens:
            # Approximate message delimiters and the assistant prefix in
            # addition to the content, images, and optional tool schemas.
            estimate += 4 * len(messages) + 16
        return estimate

    async def chat_prompt_exceeds(self, messages: list[BaseMessage], window: int, *, include_tools=False) -> bool:
        estimate = self.generation_prompt_tokens("chat", messages, include_tools=include_tools)
        budget = self.generation_input_budget("chat", window)
        if budget != window:
            # Check the actual rendered prompt rather than count a potentially
            # different conversation projection when the caller overrides it.
            return estimate > min(window * 0.9, budget)
        return await self.prompt_exceeds(estimate, window)

    def add_reply_artifact(
        self,
        messages: list[BaseMessage],
        artifact: ArtifactSource | None,
        surface: GenerationSurface,
        *,
        limit: float,
        include_tools: bool = False,
    ) -> list[BaseMessage]:
        if artifact is None:
            return messages
        # The standard count already includes the new message as prose. Add
        # the difference for dense source, which can tokenize poorly.
        # The existing exact-count probe measures normal history, not this
        # one-off projection.
        extra = _estimate_text_tokens(artifact.source, dense=True) - _estimate_text_tokens(artifact.source)
        return with_reply_artifact(
            messages,
            artifact,
            fits=lambda prompt, full: (
                self.generation_prompt_tokens(surface, prompt, include_tools=include_tools) + (extra if full else 0)
                <= limit
            ),
        )

    def chat_input_limit(self, window: int) -> float:
        return min(window * 0.9, self.generation_input_budget("chat", window))

    def usage_summary(self) -> list[dict]:
        stats = self.bot_data.get("usage_stats")
        if not isinstance(stats, dict):
            return []
        rows = []
        for (model, workload), entry in sorted(stats.items()):
            if not isinstance(entry, dict):
                continue
            input_tokens = entry.get("input_tokens", 0)
            cache_read = entry.get("cache_read", 0)
            cached_input = entry.get("cache_input_tokens", 0)
            rows.append(
                {
                    "model": model,
                    "workload": workload,
                    "requests": entry.get("requests", 0),
                    "input_tokens": input_tokens,
                    "output_tokens": entry.get("output_tokens", 0),
                    "cache_read": cache_read,
                    "cache_write": entry.get("cache_write", 0),
                    # None when no request in this row reported cache data.
                    "hit_rate": (100.0 * cache_read / cached_input) if cached_input else None,
                }
            )
        return rows

    async def get_model_details(self) -> dict:
        if self.settings.llm_provider != "ollama":
            return {}
        async with httpx.AsyncClient(headers=self.settings.llm_headers) as client:
            response = await client.post(
                f"{self.settings.ollama_url}/api/show",
                json={"name": self.get_model()},
            )

        if not response.is_success:
            return {}

        result = response.json()
        for field in ("license", "modelfile", "parameters", "template"):
            result.pop(field, None)
        return result

    async def get_models(self) -> list:
        if self.settings.llm_provider == "openai":
            return await self._get_openai_models()
        return await self._get_ollama_models()

    async def _get_ollama_models(self) -> list:
        async with httpx.AsyncClient(headers=self.settings.llm_headers) as client:
            response = await client.get(f"{self.settings.ollama_url}/api/tags")
            if not response.is_success:
                return []

            result = [r for r in response.json()["models"] if r["model"] not in self.settings.llm_disallowed_models]
            # One lookup per installed model: gathering them keeps the order of the
            # list while costing one round trip instead of one per model. A single
            # slow or missing model must not cost the whole list.
            shows = await asyncio.gather(
                *(client.post(f"{self.settings.ollama_url}/api/show", json={"name": r["model"]}) for r in result),
                return_exceptions=True,
            )

        for r, show_response in zip(result, shows):
            if isinstance(show_response, Exception):
                logger.warning("Ollama metadata lookup failed for %s: %s", r["model"], show_response)
            elif show_response.is_success:
                r.update(show_response.json())

        return self._label_models(result)

    async def _get_openai_models(self) -> list:
        async with httpx.AsyncClient(headers=self._openai_headers()) as client:
            response = await client.get(f"{self.settings.openai_base_url.rstrip('/')}/models")
        if not response.is_success:
            logger.warning("OpenAI model list request failed with %s", response.status_code)
            return []

        data = response.json().get("data")
        if not isinstance(data, list):
            logger.warning("OpenAI model list returned no data")
            return []

        result = [
            {"model": entry["id"]}
            for entry in data
            if isinstance(entry, dict) and entry.get("id") and entry["id"] not in self.settings.llm_disallowed_models
        ]
        return self._label_models(result)

    def _openai_headers(self) -> httpx.Headers:
        # Headers is case-insensitive, so a custom "authorization" is not
        # duplicated by the Bearer default below.
        headers = httpx.Headers(self.settings.llm_headers)
        if "authorization" not in headers:
            headers["Authorization"] = f"Bearer {self.settings.openai_api_key.get_secret_value() or 'dummy'}"
        return headers

    def _label_models(self, models: list) -> list:
        mode = image_mode(self.settings)
        for r in models:
            r["is_default_active"] = r["model"] == self.get_model()
            # The model that actually reads photos: the default one in native
            # mode, the describing one in describe mode, none when off.
            r["is_vision_active"] = (
                r["is_default_active"]
                if mode == "native"
                else mode == "describe" and r["model"] == self.settings.vision_model
            )
            r["label"] = (
                f"{'✅ ' if r['is_default_active'] else ''}{'👁️‍🗨️ ' if r['is_vision_active'] else ''}{r['model']}"
            )
        return models

    # Context window

    async def get_context_length(self) -> Optional[int]:
        """The server's context window for the active model, when it advertises one.

        Settings win, then a cached value, then a lookup. A successful response
        that carries no window is cached as unknown; a timeout or an auth
        failure is not cached, so fixing the server or its credentials triggers
        a fresh lookup. Values derived from Ollama metadata (rather than the
        running model or an explicit num_ctx) are provisional and expire, since
        a cold model reports training capacity instead of the served window.
        """
        if self.settings.context_length > 0:
            return self.settings.context_length

        key = self._context_length_key()
        cache = self.bot_data.setdefault("context_lengths", {})
        cached = cache.get(key)
        if isinstance(cached, tuple):
            length, expires = cached
            if time() < expires:
                return length
            cache.pop(key, None)
        elif key in cache:
            return cached

        try:
            if self.settings.llm_provider == "openai":
                length, provisional = await self._openai_context_length()
            else:
                length, provisional = await self._ollama_context_length()
        except Exception as error:
            logger.debug("Could not detect the context length (%s); will retry", error)
            return None

        cache[key] = (length, time() + 60) if provisional else length
        return length

    def _context_length_key(self) -> tuple:
        provider = self.settings.llm_provider
        endpoint = (self.settings.openai_base_url if provider == "openai" else self.settings.ollama_url).rstrip("/")
        key = self.settings.openai_api_key.get_secret_value() if provider == "openai" else ""
        headers = tuple(sorted(self.settings.llm_headers.items()))
        # Credentials and headers belong in the key: a 401 or a wrong endpoint
        # must not leave a stale "unknown" cached against the fixed settings.
        return provider, endpoint, self.get_model(), hash(headers), hash(key)

    async def get_context_budget(self) -> int:
        """The token budget compaction works against."""
        return await self.get_context_length() or DEFAULT_CONTEXT_LENGTH

    def settled_context_budget(self) -> int | None:
        """The budget once settings or an earlier lookup settled it, else None. Never a lookup."""
        if self.settings.context_length > 0:
            return self.settings.context_length
        cache = self.bot_data.get("context_lengths", {})
        key = self._context_length_key()
        # A server that advertises no window is cached as unknown and gets the
        # default; a timeout or auth failure is not cached at all.
        if key not in cache:
            return None
        cached = cache[key]
        if isinstance(cached, tuple):
            # A provisional value past its time is due for a fresh lookup, which
            # may answer differently: not settled.
            if time() >= cached[1]:
                return None
            cached = cached[0]
        return cached or DEFAULT_CONTEXT_LENGTH

    def known_context_budget(self) -> int:
        """The budget as far as it is already known: settings or the cache, never a lookup."""
        if self.settings.context_length > 0:
            return self.settings.context_length
        cached = self.bot_data.get("context_lengths", {}).get(self._context_length_key())
        if isinstance(cached, tuple):
            # Provisional values expire for compaction; a stale one still sizes a tool result.
            cached = cached[0]
        return cached or DEFAULT_CONTEXT_LENGTH

    def chat_input_room(self, window: int) -> int:
        """Tokens of ``window`` left for input after the chat output reservation; never raises."""
        return max(0, window - (self.settings.generation_for("chat").max_output_tokens or 0))

    async def _openai_context_length(self) -> tuple[Optional[int], bool]:
        async with httpx.AsyncClient(
            headers=self._openai_headers(),
            timeout=min(self.settings.llm_timeout, 10.0),
        ) as client:
            response = await client.get(f"{self.settings.openai_base_url.rstrip('/')}/models")
        if not response.is_success:
            if response.status_code in {404, 405, 501}:
                # The route does not exist here; that will not change.
                return None, False
            raise RuntimeError(f"the model list returned HTTP {response.status_code}")

        for entry in response.json().get("data") or []:
            if not isinstance(entry, dict) or entry.get("id") != self.get_model():
                continue
            # Runtime limits first: a training window can be larger than the
            # window the server was started with.
            for field in (
                "context_length",
                "max_model_len",
                "max_context_length",
                "loaded_context_length",
                "max_input_tokens",
            ):
                length = _positive_int(entry.get(field))
                if length:
                    return length, False
            meta = entry.get("meta")
            if isinstance(meta, dict):
                for field in ("n_ctx", "n_ctx_train"):
                    length = _positive_int(meta.get(field))
                    if length:
                        return length, False
            top_provider = entry.get("top_provider")
            if isinstance(top_provider, dict):
                length = _positive_int(top_provider.get("context_length"))
                if length:
                    return length, False
            return None, False
        return None, False

    async def _ollama_context_length(self) -> tuple[Optional[int], bool]:
        base = self.settings.ollama_url.rstrip("/")
        timeout = min(self.settings.llm_timeout, 10.0)
        async with httpx.AsyncClient(headers=self.settings.llm_headers, timeout=timeout) as client:
            running = await client.get(f"{base}/api/ps")
            if not running.is_success and running.status_code not in {404, 405, 501}:
                raise RuntimeError(f"the running model list returned HTTP {running.status_code}")
            if running.is_success:
                # The loaded model reports the window it was actually started with.
                for model in running.json().get("models") or []:
                    if not isinstance(model, dict):
                        continue
                    if (model.get("model") or model.get("name")) == self.get_model():
                        length = _positive_int(model.get("context_length"))
                        if length:
                            return length, False
            shown = await client.post(f"{base}/api/show", json={"name": self.get_model()})
        if not shown.is_success:
            if shown.status_code in {404, 405, 501}:
                return None, False
            raise RuntimeError(f"the model details returned HTTP {shown.status_code}")

        data = shown.json()
        # An explicit num_ctx is the window the user configured. The
        # architecture's context_length is training capacity, which is only an
        # upper bound and can be far above what the server actually serves.
        for line in str(data.get("parameters") or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "num_ctx":
                length = _positive_int(parts[1])
                if length:
                    return length, False
        info = data.get("model_info") or {}
        lengths = [
            length
            for key, value in info.items()
            if key.endswith(".context_length")
            for length in [_positive_int(value)]
            if length
        ]
        if lengths:
            # Provisional: a cold model reports what it was trained for.
            return max(lengths), True
        return None, False

    # Token counting

    async def count_context_tokens(self) -> int:
        """Count the prompt the next chat request would send.

        The count comes from the model server, not a local tokenizer. When the
        context has not changed since the last count, the cached value is
        returned without another request. If the server cannot report a count,
        a local estimate is returned and ``token_count_is_exact`` is False.
        """
        started = monotonic()
        self._refresh_model_if_settings_changed()
        messages = await self._current_context_messages()
        fingerprint = self._token_count_fingerprint(messages)
        cached = self.conversation_data.get("token_count")
        if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
            cached_tokens = cached.get("tokens")
            if isinstance(cached_tokens, int):
                logger.debug(
                    "Context token count source=cache tokens=%d elapsed_ms=%.0f",
                    cached_tokens,
                    (monotonic() - started) * 1000,
                )
                return cached_tokens

        tokens = None
        exact = True
        source = "input_tokens_endpoint"
        # A count of an already oversized prompt must not become an inference
        # probe. The same preflight automatic compaction uses applies to manual
        # /tokens and /compact counts; return the conservative local estimate.
        budget = await self.get_context_budget()
        schemas = self._visible_tool_schemas()
        estimate = self._estimate_token_count(messages, include_tools=bool(schemas))
        if estimate > budget:
            # Only a prompt over the full window is certainly oversized; an
            # estimate between 90% and 100% must still go through the exact
            # confirmation path in prompt_exceeds.
            source = "local_estimate"
            tokens = estimate
            exact = False
        elif self.settings.llm_provider == "openai":
            # Free on OpenAI and any server that implements it; Ollama does not.
            tokens = await self._count_with_openai_endpoint(messages)
        if tokens is None:
            try:
                source = "inference_probe"
                tokens = await self._probe_token_count(messages)
            except Exception:
                logger.warning("Exact token count failed; using a local estimate", exc_info=True)
                source = "local_estimate"
                tokens = self._estimate_token_count(messages, include_tools=True)
                exact = False

        self.conversation_data["token_count"] = {"fingerprint": fingerprint, "tokens": tokens, "exact": exact}
        logger.debug(
            "Context token count source=%s tokens=%d elapsed_ms=%.0f",
            source,
            tokens,
            (monotonic() - started) * 1000,
        )
        return tokens

    def estimate_tokens(self, text: str) -> int:
        """The local conservative estimate for one piece of text (catalog budgeting, limits)."""
        return _estimate_text_tokens(text)

    def _estimate_token_count(self, messages: list[BaseMessage], *, include_tools: bool = False) -> int:
        """A dependency-free fallback; conservative for non-ASCII text."""
        text = "\n".join(prompt_history_text(message) for message in messages)
        if include_tools:
            text += json.dumps(self._visible_tool_schemas(), ensure_ascii=False)
        # Image blocks are pixels, not text; estimate them from their size.
        patch = self.settings.image_patch_px
        return _estimate_text_tokens(text) + sum(message_image_tokens(message, patch) for message in messages)

    @property
    def token_count_is_exact(self) -> bool:
        cached = self.conversation_data.get("token_count")
        return bool(isinstance(cached, dict) and cached.get("exact"))

    def _token_count_fingerprint(self, messages: list[BaseMessage]) -> tuple:
        # The snapshot's clock changes on every update without changing the
        # size (the timestamp has a fixed width), so it must not defeat reuse.
        return (
            *self._model_config(self.get_model()),
            tuple(
                (m.type, getattr(m, "name", None), _VOLATILE_TIME.sub("", prompt_history_text(m)), image_signature(m))
                for m in messages
            ),
            repr(self._visible_tool_schemas()),
        )

    async def prompt_exceeds(self, estimate: int, budget: int, ratio: float = 0.9) -> bool:
        """Whether the current prompt is over ``ratio`` of the window.

        An estimate between the line and the full window is confirmed by an
        exact count before a turn fails on it, because the estimate
        deliberately errs high. Above the window it is not: probing an
        oversized prompt costs a request, and a server that silently truncates
        (Ollama) would report a count that looks like it fits.
        """
        if estimate <= budget * ratio:
            return False
        if estimate > budget:
            return True
        try:
            tokens = await self.count_context_tokens()
        except Exception:
            logger.warning("Could not confirm the prompt size; using the estimate", exc_info=True)
            return True
        return not self.token_count_is_exact or tokens > budget * ratio

    async def _count_with_openai_endpoint(self, messages: list[BaseMessage]) -> int | None:
        """Use ``/responses/input_tokens`` when the server has it, which costs nothing."""
        # This endpoint's Responses projection would omit Chat Completions tool
        # calls/results. Use the exact chat probe instead of undercounting them.
        if self._visible_tool_schemas() or any(getattr(m, "tool_calls", None) or m.type == "tool" for m in messages):
            return None
        # The text projection below would drop images and undercount them.
        if has_image_blocks(messages):
            return None
        endpoint = self.settings.openai_base_url.rstrip("/")
        unavailable = self.bot_data.setdefault("token_count_unavailable", set())
        if endpoint in unavailable:
            return None

        instructions = []
        input_items = []
        for message in messages:
            text = history_text(message)
            if message.type == "system":
                instructions.append(text)
            elif message.type == "human":
                input_items.append({"role": "user", "content": text})
            elif message.type == "ai":
                input_items.append({"role": "assistant", "content": text})

        payload = {"model": self.get_model(), "input": input_items}
        if instructions:
            payload["instructions"] = "\n\n".join(instructions)

        url = f"{endpoint}/responses/input_tokens"
        try:
            async with httpx.AsyncClient(
                headers=self._openai_headers(),
                # A server without this endpoint should not hold up /tokens.
                timeout=min(self.settings.llm_timeout, 10.0),
            ) as client:
                response = await client.post(url, json=payload)
            if not response.is_success:
                # Forget only endpoints that clearly do not implement the route;
                # transient failures are retried on the next uncached call.
                if response.status_code in {404, 405, 501}:
                    unavailable.add(endpoint)
                logger.debug("Token count endpoint returned %s; using a probe instead", response.status_code)
                return None
            tokens = response.json().get("input_tokens")
        except Exception as error:
            logger.debug("Token count endpoint unavailable (%s); using a probe instead", error)
            return None
        return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0 else None

    async def _probe_token_count(self, messages: list[BaseMessage]) -> int:
        """Ask the model for one token and read the prompt count it reports."""
        model = self.bot_llm
        schemas = self._visible_tool_schemas()
        if schemas:
            model = model.bind_tools(schemas)
        probe_model = self.bind_cache(model, "token_probe")
        if self.settings.llm_provider == "ollama":
            probe = probe_model.bind(options={"num_predict": 1})
        elif self._uses_responses_api():
            # LangChain turns max_tokens into the Responses API's max_output_tokens.
            probe = probe_model.bind(max_tokens=1)
        else:
            # ChatOpenAI rewrites max_tokens to max_completion_tokens, which
            # Ollama ignores, so put max_tokens straight into the request body.
            probe = probe_model.bind(extra_body={"max_tokens": 1})

        try:
            response = await probe.ainvoke(messages)
        except Exception as error:
            if self.settings.llm_provider != "openai" or getattr(error, "status_code", None) != 400:
                raise
            if self._uses_responses_api():
                # Some Responses models reject a one-token cap.
                response = await probe_model.bind(extra_body={"max_output_tokens": 16}).ainvoke(messages)
            else:
                # Newer OpenAI models only accept max_completion_tokens.
                response = await probe_model.bind(extra_body={"max_completion_tokens": 16}).ainvoke(messages)

        record_usage(self, "token_probe", response)
        tokens = (getattr(response, "usage_metadata", None) or {}).get("input_tokens")
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
            raise RuntimeError("the model server did not report prompt tokens")
        return tokens

    def _uses_responses_api(self) -> bool:
        explicit = getattr(self.bot_llm, "use_responses_api", None)
        if isinstance(explicit, bool):
            return explicit
        check = getattr(self.bot_llm, "_use_responses_api", None)
        if not callable(check):
            return False
        try:
            return bool(check({}))
        except Exception:
            return False

    def _message_pressure(self) -> bool:
        """Whether the configured message cap is close enough to compact first.

        A zero cap means the token budget is the only guardrail. With a positive
        cap, compacting at 80% keeps the cap a true safety net instead of the
        routine way old messages disappear.
        """
        cap = self.settings.compaction_max_messages
        return cap > 0 and len(self.chat_message_history) >= max(1, math.ceil(cap * 0.8))

    async def maybe_compact(self, *, for_chat: bool = True) -> bool:
        """Compact the history when the next request would approach the budget.

        Returns True when a compaction happened. Any failure leaves the
        transcript in place where possible, and the request is still made to fit
        by dropping the oldest messages as a last resort.

        Photos waiting for a description are described first (describe mode
        only), so the estimate and the next request see the final text.
        """
        try:
            try:
                await describe_pending_images(self)
            except Exception:
                logger.warning("Describing pending photos failed", exc_info=True)
            # Restored media, edits and passive ingestion can leave history over
            # the request cap without going through save_user_message().
            self._enforce_image_cap()
            if not self.settings.compaction_enabled:
                self.conversation_data.pop("artifact_compaction_pending", None)
                self._enforce_history_cap()
                return False
            if not self.chat_message_history:
                return False

            budget = await self.get_context_budget()
            threshold = self.settings.compaction_threshold
            reply_limit = min(int(budget * 0.9), self.generation_input_budget("chat", budget)) if for_chat else budget
            trigger = min(budget * threshold, reply_limit)
            message_pressure = self._message_pressure()
            artifact_pressure = self.conversation_data.get("artifact_compaction_pending") or (
                _retained_source_chars(self.chat_message_history) > MAX_RETAINED_ARTIFACT_CHARS
            )
            history_pressure = message_pressure or artifact_pressure
            messages = await self._current_context_messages()
            estimate = (
                self.generation_prompt_tokens("chat", messages, include_tools=True)
                if for_chat
                else self._estimate_token_count(messages, include_tools=True)
            )
            # A cheap preflight that scales with the configured threshold. Fixed
            # tool-schema overhead alone must not buy a counting probe while the
            # whole prompt still fits under the threshold: no conversation turn
            # can be compacted into a smaller tool list. Once schemas plus
            # messages exceed it, though, dropping older history is what makes
            # the turn fit, so fall through. The real window and the exact count
            # are resolved past this point.
            if not history_pressure and self._estimate_token_count(messages) < trigger * 0.5 and estimate <= trigger:
                return False

            # A one-token counting probe is itself an inference request. Do
            # not send an already oversized prompt merely to discover its
            # exact size; compact using the conservative estimate instead.
            # Message pressure also skips the probe: the point is to summarize
            # before the cap, not to prove that a small transcript is small.
            if history_pressure or estimate > reply_limit:
                tokens = estimate
            else:
                tokens = await self.count_context_tokens()
            token_pressure = tokens > trigger
            if not history_pressure and not token_pressure:
                return False

            logger.debug(
                "Automatic compaction triggered: tokens=%d estimate=%d budget=%d threshold=%.2f "
                "message_pressure=%s artifact_pressure=%s",
                tokens,
                estimate,
                budget,
                threshold,
                message_pressure,
                artifact_pressure,
            )
            compacted = False
            started = monotonic()
            try:
                result = await self.compact()
                compacted = bool(result.get("compacted"))
            except Exception as error:
                logger.warning(
                    "Context compaction failed after %.1fs (%s); dropping the oldest messages if needed",
                    monotonic() - started,
                    type(error).__name__,
                    exc_info=True,
                )
            self.conversation_data.pop("artifact_compaction_pending", None)
            # Recheck the smaller prompt after success. On failure, crossing
            # the advisory threshold is not a reason to discard usable history.
            if for_chat:
                if compacted:
                    tokens = self.generation_prompt_tokens(
                        "chat", await self._current_context_messages(), include_tools=True
                    )
                if tokens > reply_limit:
                    await self._trim_to_budget(reply_limit)
            return compacted
        except Exception:
            logger.warning("Context compaction check failed; keeping the transcript", exc_info=True)
            self._enforce_history_cap()
            return False
        finally:
            # The hard cap must hold if summarization is skipped, fails, or is
            # cancelled by the turn deadline.
            self._enforce_artifact_history_cap()

    async def compact(self) -> dict:
        """Fold the oldest messages into the running summary.

        The most recent ``compaction_keep_messages`` messages stay verbatim so
        the reply still sees the immediate conversation exactly, as does every
        entry a turn not done yet holds (``debounce.pending_input_ids``): its
        decision and its answer read its whole batch as stored (rule 3).
        """
        history = list(self.chat_message_history)
        if len(history) <= 1:
            return {"compacted": False, "evicted": 0, "kept": len(history), "summary": self.context_summary}

        # Keep the configured tail, but always leave at least one message to
        # summarize; a forced compaction on a short history still makes progress.
        keep = max(1, min(self.settings.compaction_keep_messages, len(history) - 1))

        cut = safe_cut(history, len(history) - keep)
        pending = pending_input_ids(self)
        held = [item for item in history[:cut] if pending and _holds_input(item, pending)]
        evicted = [item for item in history[:cut] if all(item is not entry for entry in held)]
        if not evicted:
            return {"compacted": False, "evicted": 0, "kept": len(history), "summary": self.context_summary}
        max_chars = self.settings.compaction_summary_max_chars
        budget = await self.get_context_budget()
        trace_id = uuid4().hex[:12]
        started = monotonic()
        # A correction folded in after its message left is all the summary
        # gets of the edited text, so it is folded in whole.
        folded = self.project_history(whole_corrections(evicted, history))
        summary, chunk_number = await self._compact_chunks(folded, budget, max_chars, trace_id)

        # The prompt prefix changes here anyway, so this is where older photos
        # are detached without costing an extra cache miss.
        kept, detached = detach_images(
            [*held, *history[cut:]],
            self.settings.image_history_limit,
            preserve_pending=True,
            max_attached=self.settings.image_max_attached or None,
            keep_still_pending=True,
        )
        if detached:
            logger.info("Detached %s older photos during compaction", detached)
        self.chat_message_history = kept
        self.context_summary = summary
        self.conversation_data["context_compaction"] = {
            "evicted": len(evicted),
            "kept": len(history) - len(evicted),
            "at": time(),
        }
        self.conversation_data.pop("token_count", None)
        logger.info(
            "Compacted %s messages into a %s character summary (trace=%s chunks=%d elapsed_ms=%.0f)",
            len(evicted),
            len(summary),
            trace_id,
            chunk_number,
            (monotonic() - started) * 1000,
        )
        return {"compacted": True, "evicted": len(evicted), "kept": len(history) - len(evicted), "summary": summary}

    async def _compact_chunks(self, remaining: list, budget: int, max_chars: int, trace_id: str) -> tuple[str, int]:
        remaining = self.project_history(remaining)
        summary = self.context_summary
        chunk_number = 0
        splits = 0
        retry_capacity = budget
        deadline = self.settings.generation_for("compaction").timeout or self.settings.llm_timeout
        # Keep the whole transaction, including retries, inside one deadline.
        async with asyncio.timeout(deadline):
            while remaining:
                capacity = min(self._chunk_capacity(budget, summary, max_chars), retry_capacity)
                chunk, tail = self._take_summary_chunk(remaining, capacity)
                chunk_number += 1
                try:
                    summary = await self._summarize_chunk(
                        summary, chunk, max_chars, trace_id=f"{trace_id}/{chunk_number}"
                    )
                except _SummaryOutputLimit:
                    size = sum(_estimate_text_tokens(history_text(message)) for message in chunk)
                    if splits >= MAX_COMPACTION_SPLITS or size < 2 or capacity <= 1:
                        raise
                    splits += 1
                    retry_capacity = max(1, min(capacity - 1, size // 2))
                    logger.debug(
                        "Retrying compaction trace=%s with chunk estimate capped at %d", trace_id, retry_capacity
                    )
                else:
                    remaining = tail
        return summary, chunk_number

    async def _summarize_chunk(self, previous: str, messages: list, max_chars: int, *, trace_id: str) -> str:
        system_prompt = self._compaction_system_prompt(max_chars)
        transcript = "\n".join(f"[{message.type}] {history_text(message)}" for message in messages)
        user_prompt = (
            f"Previous summary:\n{previous or '(none yet)'}\n\nTranscript to merge into the summary:\n{transcript}"
        )
        prompt = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        request = self.generation_request(self.bot_llm, "compaction")
        controls = request.controls
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Compaction request trace=%s model=%s messages=%d input_chars=%d estimated_input_tokens=%d "
                "summary_char_target=%d transport_timeout_s=%.1f deadline_s=%s reasoning=%s max_output_tokens=%s",
                trace_id,
                self.get_model(),
                len(messages),
                len(system_prompt) + len(user_prompt),
                _estimate_text_tokens(system_prompt) + _estimate_text_tokens(user_prompt),
                max_chars,
                self.settings.llm_timeout,
                controls.timeout,
                controls.reasoning or "default",
                controls.max_output_tokens or None,
            )
        started = monotonic()
        try:
            response = await request.ainvoke(prompt)
        except Exception as error:
            logger.debug(
                "Compaction request failed trace=%s elapsed_ms=%.0f error_type=%s",
                trace_id,
                (monotonic() - started) * 1000,
                type(error).__name__,
            )
            raise
        elapsed_ms = (monotonic() - started) * 1000
        usage = record_usage(self, "compaction", response)
        text = message_text(response)
        metadata = response.response_metadata
        reason = trace_finish_reason(
            metadata.get("normalized_finish_reason") or metadata.get("finish_reason") or metadata.get("done_reason")
        )
        logger.debug(
            "Compaction response trace=%s elapsed_ms=%.0f finish_reason=%s visible_chars=%d usage=%s",
            trace_id,
            elapsed_ms,
            reason,
            len(text),
            usage or {},
        )
        if message_refused(response):
            raise RuntimeError("the model refused to summarize the transcript")
        if output_was_truncated(response):
            raise _SummaryOutputLimit("the model reached its output limit before finishing the summary")
        summary = strip_internal_envelope(text).strip()
        if not summary:
            raise RuntimeError("the model returned an empty summary")
        return summary[:max_chars]

    def _compaction_system_prompt(self, max_chars: int) -> str:
        prompt = self.settings.system_prompts.compaction.replace("{MAX_CHARS}", str(max_chars))
        if cap := self.settings.generation_for("compaction").max_output_tokens:
            # Leave room for the model to end naturally instead of hitting the
            # hard cap. An exhaustive digest of a long transcript cannot fit.
            target = max(1, min(max_chars // 4, cap // 2))
            prompt += f" Finish the handoff in at most {target} tokens; do not fill the output budget."
        return prompt

    def _chunk_capacity(self, budget: int, summary: str, max_chars: int) -> int:
        """Tokens available for one summarization transcript."""
        instructions = _estimate_text_tokens(self._compaction_system_prompt(max_chars))
        output = self.settings.generation_for("compaction").max_output_tokens or min(
            max_chars // 4, max(1, budget // 4)
        )
        capacity = budget - instructions - _estimate_text_tokens(summary) - output - 64
        if capacity < 128:
            raise RuntimeError("no room to summarize inside the context window")
        return capacity

    @staticmethod
    def _take_summary_chunk(messages: list, limit: int) -> tuple[list, list]:
        """Take one chunk from the front, splitting an oversized first message."""
        chunk = []
        tokens = 0
        for index, message in enumerate(messages):
            text = history_text(message)
            size = _estimate_text_tokens(text)
            if size > limit:
                pieces = _split_text(text, limit)
                if chunk:
                    return chunk, messages[index:]
                # Keep the speaker: the bot's long text must not be summarized
                # as if a user wrote it.
                role = AIMessage if isinstance(message, AIMessage) else HumanMessage
                rest = [role(content=piece) for piece in pieces[1:]] + messages[index + 1 :]
                return [role(content=pieces[0])], rest
            if chunk and tokens + size > limit:
                return chunk, messages[index:]
            chunk.append(message)
            tokens += size
        return chunk, []

    async def _trim_to_budget(self, limit: int) -> None:
        """Drop context until the complete rendered prompt fits the window.

        The summary is shrunk first because it is the cheapest thing to lose.
        This is the last resort after a compaction that could not free enough,
        or a summarizer that failed: it trades old context for a request the
        server can still accept.
        """
        history = self.chat_message_history
        original_summary = self.context_summary
        include_tools = bool(self._visible_tool_schemas())

        def estimate(messages) -> int:
            # Count history as it is sent, attached photos included; without
            # tools the actual request projects tool events into plain prose.
            projected = self.project_history(messages)
            if not include_tools:
                projected = plain_history(projected)
            return self.generation_prompt_tokens("chat", self._prompt_projection(projected))

        async def overhead() -> int:
            full = self.generation_prompt_tokens(
                "chat", await self._current_context_messages(), include_tools=include_tools
            )
            return max(0, full - estimate(history))

        # The newest message stays whatever happens, so the summary must leave
        # room for it as well as for the system prompt. Pending input (the
        # message a live turn is answering) is never dropped either: if it and
        # the newest tool transaction cannot fit, leave the history intact and
        # let the caller's optional-tool fallback try first.
        groups = history_groups(history)
        fits = False
        pending = pending_input_ids(self)
        reply_id = active_reply_target_id(self)
        reply_ids = {reply_id} if reply_id is not None else set()
        current_ids = pending - reply_ids
        # The current turn's pending input protects a suffix through the newest
        # group. An older replied-to media entry is protected on its own, so
        # unrelated complete groups between it and the current request can still
        # be removed while keeping chronological order.
        suffix_start = max(0, len(groups) - 1)
        for index, group in enumerate(groups[:-1]):
            if current_ids and any(_holds_input(item, current_ids) for item in group):
                suffix_start = index
                break
        protected = set(range(suffix_start, len(groups)))
        if reply_ids:
            for index, group in enumerate(groups):
                if index not in protected and any(_holds_input(item, reply_ids) for item in group):
                    protected.add(index)
        protected_messages = [item for index, group in enumerate(groups) if index in protected for item in group]

        async def rendered_protected() -> int:
            saved = self.chat_message_history
            try:
                self.chat_message_history = protected_messages
                return self.generation_prompt_tokens(
                    "chat", await self._current_context_messages(), include_tools=include_tools
                )
            finally:
                self.chat_message_history = saved

        removed_count = 0
        try:
            # The summary must leave room for every protected group, rendered
            # exactly rather than through independently rounded estimates.
            protected_tokens = await rendered_protected() if groups else 0
            while self.context_summary and protected_tokens > limit:
                summary = self.context_summary
                self.context_summary = summary[: len(summary) // 2]
                protected_tokens = await rendered_protected()
            if protected_tokens > limit:
                return  # Irreducible prompt: discarding any unprotected messages would not help.
            base = await overhead()
            retained = list(history)
            remove_queue = [index for index in range(len(groups)) if index not in protected]
            while remove_queue and base + estimate(retained) > limit:
                index = remove_queue.pop(0)
                removed_ids = {id(item) for item in groups[index]}
                retained = [item for item in retained if id(item) not in removed_ids]
                removed_count += len(groups[index])
            if removed_count:
                self.chat_message_history = retained
            final = self.generation_prompt_tokens(
                "chat", await self._current_context_messages(), include_tools=include_tools
            )
            # If local estimation was slightly optimistic, keep removing the
            # next eligible complete group until the rendered prompt verifies fit.
            while final > limit and remove_queue:
                index = remove_queue.pop(0)
                removed_ids = {id(item) for item in groups[index]}
                retained = [item for item in retained if id(item) not in removed_ids]
                removed_count += len(groups[index])
                self.chat_message_history = retained
                final = self.generation_prompt_tokens(
                    "chat", await self._current_context_messages(), include_tools=include_tools
                )
            fits = final <= limit
            if not fits:
                logger.warning("The context still estimates %s tokens over the window", final - limit)
        finally:
            if not fits:
                self.chat_message_history = history
                self.context_summary = original_summary
        if fits and (removed_count or self.context_summary != original_summary):
            self.conversation_data.pop("token_count", None)
        if fits and removed_count:
            logger.warning("Dropped %s messages to fit the context window", removed_count)

    def _enforce_history_cap(self) -> None:
        """Bound memory when compaction is off or failed.

        A zero cap disables this safety net entirely; startup validation then
        requires compaction to be enabled so the token guardrail remains. An
        entry a turn not done yet holds (its own message, or one of the batch
        it combined: ``debounce.pending_input_ids``) is kept beyond the cap
        until that turn is done: its decision and its answer read the whole
        batch, extracted file text and transcripts included (rule 3).
        """
        history = self.chat_message_history
        cap = self.settings.compaction_max_messages
        if cap > 0 and len(history) > cap:
            cut = safe_cut(history, len(history) - cap)
            pending = pending_input_ids(self)
            kept = [item for item in history[:cut] if pending and _holds_input(item, pending)]
            if len(kept) == cut:
                return
            self.chat_message_history = kept + history[cut:]
            self.conversation_data.pop("token_count", None)
            logger.warning("History exceeded %s messages; dropped the oldest ones", cap)

    def _enforce_artifact_history_cap(self) -> bool:
        """Drop the oldest full-source copies without removing transcript entries."""
        history = self.chat_message_history
        total = _retained_source_chars(history)
        if total <= MAX_RETAINED_ARTIFACT_CHARS:
            return False
        evicted = 0
        # Excerpts and receipts stay intact, even when a single batch contains
        # more full source than the cap allows.
        for index, entry in enumerate(history):
            if total <= MAX_RETAINED_ARTIFACT_CHARS:
                break
            artifact = entry.additional_kwargs.get(ARTIFACT_SOURCE)
            if not isinstance(artifact, ArtifactSource):
                continue
            kwargs = {key: value for key, value in entry.additional_kwargs.items() if key != ARTIFACT_SOURCE}
            history[index] = entry.model_copy(update={"additional_kwargs": kwargs})
            total -= len(artifact.source)
            evicted += 1
        logger.warning(
            "Retained artifact source exceeded %d characters; evicted %d full-source copies",
            MAX_RETAINED_ARTIFACT_CHARS,
            evicted,
        )
        return True

    def add_agent_system_prompt(
        self, messages: list, *, tool_names: set[str] | None = None, include_catalog: bool = True
    ) -> None:
        """Insert the agent guidance and trailing skill catalog shared by request and counting."""
        schemas = self._visible_tool_schemas()
        names = (
            set(tool_names)
            if tool_names is not None
            else {(schema.get("function") or {}).get("name") for schema in schemas if isinstance(schema, dict)}
        )
        skills_on = bool(getattr(self.settings, "skills_enabled", True))
        messages.insert(
            1,
            SystemMessage(
                content=agent_system_prompt(
                    speech=bool(getattr(self.settings, "speech_base_url", "").strip()),
                    image_generation="generate_image" in names and bool(self.settings.image_generation_provider),
                    image_editing="edit_image" in names and self.settings.image_edit_enabled,
                    describe=image_mode(self.settings) != "off",
                    source="inspect_source" in names,
                    skills=skills_on and "use_skill" in names,
                    manage_skills=skills_on and "propose_skill_change" in names,
                    disabled=getattr(self.settings, "disabled_tools", ()),
                )
            ),
        )
        catalog = self.conversation_data.get("skill_catalog_prompt") if include_catalog else None
        if (
            skills_on
            and isinstance(catalog, str)
            and catalog
            and ("use_skill" in names or "propose_skill_change" in names)
        ):
            messages.append(SystemMessage(content=catalog))

    async def _current_context_messages(self) -> list:
        schemas = self._visible_tool_schemas()
        has_tools = bool(schemas)
        messages = self.get_templated_messages(tool_history=has_tools).format_messages(
            **(await self.get_system_template_dict())
        )
        if has_tools:
            self.add_agent_system_prompt(messages)
            if (
                bool(getattr(self.settings, "skills_enabled", True))
                and "skill_catalog_prompt" not in self.conversation_data
            ):
                # No active turn pinned a snapshot (standalone /tokens or
                # compaction before a turn). Rebuild the catalog for the current
                # scope so the counted prompt matches the next agent request.
                names = {(schema.get("function") or {}).get("name") for schema in schemas if isinstance(schema, dict)}
                if "use_skill" in names or "propose_skill_change" in names:
                    from .skills import standalone_skill_catalog_prompt

                    catalog = await standalone_skill_catalog_prompt(self, can_use="use_skill" in names)
                    if catalog:
                        messages.append(SystemMessage(content=catalog))
        return messages

    def media_available(self, identifier: int) -> bool:
        """Whether a message still has at least one pixel block after a cap pass."""
        for item in self.chat_message_history:
            metadata = item.additional_kwargs.get("telegram") or {}
            if item.type != "human" or metadata.get("kind") == "chat_event":
                continue
            album_ids = item.additional_kwargs.get("album_message_ids") or []
            images = message_images(item)
            if identifier in album_ids:
                # Older entries can be missing a non-image member's slot. None
                # of their remaining images can be safely attributed by index.
                return len(album_ids) == len(images) and bool(record_data(images[album_ids.index(identifier)]))
            if metadata.get("message_id") == identifier:
                return any(record_data(image) for image in images)
        return False

    async def ensure_reply_target(self) -> bool:
        """Put the media the user replied to back in front of the prompt.

        Compaction, token trimming or the message cap may remove the target
        between ingestion and the model request. Telegram still carries the
        media object, so re-add a compact copy just before the current message.
        """
        from .gifs import load_animations, message_animation
        from .images import image_mode, load_photos

        reply = self.conversation_data.get("reply_target")
        identifier = getattr(reply, "message_id", None)
        if reply is None or type(identifier) is not int or not self.in_conversation(reply):
            return False
        history = self.chat_message_history
        saw_media_entry = False
        for item in history:
            metadata = item.additional_kwargs.get("telegram") or {}
            # An assistant delivery receipt shares the ID but has no media to refresh.
            if item.type != "human" or metadata.get("kind") == "chat_event":
                continue
            album_ids = item.additional_kwargs.get("album_message_ids") or []
            if metadata.get("message_id") == identifier or identifier in album_ids:
                saw_media_entry = True
                if await self.refresh_replied_media(reply):
                    return True
        if saw_media_entry:
            # The real entry exists but could not be refreshed; inserting a
            # second copy would duplicate the same message ID.
            return False
        receipt = self.conversation_data.get("message_edits", {}).get(identifier)
        if receipt:
            # The target can be evicted while a reply quoting its old version waits.
            if not receipt_matches(receipt, reply):
                return False
        event = self.make_user_message(reply, include_command=True)
        if event is None:
            return False
        if message_animation(reply) is not None:
            records = await load_animations([reply], self.settings, image_mode(self.settings))
        else:
            records = await load_photos([reply], self.settings)
        if not records or not any(record_data(record) for record in records):
            return False
        event = with_images(event, records)
        event.additional_kwargs["media_pending"] = True
        position = len(history)
        for index in range(len(history) - 1, -1, -1):
            if isinstance(history[index], HumanMessage):
                position = index
                break
        history.insert(position, event)
        self.conversation_data.pop("token_count", None)
        self._enforce_image_cap(priority_ids={identifier})
        logger.info("Re-inserted replied media %s for the prompt", identifier)
        return self.media_available(identifier)

    async def refresh_replied_media(self, reply) -> bool:
        """Re-open a detached GIF/photo the user just replied to.

        The original message is still in history, but its pixels may have been
        released. Telegram includes the media object in ``reply_to_message``,
        so this is the one case where a detached file can be restored without
        an extra tool.
        """
        from .gifs import load_animations, message_animation
        from .images import load_photos, message_photos

        identifier = getattr(reply, "message_id", None)
        if type(identifier) is not int or not self.in_conversation(reply):
            return False
        history = self.chat_message_history
        for index, item in enumerate(history):
            metadata = item.additional_kwargs.get("telegram") or {}
            if item.type != "human" or metadata.get("kind") == "chat_event":
                continue
            member_ids = item.additional_kwargs.get("album_message_ids") or [metadata.get("message_id")]
            slots = item.additional_kwargs.get("album_media")
            if slots and len(slots) == len(member_ids):
                member_ids = [mid for mid, slot in zip(member_ids, slots, strict=True) if slot == "images"]
            if identifier not in member_ids:
                continue
            images = message_images(item)
            if len(images) != len(member_ids):
                return False
            position = member_ids.index(identifier)
            target = images[position]
            animation = message_animation(reply)
            quoted = [animation] if animation is not None else message_photos(reply, self.settings)
            if not quoted or target.get("type") == "non_image" or is_gif(target) != (animation is not None):
                return False
            # The reply can predate a media edit. Match any quoted rendition:
            # a different image_max_side at restart can select another size of
            # the same photo. Older records without either ID can only match by kind.
            stored_id = target.get("id") or target.get("file_id")
            replaced = stored_id and not any(
                stored_id in (getattr(media, "file_unique_id", None), getattr(media, "file_id", None))
                for media in quoted
            )
            if replaced:
                # A live reply can be the first sight of a replacement. Only
                # advance a cached photo on positive evidence of a newer edit.
                edited = utc_timestamp(getattr(reply, "edit_date", None))
                receipt = self.conversation_data.get("message_edits", {}).get(identifier, {})
                known = max(target.get("edited_at", ""), receipt.get("at", ""))
                if not self.settings.image_edit_enabled or animation is not None or not edited or edited <= known:
                    return False
            elif target.get("description") or record_data(target):
                return True
            if animation is not None:
                records = await load_animations([reply], self.settings, image_mode(self.settings))
            else:
                siblings = images[:position] + images[position + 1 :]
                records = await load_photos([reply], self.settings, retained=siblings)
            if not records or (not replaced and not any(record_data(record) for record in records)):
                # A failed/off-mode refresh must not overwrite a usable still or
                # description. Superseded pixels, however, must never be shown.
                return False
            updated = with_images(item, [*images[:position], *records, *images[position + 1 :]])
            updated.additional_kwargs["media_pending"] = True
            history[index] = updated
            self.conversation_data.pop("token_count", None)
            self._enforce_image_cap(priority_ids={identifier})
            logger.info("Restored media from replied message %s", identifier)
            return self.media_available(identifier)
        return False

    def save_user_message(
        self,
        message: Message,
        *,
        include_command: bool = False,
        album=None,
        images=None,
        audios=None,
        documents=None,
        stickers=None,
    ) -> bool:
        """Append one incoming message; ``images`` are downloaded photo records."""
        event = SectorContext.make_user_message(
            self,
            message,
            include_command=include_command,
            album=album,
            images=images,
            audios=audios,
            documents=documents,
            stickers=stickers,
        )
        # This is the final version, including a queued replacement that left
        # neither a photo nor a caption and therefore produced no history entry.
        for member in album or [message]:
            remember_incoming_media(self, member)
        if event is None:
            return False
        seen = self.conversation_data.setdefault("ingested_messages", [])
        message_id = getattr(message, "message_id", None)
        for item in album or [message]:
            self.remember_message_route(getattr(item, "message_id", None))
        if type(message_id) is int and message_id in seen:
            return True
        # Only newly received messages start a range. A later caption edit
        # or a restored reply target cannot certify an older part of history.
        if self.settings.image_edit_enabled:
            first = min(album, key=lambda item: getattr(item, "message_id", 0)) if album else message
            self.observe_image_history(first)
        for item in album or [message]:
            identifier = getattr(item, "message_id", None)
            if type(identifier) is int and identifier not in seen:
                seen.append(identifier)
        del seen[:-512]
        self.chat_message_history.append(event)
        if images:
            # Metadata only: makes "who sent which GIF when" auditable without
            # putting chat text or pixels in the journal.
            media = []
            for image in images:
                if image.get("type") == "non_image":
                    media.append("non-image album member")
                    continue
                kind = "gif" if is_gif(image) else "photo"
                size = f"{image.get('width')}x{image.get('height')}"
                frames = len(record_data(image))
                media.append(f"{kind} {size} ({frames} frame{'s' if frames != 1 else ''})")
            logger.info("Media in message %s from %s: %s", message_id, event.name, ", ".join(media))
        for record in audios or []:
            # The words are message content, logged like any other text;
            # a failed record carries its error instead.
            if record.get("status") == "transcribed":
                outcome = f"transcribed by {record.get('transcribed_by') or 'a transcription model'}"
                transcript = record.get("transcript")
            else:
                outcome = f"not transcribed ({record.get('error') or 'no transcript'})"
                transcript = None
            logger.info(
                "Audio in message %s from %s: %s, %s%s",
                message_id,
                event.name,
                duration_text(record.get("duration")),
                outcome,
                f": {transcript}" if isinstance(transcript, str) and transcript else "",
            )
        for record in event.additional_kwargs.get("documents") or []:
            # The records actually attached to the event, including derived
            # ones. The file's content is message text and is logged like any
            # other prompt, but the full extracted text is not; the summary is.
            logger.info("Document in message %s from %s: %s", message_id, event.name, document_summary(record))
        for record in message_sticker_records(event):
            # Markers only: sticker artwork is never downloaded, so there are no
            # pixels or extracted words to log here.
            logger.info("Sticker in message %s from %s: %s", message_id, event.name, sticker_marker(record))
        # Messages arrive even when autoreply stays silent, so the cap cannot
        # wait for the reply path.
        self._enforce_history_cap()
        if images:
            self._enforce_image_cap()
        return True

    def _enforce_image_cap(self, priority_ids=None) -> None:
        """Bound attached images (and their memory) even when the bot stays silent.

        Detaching goes down to ``image_history_limit`` in one step, so the
        cache-breaking change happens once rather than on every new image.
        """
        cap = self.settings.image_max_attached
        history = self.chat_message_history
        if not cap or attached_count(history) <= cap:
            return
        priority = set(priority_ids or ())
        reply = self.conversation_data.get("reply_target")
        reply_id = getattr(reply, "message_id", None)
        if type(reply_id) is int:
            priority.add(reply_id)
        kept, detached = detach_images(
            history,
            min(self.settings.image_history_limit, cap),
            preserve_pending=True,
            max_attached=cap,
            keep_still_pending=True,
            priority_ids=priority,
        )
        if kept != history:
            self.chat_message_history = kept
            self.conversation_data.pop("token_count", None)
        if detached:
            logger.info("More than %s images attached; detached %s older ones", cap, detached)

    def project_history(self, messages: list) -> list:
        """Model-facing history projection; hides skill bodies while skills are disabled."""
        if bool(getattr(self.settings, "skills_enabled", True)):
            return messages
        from .skills import project_skill_history

        return project_skill_history(messages)

    def _visible_tool_schemas(self) -> list[dict]:
        """Stored tool schemas without skill tools while the skills feature is off."""
        schemas = self.conversation_data.get("tool_schemas") or []
        if bool(getattr(self.settings, "skills_enabled", True)):
            return schemas
        if not isinstance(schemas, list):
            return []
        return [
            schema
            for schema in schemas
            if isinstance(schema, dict)
            and (schema.get("function") or {}).get("name") not in {"use_skill", "propose_skill_change"}
        ]

    def _prompt_projection(self, messages: list) -> list:
        """Render history as the model receives it, with photos attached in native mode.

        A correction whose message is not among ``messages`` any more is shown
        whole: nothing else holds the rest of its text (``whole_corrections``).
        """
        native = image_mode(self.settings) == "native"
        rendered = [
            render_prompt_message(message, image_editing=self.settings.image_edit_enabled)
            for message in whole_corrections(self.project_history(messages))
        ]
        return [attach_images(message) for message in rendered] if native else rendered

    def message_exists(self, new_message: ChatMessage) -> bool:
        return any(
            existing_message.content == new_message.content and existing_message.type == new_message.type
            for existing_message in self.chat_message_history
        )

    async def get_system_template_dict(self) -> dict:
        username = await self.get_username()
        return {
            "MAX_LEN": MessageLimit.MAX_TEXT_LENGTH,
            "USERNAME": username,
        }

    def get_templated_messages(self, system_prompt=None, num_history=None, *, tool_history=False) -> ChatPromptTemplate:
        system_prompt = system_prompt or self.chat_system_prompt
        included_history = (
            self.chat_message_history
            if num_history is None
            else list(self.chat_message_history)[
                safe_cut(self.chat_message_history, max(0, len(self.chat_message_history) - num_history)) :
            ]
        )
        included_history = self.project_history(included_history)
        if not tool_history:
            included_history = plain_history(included_history)
        # The prompt is text a person can edit (/system, /characterize), so its
        # braces are literal. Only the placeholders every prompt may use stay
        # active; anything else used to raise "Invalid format specifier" on
        # every turn until /clear.
        messages = [SystemMessagePromptTemplate.from_template(template=_escape_prompt_braces(system_prompt))]
        static, dynamic = self.context_metadata_messages()
        if static is not None:
            messages.append(static)
        if self.context_summary:
            # A separate message keeps a user-supplied prompt's braces intact.
            messages.append(SystemMessage(content=f"Summary of the earlier conversation:\n{self.context_summary}"))
        # Retained history comes before changing shared events and the current
        # snapshot so the longest possible prompt prefix stays reusable.
        messages.extend(self._prompt_projection(included_history))
        messages.extend(render_prompt_message(message) for message in self.project_history(self.shared_chat_events()))
        if dynamic is not None:
            messages.append(dynamic)
        suffix = self.conversation_data.get("turn_system_suffix")
        if isinstance(suffix, str) and suffix.strip():
            # A trailing system message keeps the reusable prompt prefix intact.
            messages.append(SystemMessage(content=suffix.strip()))
        return ChatPromptTemplate.from_messages(messages)
