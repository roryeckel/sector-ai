"""Inline-keyboard callbacks for agent replies.

Callback data carries only a random token and an action index::

    sector:<token>:<index>

The registry that maps a token to its chat, topic, message and actions lives in
``bot_data``. It is bounded and expires entries, so old messages cannot keep
acting indefinitely. The callback itself is never trusted for the chat, action
or prompt: all of those come from the stored state.
"""

import logging
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, NetworkError, TelegramError

logger = logging.getLogger(__name__)

CALLBACK_PREFIX = "sector:"
MAX_CALLBACK_BYTES = 64
MAX_ACTIONS = 4
MAX_LABEL_LENGTH = 30
MAX_PROMPT_LENGTH = 500
MAX_REPLY_EXCERPT = 1200
INTERACTION_REGISTRY_KEY = "interaction_registry"
PENDING_ACTIONS_KEY = "pending_reply_actions"
REPLY_DELIVERED_KEY = "interaction_reply_delivered"
ALLOWED_ACTIONS = ("more", "explain", "again", "delete")

EXPIRED_TEXT = "These buttons expired. Ask again."
INVALID_TEXT = "These buttons are not valid in this conversation."
DELETED_TEXT = "Deleted."
DELETE_FAILED_TEXT = "Could not delete that message."

_TOKEN = re.compile(r"^[A-Za-z0-9_-]{8,32}$")
_INDEX = re.compile(r"^[0-3]$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class InteractionAction:
    """One button: the label shown and the action it runs when pressed."""

    label: str
    action: str
    prompt: str | None = None


#: The row attached to an ordinary agent reply when reply buttons are enabled.
DEFAULT_ACTIONS = (
    InteractionAction("More", "more"),
    InteractionAction("Explain", "explain"),
)


@dataclass
class InteractionState:
    """The server-side meaning of one keyboard message."""

    token: str
    chat_id: int | str
    actions: tuple[InteractionAction, ...]
    created_at: float
    message_thread_id: int | None = None
    message_id: int | None = None
    source_user_id: int | None = None
    reply_text: str | None = None


@dataclass(frozen=True)
class InteractionTrigger:
    """A follow-up turn requested by an inline button."""

    action: str
    label: str
    prompt: str | None = None
    reply_text: str | None = None
    message_id: int | None = None


@dataclass
class PreparedMarkup:
    """A keyboard whose registry entry is already stored, ready to send."""

    markup: InlineKeyboardMarkup
    token: str
    registry: "InteractionRegistry"
    actions: tuple[InteractionAction, ...] = ()
    context: object | None = None
    restore_pending: bool = False

    def record_message(self, message) -> None:
        """Remember which message carries the buttons, once Telegram accepts it."""
        self.registry.update(self.token, message_id=getattr(message, "message_id", None))

    def record_reply_text(self, text: str) -> None:
        """Keep the delivered reply for the follow-up prompt, without the full history."""
        if isinstance(text, str) and text.strip():
            self.registry.update(self.token, reply_text=text.strip()[:MAX_REPLY_EXCERPT])

    def discard(self) -> None:
        """Forget the state when its message was never sent.

        A model-requested keyboard is staged again, so a plain-text retry after
        Telegram rejects formatting keeps the buttons the model chose.
        """
        self.registry.discard(self.token)
        if self.restore_pending and self.context is not None:
            self.context.conversation_data[PENDING_ACTIONS_KEY] = self.actions


def _normalize_action(raw) -> InteractionAction:
    """Validate one model-supplied button; raise ``ValueError`` with a usable reason."""
    if not isinstance(raw, dict):
        raise ValueError("each button must be an object")
    if set(raw) - {"label", "action", "prompt"}:
        raise ValueError("buttons allow only label, action and prompt")
    label = raw.get("label")
    action = raw.get("action")
    prompt = raw.get("prompt")
    if not isinstance(label, str):
        raise ValueError("each button needs a text label")
    label = label.strip()
    if not label or len(label) > MAX_LABEL_LENGTH:
        raise ValueError(f"labels must be 1 to {MAX_LABEL_LENGTH} characters")
    if _CONTROL.search(label):
        raise ValueError("labels must not contain control characters")
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise ValueError(f"action must be one of: {', '.join(ALLOWED_ACTIONS)}")
    if prompt is not None:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be text")
        if len(prompt) > MAX_PROMPT_LENGTH:
            raise ValueError(f"prompts are limited to {MAX_PROMPT_LENGTH} characters")
        prompt = prompt.strip() or None
    return InteractionAction(label, action, prompt)


def validate_actions(raw_actions) -> tuple[InteractionAction, ...]:
    """Validate the complete 1-4 button list from ``offer_actions``."""
    if not isinstance(raw_actions, (list, tuple)):
        raise ValueError("buttons must be a list")
    if not 1 <= len(raw_actions) <= MAX_ACTIONS:
        raise ValueError(f"buttons must contain 1 to {MAX_ACTIONS} entries")
    return tuple(_normalize_action(raw) for raw in raw_actions)


def new_token() -> str:
    """A random token short enough for Telegram's 64-byte callback data."""
    return secrets.token_urlsafe(9)


def encode_callback(token: str, index: int) -> str:
    """Build ``sector:<token>:<index>``; reject anything Telegram would truncate."""
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise ValueError("invalid interaction token")
    if type(index) is not int or not 0 <= index < MAX_ACTIONS:
        raise ValueError("invalid interaction index")
    data = f"{CALLBACK_PREFIX}{token}:{index}"
    if len(data.encode("utf-8")) > MAX_CALLBACK_BYTES:
        raise ValueError("callback data is too long")
    return data


def parse_callback(data) -> tuple[str, int] | None:
    """Parse untrusted callback data, returning ``(token, index)`` or None."""
    if not isinstance(data, str) or len(data.encode("utf-8")) > MAX_CALLBACK_BYTES:
        return None
    if not data.startswith(CALLBACK_PREFIX):
        return None
    token, separator, raw_index = data[len(CALLBACK_PREFIX) :].partition(":")
    if not separator or ":" in raw_index:
        return None
    if not _TOKEN.fullmatch(token) or not _INDEX.fullmatch(raw_index):
        return None
    return token, int(raw_index)


class InteractionRegistry:
    """Bounded, expiring callback state; one instance per application process."""

    def __init__(
        self,
        *,
        ttl_sec: float = 86400,
        max_entries: int = 512,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ttl_sec = ttl_sec
        self.max_entries = max(1, max_entries)
        self._clock = clock
        self._states: OrderedDict[str, InteractionState] = OrderedDict()
        self._in_flight: set[tuple[str, int]] = set()

    def now(self) -> float:
        """The registry's clock, shared with callers creating a state."""
        return self._clock()

    def _expired(self, state: InteractionState, now: float) -> bool:
        return now - state.created_at >= self.ttl_sec

    def prune(self, *, now: float | None = None) -> None:
        """Drop every expired state; insertion order makes this a short prefix."""
        current = self._clock() if now is None else now
        expired = [token for token, state in self._states.items() if self._expired(state, current)]
        for token in expired:
            self._states.pop(token, None)

    def add(self, state: InteractionState, *, now: float | None = None) -> InteractionState:
        """Store a state, evicting the oldest entries when the cap is reached."""
        current = self._clock() if now is None else now
        self.prune(now=current)
        while len(self._states) >= self.max_entries:
            self._states.popitem(last=False)
        self._states[state.token] = state
        return state

    def get(self, token: str, *, now: float | None = None) -> InteractionState | None:
        state = self._states.get(token)
        if state is None:
            return None
        current = self._clock() if now is None else now
        if self._expired(state, current):
            self._states.pop(token, None)
            return None
        return state

    def update(
        self,
        token: str,
        *,
        message_id: int | None = None,
        reply_text: str | None = None,
    ) -> InteractionState | None:
        state = self.get(token)
        if state is None:
            return None
        if type(message_id) is int:
            state.message_id = message_id
        if isinstance(reply_text, str) and reply_text:
            state.reply_text = reply_text[:MAX_REPLY_EXCERPT]
        return state

    def discard(self, token: str) -> None:
        self._states.pop(token, None)
        self._in_flight = {key for key in self._in_flight if key[0] != token}

    def begin(self, token: str, index: int) -> bool:
        """Claim a click; False means an identical click is already being handled."""
        key = (token, index)
        if key in self._in_flight:
            return False
        self._in_flight.add(key)
        return True

    def end(self, token: str, index: int) -> None:
        self._in_flight.discard((token, index))

    def __len__(self) -> int:
        return len(self._states)


def interaction_registry(context) -> InteractionRegistry:
    """The application-wide registry, created from settings on first use."""
    existing = context.bot_data.get(INTERACTION_REGISTRY_KEY)
    if isinstance(existing, InteractionRegistry):
        return existing
    settings = context.settings
    registry = InteractionRegistry(
        ttl_sec=settings.interaction_ttl_sec,
        max_entries=settings.interaction_max,
    )
    context.bot_data[INTERACTION_REGISTRY_KEY] = registry
    return registry


def prepare_markup(
    context,
    *,
    chat_id,
    message_thread_id=None,
    actions,
    source_user_id=None,
    restore_pending=False,
) -> PreparedMarkup | None:
    """Store callback state and build its keyboard before the message is sent.

    ``message_id`` is deliberately unknown here; the send records it afterwards.
    Validation on a click therefore uses the stored chat and topic, never a
    caller-supplied message ID.
    """
    if chat_id is None or not actions:
        return None
    registry = interaction_registry(context)
    try:
        validated = tuple(actions)
        if not 1 <= len(validated) <= MAX_ACTIONS:
            return None
    except TypeError:
        return None
    token = new_token()
    state = InteractionState(
        token=token,
        chat_id=chat_id,
        actions=validated,
        created_at=registry.now(),
        message_thread_id=message_thread_id if type(message_thread_id) is int else None,
        source_user_id=source_user_id if type(source_user_id) is int else None,
    )
    registry.add(state)
    try:
        row = [
            InlineKeyboardButton(action.label, callback_data=encode_callback(token, index))
            for index, action in enumerate(validated)
        ]
    except ValueError:
        registry.discard(token)
        raise
    return PreparedMarkup(
        InlineKeyboardMarkup([row]),
        token,
        registry,
        actions=validated,
        context=context,
        restore_pending=restore_pending,
    )


def set_pending_actions(context, actions) -> tuple[InteractionAction, ...]:
    """Stage buttons for the reply the model is about to write."""
    validated = validate_actions(actions)
    context.conversation_data[PENDING_ACTIONS_KEY] = validated
    return validated


def take_pending_actions(context) -> tuple[InteractionAction, ...] | None:
    """Consume the staged buttons, if any, for one reply."""
    actions = context.conversation_data.pop(PENDING_ACTIONS_KEY, None)
    if isinstance(actions, tuple) and actions:
        return actions
    return None


def clear_pending_actions(context) -> None:
    context.conversation_data.pop(PENDING_ACTIONS_KEY, None)


def mark_reply_delivered(context) -> None:
    """Record that the current model response put text on screen."""
    context.conversation_data[REPLY_DELIVERED_KEY] = True


def reply_delivered(context) -> bool:
    """Whether the current model response already delivered text."""
    return bool(context.conversation_data.get(REPLY_DELIVERED_KEY))


def reset_reply_delivery(context) -> None:
    context.conversation_data.pop(REPLY_DELIVERED_KEY, None)


def _query_message(query):
    return getattr(query, "message", None)


def _message_chat_id(message):
    chat_id = getattr(message, "chat_id", None)
    if chat_id is None:
        chat = getattr(message, "chat", None)
        chat_id = getattr(chat, "id", None)
    return chat_id


def _message_topic(message):
    if getattr(message, "is_topic_message", False) is not True:
        return None
    thread_id = getattr(message, "message_thread_id", None)
    return thread_id if type(thread_id) is int else None


def _matches(state: InteractionState, message) -> bool:
    chat_id = _message_chat_id(message)
    if chat_id is None or chat_id != state.chat_id:
        return False
    return _message_topic(message) == state.message_thread_id


async def _answer(query, text: str | None = None, *, alert: bool = False) -> None:
    try:
        if text:
            await query.answer(text, show_alert=alert)
        else:
            await query.answer()
    except TelegramError as error:
        # The callback may already be too old to answer; the action is unaffected.
        logger.debug("Could not answer interaction callback: %s", error)


async def _delete_message(query, context, registry, state) -> None:
    message = _query_message(query)
    message_id = state.message_id
    if type(message_id) is not int:
        message_id = getattr(message, "message_id", None)
    deleted = False
    try:
        if type(message_id) is not int:
            raise BadRequest("the message id is not known")
        await context.bot.delete_message(chat_id=state.chat_id, message_id=message_id)
        deleted = True
    except BadRequest as error:
        logger.info("Interaction message could not be deleted: %s", error)
    except NetworkError as error:
        logger.warning("Deleting an interaction message was uncertain: %s", error)
    except TelegramError as error:
        logger.warning("Interaction message deletion failed: %s", error)
    if deleted:
        registry.discard(state.token)
    await _answer(
        query,
        DELETED_TEXT if deleted else DELETE_FAILED_TEXT,
        alert=not deleted,
    )


async def _run_follow_up(update, context, state: InteractionState, action: InteractionAction) -> None:
    # Imported here: agent imports the streaming layer, which imports this module.
    from .agent import run_agent

    trigger = InteractionTrigger(
        action=action.action,
        label=action.label,
        prompt=action.prompt,
        reply_text=state.reply_text,
        message_id=state.message_id,
    )
    await run_agent(update, context, force=True, ingest=False, interaction=trigger)


async def handle_interaction_callback(update, context) -> None:
    """Dispatch one ``sector:`` keyboard click, answering before any slow work."""
    query = getattr(update, "callback_query", None)
    if query is None:
        return
    parsed = parse_callback(getattr(query, "data", None))
    if parsed is None:
        await _answer(query, EXPIRED_TEXT, alert=True)
        return
    token, index = parsed
    registry = interaction_registry(context)
    state = registry.get(token)
    message = _query_message(query)
    if state is None:
        await _answer(query, EXPIRED_TEXT, alert=True)
        return
    if message is None or not _matches(state, message):
        await _answer(query, INVALID_TEXT, alert=True)
        return
    if index >= len(state.actions):
        await _answer(query, EXPIRED_TEXT, alert=True)
        return
    action = state.actions[index]
    if action.action not in ALLOWED_ACTIONS:
        await _answer(query, EXPIRED_TEXT, alert=True)
        return
    if not registry.begin(token, index):
        # A second delivery (or double tap) of the same button: the first click
        # already answered and is running.
        await _answer(query)
        return
    try:
        if action.action == "delete":
            # Deletion is one quick API call and its toast is the result, so it
            # is answered with the outcome rather than a placeholder.
            await _delete_message(query, context, registry, state)
            return
        await _answer(query)
        try:
            await _run_follow_up(update, context, state, action)
        except Exception:
            # The handler has already answered; a slow turn must not turn into
            # an unhandled update error or a second callback answer.
            logger.exception("Interaction follow-up failed")
    finally:
        registry.end(token, index)
