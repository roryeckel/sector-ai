"""Bounded, process-local routing for polls this bot actually delivered."""

from datetime import timedelta
from time import time

from telegram.constants import PollLimit

from .chat_metadata import text_value

MAX_TRACKED_POLLS = 512

#: As many answers as Telegram allows in a poll (the poll tools allow the same).
MAX_POLL_OPTIONS = PollLimit.MAX_OPTION_NUMBER


def plain_int(value) -> int | None:
    """Keep only true integers (not bools); any other type becomes None."""
    return value if type(value) is int else None


def correct_option_ids(poll) -> list[int]:
    """0-based correct options of a quiz poll.

    Objects that carry only the deprecated ``correct_option_id`` field (no
    ``correct_option_ids`` attribute at all) are tolerated; PTB's own ``Poll``
    always derives the modern field, so a ``None`` there means a regular poll.
    """
    if hasattr(poll, "correct_option_ids"):
        return [identifier for identifier in (poll.correct_option_ids or []) if type(identifier) is int]
    # PTB derives correct_option_ids from the deprecated single field, so only
    # an object without the modern attribute can carry just that one.
    single = getattr(poll, "correct_option_id", None)
    return [single] if type(single) is int else []


def poll_type(poll) -> str:
    kind = getattr(poll, "type", None)
    if kind in ("quiz", "regular"):
        return str(kind)
    return "quiz" if correct_option_ids(poll) else "regular"


def poll_option_snapshot(poll) -> list[dict]:
    """Keep option text so a later vote update can name what was chosen."""
    options = []
    for option in (getattr(poll, "options", None) or [])[:MAX_POLL_OPTIONS]:
        text = text_value(getattr(option, "text", None), 100)
        if text is None:
            continue
        entry = {"text": text}
        persistent_id = text_value(getattr(option, "persistent_id", None), 100)
        if persistent_id:
            entry["persistent_id"] = persistent_id
        options.append(entry)
    return options


def track_delivered_poll(sent, update, context) -> None:
    poll = getattr(sent, "poll", None)
    poll_id = getattr(poll, "id", None)
    chat_id = getattr(sent, "chat_id", None)
    if type(chat_id) is not int:
        chat_id = getattr(getattr(update, "effective_chat", None), "id", None)
    if not isinstance(poll_id, str) or type(chat_id) is not int:
        return
    close_date = getattr(poll, "close_date", None)
    if type(close_date) is not int:
        timestamp = getattr(close_date, "timestamp", None)
        close_date = int(timestamp()) if callable(timestamp) else None
    open_period = getattr(poll, "open_period", None)
    if isinstance(open_period, timedelta):
        # PTB reports a timedelta when PTB_TIMEDELTA is enabled.
        open_period = int(open_period.total_seconds())
    if close_date is None and type(open_period) is int:
        # A timed poll has no absolute close date; derive one from the send
        # time so find_open_poll can tell an auto-closed poll from an open one.
        sent_at = getattr(sent, "date", None)
        sent_timestamp = getattr(sent_at, "timestamp", None)
        if callable(sent_timestamp):
            close_date = int(sent_timestamp()) + open_period
    registry = context.bot_data.setdefault("tracked_polls", {})
    registry[poll_id] = {
        "chat_id": chat_id,
        "thread_id": context._message_thread_id,
        "message_id": getattr(sent, "message_id", None),
        "question": text_value(getattr(poll, "question", None), 300),
        "options": poll_option_snapshot(poll),
        "is_anonymous": bool(getattr(poll, "is_anonymous", False)),
        "allows_multiple_answers": bool(getattr(poll, "allows_multiple_answers", False)),
        "is_closed": bool(getattr(poll, "is_closed", False)),
        "type": poll_type(poll),
        "correct_option_ids": correct_option_ids(poll),
        "description": text_value(getattr(poll, "description", None), 1024),
        "explanation": text_value(getattr(poll, "explanation", None), 200),
        "open_period": plain_int(open_period),
        "close_date": close_date,
    }
    while len(registry) > MAX_TRACKED_POLLS:
        registry.pop(next(iter(registry)))


def find_open_poll(context, message_id=None) -> dict | None:
    """The newest open poll this bot delivered to the bound chat and topic.

    The registry keeps delivery order, so the last matching entry is the
    newest. Entries without a usable message ID cannot be closed, and polls
    whose stored close time has passed are skipped: Telegram has likely not
    delivered their closed update yet, but stopping them would fail anyway.
    """
    chat_id = getattr(context, "_chat_id", None)
    thread_id = getattr(context, "_message_thread_id", 0)
    registry = context.bot_data.get("tracked_polls", {})
    for origin in reversed(list(registry.values())):
        if origin.get("chat_id") != chat_id or origin.get("thread_id") != thread_id:
            continue
        if origin.get("is_closed") or origin.get("final_signature"):
            continue
        if type(origin.get("message_id")) is not int:
            continue
        close_date = origin.get("close_date")
        if type(close_date) is int and close_date <= time():
            continue
        if message_id is not None and origin.get("message_id") != message_id:
            continue
        return origin
    return None


def poll_vote_positions(origin: dict, answer) -> list[int]:
    """Resolve a vote to option positions, trusting persistent IDs over raw ones.

    Shuffle options and user-added options make raw positions unreliable; a
    persistent ID identifies the option across both. The same resolution backs
    the vote labels and the quiz correctness flag, so they can never disagree.
    """
    options = origin.get("options") or []
    positions = [index for index in (getattr(answer, "option_ids", None) or []) if type(index) is int]
    persisted = list(getattr(answer, "option_persistent_ids", None) or [])
    if not persisted:
        return positions
    resolved = []
    for index, position in enumerate(positions):
        persistent = persisted[index] if index < len(persisted) else None
        match = next(
            (
                slot
                for slot, option in enumerate(options)
                if persistent is not None and isinstance(option, dict) and option.get("persistent_id") == persistent
            ),
            None,
        )
        resolved.append(match if match is not None else position)
    return resolved


def poll_vote_correct(origin: dict, answer) -> bool | None:
    """Whether a quiz vote chose exactly the correct options; None outside quizzes."""
    correct = origin.get("correct_option_ids") or []
    if not correct:
        return None
    return sorted(set(poll_vote_positions(origin, answer))) == sorted(set(correct))


def poll_vote_labels(origin: dict, answer) -> list[str]:
    """Map a vote update to option text through the same positions correctness uses."""
    options = origin.get("options") or []
    labels = []
    for position in poll_vote_positions(origin, answer):
        if type(position) is int and 0 <= position < len(options) and isinstance(options[position], dict):
            label = options[position].get("text")
            if label and label not in labels:
                labels.append(label)
    return labels
