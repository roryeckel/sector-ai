"""Arrival order: each update's number in its chat, and the transcript that enforces rule 1 by it.

Every update takes one arrival number (its reset-barrier ticket) from a
per-chat counter as its handler binds it, so numbers are comparable across a
chat's topics. Whatever a handler writes to a conversation, directly or
through tasks it starts (an album flush, a command's answer, a model turn),
was produced by that update, so the number lives in a context variable of
the handler's task (``ARRIVAL``), which those tasks inherit.

``HistoryList`` is every topic's transcript. It admits a new entry only if
the update that produced it arrived after the topic's last reset that
cleared: one place that every history write passes, so no path can record
something sent before a ``/clear`` after it (rule 1). Arrival numbers are
in-memory: after a restart they start again, and nothing is dropped by them
until a reset clears in this process.
"""

import contextvars
import logging

logger = logging.getLogger(__name__)

#: The arrival number of the update this task is handling (None: no update,
#: or one that took no number, such as a test calling a helper directly).
ARRIVAL: contextvars.ContextVar[int | None] = contextvars.ContextVar("sector_ai_arrival", default=None)

#: chat_data key of the chat's arrival counter (in memory, never persisted).
ARRIVALS = "arrival_counter"

#: Where a chat-wide event keeps the arrival number of the update that produced it.
CHAT_ARRIVAL = "chat_arrival"
#: This process's run: arrival numbers compare only within one run. A
#: bot_data key (the run's token) and the event key that names its run.
ARRIVAL_RUN = "arrival_run"
#: chat_data key (in memory): topic → arrival number of its last clear in this run.
TOPIC_CLEARS = "topic_clears"
#: On a chat-wide event (persisted with it): topics whose /clear it arrived
#: before but was recorded after, which never show it; and topics whose
#: /clear it arrived after but was recorded before it ran, which show it
#: although their recorded-sequence cutoff (``shared_events_after``) is past it.
HIDDEN_IN = "hidden_in_topics"
SHOWN_IN = "shown_in_topics"


def current_arrival() -> int | None:
    return ARRIVAL.get()


def produced_before(ticket: int | None, cleared: int) -> bool:
    """Whether something produced by the update with ``ticket`` predates a reset that cleared at ``cleared``."""
    return ticket is not None and ticket < cleared


class HistoryList(list):
    """A topic's transcript: drops a new entry produced by an update older than the topic's last clear.

    ``cleared`` is the arrival number of the reset that last cleared the topic
    when this list was created: ``clear_history`` drops the transcript, and the
    next one starts from the new number. Only additions are checked (append,
    extend, insert, ``+=``): replacing or reordering entries already admitted
    (an edit's correction, compaction) adds nothing new.
    """

    __slots__ = ("cleared",)

    def __init__(self, items=(), *, cleared: int = 0):
        super().__init__(items)
        self.cleared = cleared

    def _admits(self, item) -> bool:
        ticket = ARRIVAL.get()
        if produced_before(ticket, self.cleared):
            logger.debug(
                "Dropped a history entry produced by update %s, before the reset at %s that cleared",
                ticket,
                self.cleared,
            )
            return False
        return True

    def append(self, item) -> None:
        if self._admits(item):
            super().append(item)

    def extend(self, items) -> None:
        items = list(items)
        if items and self._admits(items[0]):
            super().extend(items)

    def insert(self, index, item) -> None:
        if self._admits(item):
            super().insert(index, item)

    def __iadd__(self, items):
        self.extend(items)
        return self

    def __reduce_ex__(self, protocol):
        # Copied or pickled as the plain list it holds.
        return (list, (list(self),))
