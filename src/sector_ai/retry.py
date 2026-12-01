"""Retry helpers for transient Telegram network errors.

Long-polling survives outages on its own, but a handler that dies mid-run
loses its update: Telegram has already marked it as delivered. These helpers
give a handler a bounded window (default: three attempts over ~20 seconds) to
get through a short network blip instead of silently dropping the message.

Flood control is a separate decision: a preview edit should skip rather than
sleep, while a final reply should wait for the window Telegram asks for.
"""

import asyncio
import logging
from datetime import timedelta

from telegram.error import BadRequest, NetworkError, RetryAfter

logger = logging.getLogger(__name__)

#: Default cap for a flood-control wait. Preview edits never wait at all; a
#: final reply uses the longer cap below so a typical edit window is survived
#: without letting one chat block its handler indefinitely.
MAX_RETRY_AFTER = 30.0
MAX_FINAL_RETRY_AFTER = 300.0


def retry_after_seconds(error: RetryAfter) -> float:
    """PTB may expose ``retry_after`` as seconds or as a timedelta."""
    value = error.retry_after
    if isinstance(value, timedelta):
        return value.total_seconds()
    return float(value)


async def retry_on_network_error(
    call,
    *,
    what: str,
    attempts: int = 3,
    delays: tuple[float, ...] = (5.0, 15.0),
    retry_after_waits: bool = True,
    max_retry_after: float | None = MAX_RETRY_AFTER,
):
    """Await ``call()``, retrying while it raises a Telegram network error.

    Returns the call's result, or ``None`` when every attempt failed. Other
    exceptions propagate to the caller. ``BadRequest`` subclasses
    ``NetworkError``, but a rejected request will not succeed on a retry.

    ``RetryAfter`` is Telegram flood control. With ``retry_after_waits`` the
    helper sleeps for the requested window and retries, unless the window is
    longer than ``max_retry_after``. Without it the exception is re-raised so a
    replaceable preview can be skipped and the stream can keep consuming text.
    A final reply uses the longer ``MAX_FINAL_RETRY_AFTER`` cap; passing
    ``max_retry_after=None`` removes the cap entirely.
    """
    for attempt in range(attempts):
        try:
            return await call()
        except BadRequest:
            raise
        except RetryAfter as error:
            if not retry_after_waits:
                raise
            delay = max(retry_after_seconds(error), 0.0)
            if max_retry_after is not None and delay > max_retry_after:
                # Retrying sooner than Telegram allows only fails again.
                logger.error("%s hit flood control for %.0fs; giving up", what, delay)
                return None
            if attempt == attempts - 1:
                logger.error("%s hit flood control after %d attempts: %s", what, attempts, error)
                return None
            logger.warning("%s hit flood control; retrying in %.0fs", what, delay)
            await asyncio.sleep(delay)
        except NetworkError as error:
            if attempt == attempts - 1:
                logger.error("%s failed after %d attempts: %s", what, attempts, error)
                return None
            delay = delays[min(attempt, len(delays) - 1)]
            logger.warning("%s hit a network error (%s); retrying in %.0fs", what, error, delay)
            await asyncio.sleep(delay)
