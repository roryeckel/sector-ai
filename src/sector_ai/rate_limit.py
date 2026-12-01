"""Outbound Bot API rate limiting tuned for streaming replies.

Telegram documents three ceilings for the default free tier: about 30 messages
per second for bulk notifications, roughly one message per second in a single
chat, and 20 messages per minute in a group. Its TDLib maintainers add that
editing and sending share those limits, so a streaming preview spends the same
per-chat allowance as a new message. PTB's ``AIORateLimiter`` charges every
chat-scoped request to one per-group bucket, which also counts typing pings and
makes a long group answer stall behind its own edits.

``OutboundRateLimiter`` keeps the global ceiling from PTB and adds:

* one content request per second per chat, for sends and edits;
* twenty content requests per minute per group or channel, for sends and edits;
* twenty, then forty, actions per five and thirty seconds per peer, matching
  Telegram's documented live-draft and typing limits.

Deletes, reactions and other chat-scoped calls keep only the global ceiling.
Paid broadcasts bypass these buckets, as PTB's own limiter does. Groups and
channels both use negative chat IDs, so both receive the group quota.
"""

from collections.abc import Callable, Coroutine
from typing import Any

from aiolimiter import AsyncLimiter
from telegram.constants import FloodLimit
from telegram.ext import AIORateLimiter

#: Methods that create a new chat message.
NEW_MESSAGE_ENDPOINTS = frozenset(
    {
        "copyMessage",
        "copyMessages",
        "forwardMessage",
        "forwardMessages",
        "sendAnimation",
        "sendAudio",
        "sendChecklist",
        "sendContact",
        "sendDice",
        "sendDocument",
        "sendGame",
        "sendGift",
        "sendInvoice",
        "sendLivePhoto",
        "sendLocation",
        "sendMediaGroup",
        "sendMessage",
        "sendPaidMedia",
        "sendPhoto",
        "sendPoll",
        "sendSticker",
        "sendVenue",
        "sendVideo",
        "sendVideoNote",
        "sendVoice",
    }
)

#: Methods that change an existing message. Telegram counts these against the
#: same per-chat and per-group limits as a new message.
EDIT_MESSAGE_ENDPOINTS = frozenset(
    {
        "editMessageCaption",
        "editMessageChecklist",
        "editMessageLiveLocation",
        "editMessageMedia",
        "editMessageReplyMarkup",
        "editMessageText",
        "stopMessageLiveLocation",
        "stopPoll",
    }
)

#: Requests that paint or change chat content and therefore get the per-chat
#: and per-group content quotas. Deletes, reactions and other calls do not.
CHAT_CONTENT_ENDPOINTS = NEW_MESSAGE_ENDPOINTS | EDIT_MESSAGE_ENDPOINTS

#: Live drafts and typing pings. Telegram limits both to 20 calls per five
#: seconds and 40 calls per thirty seconds per peer, independently of messages.
ACTION_ENDPOINTS = frozenset({"sendChatAction", "sendMessageDraft"})

ACTIONS_PER_SHORT_WINDOW = 20
ACTION_SHORT_WINDOW_SEC = 5
ACTIONS_PER_LONG_WINDOW = 40
ACTION_LONG_WINDOW_SEC = 30


class OutboundRateLimiter(AIORateLimiter):
    """Apply Telegram's global, per-chat, per-group and action limits.

    The global limiter comes from :class:`~telegram.ext.AIORateLimiter`; this
    subclass disables its group bucket and adds buckets of its own:

    * one content request per second per chat;
    * twenty content requests per minute per group or channel;
    * twenty and forty actions per five and thirty seconds per peer.

    A content request is a new message or an edit. Telegram shares the limits
    between the two, so preview edits cannot escape the per-chat pace. Actions
    are live drafts and typing pings, which have their own documented budget.

    ``max_retries`` keeps PTB's default of 0. A flood-control response is
    raised to the caller so the existing retry path decides how long to wait,
    instead of the limiter stalling every request in the process. Paid
    broadcasts bypass the extra buckets and use PTB's paid-broadcast limiter.
    """

    __slots__ = (
        "_action_long_limiters",
        "_action_long_max_rate",
        "_action_long_time_period",
        "_action_short_limiters",
        "_action_short_max_rate",
        "_action_short_time_period",
        "_chat_limiters",
        "_chat_max_rate",
        "_chat_time_period",
        "_group_content_limiters",
        "_group_content_max_rate",
        "_group_content_time_period",
    )

    def __init__(
        self,
        overall_max_rate: float = FloodLimit.MESSAGES_PER_SECOND,
        overall_time_period: float = 1,
        chat_max_rate: float = FloodLimit.MESSAGES_PER_SECOND_PER_CHAT,
        chat_time_period: float = 1,
        group_content_max_rate: float = FloodLimit.MESSAGES_PER_MINUTE_PER_GROUP,
        group_content_time_period: float = 60,
        action_short_max_rate: float = ACTIONS_PER_SHORT_WINDOW,
        action_short_time_period: float = ACTION_SHORT_WINDOW_SEC,
        action_long_max_rate: float = ACTIONS_PER_LONG_WINDOW,
        action_long_time_period: float = ACTION_LONG_WINDOW_SEC,
        max_retries: int = 0,
    ) -> None:
        super().__init__(
            overall_max_rate=overall_max_rate,
            overall_time_period=overall_time_period,
            group_max_rate=0,
            group_time_period=0,
            max_retries=max_retries,
        )
        self._chat_max_rate = chat_max_rate
        self._chat_time_period = chat_time_period
        self._group_content_max_rate = group_content_max_rate
        self._group_content_time_period = group_content_time_period
        self._action_short_max_rate = action_short_max_rate
        self._action_short_time_period = action_short_time_period
        self._action_long_max_rate = action_long_max_rate
        self._action_long_time_period = action_long_time_period
        self._chat_limiters: dict[int | str, AsyncLimiter] = {}
        self._group_content_limiters: dict[int | str, AsyncLimiter] = {}
        self._action_short_limiters: dict[int | str, AsyncLimiter] = {}
        self._action_long_limiters: dict[int | str, AsyncLimiter] = {}

    @staticmethod
    def _chat_key(chat_id: object) -> int | str:
        try:
            return int(chat_id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return str(chat_id)

    @staticmethod
    def _is_group(chat_id: object) -> bool:
        # Telegram uses negative IDs for groups and channels; a string is a
        # @username, which can only name a group or channel.
        return (isinstance(chat_id, int) and chat_id < 0) or isinstance(chat_id, str)

    @classmethod
    def _is_group_content(cls, chat_id: object, endpoint: str) -> bool:
        return cls._is_group(cls._chat_key(chat_id)) and endpoint in CHAT_CONTENT_ENDPOINTS

    def _get_limiter(
        self,
        store: dict[int | str, AsyncLimiter],
        key: int | str,
        max_rate: float,
        time_period: float,
    ) -> AsyncLimiter:
        if len(store) > 512:
            for existing, limiter in store.copy().items():
                if existing == key:
                    continue
                if limiter.has_capacity(limiter.max_rate):
                    del store[existing]
        if key not in store:
            store[key] = AsyncLimiter(max_rate, time_period)
        return store[key]

    def _content_limiters(self, key: int | str, endpoint: str) -> list[AsyncLimiter]:
        limiters = []
        if self._group_content_max_rate and self._group_content_time_period and self._is_group_content(key, endpoint):
            limiters.append(
                self._get_limiter(
                    self._group_content_limiters,
                    key,
                    self._group_content_max_rate,
                    self._group_content_time_period,
                )
            )
        if self._chat_max_rate and self._chat_time_period and endpoint in CHAT_CONTENT_ENDPOINTS:
            limiters.append(self._get_limiter(self._chat_limiters, key, self._chat_max_rate, self._chat_time_period))
        return limiters

    def _action_limiters(self, key: int | str) -> list[AsyncLimiter]:
        limiters = []
        if self._action_short_max_rate and self._action_short_time_period:
            limiters.append(
                self._get_limiter(
                    self._action_short_limiters,
                    key,
                    self._action_short_max_rate,
                    self._action_short_time_period,
                )
            )
        if self._action_long_max_rate and self._action_long_time_period:
            limiters.append(
                self._get_limiter(
                    self._action_long_limiters,
                    key,
                    self._action_long_max_rate,
                    self._action_long_time_period,
                )
            )
        return limiters

    async def process_request(
        self,
        callback: Callable[..., Coroutine[Any, Any, bool | dict | list[dict]]],
        args: Any,
        kwargs: dict[str, Any],
        endpoint: str,
        data: dict[str, Any],
        rate_limit_args: int | None,
    ) -> bool | dict | list[dict]:
        # PTB's paid-broadcast path uses its own 1000/s bucket. Charging those
        # sends to the free-tier buckets would silently undo the paid feature.
        if data.get("allow_paid_broadcast"):
            return await super().process_request(callback, args, kwargs, endpoint, data, rate_limit_args)

        chat_id = data.get("chat_id")
        if chat_id is None:
            return await super().process_request(callback, args, kwargs, endpoint, data, rate_limit_args)

        key = self._chat_key(chat_id)
        if endpoint in ACTION_ENDPOINTS:
            limiters = self._action_limiters(key)
        else:
            limiters = self._content_limiters(key, endpoint)

        for limiter in limiters:
            await limiter.acquire()
        return await super().process_request(callback, args, kwargs, endpoint, data, rate_limit_args)

    async def shutdown(self) -> None:
        self._chat_limiters.clear()
        self._group_content_limiters.clear()
        self._action_short_limiters.clear()
        self._action_long_limiters.clear()
        await super().shutdown()
