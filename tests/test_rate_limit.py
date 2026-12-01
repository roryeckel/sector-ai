"""Outbound rate limiting must share Telegram's content budgets correctly."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiolimiter import AsyncLimiter
from telegram import Bot
from telegram.constants import FloodLimit

from sector_ai.rate_limit import (
    ACTION_ENDPOINTS,
    CHAT_CONTENT_ENDPOINTS,
    EDIT_MESSAGE_ENDPOINTS,
    NEW_MESSAGE_ENDPOINTS,
    OutboundRateLimiter,
)


def test_content_endpoints_are_sends_and_edits_only():
    assert {"sendMessage", "sendPhoto", "sendDocument", "sendPoll"} <= NEW_MESSAGE_ENDPOINTS
    assert {"editMessageText", "editMessageCaption", "editMessageMedia"} <= EDIT_MESSAGE_ENDPOINTS
    assert CHAT_CONTENT_ENDPOINTS == NEW_MESSAGE_ENDPOINTS | EDIT_MESSAGE_ENDPOINTS
    assert "sendChatAction" not in CHAT_CONTENT_ENDPOINTS
    assert "sendMessageDraft" not in CHAT_CONTENT_ENDPOINTS
    assert "deleteMessage" not in CHAT_CONTENT_ENDPOINTS
    assert ACTION_ENDPOINTS == {"sendChatAction", "sendMessageDraft"}


def test_group_content_detection_normalizes_ids():
    assert OutboundRateLimiter._is_group_content(-100, "sendMessage")
    assert OutboundRateLimiter._is_group_content(-100, "editMessageText")
    assert OutboundRateLimiter._is_group_content("-100", "sendMessage")
    assert not OutboundRateLimiter._is_group_content("42", "sendMessage")
    assert not OutboundRateLimiter._is_group_content(42, "editMessageText")
    assert not OutboundRateLimiter._is_group_content(-100, "sendChatAction")
    assert not OutboundRateLimiter._is_group_content(-100, "deleteMessage")


def test_every_metered_endpoint_is_a_bot_method():
    for endpoint in CHAT_CONTENT_ENDPOINTS | ACTION_ENDPOINTS:
        assert callable(getattr(Bot, endpoint, None)), endpoint


def test_defaults_match_telegram_and_leave_flood_control_to_the_caller():
    limiter = OutboundRateLimiter()

    assert limiter._base_limiter.max_rate == FloodLimit.MESSAGES_PER_SECOND
    assert limiter._chat_max_rate == FloodLimit.MESSAGES_PER_SECOND_PER_CHAT
    assert limiter._group_content_max_rate == FloodLimit.MESSAGES_PER_MINUTE_PER_GROUP
    assert limiter._action_short_max_rate == 20
    assert limiter._action_short_time_period == 5
    assert limiter._action_long_max_rate == 40
    assert limiter._action_long_time_period == 30
    # PTB's own retries halt every request for the server's window. The
    # existing retry path already waits only where it is used.
    assert limiter._max_retries == 0
    # Its group bucket would charge edits and typing pings to the same budget.
    assert limiter._group_max_rate == 0
    assert limiter._group_limiters == {}


def test_chat_keys_normalize_numeric_strings():
    assert OutboundRateLimiter._chat_key(-100) == -100
    assert OutboundRateLimiter._chat_key("-100") == -100
    assert OutboundRateLimiter._chat_key("@group") == "@group"


async def test_idle_chat_buckets_are_pruned():
    limiter = OutboundRateLimiter()
    store = {chat_id: AsyncLimiter(1, 60) for chat_id in range(513)}

    current = limiter._get_limiter(store, 999, 1, 60)

    assert store == {999: current}


async def test_pruning_keeps_the_current_key():
    limiter = OutboundRateLimiter()
    store = {chat_id: AsyncLimiter(1, 60) for chat_id in range(513)}

    current = limiter._get_limiter(store, 100, 1, 60)

    assert store == {100: current}


async def test_shutdown_clears_every_bucket():
    limiter = OutboundRateLimiter()
    limiter._chat_limiters[42] = AsyncLimiter(1, 1)
    limiter._group_content_limiters[-100] = AsyncLimiter(20, 60)
    limiter._action_short_limiters[42] = AsyncLimiter(20, 5)
    limiter._action_long_limiters[42] = AsyncLimiter(40, 30)

    await limiter.shutdown()

    assert limiter._chat_limiters == {}
    assert limiter._group_content_limiters == {}
    assert limiter._action_short_limiters == {}
    assert limiter._action_long_limiters == {}


async def test_a_chatless_request_uses_no_chat_bucket():
    limiter = OutboundRateLimiter()
    callback = AsyncMock(return_value=True)

    assert await limiter.process_request(callback, (), {}, "getMe", {}, None) is True

    callback.assert_awaited_once()
    assert limiter._chat_limiters == {}
    assert limiter._group_content_limiters == {}
    assert limiter._action_short_limiters == {}
    assert limiter._action_long_limiters == {}


async def test_sends_and_edits_share_the_group_and_chat_buckets():
    callback = AsyncMock(return_value=True)

    limiter = OutboundRateLimiter()
    await limiter.process_request(callback, (), {}, "sendMessage", {"chat_id": -100}, None)
    assert -100 in limiter._chat_limiters
    assert -100 in limiter._group_content_limiters

    limiter = OutboundRateLimiter()
    await limiter.process_request(callback, (), {}, "editMessageText", {"chat_id": -100}, None)
    assert -100 in limiter._chat_limiters
    assert -100 in limiter._group_content_limiters

    limiter = OutboundRateLimiter()
    await limiter.process_request(callback, (), {}, "editMessageText", {"chat_id": 42}, None)
    assert 42 in limiter._chat_limiters
    assert limiter._group_content_limiters == {}


async def test_deletes_and_other_chat_calls_only_get_the_global_bucket():
    callback = AsyncMock(return_value=True)

    limiter = OutboundRateLimiter()
    await limiter.process_request(callback, (), {}, "deleteMessage", {"chat_id": -100}, None)

    assert limiter._chat_limiters == {}
    assert limiter._group_content_limiters == {}
    assert limiter._action_short_limiters == {}
    assert limiter._action_long_limiters == {}


async def test_actions_use_the_documented_per_peer_windows():
    callback = AsyncMock(return_value=True)

    for endpoint in ("sendChatAction", "sendMessageDraft"):
        limiter = OutboundRateLimiter()
        await limiter.process_request(callback, (), {}, endpoint, {"chat_id": 42}, None)

        assert 42 in limiter._action_short_limiters
        assert 42 in limiter._action_long_limiters
        assert limiter._chat_limiters == {}
        assert limiter._group_content_limiters == {}


async def test_a_private_chat_has_no_group_content_bucket():
    limiter = OutboundRateLimiter()
    callback = AsyncMock(return_value=True)

    await limiter.process_request(callback, (), {}, "sendMessage", {"chat_id": 42}, None)

    assert 42 in limiter._chat_limiters
    assert limiter._group_content_limiters == {}


async def test_a_numeric_string_group_id_uses_one_bucket():
    limiter = OutboundRateLimiter()
    callback = AsyncMock(return_value=True)

    await limiter.process_request(callback, (), {}, "sendMessage", {"chat_id": "-100"}, None)

    assert -100 in limiter._chat_limiters
    assert -100 in limiter._group_content_limiters
    assert "-100" not in limiter._chat_limiters


async def test_process_request_awaits_the_selected_limiters():
    limiter = OutboundRateLimiter()
    callback = AsyncMock(return_value=True)
    fake = SimpleNamespace(acquire=AsyncMock())
    limiter._chat_limiters[42] = fake

    assert await limiter.process_request(callback, (), {}, "sendMessage", {"chat_id": 42}, None) is True

    fake.acquire.assert_awaited_once()
    callback.assert_awaited_once()


async def test_a_paid_broadcast_bypasses_the_free_tier_buckets():
    limiter = OutboundRateLimiter()
    callback = AsyncMock(return_value=True)

    assert (
        await limiter.process_request(
            callback,
            (),
            {},
            "sendMessage",
            {"chat_id": 42, "allow_paid_broadcast": True},
            None,
        )
        is True
    )

    callback.assert_awaited_once()
    assert limiter._chat_limiters == {}
    assert limiter._group_content_limiters == {}
    assert limiter._action_short_limiters == {}
    assert limiter._action_long_limiters == {}
