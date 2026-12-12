"""Inline reply buttons: registry, callback routing, markup and offer_actions."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from telegram.error import BadRequest, Forbidden, NetworkError

from sector_ai.capabilities import builtin_tools
from sector_ai.interactions import (
    CALLBACK_PREFIX,
    DELETE_FAILED_TEXT,
    DELETE_UNCONFIRMED_TEXT,
    DELETED_TEXT,
    EXPIRED_TEXT,
    INTERACTION_REGISTRY_KEY,
    INVALID_TEXT,
    PENDING_ACTIONS_KEY,
    InteractionAction,
    InteractionRegistry,
    InteractionState,
    encode_callback,
    handle_interaction_callback,
    interaction_registry,
    mark_reply_delivered,
    new_token,
    parse_callback,
    prepare_markup,
    set_pending_actions,
    take_attach_to_delivered,
    take_pending_actions,
    validate_actions,
)
from sector_ai.streaming_handler import LazyReply, handle_streaming_response

FOLLOW_UP = InteractionAction("Tell me more", "ask", "Continue with a fresh detail, without repeating yourself.")


class ToolModel(BaseChatModel):
    responses: list = []
    received: list = []

    @property
    def _llm_type(self):
        return "interaction-tools"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(messages)
        if not self.responses:
            raise AssertionError("Unexpected extra model invocation")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def chunks(*parts):
    return [SimpleNamespace(content=part) for part in parts]


async def aiter_chunks(items):
    for item in items:
        yield item


def callback_message(recording_message, *, chat_id=1, message_id=50, thread_id=None, fail_times=0):
    message = recording_message(text="previous answer", fail_times=fail_times)
    message.message_id = message_id
    message.chat = SimpleNamespace(id=chat_id)
    message.chat_id = chat_id
    if thread_id is not None:
        message.message_thread_id = thread_id
        message.is_topic_message = True
    return message


def callback_update(message, data, *, user_id=99):
    query = SimpleNamespace(
        data=data,
        message=message,
        from_user=SimpleNamespace(id=user_id, username="testuser"),
        answer=AsyncMock(),
    )
    return SimpleNamespace(
        callback_query=query,
        message=message,
        effective_message=message,
        effective_user=SimpleNamespace(id=user_id, username="testuser"),
        effective_chat=message.chat,
    )


def state_for(
    *,
    chat_id=1,
    thread_id=None,
    message_id=50,
    message_ids=None,
    actions=None,
    created_at=None,
    reply_text=None,
    source_user_id=None,
    generation=0,
):
    return InteractionState(
        token=new_token(),
        chat_id=chat_id,
        actions=tuple(actions or (FOLLOW_UP,)),
        created_at=time.monotonic() if created_at is None else created_at,
        message_thread_id=thread_id,
        message_id=message_id,
        message_ids=list(message_ids or []),
        reply_text=reply_text,
        source_user_id=source_user_id,
        generation=generation,
    )


def store(context, state):
    registry = interaction_registry(context)
    registry.add(state)
    return registry


# --- Registry and encoding ---


def test_registry_expires_by_ttl():
    now = [100.0]
    registry = InteractionRegistry(ttl_sec=10, max_entries=10, clock=lambda: now[0])
    first = state_for(created_at=100.0)
    registry.add(first)

    assert registry.get(first.token) is not None
    now[0] = 109.9
    assert registry.get(first.token) is not None
    now[0] = 110.0
    assert registry.get(first.token) is None
    assert len(registry) == 0


def test_registry_evicts_the_oldest_entry_at_the_cap():
    registry = InteractionRegistry(ttl_sec=100, max_entries=2, clock=lambda: 0.0)
    first, second, third = state_for(), state_for(), state_for()
    registry.add(first)
    registry.add(second)
    registry.add(third)

    assert len(registry) == 2
    assert registry.get(first.token) is None
    assert registry.get(second.token) is second
    assert registry.get(third.token) is third


def test_registry_prune_drops_only_expired_states():
    registry = InteractionRegistry(ttl_sec=10, max_entries=5, clock=lambda: 0.0)
    expired = state_for(created_at=0.0)
    fresh = state_for(created_at=5.0)
    registry.add(expired, now=0.0)
    registry.add(fresh, now=5.0)

    registry.prune(now=12.0)

    assert registry.get(expired.token, now=12.0) is None
    assert registry.get(fresh.token, now=12.0) is fresh


def test_restoring_expired_keyboard_cannot_evict_live_keyboard():
    registry = InteractionRegistry(ttl_sec=100, max_entries=1, clock=lambda: 50)
    active = registry.add(state_for(created_at=10))
    expired = state_for(created_at=20)
    expired.expires_at = 50
    registry.add(expired)

    assert registry.get(expired.token) is None
    assert registry.get(active.token) is active


@pytest.mark.parametrize("spent_action", ["follow-up", "unconfirmed-delete"])
def test_registration_evicts_spent_keyboards_before_live_ones(spent_action):
    registry = InteractionRegistry(max_entries=2)
    oldest = registry.add(state_for())
    if spent_action == "follow-up":
        spent = registry.add(state_for())
        spent.used = True
    else:
        spent = registry.add(state_for(actions=(InteractionAction("Delete", "delete"),)))
        spent.delete_remaining_ids = []
        spent.delete_unconfirmed_ids = [spent.message_id]

    newer = registry.add(state_for())
    assert registry.get(spent.token) is None
    assert registry.get(oldest.token) is oldest
    registry.add(state_for())
    assert registry.get(oldest.token) is None
    assert registry.get(newer.token) is newer


@pytest.mark.parametrize("in_flight", [True, False], ids=["awaiting-last-part", "retryable-part"])
def test_unfinished_delete_keeps_fifo_priority(in_flight):
    registry = InteractionRegistry(max_entries=2)
    oldest = registry.add(state_for())
    deleting = registry.add(state_for(actions=(InteractionAction("Delete", "delete"),), message_ids=[49, 50]))
    if in_flight:
        assert registry.begin(deleting.token, 0)
        deleting.delete_remaining_ids = []
        deleting.delete_unconfirmed_ids = [50]
    else:
        deleting.delete_remaining_ids = [deleting.message_id]
        deleting.delete_unconfirmed_ids = [49]

    registry.add(state_for())
    assert registry.get(oldest.token) is None
    assert registry.get(deleting.token) is deleting


def test_registry_update_and_discard_are_bounded():
    registry = InteractionRegistry(ttl_sec=100, max_entries=5, clock=lambda: 0.0)
    state = state_for()
    registry.add(state)

    assert registry.update("missing", message_id=1) is None
    updated = registry.update(state.token, message_id=77, reply_text="hello")
    assert updated is state
    assert state.message_id == 77
    assert state.reply_text == "hello"

    registry.discard(state.token)
    assert registry.get(state.token) is None
    assert registry.begin(state.token, 0) is True
    assert registry.begin(state.token, 0) is False
    registry.end(state.token, 0)
    assert registry.begin(state.token, 0) is True


def test_tokens_are_random_and_fit_callback_data():
    first, second = new_token(), new_token()

    assert first != second
    assert 8 <= len(first) <= 32
    data = encode_callback(first, 3)
    assert data.startswith(CALLBACK_PREFIX)
    assert len(data.encode("utf-8")) <= 64
    assert parse_callback(data) == (first, 3)


@pytest.mark.parametrize(
    "data",
    [
        None,
        123,
        "",
        "sector:",
        "sector:token",  # no index
        "sector:short:0",
        "sector:validtoken:9",
        "sector:validtoken:x",
        "sector:validtoken:0:1",
        "sector:validtoken:00",
        "other:validtoken:0",
        "sector:" + "x" * 60 + ":0",
    ],
)
def test_malformed_callback_data_is_rejected(data):
    assert parse_callback(data) is None


@pytest.mark.parametrize("token,index", [("short", 0), ("validtoken", -1), ("validtoken", 4), ("validtoken", True)])
def test_encoding_rejects_invalid_parts(token, index):
    with pytest.raises(ValueError):
        encode_callback(token, index)


# --- Preparing markup ---


def test_prepare_markup_stores_state_before_any_message_exists(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        message_thread_id=42,
        actions=(
            InteractionAction("Tell me more", "ask", "Continue with one fresh detail."),
            InteractionAction("Delete", "delete"),
        ),
    )

    assert prepared is not None
    assert [[button.text for button in row] for row in prepared.markup.inline_keyboard] == [
        ["Tell me more"],
        ["Delete"],
    ]
    state = interaction_registry(context).get(prepared.token)
    assert state is not None
    assert state.message_id is None
    assert state.message_thread_id == 42
    assert encode_callback(prepared.token, 1) == prepared.markup.inline_keyboard[1][0].callback_data

    prepared.record_message(SimpleNamespace(message_id=77))
    prepared.record_reply_text("the answer")
    assert state.message_id == 77
    assert state.reply_text == "the answer"
    prepared.discard()
    assert interaction_registry(context).get(prepared.token) is None


def test_prepare_markup_rejects_missing_chat_and_odd_actions(make_context):
    context = make_context()

    assert prepare_markup(context, chat_id=None, actions=(FOLLOW_UP,)) is None
    assert prepare_markup(context, chat_id=1, actions=[]) is None
    assert prepare_markup(context, chat_id=1, actions=(FOLLOW_UP,) * 5) is None
    assert prepare_markup(context, chat_id=1, actions=42) is None


def texts_by_row(prepared):
    return [[button.text for button in row] for row in prepared.markup.inline_keyboard]


def test_auto_layout_keeps_two_short_buttons_on_one_row(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("Yes", "ask", "Yes please."),
            InteractionAction("No", "ask", "No thanks."),
        ),
    )

    assert texts_by_row(prepared) == [["Yes", "No"]]


def test_auto_layout_splits_four_medium_labels_into_two_rows(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=tuple(InteractionAction(f"Option {number}", "ask", "x") for number in range(4)),
    )

    assert texts_by_row(prepared) == [["Option 0", "Option 1"], ["Option 2", "Option 3"]]


def test_auto_layout_keeps_label_sized_pairs_together(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("🐝 More bee facts", "ask", "x"),
            InteractionAction("🗣 Say it as a bee", "ask", "x"),
            InteractionAction("🖼 Bee-dog facts", "ask", "x"),
            InteractionAction("Delete", "delete"),
        ),
    )

    assert texts_by_row(prepared) == [
        ["🐝 More bee facts", "🗣 Say it as a bee"],
        ["🖼 Bee-dog facts"],
        ["Delete"],
    ]


def test_auto_layout_counts_emoji_as_two_columns(make_context):
    context = make_context()
    emoji = prepare_markup(
        context,
        chat_id=1,
        actions=tuple(InteractionAction("🐝" * 10, "ask", "x") for _ in range(2)),
    )
    ascii_labels = prepare_markup(
        context,
        chat_id=1,
        actions=tuple(InteractionAction("abcdefghij", "ask", "x") for _ in range(2)),
    )

    assert texts_by_row(emoji) == [["🐝" * 10], ["🐝" * 10]]
    assert texts_by_row(ascii_labels) == [["abcdefghij", "abcdefghij"]]


def test_auto_layout_never_pairs_labels_wider_than_a_row(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("X" * 28, "ask", "x"),
            InteractionAction("Y" * 28, "ask", "x"),
            InteractionAction("Hi", "ask", "x"),
            InteractionAction("No", "ask", "x"),
        ),
    )

    rows = [row for row in prepared.markup.inline_keyboard]
    assert [[button.text for button in row] for row in rows] == [
        ["X" * 28],
        ["Y" * 28, "Hi", "No"],
    ]


def test_auto_layout_puts_delete_on_its_own_last_row(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("Yes", "ask", "Yes please."),
            InteractionAction("Delete", "delete"),
            InteractionAction("No", "ask", "No thanks."),
        ),
    )

    assert texts_by_row(prepared) == [["Yes", "No"], ["Delete"]]


def test_explicit_rows_group_buttons_and_keep_flat_callback_indices(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("First", "ask", "x", 1),
            InteractionAction("Second", "ask", "x", 2),
            InteractionAction("Third", "ask", "x", 1),
        ),
    )

    assert texts_by_row(prepared) == [["First", "Third"], ["Second"]]
    # The third button lives on the first keyboard row but keeps its flat index.
    assert prepared.markup.inline_keyboard[0][1].callback_data == encode_callback(prepared.token, 2)
    assert prepared.markup.inline_keyboard[1][0].callback_data == encode_callback(prepared.token, 1)


def test_an_unset_row_joins_the_last_explicit_row_when_it_fits(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("First", "ask", "x", 1),
            InteractionAction("Also", "ask", "x"),
        ),
    )

    assert texts_by_row(prepared) == [["First", "Also"]]


def test_an_unset_row_starts_a_new_row_when_the_last_one_is_full(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("A long first label", "ask", "x", 1),
            InteractionAction("Another fairly long label", "ask", "x"),
        ),
    )

    assert texts_by_row(prepared) == [["A long first label"], ["Another fairly long label"]]


def test_named_rows_come_first_even_when_an_unset_button_precedes_them(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("Early", "ask", "x"),
            InteractionAction("Named", "ask", "x", 1),
        ),
    )

    # Unset buttons follow the named rows; the number is a row, not a list position.
    assert texts_by_row(prepared) == [["Named", "Early"]]


def test_explicit_rows_are_ordered_by_their_number(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("Third", "ask", "x", 3),
            InteractionAction("First", "ask", "x", 1),
        ),
    )

    assert texts_by_row(prepared) == [["First"], ["Third"]]


def test_an_unset_delete_still_gets_its_own_row_in_explicit_mode(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("First", "ask", "x", 1),
            InteractionAction("Second", "ask", "x", 2),
            InteractionAction("Delete", "delete"),
        ),
    )

    assert texts_by_row(prepared) == [["First"], ["Second"], ["Delete"]]


def test_each_delete_button_gets_its_own_row(make_context):
    context = make_context()
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=(
            InteractionAction("Delete", "delete"),
            InteractionAction("Delete", "delete"),
        ),
    )

    assert len(prepared.markup.inline_keyboard) == 2
    assert all(len(row) == 1 for row in prepared.markup.inline_keyboard)


def test_symbol_emoji_count_as_two_columns(make_context):
    context = make_context()
    # U+2764 is East Asian "N" but still a pictograph: counting it as one
    # column would squeeze two of these labels onto one row.
    prepared = prepare_markup(
        context,
        chat_id=1,
        actions=tuple(InteractionAction("❤" * 10, "ask", "x") for _ in range(2)),
    )

    assert texts_by_row(prepared) == [["❤" * 10], ["❤" * 10]]


def test_the_same_action_object_twice_keeps_both_callback_indices(make_context):
    context = make_context()
    shared = InteractionAction("Same", "ask", "x")
    prepared = prepare_markup(context, chat_id=1, actions=(shared, shared))

    assert texts_by_row(prepared) == [["Same", "Same"]]
    assert [button.callback_data for button in prepared.markup.inline_keyboard[0]] == [
        encode_callback(prepared.token, 0),
        encode_callback(prepared.token, 1),
    ]


def test_pending_actions_are_consumed_once(make_context):
    context = make_context()

    set_pending_actions(context, [{"label": "Again", "action": "ask", "prompt": "Answer again differently."}])
    pending = take_pending_actions(context)

    assert pending == (InteractionAction("Again", "ask", "Answer again differently."),)
    assert take_pending_actions(context) is None
    with pytest.raises(ValueError):
        set_pending_actions(context, [])


# --- Callback routing ---


async def test_unknown_and_malformed_tokens_get_an_expired_alert(make_context, recording_message):
    context = make_context()
    message = callback_message(recording_message, message_id=50)

    for data in ("sector:short:0", "sector:" + "a" * 12 + ":0"):
        update = callback_update(message, data)
        await handle_interaction_callback(update, context)
        update.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)
        assert context.bot.delete_message.await_count == 0


async def test_expired_registry_state_gets_an_expired_alert(make_context, recording_message):
    context = make_context()
    now = [100.0]
    registry = InteractionRegistry(ttl_sec=10, max_entries=5, clock=lambda: now[0])
    context.bot_data[INTERACTION_REGISTRY_KEY] = registry
    state = state_for(created_at=100.0)
    registry.add(state)
    message = callback_message(recording_message, message_id=50)
    update = callback_update(message, encode_callback(state.token, 0))

    now[0] = 111.0
    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)
    assert len(registry) == 0


async def test_callback_without_a_query_is_ignored(make_context):
    await handle_interaction_callback(SimpleNamespace(callback_query=None), make_context())


async def test_wrong_chat_and_topic_are_rejected_without_acting(make_context, recording_message, monkeypatch):
    run_agent = AsyncMock()
    monkeypatch.setattr("sector_ai.agent.run_agent", run_agent)
    context = make_context()

    wrong_chat = state_for(chat_id=2, thread_id=None)
    store(context, wrong_chat)
    message = callback_message(recording_message, chat_id=1, message_id=50)
    update = callback_update(message, encode_callback(wrong_chat.token, 0))
    await handle_interaction_callback(update, context)
    update.callback_query.answer.assert_awaited_once_with(INVALID_TEXT, show_alert=True)

    wrong_topic = state_for(chat_id=1, thread_id=42)
    store(context, wrong_topic)
    message = callback_message(recording_message, chat_id=1, message_id=51, thread_id=None)
    update = callback_update(message, encode_callback(wrong_topic.token, 0))
    await handle_interaction_callback(update, context)
    update.callback_query.answer.assert_awaited_once_with(INVALID_TEXT, show_alert=True)

    run_agent.assert_not_awaited()
    context.bot.delete_message.assert_not_awaited()


async def test_an_out_of_range_index_or_unknown_action_expires(make_context, recording_message):
    context = make_context()
    state = state_for(actions=(FOLLOW_UP,))
    store(context, state)
    message = callback_message(recording_message, message_id=50)

    update = callback_update(message, encode_callback(state.token, 1))
    await handle_interaction_callback(update, context)
    update.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)

    bad = InteractionState(
        token=new_token(),
        chat_id=1,
        actions=(InteractionAction("Odd", "not-an-action"),),
        created_at=time.monotonic(),
    )
    store(context, bad)
    update = callback_update(message, encode_callback(bad.token, 0))
    await handle_interaction_callback(update, context)
    update.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)


async def test_a_double_click_runs_the_action_once(make_context, recording_message, monkeypatch):
    context = make_context()
    state = state_for(actions=(FOLLOW_UP,), reply_text="old")
    store(context, state)
    message = callback_message(recording_message, message_id=50)
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def follow_up(*args, **kwargs):
        calls.append(kwargs["interaction"])
        started.set()
        await release.wait()

    monkeypatch.setattr("sector_ai.agent.run_agent", follow_up)
    first = callback_update(message, encode_callback(state.token, 0))
    second = callback_update(message, encode_callback(state.token, 0))

    task = asyncio.create_task(handle_interaction_callback(first, context))
    await started.wait()
    await handle_interaction_callback(second, context)
    release.set()
    await task

    assert [call.action for call in calls] == ["ask"]
    first.callback_query.answer.assert_awaited_once()
    second.callback_query.answer.assert_awaited_once()


async def test_answering_the_callback_does_not_wait_for_the_follow_up(make_context, recording_message, monkeypatch):
    context = make_context()
    state = state_for(actions=(InteractionAction("Explain that", "ask", "Explain it in simpler terms."),))
    store(context, state)
    message = callback_message(recording_message, message_id=50)
    update = callback_update(message, encode_callback(state.token, 0))
    answered = []

    async def follow_up(*args, **kwargs):
        answered.append(update.callback_query.answer.await_count)

    monkeypatch.setattr("sector_ai.agent.run_agent", follow_up)

    await handle_interaction_callback(update, context)

    assert answered == [1]


async def test_a_follow_up_failure_does_not_escape_the_handler(make_context, recording_message, monkeypatch):
    context = make_context()
    state = state_for(actions=(FOLLOW_UP,))
    store(context, state)
    message = callback_message(recording_message, message_id=50)
    update = callback_update(message, encode_callback(state.token, 0))
    monkeypatch.setattr("sector_ai.agent.run_agent", AsyncMock(side_effect=RuntimeError("down")))

    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once()


async def test_a_failed_callback_answer_does_not_block_the_action(make_context, recording_message, monkeypatch):
    context = make_context()
    state = state_for(actions=(FOLLOW_UP,))
    store(context, state)
    message = callback_message(recording_message, message_id=50)
    update = callback_update(message, encode_callback(state.token, 0))
    update.callback_query.answer = AsyncMock(side_effect=BadRequest("query is too old"))
    run_agent = AsyncMock()
    monkeypatch.setattr("sector_ai.agent.run_agent", run_agent)

    await handle_interaction_callback(update, context)

    run_agent.assert_awaited_once()


@pytest.mark.parametrize(
    "prompt",
    [
        "Explain the previous reply in simpler terms.",
        "Tell a completely different joke.",
    ],
)
async def test_follow_up_actions_run_the_graph_and_record_an_interaction_event(make_context, recording_message, prompt):
    context = make_context("Fresh answer")
    message = callback_message(recording_message, message_id=60, thread_id=42)
    state = state_for(
        thread_id=42,
        message_id=60,
        actions=(InteractionAction("Go on", "ask", prompt),),
        reply_text="The old answer",
    )
    store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once()
    assert message.texts("reply_text")[-1] == "Fresh answer"
    history = context.chat_data["topics"][42]["message_history"]
    events = [item for item in history if isinstance(item, HumanMessage) and item.name == "telegram_event"]
    assert events
    event = events[-1]
    assert "Telegram interaction event (observed data)" in event.content
    assert prompt in event.content
    assert "The old answer" in event.content
    assert event.additional_kwargs["interaction"]["action"] == "ask"
    assert not any(isinstance(item, SystemMessage) for item in history)
    # The instruction is turn-scoped, not stored; it reaches the model prompt and
    # points at the prompt recorded with the event.
    assert any(
        "button's prompt" in str(message.content)
        for request in context.bot_llm.received
        for message in request
        if isinstance(message, SystemMessage)
    )
    # The synthetic event did not become a Telegram reply target.
    assert message.message_id == 60
    # The clicked row is one-shot: it is removed before the follow-up runs.
    assert message.calls_to("edit_reply_markup")[-1][1]["reply_markup"] is None


async def test_delete_removes_only_the_registered_button_message(make_context, recording_message):
    context = make_context()
    message = callback_message(recording_message, message_id=70)
    state = state_for(
        actions=(InteractionAction("Delete", "delete"),),
        message_id=70,
        message_ids=[60, 70],
    )
    registry = store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    context.bot.delete_message.assert_has_awaits(
        [
            call(chat_id=1, message_id=60),
            call(chat_id=1, message_id=70),
        ]
    )
    assert len(registry) == 0
    update.callback_query.answer.assert_awaited_once_with(DELETED_TEXT, show_alert=False)
    assert any(
        "message_deleted" in item.content and "[60, 70]" in item.content for item in context.chat_message_history
    )


@pytest.mark.parametrize(
    ("error", "expected_text"),
    [
        (BadRequest("message can't be deleted"), DELETE_FAILED_TEXT),
        (NetworkError("timeout"), DELETE_UNCONFIRMED_TEXT),
        (Forbidden("not allowed"), DELETE_FAILED_TEXT),
    ],
)
async def test_a_failed_delete_is_toasted_and_keeps_the_state(make_context, recording_message, error, expected_text):
    context = make_context()
    context.bot.delete_message = AsyncMock(side_effect=error)
    message = callback_message(recording_message, message_id=70)
    state = state_for(actions=(InteractionAction("Delete", "delete"),), message_id=70)
    registry = store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once_with(expected_text, show_alert=True)
    assert len(registry) == 1


@pytest.mark.parametrize(
    ("other_outcomes", "confirmed", "toast"),
    [
        ([True, True], [49, 50], "The reply is gone."),
        ([NetworkError("timeout"), True], [50], DELETE_UNCONFIRMED_TEXT),
        ([BadRequest("Message to delete not found")] * 2, [], "The reply is gone."),
    ],
)
async def test_delete_skips_absent_parts_and_records_only_confirmations(
    make_context, recording_message, other_outcomes, confirmed, toast
):
    context = make_context()
    state = state_for(actions=(InteractionAction("Delete", "delete"),), message_ids=[48, 49, 50])
    registry = store(context, state)
    context.bot.delete_message.side_effect = [BadRequest("Message to delete not found"), *other_outcomes]
    update = callback_update(callback_message(recording_message), encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    assert context.bot.delete_message.await_args_list == [call(chat_id=1, message_id=i) for i in (48, 49, 50)]
    assert registry.get(state.token) is None
    update.callback_query.answer.assert_awaited_once_with(toast, show_alert=toast == DELETE_UNCONFIRMED_TEXT)
    events = [json.loads(item.content.split(": ", 1)[1]) for item in context.chat_message_history]
    assert events == ([{"event": "message_deleted", "message_ids": confirmed}] if confirmed else [])


async def test_delete_without_a_known_message_id_reports_failure(make_context, recording_message):
    context = make_context()
    message = callback_message(recording_message, message_id=None)
    state = state_for(actions=(InteractionAction("Delete", "delete"),), message_id=None)
    registry = store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once_with(DELETE_FAILED_TEXT, show_alert=True)
    assert len(registry) == 1


async def test_delete_is_limited_to_the_person_who_asked(make_context, recording_message):
    context = make_context()
    message = callback_message(recording_message, message_id=70)
    state = state_for(
        actions=(InteractionAction("Delete", "delete"),),
        message_id=70,
        source_user_id=99,
    )
    store(context, state)
    update = callback_update(message, encode_callback(state.token, 0), user_id=98)

    await handle_interaction_callback(update, context)

    context.bot.delete_message.assert_not_awaited()
    update.callback_query.answer.assert_awaited_once_with(
        "Only the person who asked can delete this reply.", show_alert=True
    )


async def test_button_actions_are_rate_limited_per_user(make_context, recording_message, make_settings, monkeypatch):
    context = make_context(settings=make_settings(interaction_cooldown_sec=30))
    run = AsyncMock()
    monkeypatch.setattr("sector_ai.agent.run_agent", run)
    first_message = callback_message(recording_message, message_id=70)
    first_state = state_for(
        actions=(FOLLOW_UP,),
        message_id=70,
        source_user_id=99,
    )
    store(context, first_state)
    second_message = callback_message(recording_message, message_id=71)
    second_state = state_for(
        actions=(FOLLOW_UP,),
        message_id=71,
        source_user_id=99,
    )
    store(context, second_state)

    first = callback_update(first_message, encode_callback(first_state.token, 0), user_id=99)
    await handle_interaction_callback(first, context)
    second = callback_update(second_message, encode_callback(second_state.token, 0), user_id=99)
    await handle_interaction_callback(second, context)

    assert run.await_count == 1
    second.callback_query.answer.assert_awaited_once_with(
        "Please wait a moment before pressing another button.", show_alert=True
    )


async def test_buttons_from_before_clear_expire(make_context, recording_message):
    context = make_context()
    context.conversation_data["interaction_generation"] = 1
    message = callback_message(recording_message, message_id=70)
    state = state_for(message_id=70, generation=0)
    store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)


async def test_topic_generation_is_checked_in_the_topic(make_context, recording_message):
    context = make_context()
    context.chat_data["topics"] = {42: {"interaction_generation": 1}}
    message = callback_message(recording_message, message_id=70, thread_id=42)
    state = state_for(message_id=70, thread_id=42, generation=0)
    store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))

    await handle_interaction_callback(update, context)

    update.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)


async def test_delete_records_its_event_under_the_conversation_lock(make_context, recording_message):
    context = make_context()
    message = callback_message(recording_message, message_id=70)
    state = state_for(
        actions=(InteractionAction("Delete", "delete"),),
        message_id=70,
        message_ids=[70],
    )
    store(context, state)
    update = callback_update(message, encode_callback(state.token, 0))
    locked = []
    original = context.save_message_deleted

    def save(identifiers, **kwargs):
        locked.append(context.conversation_lock.locked())
        original(identifiers, **kwargs)

    context.save_message_deleted = save

    await handle_interaction_callback(update, context)

    assert locked == [True]


# --- Markup on delivered replies ---


def stage(context, label="Tell me more", prompt="Continue with a fresh detail."):
    set_pending_actions(context, [{"label": label, "action": "ask", "prompt": prompt}])


async def test_a_reply_without_model_buttons_gets_no_keyboard(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=0, streaming_chunk_size=0))
    source = callback_message(recording_message, message_id=50)
    reply = LazyReply(context, source)

    response = await handle_streaming_response(context, reply, aiter_chunks(chunks("alpha", " ", "beta")), "Chat")

    assert response == "alpha beta"
    assert "reply_markup" not in source.calls_to("reply_text")[-1][1]
    assert "reply_markup" not in source.calls_to("edit_text")[-1][1]
    assert context.bot.edit_message_reply_markup.await_count == 0
    assert len(interaction_registry(context)) == 0


async def test_model_buttons_attach_after_the_final_edit(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=0, streaming_chunk_size=0))
    stage(context)
    source = callback_message(recording_message, message_id=50)
    reply = LazyReply(context, source)

    response = await handle_streaming_response(context, reply, aiter_chunks(chunks("alpha", " ", "beta")), "Chat")

    assert response == "alpha beta"
    assert "reply_markup" not in source.calls_to("reply_text")[-1][1]
    assert "reply_markup" not in source.calls_to("edit_text")[-1][1]
    markup = context.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    assert markup.inline_keyboard[0][0].text == "Tell me more"
    assert context.bot.edit_message_reply_markup.await_args.kwargs["message_id"] == 50
    token = parse_callback(markup.inline_keyboard[0][0].callback_data)[0]
    stored = interaction_registry(context).get(token)
    assert stored is not None
    assert stored.message_id == 50
    assert stored.reply_text == "alpha beta"
    assert stored.actions[0].prompt == "Continue with a fresh detail."


async def test_draft_previews_carry_no_markup_but_the_final_send_does(make_context, recording_message, make_settings):
    context = make_context(
        settings=make_settings(
            streaming_drafts=True,
            streaming_interval_sec=0,
            streaming_chunk_size=0,
            streaming_draft_interval_sec=0,
        )
    )
    stage(context)
    source = callback_message(recording_message, message_id=51)
    reply = LazyReply(context, source)

    await handle_streaming_response(context, reply, aiter_chunks(chunks("alpha", " ", "beta")), "Chat")

    assert context.bot.send_message_draft.await_count >= 1
    assert all("reply_markup" not in call.kwargs for call in context.bot.send_message_draft.await_args_list)
    assert "reply_markup" not in source.calls_to("reply_text")[-1][1]
    markup = context.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    assert markup.inline_keyboard[0][0].text == "Tell me more"


async def test_a_long_reply_puts_buttons_on_the_last_part(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context)
    source = callback_message(recording_message, message_id=52)
    reply = LazyReply(context, source)

    response = await handle_streaming_response(context, reply, aiter_chunks(chunks("x" * 5000)), "Chat")

    assert response == "x" * 5000
    assert "reply_markup" not in source.calls_to("reply_text")[0][1]
    assert "reply_markup" not in context.bot.send_message.await_args.kwargs
    # The keyboard goes on the last delivered part, not the first.
    assert context.bot.edit_message_reply_markup.await_args.kwargs["message_id"] == 0


async def test_reply_buttons_can_be_disabled(make_context, recording_message, make_settings):
    context = make_context(
        settings=make_settings(reply_buttons=False, streaming_interval_sec=999, streaming_chunk_size=999999)
    )
    stage(context)
    source = callback_message(recording_message, message_id=53)
    reply = LazyReply(context, source)

    await handle_streaming_response(context, reply, aiter_chunks(chunks("Hello")), "Chat")

    assert "reply_markup" not in source.calls_to("reply_text")[-1][1]
    assert context.bot.edit_message_reply_markup.await_count == 0
    assert len(interaction_registry(context)) == 0


async def test_custom_system_prompt_replies_get_no_buttons(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context)
    source = callback_message(recording_message, message_id=58)
    reply = LazyReply(context, source, allow_buttons=False)

    await handle_streaming_response(context, reply, aiter_chunks(chunks("Hello")), "Chat")

    assert context.bot.edit_message_reply_markup.await_count == 0
    assert len(interaction_registry(context)) == 0


async def test_a_partial_stream_that_errors_gets_no_buttons(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context)
    source = callback_message(recording_message, message_id=59)
    reply = LazyReply(context, source)

    async def broken():
        yield SimpleNamespace(content="Partial")
        raise RuntimeError("stream broke")

    await handle_streaming_response(context, reply, broken(), "Chat")

    assert context.bot.edit_message_reply_markup.await_count == 0
    assert len(interaction_registry(context)) == 0


async def test_a_turn_without_text_attaches_nothing(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    source = callback_message(recording_message, message_id=54)
    reply = LazyReply(context, source)

    response = await handle_streaming_response(context, reply, aiter_chunks([None]), "Chat")

    assert response == ""
    assert source.shown() == []
    assert len(interaction_registry(context)) == 0


async def test_an_error_notice_carries_no_buttons(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context)
    source = callback_message(recording_message, message_id=59)
    reply = LazyReply(context, source)

    async def exploding():
        yield SimpleNamespace(content="partial")
        raise RuntimeError("boom")

    response = await handle_streaming_response(context, reply, exploding(), "Chat")

    assert response == ""
    assert source.texts("reply_text")[-1].startswith("Error processing chat:")
    assert "reply_markup" not in source.calls_to("reply_text")[-1][1]
    assert len(interaction_registry(context)) == 0


async def test_a_failed_first_send_discards_the_keyboard_state(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context)
    source = callback_message(recording_message, message_id=55, fail_times=10)
    reply = LazyReply(context, source)

    response = await handle_streaming_response(context, reply, aiter_chunks(chunks("Hello")), "Chat")

    assert response == ""
    assert reply.failed is True
    assert len(interaction_registry(context)) == 0


class FormattingRejectingMessage:
    """Accepts plain text, rejects styled text, and records every send."""

    def __init__(self):
        self.chat = SimpleNamespace(id=1, type="private")
        self.chat_id = 1
        self.message_id = 58
        self.text = "previous answer"
        self.calls = []

    async def reply_text(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if kwargs.get("entities"):
            raise BadRequest("Can't parse entities")
        return self

    async def edit_text(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return self


async def test_a_plain_text_retry_keeps_model_requested_buttons(make_context, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context, "Again", "Answer again with a different angle.")
    source = FormattingRejectingMessage()
    reply = LazyReply(context, source)

    response = await handle_streaming_response(context, reply, aiter_chunks(chunks("**bold**")), "Chat")

    assert response == "**bold**"
    assert len(source.calls) == 2
    assert source.calls[0][1]["entities"]
    assert "reply_markup" not in source.calls[0][1]
    assert source.calls[1][1]["entities"] is None
    markup = context.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    assert [button.text for button in markup.inline_keyboard[0]] == ["Again"]
    assert take_pending_actions(context) is None


async def test_the_model_buttons_are_the_whole_row(make_context, recording_message, make_settings):
    context = make_context(settings=make_settings(streaming_interval_sec=999, streaming_chunk_size=999999))
    stage(context, "Again", "Answer again with a different angle.")
    source = callback_message(recording_message, message_id=56)
    reply = LazyReply(context, source)

    await handle_streaming_response(context, reply, aiter_chunks(chunks("Hello")), "Chat")

    markup = context.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    assert [button.text for button in markup.inline_keyboard[0]] == ["Again"]
    assert take_pending_actions(context) is None


async def test_reply_buttons_false_suppresses_even_model_buttons(make_context, recording_message, make_settings):
    context = make_context(
        settings=make_settings(reply_buttons=False, streaming_interval_sec=999, streaming_chunk_size=999999)
    )
    stage(context, "Again", "Answer again with a different angle.")
    source = callback_message(recording_message, message_id=57)
    reply = LazyReply(context, source)

    await handle_streaming_response(context, reply, aiter_chunks(chunks("Hello")), "Chat")

    assert context.bot.edit_message_reply_markup.await_count == 0
    assert len(interaction_registry(context)) == 0


# --- offer_actions tool ---


def offer_tool(context, update):
    return next(tool for tool in builtin_tools(update, context, context.bot_llm) if tool.name == "offer_actions")


def test_offer_actions_tool_schema_is_strict(make_context, make_update):
    context = make_context()
    tool = offer_tool(context, make_update(text="hello"))

    assert tool.parameters["required"] == ["buttons"]
    assert tool.parameters["additionalProperties"] is False
    buttons = tool.parameters["properties"]["buttons"]
    assert buttons["minItems"] == 1
    assert buttons["maxItems"] == 4
    assert buttons["items"]["required"] == ["label", "action"]
    assert buttons["items"]["additionalProperties"] is False
    assert buttons["items"]["properties"]["action"]["enum"] == ["ask", "delete"]
    assert buttons["items"]["properties"]["prompt"]["maxLength"] == 500
    assert buttons["items"]["properties"]["row"]["minimum"] == 1
    assert buttons["items"]["properties"]["row"]["maximum"] == 4


def test_button_validation_accepts_and_bounds_an_optional_row():
    [placed] = validate_actions([{"label": "Yes", "action": "ask", "prompt": "x", "row": 2}])
    assert placed.row == 2

    for row in (0, 5, "2", True, 1.5):
        with pytest.raises(ValueError, match="row must be"):
            validate_actions([{"label": "Yes", "action": "ask", "prompt": "x", "row": row}])


def test_offer_actions_is_not_offered_when_buttons_are_disabled(make_context, make_update, make_settings):
    context = make_context(settings=make_settings(reply_buttons=False))
    names = [tool.name for tool in builtin_tools(make_update(text="hi"), context, context.bot_llm)]
    assert "offer_actions" not in names


def test_button_validation_requires_a_prompt_for_follow_ups_and_forces_delete_labels():
    [delete] = validate_actions([{"label": "More info", "action": "delete"}])
    assert delete.label == "Delete"

    with pytest.raises(ValueError, match="need a prompt"):
        validate_actions([{"label": "More", "action": "ask"}])
    with pytest.raises(ValueError, match="do not take a prompt"):
        validate_actions([{"label": "Delete", "action": "delete", "prompt": "remove it"}])
    with pytest.raises(ValueError, match="single line"):
        validate_actions([{"label": "More", "action": "ask", "prompt": "one\ntwo"}])
    with pytest.raises(ValueError, match="formatting"):
        validate_actions([{"label": "\u202eMore", "action": "ask", "prompt": "x"}])


async def test_offer_actions_stages_valid_buttons_without_sending(make_context, make_update):
    context = make_context()
    update = make_update(text="hello")
    tool = offer_tool(context, update)

    result = await tool.invoke(
        {
            "buttons": [
                {"label": "Tell me more", "action": "ask", "prompt": "Continue with a fresh detail."},
                {"label": "Delete", "action": "delete"},
            ]
        }
    )

    assert result["status"] == "success"
    assert result["buttons"] == ["Tell me more", "Delete"]
    assert take_pending_actions(context) == (
        InteractionAction("Tell me more", "ask", "Continue with a fresh detail."),
        InteractionAction("Delete", "delete"),
    )
    assert update.message.calls == []


async def test_offer_actions_in_a_real_turn_attaches_the_buttons(make_context, make_update, make_settings):
    model = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "offer_actions",
                        "args": {
                            "buttons": [
                                {"label": "Again", "action": "ask", "prompt": "Answer again with a different angle."}
                            ]
                        },
                        "id": "call-actions",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Here is the answer."),
        ]
    )
    context = make_context(
        model=model,
        settings=make_settings(
            context_length=20000,
            streaming_interval_sec=999,
            streaming_chunk_size=999999,
        ),
    )
    update = make_update(text="hello", message_id=10)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    markup = context.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    assert [button.text for button in markup.inline_keyboard[0]] == ["Again"]
    assert take_pending_actions(context) is None


async def test_buttons_offered_after_text_attach_to_that_text(make_context, make_update, make_settings):
    model = ToolModel(
        responses=[
            AIMessage(
                content="One moment.",
                tool_calls=[
                    {
                        "name": "offer_actions",
                        "args": {
                            "buttons": [{"label": "More", "action": "ask", "prompt": "Continue with one more detail."}]
                        },
                        "id": "call-interim",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Here is the answer."),
        ]
    )
    context = make_context(
        model=model,
        settings=make_settings(
            context_length=20000,
            streaming_interval_sec=999,
            streaming_chunk_size=999999,
        ),
    )
    update = make_update(text="hello", message_id=10)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    # Text first, then offer_actions in the same response: that text is the
    # reply, so the buttons go on it, and the later text gets none.
    context.bot.edit_message_reply_markup.assert_awaited_once()
    kwargs = context.bot.edit_message_reply_markup.await_args.kwargs
    assert [button.text for button in kwargs["reply_markup"].inline_keyboard[0]] == ["More"]
    token = parse_callback(kwargs["reply_markup"].inline_keyboard[0][0].callback_data)[0]
    assert interaction_registry(context).get(token).reply_text == "One moment."
    receipt = next(
        item for item in context.chat_message_history if getattr(item, "tool_call_id", None) == "call-interim"
    )
    assert "attached to the message you just wrote" in receipt.content
    assert PENDING_ACTIONS_KEY not in context.conversation_data


@pytest.mark.parametrize(
    "buttons",
    [
        [],
        [{}],
        [{"label": "", "action": "ask", "prompt": "x"}],
        [{"label": " " * 2, "action": "ask", "prompt": "x"}],
        [{"label": "x" * 31, "action": "ask", "prompt": "x"}],
        [{"label": "bad\nlabel", "action": "ask", "prompt": "x"}],
        [{"label": "More", "action": "jump"}],
        [{"label": "More", "action": "ask"}],
        [{"label": "More", "action": "ask", "prompt": "x" * 501}],
        [{"label": "More", "action": "ask", "prompt": "x", "extra": True}],
        [{"label": "More", "action": "ask", "prompt": "x", "row": 0}],
        [{"label": "More", "action": "ask", "prompt": "x", "row": 5}],
        [{"label": "Delete", "action": "delete", "prompt": "remove it"}],
        ["not-an-object"],
        [{"label": "One", "action": "ask", "prompt": "x"}] * 5,
        {"not": "a list"},
    ],
)
async def test_offer_actions_rejects_invalid_buttons(make_context, make_update, buttons):
    context = make_context()
    update = make_update(text="hello")
    tool = offer_tool(context, update)

    result = await tool.invoke({"buttons": buttons})

    assert result["status"] == "error"
    assert PENDING_ACTIONS_KEY not in context.conversation_data


async def test_offer_actions_after_delivered_text_asks_to_attach_there(make_context, make_update):
    context = make_context()
    update = make_update(text="hello")
    tool = offer_tool(context, update)
    mark_reply_delivered(context)

    result = await tool.invoke(
        {"buttons": [{"label": "More", "action": "ask", "prompt": "Continue with one more detail."}]}
    )

    assert result["status"] == "success"
    assert "attached to the message you just wrote" in result["note"]
    assert take_attach_to_delivered(context) is True
    assert take_pending_actions(context) == (InteractionAction("More", "ask", "Continue with one more detail."),)


def offer_call(identifier="call-offer", content="", label="More"):
    return AIMessage(
        content=content,
        tool_calls=[
            {
                "name": "offer_actions",
                "args": {"buttons": [{"label": label, "action": "ask", "prompt": "Continue with one more detail."}]},
                "id": identifier,
                "type": "tool_call",
            }
        ],
    )


def distinct_replies(update, recording_message, start=101):
    """Give every reply its own Telegram message, so targets can be told apart."""
    sent = []

    async def reply_text(text, **kwargs):
        message = recording_message(text=text)
        message.message_id = start + len(sent)
        sent.append(message)
        return message

    update.message.reply_text = reply_text
    return sent


def receipt_for(context, identifier):
    return next(item for item in context.chat_message_history if getattr(item, "tool_call_id", None) == identifier)


def tool_turn_context(make_context, make_settings, *responses):
    return make_context(
        model=ToolModel(responses=list(responses)),
        settings=make_settings(context_length=20000, streaming_interval_sec=999, streaming_chunk_size=999999),
    )


async def test_same_response_buttons_end_the_turn_on_that_text(
    make_context, make_update, make_settings, recording_message
):
    context = tool_turn_context(
        make_context,
        make_settings,
        offer_call(content="Report's in the chat."),
        AIMessage(content="One more thing."),
    )
    update = make_update(text="hello", message_id=10)
    sent = distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    # Text plus nothing but offer_actions is a finished reply: no second model
    # call, so no second message answering the same request again.
    assert [message.message_id for message in sent] == [101]
    assert [message.content for message in context.bot_llm.responses] == ["One more thing."]
    context.bot.edit_message_reply_markup.assert_awaited_once()
    kwargs = context.bot.edit_message_reply_markup.await_args.kwargs
    assert kwargs["message_id"] == 101
    token = parse_callback(kwargs["reply_markup"].inline_keyboard[0][0].callback_data)[0]
    state = interaction_registry(context).get(token)
    assert state.message_ids == [101]
    assert state.source_user_id == 99


def press(label="Outbox pattern"):
    from sector_ai.interactions import InteractionTrigger

    return InteractionTrigger(action="ask", label=label, prompt="Explain the outbox pattern.", reply_text="Earlier.")


def system_texts(request):
    return [str(message.content) for message in request if isinstance(message, SystemMessage)]


async def test_a_button_press_answered_with_buttons_gets_exactly_one_reply(
    make_context, make_update, make_settings, recording_message
):
    context = tool_turn_context(
        make_context,
        make_settings,
        offer_call(content="Here is the outbox pattern."),
        AIMessage(content="That press is the same one as before."),
    )
    update = make_update(text="previous answer", message_id=50)
    sent = distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True, ingest=False, interaction=press())

    assert [message.text for message in sent] == ["Here is the outbox pattern."]
    assert len(context.bot_llm.received) == 1
    context.bot.edit_message_reply_markup.assert_awaited_once()


async def test_a_later_call_in_a_button_turn_is_told_the_press_is_answered(
    make_context, make_update, make_settings, recording_message
):
    mixed = offer_call(content="Here is the outbox pattern.")
    mixed.tool_calls.insert(
        0, {"name": "react_to_message", "args": {"emoji": "👍"}, "id": "call-react", "type": "tool_call"}
    )
    context = tool_turn_context(make_context, make_settings, mixed, AIMessage(content=""))
    update = make_update(text="previous answer", message_id=50)
    distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True, ingest=False, interaction=press())

    # Another tool ran, so the loop continues, but with the one-shot suffix.
    first, second = context.bot_llm.received
    assert any("Do what that button's prompt asks" in text for text in system_texts(first))
    assert not any("Do what that button's prompt asks" in text for text in system_texts(second))
    assert any("already answered that press" in text for text in system_texts(second))
    assert "turn_system_suffix" not in context.conversation_data


async def test_a_reaction_alone_does_not_answer_a_button_press(
    make_context, make_update, make_settings, recording_message
):
    reaction_only = AIMessage(
        content="",
        tool_calls=[{"name": "react_to_message", "args": {"emoji": "👍"}, "id": "call-react", "type": "tool_call"}],
    )
    context = tool_turn_context(
        make_context, make_settings, reaction_only, AIMessage(content="Here is the outbox pattern.")
    )
    update = make_update(text="previous answer", message_id=50)
    sent = distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True, ingest=False, interaction=press())

    # The reaction landed, but the explanation the button asked for had not:
    # the second call must still carry the original instruction.
    _, second = context.bot_llm.received
    assert any("Do what that button's prompt asks" in text for text in system_texts(second))
    assert not any("already answered that press" in text for text in system_texts(second))
    assert [message.text for message in sent] == ["Here is the outbox pattern."]


async def test_a_slow_same_response_attach_is_bounded_and_kept(
    make_context, make_update, make_settings, recording_message, monkeypatch
):
    context = tool_turn_context(make_context, make_settings, offer_call(content="Report's in the chat."))
    monkeypatch.setattr("sector_ai.agent.ATTACH_TIMEOUT_SEC", 0.05)
    release = asyncio.Event()

    async def stalled(**kwargs):
        await release.wait()

    context.bot.edit_message_reply_markup = AsyncMock(side_effect=stalled)
    update = make_update(text="hello", message_id=10)
    distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await asyncio.wait_for(run_agent(update, context, force=True), timeout=5)
    release.set()

    receipt = receipt_for(context, "call-offer")
    assert receipt.status == "success"
    assert "did not confirm" in receipt.content
    # The edit may still land, so the attempted keyboard's state stays resolvable.
    token = parse_callback(
        context.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    )[0]
    assert interaction_registry(context).get(token).message_ids == [101]
    assert PENDING_ACTIONS_KEY not in context.conversation_data


async def test_ending_the_turn_after_same_response_buttons_posts_no_notice(
    make_context, make_update, make_settings, recording_message
):
    context = tool_turn_context(
        make_context,
        make_settings,
        offer_call(content="Report's in the chat."),
        AIMessage(content=""),
    )
    update = make_update(text="hello", message_id=10)
    sent = distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    assert [message.text for message in sent] == ["Report's in the chat."]
    context.bot.edit_message_reply_markup.assert_awaited_once()


async def test_a_failed_same_response_attach_never_moves_to_the_next_reply(
    make_context, make_update, make_settings, recording_message
):
    # A reaction in the same batch keeps the loop going, so a later reply exists.
    batch = offer_call(content="Report's in the chat.")
    batch.tool_calls.insert(
        0, {"name": "react_to_message", "args": {"emoji": "👍"}, "id": "call-react", "type": "tool_call"}
    )
    context = tool_turn_context(make_context, make_settings, batch, AIMessage(content="Anything else?"))
    context.bot.edit_message_reply_markup = AsyncMock(side_effect=BadRequest("message is not modified"))
    update = make_update(text="hello", message_id=10)
    sent = distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    # One attempt on the first message only; the later reply gets no keyboard.
    assert [message.text for message in sent] == ["Report's in the chat.", "Anything else?"]
    context.bot.edit_message_reply_markup.assert_awaited_once()
    assert context.bot.edit_message_reply_markup.await_args.kwargs["message_id"] == 101
    receipt = receipt_for(context, "call-offer")
    assert receipt.status == "error"
    assert "could not be attached" in receipt.content
    assert len(interaction_registry(context)) == 0
    assert PENDING_ACTIONS_KEY not in context.conversation_data


async def test_a_partly_delivered_reply_gets_no_buttons_and_an_honest_receipt(
    make_context, make_update, make_settings, recording_message
):
    context = tool_turn_context(
        make_context,
        make_settings,
        offer_call(content="x" * 5000),
        AIMessage(content="Sorry, that was cut off."),
    )
    context.bot.send_message = AsyncMock(side_effect=NetworkError("connection lost"))
    update = make_update(text="hello", message_id=10)
    distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    context.bot.edit_message_reply_markup.assert_not_awaited()
    receipt = receipt_for(context, "call-offer")
    assert receipt.status == "error"
    assert "could not be attached" in receipt.content
    assert PENDING_ACTIONS_KEY not in context.conversation_data


async def test_a_failed_first_send_never_hands_its_buttons_to_a_later_reply(
    make_context, make_update, make_settings, recording_message
):
    context = tool_turn_context(
        make_context,
        make_settings,
        offer_call(content="Report's in the chat."),
        AIMessage(content="Here it is again."),
    )
    update = make_update(text="hello", message_id=10)
    sent = distinct_replies(update, recording_message)
    working = update.message.reply_text
    calls = []

    async def first_fails(text, **kwargs):
        calls.append(text)
        if len(calls) == 1:
            raise BadRequest("chat write forbidden")
        return await working(text, **kwargs)

    update.message.reply_text = first_fails

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    context.bot.edit_message_reply_markup.assert_not_awaited()
    receipt = receipt_for(context, "call-offer")
    assert receipt.status == "error"
    assert "could not be attached" in receipt.content
    assert "Here it is again." in [message.text for message in sent]
    assert PENDING_ACTIONS_KEY not in context.conversation_data


async def test_an_unconfirmed_markup_edit_keeps_its_buttons_usable(
    make_context, make_update, make_settings, recording_message
):
    context = tool_turn_context(
        make_context,
        make_settings,
        offer_call(content="Report's in the chat."),
        AIMessage(content=""),
    )
    context.bot.edit_message_reply_markup = AsyncMock(side_effect=NetworkError("timed out"))
    update = make_update(text="hello", message_id=10)
    distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    receipt = receipt_for(context, "call-offer")
    assert receipt.status == "success"
    assert "did not confirm" in receipt.content
    # Telegram may have shown them, so their callback state must still resolve.
    assert len(interaction_registry(context)) == 1
    assert PENDING_ACTIONS_KEY not in context.conversation_data


async def test_a_second_offer_in_the_same_batch_has_nowhere_to_go(
    make_context, make_update, make_settings, recording_message
):
    double = offer_call(content="Report's in the chat.")
    double.tool_calls.append({**offer_call("call-second", label="Again").tool_calls[0]})
    context = tool_turn_context(make_context, make_settings, double, AIMessage(content=""))
    update = make_update(text="hello", message_id=10)
    distinct_replies(update, recording_message)

    from sector_ai.agent import run_agent

    await run_agent(update, context, force=True)

    context.bot.edit_message_reply_markup.assert_awaited_once()
    assert receipt_for(context, "call-offer").status == "success"
    assert receipt_for(context, "call-second").status == "error"


async def test_offer_actions_does_not_send_a_second_message_when_text_is_delivered(make_context, make_update):
    context = make_context()
    update = make_update(text="hello")
    tool = offer_tool(context, update)
    mark_reply_delivered(context)

    await tool.invoke({"buttons": [{"label": "More", "action": "ask", "prompt": "Continue with one more detail."}]})

    assert update.message.calls_to("reply_text") == []
    assert update.message.calls_to("edit_text") == []
