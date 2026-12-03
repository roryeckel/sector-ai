"""Quiz polls, the create_poll controls, and the stop-poll tool."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ValidationError
from telegram import Poll, Update
from telegram.error import BadRequest, NetworkError

from sector_ai.agent import run_agent
from sector_ai.capabilities import PollContent, builtin_tools, deliver_output
from sector_ai.chat_events import flush_deferred_poll_events, handle_poll_answer, handle_poll_result
from sector_ai.poll import quiz_cmd, stop_poll_cmd

CHAT = {"id": 1, "type": "supergroup", "title": "Design club"}
USER = {"id": 99, "first_name": "Alice", "username": "alice", "is_bot": False}


@pytest.fixture(autouse=True)
def local_context_budget(monkeypatch):
    monkeypatch.setattr("sector_ai.sector_context.SectorContext.get_context_budget", AsyncMock(return_value=8192))


class ToolModel(BaseChatModel):
    responses: list[AIMessage]
    received: list = []
    received_kwargs: list[dict] = []

    @property
    def _llm_type(self):
        return "test-tools"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        self.received_kwargs.append(dict(kwargs))
        if not self.responses:
            raise AssertionError("Unexpected extra model invocation")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


@pytest.fixture
def agent_context(make_context, make_settings):
    def make(*responses, **settings):
        return make_context(
            model=ToolModel(responses=list(responses)),
            settings=make_settings(
                **{
                    "context_length": 8192,
                    "streaming_interval_sec": 999,
                    "streaming_chunk_size": 999999,
                    **settings,
                }
            ),
        )

    return make


QUIZ = {
    "question": "Capital of France?",
    "options": ["Paris", "Lyon", "Nice"],
    "quiz": True,
    "correct_option_ids": [0],
    "explanation": "Paris is the capital.",
    "description": "Geography warm-up",
    "shuffle_options": True,
    "open_period": 600,
}


def tool_call(name, args, identifier="call-1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": identifier, "type": "tool_call"}],
    )


def poll_update(*, closed=True, update_id=601, poll_id="our-poll", votes=(3, 2), kind="regular", correct=None):
    poll = {
        "id": poll_id,
        "question": "Which color?",
        "type": kind,
        "options": [
            {"text": text, "voter_count": count, "persistent_id": str(index)}
            for index, (text, count) in enumerate(zip(("Blue", "Green"), votes))
        ],
        "total_voter_count": sum(votes),
        "is_closed": closed,
        "is_anonymous": False,
        "allows_multiple_answers": False,
        "allows_revoting": True,
        "members_only": False,
    }
    if correct is not None:
        poll["correct_option_ids"] = list(correct)
    return Update.de_json({"update_id": update_id, "poll": poll}, None)


def poll_answer_update(*, update_id=801, poll_id="our-poll", option_ids=(1,), persistent_ids=("1",)):
    return Update.de_json(
        {
            "update_id": update_id,
            "poll_answer": {
                "poll_id": poll_id,
                "user": USER,
                "option_ids": list(option_ids),
                "option_persistent_ids": list(persistent_ids),
            },
        },
        None,
    )


def origin(**overrides):
    base = {
        "chat_id": 1,
        "thread_id": 0,
        "message_id": 200,
        "question": "Which color?",
        "options": [
            {"text": "Blue", "persistent_id": "0"},
            {"text": "Green", "persistent_id": "1"},
        ],
        "is_anonymous": False,
        "allows_multiple_answers": False,
        "is_closed": False,
        "type": "regular",
        "correct_option_ids": [],
    }
    base.update(overrides)
    return base


def closed_poll(**overrides):
    poll = SimpleNamespace(
        id="our-poll",
        question="Which color?",
        type="regular",
        options=[
            SimpleNamespace(text="Blue", voter_count=3),
            SimpleNamespace(text="Green", voter_count=2),
        ],
        total_voter_count=5,
        is_closed=True,
        is_anonymous=False,
        allows_multiple_answers=False,
        correct_option_ids=None,
        correct_option_id=None,
        explanation=None,
        description=None,
        open_period=None,
        close_date=None,
    )
    for key, value in overrides.items():
        setattr(poll, key, value)
    return poll


def make_poll(**overrides):
    base = {"question": "Pick one", "options": ["alpha", "beta", "gamma"]}
    base.update(overrides)
    return PollContent(**base)


def stop_tool(update, context):
    return next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "stop_poll")


# --- PollContent validation and Telegram mapping ---


def test_regular_poll_omits_every_optional_field():
    assert make_poll().telegram_kwargs() == {}


def test_quiz_requires_correct_option_ids():
    with pytest.raises(ValidationError):
        make_poll(quiz=True)


def test_correct_option_ids_must_index_options():
    with pytest.raises(ValidationError):
        make_poll(quiz=True, correct_option_ids=[3])


def test_correct_ids_are_sorted_and_deduplicated():
    content = make_poll(quiz=True, correct_option_ids=[2, 0, 2])
    assert content.correct_option_ids == [0, 2]
    assert content.telegram_kwargs()["correct_option_ids"] == [0, 2]


def test_multiple_correct_options_enable_multiple_answers():
    content = make_poll(quiz=True, correct_option_ids=[0, 1])
    assert content.allows_multiple_answers is True
    assert content.telegram_kwargs()["allows_multiple_answers"] is True


def test_a_single_correct_quiz_does_not_enable_multiple_answers():
    content = make_poll(quiz=True, correct_option_ids=[0])
    assert content.allows_multiple_answers is False
    assert "allows_multiple_answers" not in content.telegram_kwargs()


def test_multi_correct_options_force_multiple_answers_over_an_explicit_false():
    # A single-choice quiz cannot carry an answer key of several options, so
    # the inference wins over an explicit allows_multiple_answers=False.
    content = make_poll(quiz=True, correct_option_ids=[0, 1], allows_multiple_answers=False)
    assert content.allows_multiple_answers is True


def test_an_explicit_multiple_answers_flag_is_kept_on_a_single_correct_quiz():
    content = make_poll(quiz=True, correct_option_ids=[0], allows_multiple_answers=True)
    assert content.allows_multiple_answers is True
    assert content.telegram_kwargs()["allows_multiple_answers"] is True


def test_correct_ids_imply_quiz_mode():
    assert make_poll(correct_option_ids=[1]).quiz is True


def test_explanation_requires_quiz():
    with pytest.raises(ValidationError):
        make_poll(explanation="because")


def test_explanation_line_feeds_are_bounded():
    with pytest.raises(ValidationError):
        make_poll(quiz=True, correct_option_ids=[0], explanation="a\nb\nc\nd")


def test_open_period_and_close_date_conflict():
    with pytest.raises(ValidationError):
        make_poll(open_period=60, close_date=datetime.now(UTC) + timedelta(hours=1))


def test_open_period_has_telegrams_bounds():
    with pytest.raises(ValidationError):
        make_poll(open_period=1)
    with pytest.raises(ValidationError):
        make_poll(open_period=2_628_001)


def test_close_date_must_be_soon_enough():
    with pytest.raises(ValidationError):
        make_poll(close_date=datetime.now(UTC) + timedelta(days=31))


def test_naive_close_date_is_read_as_utc():
    naive = (datetime.now(UTC) + timedelta(hours=1)).replace(tzinfo=None)
    content = make_poll(close_date=naive)
    assert content.close_date.tzinfo is UTC
    assert content.telegram_kwargs()["close_date"] == content.close_date


# --- Delivery through the /quiz command ---


async def test_quiz_command_sends_the_full_quiz_shape(make_context, make_update):
    context = make_context(json.dumps(QUIZ))
    update = make_update(text="/quiz capitals of Europe")

    await quiz_cmd(update, context)

    args, kwargs = update.message.calls_to("reply_poll")[0]
    assert args == (QUIZ["question"], QUIZ["options"])
    assert kwargs["is_anonymous"] is False
    assert kwargs["type"] == Poll.QUIZ
    assert kwargs["correct_option_ids"] == [0]
    assert kwargs["explanation"] == "Paris is the capital."
    assert kwargs["description"] == "Geography warm-up"
    assert kwargs["shuffle_options"] is True
    assert kwargs["open_period"] == 600


async def test_quiz_close_date_is_passed_as_a_datetime(make_context, make_update):
    payload = {
        "question": "Capital?",
        "options": ["Paris", "Lyon"],
        "quiz": True,
        "correct_option_ids": [0],
        "close_date": (datetime.now(UTC) + timedelta(hours=2)).isoformat(),
    }
    context = make_context(json.dumps(payload))
    update = make_update(text="/quiz capitals")

    await quiz_cmd(update, context)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert isinstance(kwargs["close_date"], datetime)
    assert kwargs["close_date"].tzinfo is not None


async def test_invalid_quiz_gets_one_repair_attempt(make_context, make_update):
    bad = json.dumps({"question": "Q?", "options": ["a", "b"], "quiz": True})
    good = json.dumps({"question": "Q?", "options": ["a", "b"], "quiz": True, "correct_option_ids": [0]})
    context = make_context(bad, good)
    update = make_update(text="/quiz pick")

    await quiz_cmd(update, context)

    assert update.message.calls_to("reply_poll")
    assert context.bot_llm.call_count == 2


# --- The create_poll tool honors its controls ---


async def test_create_poll_quiz_control_reaches_generator_and_delivery(agent_context, make_update):
    payload = {"question": "2+2?", "options": ["3", "4"], "quiz": True, "correct_option_ids": [1]}
    context = agent_context(
        tool_call("create_poll", {"prompt": "make a math quiz", "quiz": True}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="make a quiz")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["type"] == Poll.QUIZ
    assert kwargs["correct_option_ids"] == [1]
    generation = context.bot_llm.received[1]
    assert any('"quiz": true' in message.content for message in generation if isinstance(message.content, str))
    instruction = next(
        message.content
        for message in context.bot_llm.received[-1]
        if isinstance(message, SystemMessage) and "available tools" in (message.content or "")
    )
    assert "stop_poll" in instruction


# --- The stop-poll tool ---


async def test_stop_poll_closes_the_newest_open_poll(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"old": origin(message_id=100, is_closed=True), "ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    result = await stop_tool(update, context).invoke({})

    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=200)
    assert result["status"] == "delivered"
    assert result["question"] == "Which color?"
    # The deferred tool path stages rather than records.
    assert result["snapshot_staged"] is True
    assert "snapshot_recorded" not in result
    assert result["total_voter_count"] == 5
    assert result["options"] == [{"text": "Blue", "voter_count": 3}, {"text": "Green", "voter_count": 2}]
    assert context.bot_data["tracked_polls"]["ours"]["is_closed"] is True
    # The tool runner flushes the staged event after the tool result; the unit
    # test does so by hand.
    flush_deferred_poll_events(context)
    event = json.loads(context.chat_message_history[-1].content.split(": ", 1)[1])
    assert event["event"] == "poll_closed"
    assert event["total_voter_count"] == 5


async def test_stop_poll_reports_a_quiz_with_its_answer_key(make_context, make_update):
    context = make_context()
    update = make_update(text="close the quiz")
    context.bot_data["tracked_polls"] = {
        "our-quiz": origin(
            type="quiz",
            correct_option_ids=[1],
            options=[{"text": "Red", "persistent_id": "0"}, {"text": "Blue", "persistent_id": "1"}],
        )
    }
    context.bot.stop_poll.return_value = closed_poll(
        id="our-quiz",
        type="quiz",
        correct_option_ids=[1],
        explanation="Blue is right.",
        options=[SimpleNamespace(text="Red", voter_count=2), SimpleNamespace(text="Blue", voter_count=3)],
    )

    result = await stop_tool(update, context).invoke({})
    flush_deferred_poll_events(context)

    assert result["type"] == "quiz"
    event = json.loads(context.chat_message_history[-1].content.split(": ", 1)[1])
    assert event["type"] == "quiz"
    assert event["correct_option_ids"] == [1]
    assert event["options"][1]["correct"] is True
    assert event["explanation"] == "Blue is right."


async def test_stop_poll_targets_a_specific_message(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the first poll")
    context.bot_data["tracked_polls"] = {"a": origin(message_id=100), "b": origin(message_id=200)}
    context.bot.stop_poll.return_value = closed_poll()

    result = await stop_tool(update, context).invoke({"message_id": 100})

    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=100)
    assert result["status"] == "delivered"


async def test_stop_poll_without_an_open_poll_reports_an_error(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "error"
    assert "No open poll" in result["error"]
    context.bot.stop_poll.assert_not_awaited()


async def test_stop_poll_scopes_to_the_current_topic(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"ours": origin(thread_id=22)}

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "error"
    context.bot.stop_poll.assert_not_awaited()


async def test_stop_poll_network_failure_is_uncertain_and_not_recorded(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll = AsyncMock(side_effect=NetworkError("connection lost"))

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "delivery_uncertain"
    assert context.bot_data["tracked_polls"]["ours"]["is_closed"] is False
    assert context.chat_message_history == []
    assert "side_effect_started" not in context.conversation_data


async def test_stop_poll_result_and_the_late_update_record_one_event(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"our-poll": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    tool = stop_tool(update, context)
    await tool.invoke({})
    flush_deferred_poll_events(context)
    recorded = len(context.chat_message_history)

    await handle_poll_result(poll_update(), context)

    assert len(context.chat_message_history) == recorded


async def test_stoppoll_command_closes_the_newest_poll(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_poll_cmd(update, context)

    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=200)
    assert "Closed" in update.message.shown()[-1]


async def test_stoppoll_command_passes_a_message_id(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll 200")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_poll_cmd(update, context)

    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=200)


# --- Quiz events ---


async def test_quiz_vote_records_correctness(make_context):
    context = make_context()
    tracked = origin()
    tracked["correct_option_ids"] = [1]
    context.bot_data["tracked_polls"] = {"quiz-1": tracked}

    await handle_poll_answer(poll_answer_update(poll_id="quiz-1", option_ids=(1,), persistent_ids=("1",)), context)
    await handle_poll_answer(
        poll_answer_update(update_id=802, poll_id="quiz-1", option_ids=(0,), persistent_ids=("0",)), context
    )

    payloads = [
        json.loads(message.content.split(": ", 1)[1])
        for message in context.chat_message_history
        if message.additional_kwargs.get("telegram", {}).get("kind") == "chat_event"
    ]
    assert [entry["correct"] for entry in payloads] == [True, False]


async def test_regular_poll_votes_do_not_carry_correctness(make_context):
    context = make_context()
    context.bot_data["tracked_polls"] = {"our-poll": origin()}

    await handle_poll_answer(poll_answer_update(), context)

    event = json.loads(context.chat_message_history[-1].content.split(": ", 1)[1])
    assert "correct" not in event


async def test_closed_quiz_event_marks_correct_options(make_context):
    context = make_context()
    context.bot_data["tracked_polls"] = {"quiz-1": origin()}

    await handle_poll_result(poll_update(poll_id="quiz-1", kind="quiz", correct=[1]), context)

    event = json.loads(context.chat_message_history[-1].content.split(": ", 1)[1])
    assert event["type"] == "quiz"
    assert event["correct_option_ids"] == [1]
    assert event["options"] == [
        {"text": "Blue", "voter_count": 3},
        {"text": "Green", "voter_count": 2, "correct": True},
    ]


# --- Review regressions ---


async def test_stop_poll_through_the_agent_keeps_the_tool_transaction_adjacent(agent_context, make_update):
    """The recorded event must not split the tool call from its result message."""
    from langchain_core.messages import ToolMessage

    context = agent_context(
        tool_call("stop_poll", {}, identifier="call-1"),
        AIMessage(content="The poll is closed."),
    )
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()
    update = make_update(text="close the poll")

    await run_agent(update, context, force=True)

    messages = context.bot_llm.received[-1]
    call_index = next(index for index, message in enumerate(messages) if getattr(message, "tool_calls", None))
    result = messages[call_index + 1]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call-1"
    # The staged poll-closed event lands after the tool result, not between.
    assert any("poll_closed" in (message.content or "") for message in messages[call_index + 2 :])
    history = context.chat_message_history
    event_index = next(
        index
        for index, message in enumerate(history)
        if message.additional_kwargs.get("telegram", {}).get("kind") == "chat_event"
    )
    assert any(getattr(message, "tool_calls", None) for message in history[:event_index])


async def test_conflicting_poll_controls_fail_before_any_generation(make_context, make_update):
    from sector_ai.errors import UserFacingError

    context = make_context()
    update = make_update(text="poll")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "create_poll")
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).isoformat()

    with pytest.raises(UserFacingError, match="cannot have both"):
        await tool.invoke({"prompt": "p", "open_period": 600, "close_date": tomorrow})

    assert context.bot_llm.received == []


async def test_an_unparseable_poll_close_date_is_rejected_before_any_generation(make_context, make_update):
    from sector_ai.errors import UserFacingError

    context = make_context()
    update = make_update(text="poll")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "create_poll")

    with pytest.raises(UserFacingError, match="close_date"):
        await tool.invoke({"prompt": "p", "close_date": "not-a-date"})

    assert context.bot_llm.received == []


async def test_an_explanation_with_quiz_false_is_rejected_before_any_generation(make_context, make_update):
    from sector_ai.errors import UserFacingError

    context = make_context()
    update = make_update(text="poll")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "create_poll")

    with pytest.raises(UserFacingError, match="quiz"):
        await tool.invoke({"prompt": "p", "explanation": "Because.", "quiz": False})

    assert context.bot_llm.received == []


async def test_an_explanation_without_a_quiz_flag_implies_quiz_mode(make_context, make_update):
    from sector_ai.capabilities import normalize_poll_controls

    assert normalize_poll_controls({"explanation": "Because."}) == {"explanation": "Because.", "quiz": True}


async def test_stop_poll_survives_a_recording_failure(make_context, make_update, monkeypatch):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()
    monkeypatch.setattr(
        "sector_ai.capabilities.record_poll_closed",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    result = await stop_tool(update, context).invoke({})

    # Telegram confirmed the close, so the receipt stays delivered even
    # though bookkeeping failed, and the side-effect marker is cleared.
    assert result["status"] == "delivered"
    assert "side_effect_started" not in context.conversation_data
    assert context.chat_message_history == []


async def test_a_late_closed_update_with_different_totals_is_a_duplicate(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"our-poll": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_tool(update, context).invoke({})
    flush_deferred_poll_events(context)
    recorded = len(context.chat_message_history)

    # Late revote settles change the totals; the poll already has its snapshot.
    await handle_poll_result(poll_update(update_id=602, votes=(4, 4)), context)

    assert len(context.chat_message_history) == recorded


async def test_stop_poll_cancelled_mid_call_is_uncertain_and_persisted(make_context, make_update):
    import asyncio

    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll = AsyncMock(side_effect=asyncio.CancelledError())

    tool = stop_tool(update, context)
    with pytest.raises(asyncio.CancelledError):
        await tool.invoke({})

    interrupted = context.conversation_data["interrupted_delivery"]
    assert interrupted["result"]["status"] == "delivery_uncertain"
    assert "do not automatically retry" in interrupted["result"]["error"]
    # The marker persists so a run-level timeout can attribute the side effect.
    assert "side_effect_started" in context.conversation_data
    assert context.chat_message_history == []


async def test_stop_poll_bad_request_fails_without_recording(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll = AsyncMock(side_effect=BadRequest("Poll has already been closed"))

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "delivery_failed"
    assert "closed" in result["error"]
    # Telegram reports the poll as uncloseable, so it is marked closed (the
    # snapshot itself is still owed by Telegram's own closed update).
    assert context.bot_data["tracked_polls"]["ours"]["is_closed"] is True
    assert "final_signature" not in context.bot_data["tracked_polls"]["ours"]
    assert context.chat_message_history == []


async def test_stop_poll_reports_failure_when_telegram_does_not_confirm(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll(is_closed=False)

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "delivery_failed"
    assert "did not confirm" in result["error"]
    assert context.bot_data["tracked_polls"]["ours"]["is_closed"] is False


async def test_flush_keeps_the_remaining_events_when_one_append_fails(make_context, monkeypatch):
    from sector_ai.chat_events import record_poll_closed

    context = make_context()
    first, second = origin(), origin(message_id=300)
    record_poll_closed(context, closed_poll(), first, source="test", defer=True)
    record_poll_closed(context, closed_poll(), second, source="test", defer=True)
    real_append = __import__("sector_ai.chat_events", fromlist=["_append_poll_closed"])._append_poll_closed
    calls = {"n": 0}

    def flaky(context_, event, source, origin_):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        real_append(context_, event, source, origin_)

    monkeypatch.setattr("sector_ai.chat_events._append_poll_closed", flaky)
    flush_deferred_poll_events(context)

    assert calls["n"] == 2
    assert len(context.chat_message_history) == 1
    assert "deferred_poll_events" not in context.conversation_data


async def test_a_control_close_date_reaches_reply_poll_through_the_agent(agent_context, make_update):
    close = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    payload = {"question": "q?", "options": ["a", "b"], "close_date": close}
    context = agent_context(
        tool_call("create_poll", {"prompt": "poll", "close_date": close}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="poll with a deadline")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["close_date"] is not None
    assert "open_period" not in kwargs


async def test_other_poll_controls_reach_reply_poll_through_the_agent(agent_context, make_update):
    payload = {
        "question": "q?",
        "options": ["a", "b"],
        "description": "a description",
        "explanation": "because",
        "quiz": True,
        "correct_option_ids": [0],
        "shuffle_options": True,
    }
    context = agent_context(
        tool_call(
            "create_poll",
            {"prompt": "quiz", "description": "a description", "explanation": "because", "shuffle_options": True},
        ),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="fancy quiz")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["type"] == Poll.QUIZ
    assert kwargs["description"] == "a description"
    assert kwargs["explanation"] == "because"
    assert kwargs["shuffle_options"] is True


async def test_a_forced_regular_poll_overrides_a_generated_quiz(agent_context, make_update):
    payload = {"question": "q?", "options": ["a", "b"], "quiz": True, "correct_option_ids": [1]}
    context = agent_context(
        tool_call("create_poll", {"prompt": "poll", "quiz": False}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="just a poll")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert "type" not in kwargs  # a regular poll, like before this feature
    assert "correct_option_ids" not in kwargs
    # The override did not need a repair.
    assert len(context.bot_llm.received) == 3


async def test_a_late_update_after_a_command_record_is_a_duplicate(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll")
    update.update_id = 503
    context.bot_data["tracked_polls"] = {"our-poll": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_poll_cmd(update, context)
    recorded = len(context.chat_message_history)

    await handle_poll_result(poll_update(update_id=604), context)

    assert len(context.chat_message_history) == recorded


async def test_stop_poll_after_a_recorded_update_reports_no_open_poll(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"our-poll": origin()}

    # Telegram's closed update arrives first and records the snapshot.
    await handle_poll_result(poll_update(update_id=605), context)
    assert len(context.chat_message_history) == 1

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "error"
    assert "No open poll" in result["error"]
    context.bot.stop_poll.assert_not_awaited()


async def test_find_open_poll_falls_back_to_an_older_open_poll(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {
        "old": origin(message_id=100),
        "closed": origin(message_id=200, is_closed=True),
    }
    context.bot.stop_poll.return_value = closed_poll()

    await stop_tool(update, context).invoke({})

    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=100)


async def test_stop_poll_rejects_a_non_integer_message_id(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")

    result = await stop_tool(update, context).invoke({"message_id": "5"})

    assert result["status"] == "error"
    assert "positive integer" in result["error"]
    context.bot.stop_poll.assert_not_awaited()


def test_normalize_poll_controls_enforces_text_limits():
    from sector_ai.capabilities import normalize_poll_controls
    from sector_ai.errors import UserFacingError

    assert normalize_poll_controls({"description": "x" * 1024})["description"] == "x" * 1024
    with pytest.raises(UserFacingError, match="at most 1024"):
        normalize_poll_controls({"description": "x" * 1025})
    assert normalize_poll_controls({"quiz": True, "explanation": "x" * 200})["explanation"] == "x" * 200
    with pytest.raises(UserFacingError, match="at most 200"):
        normalize_poll_controls({"quiz": True, "explanation": "x" * 201})


async def test_stoppoll_command_ignores_a_replayed_update(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll")
    update.update_id = 501
    context.bot_data["tracked_polls"] = {"a": origin(message_id=100), "b": origin(message_id=200)}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_poll_cmd(update, context)
    await stop_poll_cmd(update, context)

    # The replay must not close the second open poll.
    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=200)


async def test_stoppoll_command_ignores_a_replayed_malformed_update(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll abc")
    update.update_id = 502

    await stop_poll_cmd(update, context)
    await stop_poll_cmd(update, context)

    # Dedupe applies before argument handling: only one usage reply.
    assert len(update.message.shown()) == 1
    context.bot.stop_poll.assert_not_awaited()


async def test_stoppoll_command_does_not_claim_recording_when_bookkeeping_failed(
    make_context, make_update, monkeypatch
):
    context = make_context()
    update = make_update(text="/stoppoll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()
    monkeypatch.setattr(
        "sector_ai.capabilities.record_poll_closed",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    await stop_poll_cmd(update, context)

    assert "recorded" not in update.message.shown()[-1]
    assert "Closed" in update.message.shown()[-1]


def test_poll_closed_event_drops_correct_ids_beyond_the_options():
    from sector_ai.chat_events import poll_closed_event

    event = poll_closed_event(closed_poll(correct_option_ids=[5]), origin())
    assert "correct_option_ids" not in event
    assert all("correct" not in option for option in event["options"])


def test_parse_close_datetime_accepts_the_documented_formats():
    from sector_ai.capabilities import parse_close_datetime

    soon = datetime.now(UTC) + timedelta(hours=1)
    stamp = int(soon.timestamp())
    for value in (soon.isoformat(), soon.strftime("%Y-%m-%dT%H:%M:%SZ"), soon.strftime("%Y-%m-%dT%H:%M:%Sz")):
        assert parse_close_datetime(value) is not None
    assert type(parse_close_datetime(stamp)) is datetime
    assert type(parse_close_datetime(float(stamp))) is datetime
    assert type(parse_close_datetime(str(stamp))) is datetime
    # Naive input means UTC.
    assert parse_close_datetime(soon.replace(tzinfo=None).isoformat()).tzinfo is not None


async def test_a_close_time_in_the_past_as_unix_time_fails_precisely(make_context, make_update):
    from sector_ai.capabilities import GeneratedOutput

    context = make_context()
    update = make_update(text="poll")
    past = int(datetime.now(UTC).timestamp()) - 60

    result = await deliver_output(
        GeneratedOutput("poll", {"question": "q", "options": ["a"], "close_date": past}, ""), update, context
    )

    assert result["status"] == "delivery_failed"
    assert "already passed" in result["error"]
    assert update.message.calls_to("reply_poll") == []


async def test_a_multi_correct_quiz_is_delivered_with_multiple_answers(agent_context, make_update):
    payload = {"question": "Pick two:", "options": ["A", "B", "C"], "quiz": True, "correct_option_ids": [0, 2]}
    context = agent_context(
        tool_call("create_poll", {"prompt": "pick two correct"}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="multi-answer quiz")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["correct_option_ids"] == [0, 2]
    assert kwargs["allows_multiple_answers"] is True


async def test_multi_correct_quiz_votes_need_the_full_set(make_context):
    tracked = origin()
    tracked["type"] = "quiz"
    tracked["correct_option_ids"] = [0, 2]
    tracked["options"] = [
        {"text": "A", "persistent_id": "0"},
        {"text": "B", "persistent_id": "1"},
        {"text": "C", "persistent_id": "2"},
    ]
    context = make_context()
    context.bot_data["tracked_polls"] = {"quiz-1": tracked}

    await handle_poll_answer(
        poll_answer_update(poll_id="quiz-1", option_ids=(0, 2), persistent_ids=("0", "2")), context
    )
    await handle_poll_answer(
        poll_answer_update(update_id=802, poll_id="quiz-1", option_ids=(0,), persistent_ids=("0",)), context
    )

    payloads = [
        json.loads(message.content.split(": ", 1)[1])
        for message in context.chat_message_history
        if message.additional_kwargs.get("telegram", {}).get("kind") == "chat_event"
    ]
    assert [entry["correct"] for entry in payloads] == [True, False]


async def test_a_forced_regular_poll_strips_a_generated_explanation(agent_context, make_update):
    payload = {
        "question": "q?",
        "options": ["a", "b", "c"],
        "quiz": True,
        "correct_option_ids": [0, 2],
        "explanation": "why",
    }
    context = agent_context(
        tool_call("create_poll", {"prompt": "poll", "quiz": False}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="regular please")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert "type" not in kwargs
    assert "explanation" not in kwargs
    # The multi-answer flag was derived from the stripped answer key; it must
    # not turn the forced regular poll into a multi-select poll.
    assert "allows_multiple_answers" not in kwargs
    assert len(context.bot_llm.received) == 3  # no repair spent


async def test_a_forced_regular_poll_resets_a_derived_multi_answer_flag(agent_context, make_update):
    # An unterminated fence defeats the pre-parse strip, so the merge branch
    # itself must clear the flag derived from the removed answer key.
    payload = '```json\n{"question": "q?", "options": ["a", "b", "c"], "quiz": true, "correct_option_ids": [0, 2], "explanation": "why", "allows_multiple_answers": true'
    context = agent_context(
        tool_call("create_poll", {"prompt": "poll", "quiz": False}),
        AIMessage(content=payload),
        AIMessage(content=""),
    )
    update = make_update(text="regular please")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert "type" not in kwargs
    assert "explanation" not in kwargs
    assert "allows_multiple_answers" not in kwargs
    assert len(context.bot_llm.received) == 3  # no repair spent


async def test_stoppoll_command_rejects_a_malformed_message_id(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll abc")

    await stop_poll_cmd(update, context)

    assert "Usage" in update.message.shown()[-1]
    context.bot.stop_poll.assert_not_awaited()


async def test_stop_poll_skips_entries_without_a_usable_message_id(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"bad": origin(message_id=None), "good": origin(message_id=300)}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_tool(update, context).invoke({})

    context.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=300)


async def test_stop_poll_skips_a_poll_past_its_stored_close_time(make_context, make_update):
    from time import time

    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"expired": origin(close_date=int(time()) - 60)}

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "error"
    context.bot.stop_poll.assert_not_awaited()


async def test_quiz_vote_labels_and_correctness_agree_on_persistent_ids(make_context):
    context = make_context()
    tracked = origin()
    tracked["type"] = "quiz"
    tracked["correct_option_ids"] = [0]
    tracked["options"] = [
        {"text": "Blue", "persistent_id": "p7"},
        {"text": "Green", "persistent_id": "p9"},
    ]
    context.bot_data["tracked_polls"] = {"quiz-1": tracked}

    # The raw position claims option 1; the persistent ID names option 0.
    await handle_poll_answer(poll_answer_update(poll_id="quiz-1", option_ids=(1,), persistent_ids=("p7",)), context)

    event = json.loads(context.chat_message_history[-1].content.split(": ", 1)[1])
    assert event["options"] == ["Blue"]
    assert event["correct"] is True


def test_correct_option_ids_falls_back_to_the_deprecated_single_field():
    from sector_ai.poll_tracking import correct_option_ids as resolve

    poll = SimpleNamespace(correct_option_id=2)
    assert resolve(poll) == [2]


def test_correct_option_ids_prefers_the_list_over_the_deprecated_single_field():
    from sector_ai.poll_tracking import correct_option_ids as resolve

    poll = SimpleNamespace(correct_option_ids=[1], correct_option_id=2)
    assert resolve(poll) == [1]


def test_close_pending_flushes_after_the_interrupted_results(make_context):
    from langchain_core.messages import ToolMessage

    from sector_ai.agent import _close_pending
    from sector_ai.chat_events import record_poll_closed

    context = make_context()
    pending = AIMessage(
        content="",
        tool_calls=[
            {"name": "stop_poll", "args": {}, "id": "done", "type": "tool_call"},
            {"name": "stop_poll", "args": {}, "id": "late", "type": "tool_call"},
        ],
    )
    context.chat_message_history = [
        pending,
        ToolMessage(content="{}", tool_call_id="done", name="stop_poll", status="success"),
    ]
    context.conversation_data.update(started_tool_call_ids=["late"], marked_tool_call_ids=["late"])
    record_poll_closed(context, closed_poll(), origin(), source="test", defer=True)

    _close_pending(context, pending)

    kinds = [type(message).__name__ for message in context.chat_message_history]
    assert kinds == ["AIMessage", "ToolMessage", "ToolMessage", "HumanMessage"]
    assert "deferred_poll_events" not in context.conversation_data


def test_close_pending_without_a_transaction_records_the_staged_event(make_context):
    from sector_ai.agent import _close_pending
    from sector_ai.chat_events import record_poll_closed

    context = make_context()
    record_poll_closed(context, closed_poll(), origin(), source="test", defer=True)

    _close_pending(context, AIMessage(content="not in history"))

    # There is no tool transaction left in history to protect, so the staged
    # snapshot is recorded rather than lost.
    assert len(context.chat_message_history) == 1
    assert "deferred_poll_events" not in context.conversation_data


async def test_a_staged_event_is_not_recorded_twice_after_the_late_update(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"our-poll": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_tool(update, context).invoke({})  # staged, never flushed
    assert len(context.chat_message_history) == 0

    # The Telegram closed update arrives before anything flushes.
    await handle_poll_result(poll_update(update_id=602), context)
    assert len(context.chat_message_history) == 1

    flush_deferred_poll_events(context)
    assert len(context.chat_message_history) == 1
    assert "deferred_poll_events" not in context.conversation_data


async def test_a_close_time_under_the_telegram_floor_fails_without_a_send(make_context, make_update):
    from sector_ai.capabilities import GeneratedOutput

    context = make_context()
    update = make_update(text="quiz")
    soon = (datetime.now(UTC) + timedelta(seconds=2)).isoformat()

    result = await deliver_output(
        GeneratedOutput("poll", {"question": "q", "options": ["a"], "close_date": soon}, ""), update, context
    )

    assert result["status"] == "delivery_failed"
    assert "too soon" in result["error"]
    assert update.message.calls_to("reply_poll") == []


async def test_a_generated_conflicting_schedule_is_overridden_without_a_repair(agent_context, make_update):
    payload = {"question": "q?", "options": ["a", "b"], "open_period": 600, "close_date": "2000-01-01T00:00:00+00:00"}
    context = agent_context(
        tool_call("create_poll", {"prompt": "poll", "open_period": 600}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="poll")

    await run_agent(update, context, force=True)

    # The model's doomed close_date was stripped before the strict parse, so
    # the control's open_period won with a single generation (three calls:
    # agent turn, generator, final reply — a repair would need a fourth).
    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["open_period"] == 600
    assert "close_date" not in kwargs
    assert len(context.bot_llm.received) == 3


async def test_a_fenced_generated_schedule_is_also_overridden_without_a_repair(agent_context, make_update):
    payload = (
        "```json\n"
        + json.dumps(
            {"question": "q?", "options": ["a", "b"], "open_period": 600, "close_date": "2000-01-01T00:00:00+00:00"}
        )
        + "\n```"
    )
    context = agent_context(
        tool_call("create_poll", {"prompt": "poll", "open_period": 600}),
        AIMessage(content=payload),
        AIMessage(content=""),
    )
    update = make_update(text="poll")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["open_period"] == 600
    assert "close_date" not in kwargs
    assert len(context.bot_llm.received) == 3


def test_strip_controlled_poll_fields_handles_fenced_and_odd_payloads():
    from sector_ai.capabilities import strip_controlled_poll_fields

    fenced = '```json\n{"question": "q", "options": ["a"], "open_period": 600}\n```'
    assert json.loads(strip_controlled_poll_fields(fenced, {"open_period": 600})) == {"question": "q", "options": ["a"]}
    # The parser accepts a fence wrapped in prose, so the strip must too.
    assert json.loads(strip_controlled_poll_fields(f"Sure:\n{fenced}\nEnjoy!", {"open_period": 600})) == {
        "question": "q",
        "options": ["a"],
    }
    assert strip_controlled_poll_fields("not json", {"open_period": 600}) == "not json"
    assert strip_controlled_poll_fields('["a", "b"]', {"open_period": 600}) == '["a", "b"]'
    # The parser tolerates a missing closing fence; the strip must too.
    unterminated = '```json\n{"question": "q", "options": ["a"], "open_period": 600}'
    assert json.loads(strip_controlled_poll_fields(unterminated, {"open_period": 600})) == {
        "question": "q",
        "options": ["a"],
    }


def test_the_create_poll_schema_accepts_every_tool_argument():
    from jsonschema import validate
    from jsonschema.exceptions import ValidationError as SchemaValidationError

    from sector_ai.capabilities import POLL_TOOL_PARAMETERS

    # The schema must accept what the tool documents; a mismatch only shows up
    # as a provider-side 400. close_date is deliberately a plain string (a
    # union can trip strict OpenAI-compatible providers), so Unix seconds must
    # arrive as a string, as the description promises.
    valid = {"prompt": "p", "close_date": "1767225600", "open_period": 600, "quiz": False}
    validate(instance=valid, schema=POLL_TOOL_PARAMETERS)
    with pytest.raises(SchemaValidationError):
        validate(instance={"prompt": "p", "close_date": 1767225600}, schema=POLL_TOOL_PARAMETERS)


async def test_a_close_time_over_thirty_days_fails_without_a_send(make_context, make_update):
    from sector_ai.capabilities import GeneratedOutput

    context = make_context()
    update = make_update(text="quiz")
    far = (datetime.now(UTC) + timedelta(days=40)).isoformat()

    result = await deliver_output(
        GeneratedOutput("poll", {"question": "q", "options": ["a"], "close_date": far}, ""), update, context
    )

    assert result["status"] == "delivery_failed"
    assert "30 days" in result["error"]
    assert update.message.calls_to("reply_poll") == []


async def test_a_control_close_time_expired_by_slow_generation_fails_precisely(make_context, monkeypatch):
    from sector_ai.capabilities import generate_output
    from sector_ai.errors import UserFacingError

    context = make_context()
    base = datetime.now(UTC)
    calls = {"n": 0}

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            calls["n"] += 1
            value = base if calls["n"] == 1 else base + timedelta(seconds=20)
            return value if tz is None else value.astimezone(tz)

    monkeypatch.setattr("sector_ai.capabilities.datetime", FakeDatetime)

    with pytest.raises(UserFacingError, match="already passed"):
        await generate_output(
            "poll",
            "p",
            context,
            context.bot_llm,
            poll_controls={"close_date": (base + timedelta(seconds=15)).isoformat()},
        )

    # The expired control never reached the generator, let alone a repair.
    assert context.bot_llm.received == []


def test_delivery_note_variants():
    from sector_ai.capabilities import DELIVERY_NOTES, QUIZ_DELIVERY_NOTE, QUIZ_EXPLANATION_DELIVERY_NOTE, delivery_note

    assert delivery_note("svg", {}) == DELIVERY_NOTES["svg"]
    assert delivery_note("poll", {}) == DELIVERY_NOTES["poll"]
    assert delivery_note("poll", {"quiz": True}) == QUIZ_DELIVERY_NOTE
    assert delivery_note("poll", {"quiz": True, "explanation": "why"}) == QUIZ_EXPLANATION_DELIVERY_NOTE


def test_revalidation_accepts_a_close_date_that_drifted_under_the_floor():
    soon = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
    poll = PollContent.model_validate(
        {"question": "q", "options": ["a"], "close_date": soon}, context={"relaxed_time": True}
    )
    assert poll.close_date is not None
    with pytest.raises(ValidationError):
        PollContent.model_validate(
            {"question": "q", "options": ["a"], "close_date": (datetime.now(UTC) - timedelta(seconds=1)).isoformat()},
            context={"relaxed_time": True},
        )


def test_track_delivered_poll_accepts_a_timedelta_open_period():
    from sector_ai.poll_tracking import track_delivered_poll

    poll = SimpleNamespace(
        id="p1",
        question="Q?",
        type="regular",
        options=[],
        is_anonymous=False,
        allows_multiple_answers=False,
        is_closed=False,
        correct_option_ids=None,
        correct_option_id=None,
        description=None,
        explanation=None,
        open_period=timedelta(seconds=600),
        close_date=None,
    )
    sent_at = datetime.now(UTC) - timedelta(seconds=30)
    sent = SimpleNamespace(poll=poll, chat_id=1, message_id=7, date=sent_at)
    update = SimpleNamespace(effective_chat=SimpleNamespace(id=1))
    context = SimpleNamespace(bot_data={}, _message_thread_id=0)

    track_delivered_poll(sent, update, context)

    assert context.bot_data["tracked_polls"]["p1"]["open_period"] == 600
    # An absolute expiry is derived so an auto-closed timed poll is skippable.
    assert context.bot_data["tracked_polls"]["p1"]["close_date"] == int(sent_at.timestamp()) + 600


async def test_stop_poll_skips_an_already_recorded_poll(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    tracked = origin()
    tracked["final_signature"] = "recorded"
    context.bot_data["tracked_polls"] = {"recorded": tracked}

    result = await stop_tool(update, context).invoke({})

    assert result["status"] == "error"
    context.bot.stop_poll.assert_not_awaited()


async def test_an_explanation_with_too_many_line_feeds_fails_before_any_generation(make_context, make_update):
    from sector_ai.errors import UserFacingError

    context = make_context()
    update = make_update(text="poll")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "create_poll")

    with pytest.raises(UserFacingError, match="line feeds"):
        await tool.invoke({"prompt": "p", "quiz": True, "explanation": "a\nb\nc\nd"})

    assert context.bot_llm.received == []


async def test_boolean_poll_controls_must_be_true_booleans(make_context, make_update):
    from sector_ai.errors import UserFacingError

    context = make_context()
    update = make_update(text="poll")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "create_poll")

    for key in ("quiz", "allows_multiple_answers", "shuffle_options"):
        with pytest.raises(UserFacingError, match="true or false"):
            await tool.invoke({"prompt": "p", key: 0})

    assert context.bot_llm.received == []


def test_normalize_poll_controls_accepts_the_same_close_date_formats_as_the_model():
    from sector_ai.capabilities import normalize_poll_controls
    from sector_ai.errors import UserFacingError

    soon = datetime.now(UTC) + timedelta(hours=1)
    stamp = int(soon.timestamp())
    formats = (
        soon.isoformat(),
        soon.strftime("%Y-%m-%dT%H:%M:%SZ"),
        soon.strftime("%Y-%m-%dT%H:%M:%SZ").lower(),
        stamp,
        float(stamp),
        str(stamp),
        f"{stamp}.5",
    )
    for value in formats:
        assert normalize_poll_controls({"close_date": value})["close_date"] is not None
    with pytest.raises(UserFacingError, match="close_date"):
        normalize_poll_controls({"close_date": "yesterday"})
    with pytest.raises(UserFacingError, match="close_date"):
        normalize_poll_controls({"close_date": 123})  # seconds, not milliseconds


async def test_stoppoll_command_records_the_final_snapshot_immediately(make_context, make_update):
    context = make_context()
    update = make_update(text="/stoppoll")
    context.bot_data["tracked_polls"] = {"ours": origin()}
    context.bot.stop_poll.return_value = closed_poll()

    await stop_poll_cmd(update, context)

    # Not staged for later: the command path has no tool transaction, and the
    # receipt says the snapshot was recorded.
    assert "deferred_poll_events" not in context.conversation_data
    assert "recorded" in update.message.shown()[-1]
    event = json.loads(context.chat_message_history[-1].content.split(": ", 1)[1])
    assert event["event"] == "poll_closed"


async def test_clear_history_drops_staged_poll_events(make_context):
    from sector_ai.chat_events import record_poll_closed

    context = make_context()
    record_poll_closed(context, closed_poll(), origin(), source="test", defer=True)
    assert context.conversation_data["deferred_poll_events"]

    context.clear_history()
    flush_deferred_poll_events(context)

    assert context.chat_message_history == []


async def test_a_batch_of_tool_calls_keeps_every_result_adjacent(agent_context, make_update):
    from langchain_core.messages import HumanMessage, ToolMessage

    context = agent_context(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "stop_poll", "args": {}, "id": "call-a", "type": "tool_call"},
                {"name": "stop_poll", "args": {"message_id": 100}, "id": "call-b", "type": "tool_call"},
            ],
        ),
        AIMessage(content="Both closed."),
    )
    context.bot_data["tracked_polls"] = {"a": origin(message_id=100), "b": origin(message_id=200)}
    context.bot.stop_poll.return_value = closed_poll()
    update = make_update(text="close both polls")

    await run_agent(update, context, force=True)

    messages = context.bot_llm.received[-1]
    ai_index = next(index for index, message in enumerate(messages) if getattr(message, "tool_calls", None))
    # Both results must directly follow the assistant call, in order, with no
    # event or other message between them.
    assert isinstance(messages[ai_index + 1], ToolMessage) and messages[ai_index + 1].tool_call_id == "call-a"
    assert isinstance(messages[ai_index + 2], ToolMessage) and messages[ai_index + 2].tool_call_id == "call-b"
    assert not isinstance(messages[ai_index + 3], ToolMessage)
    # Both staged events land after the whole batch's results.
    assert (
        sum("poll_closed" in (message.content or "") for message in messages if isinstance(message, HumanMessage)) == 2
    )


async def test_identical_stop_poll_calls_close_different_polls(agent_context, make_update, monkeypatch):
    # The per-turn result cache must not serve stop_poll: a call without a
    # message ID means "the newest open poll", which changes after each close.
    context = agent_context(
        tool_call("stop_poll", {}),
        tool_call("stop_poll", {}, identifier="call-2"),
        AIMessage(content="Both closed."),
        context_length=20000,
    )
    # This test is about tool caching, not token counting; a probe here would
    # consume one of the scripted model responses.
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=100))
    context.bot_data["tracked_polls"] = {"old": origin(message_id=100), "new": origin(message_id=200)}
    context.bot.stop_poll.return_value = closed_poll()
    update = make_update(text="close all the polls")

    await run_agent(update, context, force=True)

    message_ids = [call.kwargs["message_id"] for call in context.bot.stop_poll.await_args_list]
    assert message_ids == [200, 100]
    # The second call really executed against the older poll.
    assert context.bot.stop_poll.await_count == 2


async def test_an_already_closed_error_moves_selection_to_an_older_poll(make_context, make_update):
    context = make_context()
    update = make_update(text="stop the poll")
    context.bot_data["tracked_polls"] = {"old": origin(message_id=100), "new": origin(message_id=200)}
    context.bot.stop_poll = AsyncMock(side_effect=BadRequest("Poll has already been closed"))
    tool = stop_tool(update, context)

    first = await tool.invoke({})
    assert first["status"] == "delivery_failed"

    await tool.invoke({})

    # The stuck entry no longer blocks selection of the older open poll.
    assert context.bot.stop_poll.await_args_list[-1].kwargs["message_id"] == 100
    assert context.bot_data["tracked_polls"]["new"]["is_closed"] is True
    assert "final_signature" not in context.bot_data["tracked_polls"]["new"]


async def test_false_controls_override_generated_boolean_flags(agent_context, make_update):
    payload = {
        "question": "q?",
        "options": ["a", "b"],
        "shuffle_options": True,
        "allows_multiple_answers": True,
    }
    context = agent_context(
        tool_call(
            "create_poll",
            {"prompt": "p", "shuffle_options": False, "allows_multiple_answers": False},
        ),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="plain poll")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert "shuffle_options" not in kwargs
    assert "allows_multiple_answers" not in kwargs
    assert "type" not in kwargs


async def test_a_close_date_control_clears_a_generated_open_period(agent_context, make_update):
    close = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    payload = {"question": "q?", "options": ["a", "b"], "open_period": 600}
    context = agent_context(
        tool_call("create_poll", {"prompt": "p", "close_date": close}),
        AIMessage(content=json.dumps(payload)),
        AIMessage(content=""),
    )
    update = make_update(text="poll with a deadline")

    await run_agent(update, context, force=True)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["close_date"] is not None
    assert "open_period" not in kwargs


def test_an_unknown_poll_control_is_rejected():
    from sector_ai.capabilities import normalize_poll_controls
    from sector_ai.errors import UserFacingError

    with pytest.raises(UserFacingError, match="Unknown poll setting"):
        normalize_poll_controls({"color": "red"})


async def test_a_staged_event_left_by_an_earlier_turn_is_flushed_at_the_next_turn(make_context, make_update):
    from sector_ai.chat_events import record_poll_closed

    context = make_context(model=ToolModel(responses=[AIMessage(content="hi")]))
    record_poll_closed(context, closed_poll(), origin(), source="test", defer=True)
    update = make_update(text="hello")

    await run_agent(update, context, force=True)

    # The leftover snapshot is recorded before the new turn's messages.
    assert "deferred_poll_events" not in context.conversation_data
    kinds = [message.additional_kwargs.get("telegram", {}).get("kind") for message in context.chat_message_history]
    assert kinds[0] == "chat_event"


async def test_an_invalid_poll_content_fails_without_a_raw_pydantic_dump(make_context, make_update):
    from sector_ai.capabilities import GeneratedOutput

    context = make_context()
    update = make_update(text="poll")

    result = await deliver_output(GeneratedOutput("poll", {"options": ["a"]}, ""), update, context)

    assert result["status"] == "delivery_failed"
    assert "invalid and could not be delivered" in result["error"]
    assert update.message.calls_to("reply_poll") == []
