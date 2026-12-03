"""Tests for decision, autoreply, and poll commands."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from telegram import Poll
from telegram.constants import PollLimit

from sector_ai.autoreply import should_respond
from sector_ai.decision import Decision, decide_cmd, make_decision
from sector_ai.poll import poll_cmd


@pytest.fixture(autouse=True)
def local_context_budget(monkeypatch):
    monkeypatch.setattr("sector_ai.sector_context.SectorContext.get_context_budget", AsyncMock(return_value=8192))


# --- decide_cmd ---


async def test_decide_no_prompt(mock_update, mock_context):
    update = mock_update(text="/decide", username="testuser")
    await decide_cmd(update, mock_context)
    update.message.reply_text.assert_awaited_once_with("No prompt provided.")


async def test_decide_with_prompt(mock_update, mock_context):
    update = mock_update(text="/decide is sky blue?", username="testuser")
    with patch("sector_ai.decision.make_decision", new_callable=AsyncMock, return_value=True):
        await decide_cmd(update, mock_context)
    update.message.reply_text.assert_awaited_once_with("True")


# --- make_decision ---


async def test_make_decision_returns_bool(mock_context):
    mock_context.get_system_template_dict = AsyncMock(return_value={"MAX_LEN": 4096, "USERNAME": "testbot"})
    mock_context.bind_cache = lambda model, workload: model
    mock_context.bot_llm.ainvoke = AsyncMock(return_value=AIMessage(content="true"))

    with patch("sector_ai.decision.PydanticOutputParser") as parser_class:
        parser_class.return_value.invoke.return_value = Decision(result=True)
        result = await make_decision("test prompt", mock_context)

    assert result is True


async def test_make_decision_retries_once_after_a_prose_answer(mock_context):
    mock_context.get_system_template_dict = AsyncMock(return_value={"MAX_LEN": 4096, "USERNAME": "testbot"})
    mock_context.bind_cache = lambda model, workload: model
    mock_context.bot_llm.ainvoke = AsyncMock(
        side_effect=[AIMessage(content="in character prose"), AIMessage(content='{"result": false}')]
    )

    with patch("sector_ai.decision.PydanticOutputParser") as parser_class:
        parser_class.return_value.invoke.side_effect = [
            OutputParserException("bad", llm_output="in character prose"),
            Decision(result=False),
        ]
        result = await make_decision("test prompt", mock_context)

    assert result is False
    assert mock_context.bot_llm.ainvoke.await_count == 2
    first_messages = mock_context.bot_llm.ainvoke.await_args_list[0].args[0]
    retry_messages = mock_context.bot_llm.ainvoke.await_args_list[1].args[0]
    assert retry_messages[-1].content == first_messages[-1].content
    assert "Return only one JSON object" in retry_messages[0].content


async def test_make_decision_recovers_an_object_wrapped_in_prose(mock_context):
    mock_context.get_system_template_dict = AsyncMock(return_value={"MAX_LEN": 4096, "USERNAME": "testbot"})
    mock_context.bind_cache = lambda model, workload: model
    mock_context.bot_llm.ainvoke = AsyncMock(return_value=AIMessage(content='I think so. {"result": true}'))

    with patch("sector_ai.decision.PydanticOutputParser") as parser_class:
        parser_class.return_value.invoke.side_effect = OutputParserException("bad", llm_output="prose")
        result = await make_decision("test prompt", mock_context)

    assert result is True
    assert mock_context.bot_llm.ainvoke.await_count == 1


async def test_make_decision_recovers_a_bare_boolean(mock_context):
    mock_context.get_system_template_dict = AsyncMock(return_value={"MAX_LEN": 4096, "USERNAME": "testbot"})
    mock_context.bind_cache = lambda model, workload: model
    mock_context.bot_llm.ainvoke = AsyncMock(return_value=AIMessage(content="false"))

    with patch("sector_ai.decision.PydanticOutputParser") as parser_class:
        parser_class.return_value.invoke.side_effect = OutputParserException("bad", llm_output="false")
        result = await make_decision("test prompt", mock_context)

    assert result is False


async def test_make_decision_returns_string_on_parse_error(mock_context):
    mock_context.get_system_template_dict = AsyncMock(return_value={"MAX_LEN": 4096, "USERNAME": "testbot"})
    mock_context.bind_cache = lambda model, workload: model
    mock_context.bot_llm.ainvoke = AsyncMock(return_value=AIMessage(content="garbage"))

    with patch("sector_ai.decision.PydanticOutputParser") as parser_class:
        parser_class.return_value.invoke.side_effect = OutputParserException("bad", llm_output="garbage")
        result = await make_decision("test prompt", mock_context)

    assert result == "garbage"


# --- should_respond ---


async def test_should_respond_returns_none_when_save_fails(mock_update, mock_context):
    update = mock_update(text="/clear", username="testuser")
    mock_context.save_user_message.return_value = False
    result = await should_respond(update, mock_context)
    assert result is None


async def test_should_respond_returns_none_when_autoreply_disabled(mock_update, mock_context):
    update = mock_update(text="hello", username="testuser")
    mock_context.save_user_message.return_value = True
    type(mock_context).chat_autoreply_mode = PropertyMock(return_value=False)
    result = await should_respond(update, mock_context)
    assert result is None


# --- poll ---


async def test_poll_no_prompt(mock_update, mock_context):
    update = mock_update(text="/poll", username="testuser")
    await poll_cmd(update, mock_context)
    update.message.reply_text.assert_awaited_once_with("No prompt provided.")


async def test_poll_validates_option_count(make_context, make_update):
    payload = json.dumps({"question": "Test?", "options": []})
    # The one repair attempt sees the same invalid answer and fails again.
    context = make_context(payload, payload)
    update = make_update(text="/poll make a poll")
    await poll_cmd(update, context)
    assert update.message.calls_to("reply_poll") == []
    assert json.loads(context.chat_message_history[-1].content)["status"] == "error"


# --- poll end-to-end with a fake model ---


async def test_poll_sends_parsed_poll(make_context, make_update):
    payload = json.dumps({"question": "Pick one", "options": ["alpha", "beta", "gamma"]})
    context = make_context(payload)
    update = make_update(text="/poll pick something")

    await poll_cmd(update, context)

    question, options = update.message.calls_to("reply_poll")[0][0]
    assert question == "Pick one"
    assert options == ["alpha", "beta", "gamma"]
    assert update.message.calls_to("reply_poll")[0][1]["is_anonymous"] is False


async def test_poll_delivers_generated_quiz_content_and_tracks_the_answer_key(make_context, make_update):
    # /poll has no quiz control; the generator may still produce quiz content,
    # which must be delivered and tracked like a /quiz poll.
    payload = json.dumps(
        {
            "question": "Capital of France?",
            "options": ["Paris", "Lyon"],
            "quiz": True,
            "correct_option_ids": [0],
            "explanation": "Paris is the capital.",
        }
    )
    context = make_context(payload)
    update = make_update(text="/poll a quiz about capitals")
    update.message.poll = SimpleNamespace(
        id="quiz-1",
        question="Capital of France?",
        options=[SimpleNamespace(text="Paris", voter_count=0), SimpleNamespace(text="Lyon", voter_count=0)],
        correct_option_ids=[0],
        is_anonymous=False,
        allows_multiple_answers=False,
        is_closed=False,
        type="quiz",
        explanation="Paris is the capital.",
        description=None,
        open_period=None,
        close_date=None,
    )
    update.message.message_id = 5

    await poll_cmd(update, context)

    kwargs = update.message.calls_to("reply_poll")[0][1]
    assert kwargs["type"] == Poll.QUIZ
    assert kwargs["correct_option_ids"] == [0]
    assert kwargs["explanation"] == "Paris is the capital."
    assert context.bot_data["tracked_polls"]["quiz-1"]["correct_option_ids"] == [0]
    assert context.bot_data["tracked_polls"]["quiz-1"]["type"] == "quiz"


async def test_poll_rejects_overlong_option(make_context, make_update):
    payload = json.dumps({"question": "Pick one", "options": ["x" * (PollLimit.MAX_OPTION_LENGTH + 1), "beta"]})
    context = make_context(payload, payload)
    update = make_update(text="/poll pick something")

    await poll_cmd(update, context)

    assert update.message.calls_to("reply_poll") == []
    assert json.loads(context.chat_message_history[-1].content)["status"] == "error"
