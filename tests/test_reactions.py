"""Reaction targeting, emoji normalization, and honest delivery outcomes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from telegram.error import BadRequest, Forbidden, NetworkError

from sector_ai.capabilities import builtin_tools
from sector_ai.reactions import (
    ALLOWED_REACTIONS,
    MAX_OWN_REACTIONS,
    SCHEMA_REACTIONS,
    canonical_reaction,
    own_message_ids,
    own_reaction,
    reaction_tool,
    resolve_target,
)


def test_canonical_reaction_accepts_common_variation_selectors():
    assert canonical_reaction("👍") == "👍"
    assert canonical_reaction(" ❤️ ") == "\u2764"
    assert canonical_reaction("☃️") == "\u2603"
    assert canonical_reaction("❤‍🔥") == "❤️‍🔥"
    assert canonical_reaction("🦄🦄") is None
    assert canonical_reaction("") is None
    assert canonical_reaction(None) is None


def test_resolve_target_defaults_to_the_current_message(make_context, make_update):
    context = make_context()
    update = make_update(text="hello", message_id=77)

    assert resolve_target(context, update, {}) == 77
    assert resolve_target(context, update, {"target": "current"}) == 77


def test_resolve_target_accepts_an_explicit_message_id(make_context, make_update):
    context = make_context()
    update = make_update(text="hello", message_id=77)

    assert resolve_target(context, update, {"message_id": 55}) == 55
    with pytest.raises(ValueError, match="not both"):
        resolve_target(context, update, {"message_id": 55, "target": "current"})
    with pytest.raises(ValueError, match="positive integer"):
        resolve_target(context, update, {"message_id": 0})
    with pytest.raises(ValueError, match="positive integer"):
        resolve_target(context, update, {"message_id": True})


def test_resolve_target_uses_the_replied_to_message(make_context, make_update):
    context = make_context()
    update = make_update(text="hello", message_id=77, reply_to_message=SimpleNamespace(message_id=33))

    assert resolve_target(context, update, {"target": "reply_to"}) == 33
    with pytest.raises(ValueError, match="not a reply"):
        resolve_target(context, make_update(text="hello", message_id=78), {"target": "reply_to"})
    with pytest.raises(ValueError, match="Unknown reaction target"):
        resolve_target(context, update, {"target": "last_bot"})
    with pytest.raises(ValueError, match="Unknown reaction target"):
        resolve_target(context, update, {"target": "previous"})


def test_bot_message_ids_are_known_from_history(make_context):
    context = make_context()
    context.chat_message_history.extend(
        [
            AIMessage(
                content="older",
                additional_kwargs={"telegram": {"message_id": 41, "sender": {"is_bot": True}}},
            ),
            AIMessage(
                content="a person",
                additional_kwargs={"telegram": {"message_id": 44, "sender": {"id": 99}}},
            ),
        ]
    )

    assert own_message_ids(context) == {41}


async def test_reaction_tool_defaults_to_the_current_message(make_context, make_update):
    context = make_context()
    update = make_update(text="react", message_id=77)
    tool = reaction_tool(update, context)

    result = await tool.invoke({"emoji": "👍"})

    assert result["status"] == "delivered"
    assert result["reaction"] == {"emoji": "👍", "message_id": 77, "status": "delivered"}
    # The receipt says whose message it changed and what that message says, so
    # the model can describe the action instead of guessing.
    assert result["target"]["sender"]["username"] == "testuser"
    assert result["target"]["excerpt"] == "react"
    assert "testuser's message" in result["note"]
    assert '"react"' in result["note"]
    kwargs = context.bot.set_message_reaction.await_args.kwargs
    assert kwargs["chat_id"] == 1
    assert kwargs["message_id"] == 77
    assert kwargs["reaction"][0].emoji == "👍"


async def test_a_reaction_on_its_own_message_is_allowed_and_labeled(make_context, make_update):
    context = make_context()
    context.chat_message_history.append(
        AIMessage(
            content="my own message",
            additional_kwargs={"telegram": {"message_id": 43, "sender": {"is_bot": True}}},
        )
    )
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "🔥", "message_id": 43})

    assert result["status"] == "delivered"
    assert result["target"]["own_message"] is True
    assert "your own message 43" in result["note"]
    assert context.bot.set_message_reaction.await_args.kwargs["message_id"] == 43


async def test_a_reply_to_its_own_message_is_labeled_as_its_own(make_context, make_update):
    context = make_context()
    reply = SimpleNamespace(
        message_id=43,
        text="my own message",
        from_user=SimpleNamespace(id=42, username="testbot", is_bot=True),
    )
    tool = reaction_tool(make_update(text="react", message_id=77, reply_to_message=reply), context)

    result = await tool.invoke({"emoji": "🔥", "target": "reply_to"})

    assert result["status"] == "delivered"
    assert result["target"]["own_message"] is True
    assert result["target"]["sender"]["is_bot"] is True
    assert "your own message" in result["note"]


async def test_artifacts_the_bot_sent_count_as_its_own_after_history_drops_them(make_context, make_update):
    # A poll or image is recorded when sent, so a reaction on it is labeled
    # correctly even with no history entry for that message.
    context = make_context()
    context.remember_sent(SimpleNamespace(message_id=55))
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "🔥", "message_id": 55})

    assert result["target"]["own_message"] is True


async def test_a_user_message_is_not_labeled_as_its_own(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "🔥"})

    assert "own_message" not in result["target"]
    assert "your own" not in result["note"]


async def test_reaction_tool_accepts_an_explicit_past_message(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "🔥", "message_id": 55})

    assert result["status"] == "delivered"
    assert context.bot.set_message_reaction.await_args.kwargs["message_id"] == 55


async def test_reaction_tool_rejects_an_unsupported_emoji(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "not-an-emoji"})

    assert result["status"] == "error"
    assert "standard reaction" in result["error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_reaction_tool_reports_a_rejected_target(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "👍", "message_id": 55, "target": "current"})

    assert result["status"] == "error"
    assert "not both" in result["error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_reaction_tool_reports_a_telegram_rejection(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=BadRequest("reactions are disabled"))
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "👍"})

    assert result["status"] == "delivery_failed"
    assert "reactions are disabled" in result["reaction"]["error"]


async def test_reaction_tool_retries_a_network_failure_once(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=[NetworkError("lost"), True])
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "👍"})

    assert result["status"] == "delivered"
    assert context.bot.set_message_reaction.await_count == 2


async def test_reaction_tool_never_claims_an_uncertain_reaction(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=NetworkError("lost"))
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "👍"})

    assert result["status"] == "delivery_uncertain"
    assert context.bot.set_message_reaction.await_count == 2


async def test_reaction_tool_reports_a_false_confirmation(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(return_value=False)
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "👍"})

    assert result["status"] == "delivery_failed"
    assert "did not confirm" in result["reaction"]["error"]


async def test_reaction_tool_records_an_interrupted_delivery(make_context, make_update):
    context = make_context()
    context.conversation_data["active_tool_call_id"] = "call-1"
    context.bot.set_message_reaction = AsyncMock(side_effect=asyncio.CancelledError())
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    with pytest.raises(asyncio.CancelledError):
        await tool.invoke({"emoji": "👍"})

    interrupted = context.conversation_data["interrupted_delivery"]
    assert interrupted["tool_call_id"] == "call-1"
    assert interrupted["result"]["status"] == "delivery_uncertain"


def test_builtin_tools_expose_the_reaction_without_text(make_context, make_update):
    context = make_context()
    specs = builtin_tools(make_update(text="react", message_id=77), context, context.bot_llm)

    assert "react_to_message" in {tool.name for tool in specs}
    reaction = next(tool for tool in specs if tool.name == "react_to_message")
    parameters = reaction.schema["function"]["parameters"]
    # A clear needs no emoji, so the schema requires none; a set without one is
    # refused by the tool itself.
    assert "required" not in parameters
    assert parameters["properties"]["action"]["enum"] == ["set", "clear"]
    assert parameters["properties"]["action"]["default"] == "set"
    assert "clear" in reaction.schema["function"]["description"]
    assert parameters["properties"]["emoji"]["enum"] == list(SCHEMA_REACTIONS)
    assert parameters["properties"]["target"]["enum"] == ["current", "reply_to"]
    assert "text" not in parameters["properties"]


def test_the_schema_accepts_variation_selector_spellings_and_maps_each_one():
    from jsonschema import validators

    # The agent validates arguments against the schema before the tool runs, so
    # a spelling missing from the enum never reaches canonical_reaction.
    assert set(ALLOWED_REACTIONS) <= set(SCHEMA_REACTIONS)
    assert len(SCHEMA_REACTIONS) - len(ALLOWED_REACTIONS) < 16
    for spelling in ("❤️", "☃️", "❤‍\U0001f525"):
        assert spelling in SCHEMA_REACTIONS
    assert all(canonical_reaction(spelling) in ALLOWED_REACTIONS for spelling in SCHEMA_REACTIONS)
    schema = {"type": "string", "enum": list(SCHEMA_REACTIONS)}
    validators.validator_for(schema)(schema).validate("❤️")


async def test_a_sticker_style_heart_reaction_is_delivered(make_context, make_update):
    from langchain_core.language_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult

    from sector_ai.agent import run_agent

    class OneCall(BaseChatModel):
        responses: list

        @property
        def _llm_type(self):
            return "one-call"

        def bind_tools(self, tools, **kwargs):
            return self.bind(tools=tools, **kwargs)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    reacting = AIMessage(
        content="",
        tool_calls=[{"name": "react_to_message", "args": {"emoji": "❤️"}, "id": "r1", "type": "tool_call"}],
    )
    context = make_context(model=OneCall(responses=[reacting, AIMessage(content="")]))

    await run_agent(make_update(text="love it", message_id=77), context, force=True)

    context.bot.set_message_reaction.assert_awaited_once()
    [reaction] = context.bot.set_message_reaction.await_args.kwargs["reaction"]
    assert reaction.emoji == "❤"


async def test_another_bots_message_is_not_labeled_as_its_own(make_context, make_update):
    context = make_context()
    reply = SimpleNamespace(
        message_id=43, text="beep", from_user=SimpleNamespace(id=777, username="otherbot", is_bot=True)
    )
    tool = reaction_tool(make_update(text="react", message_id=77, reply_to_message=reply), context)

    result = await tool.invoke({"emoji": "🔥", "target": "reply_to"})

    assert "own_message" not in result["target"]
    assert "your own" not in result["note"]


async def test_a_reaction_on_a_message_without_an_id_is_refused(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react"), context)

    result = await tool.invoke({"emoji": "🔥"})

    assert result["status"] != "delivered"
    assert context.bot.set_message_reaction.await_count == 0


async def test_clear_removes_the_reaction_it_set(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})
    assert own_reaction(context, 77) == "👍"

    result = await tool.invoke({"action": "clear"})

    assert result["status"] == "delivered"
    assert result["action"] == "clear"
    assert result["reaction"] == {"emoji": "👍", "message_id": 77, "status": "cleared"}
    assert "Your 👍 reaction was removed from testuser's message 77" in result["note"]
    kwargs = context.bot.set_message_reaction.await_args.kwargs
    assert kwargs["chat_id"] == 1
    assert kwargs["message_id"] == 77
    # An empty list, not None: Telegram removes the bot's reaction.
    assert kwargs["reaction"] == []
    assert own_reaction(context, 77) is None
    assert "own_reactions" in context.conversation_data


async def test_a_set_receipt_keeps_its_shape_and_names_no_action(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    implicit = await tool.invoke({"emoji": "👍"})
    explicit = await tool.invoke({"action": "set", "emoji": "👍"})

    assert implicit == explicit
    assert set(implicit) == {"status", "reaction", "target", "note"}
    assert context.bot.set_message_reaction.await_count == 2


async def test_clear_without_a_record_still_asks_telegram_and_names_no_emoji(make_context, make_update):
    # A reaction set before the record existed, or evicted from it, is still
    # on the message: only Telegram can remove it.
    context = make_context()
    tool = reaction_tool(make_update(text="undo that", message_id=77), context)

    result = await tool.invoke({"action": "clear", "message_id": 55})

    assert result["status"] == "delivered"
    assert result["reaction"] == {"message_id": 55, "status": "cleared"}
    assert "Any reaction of yours was removed from message 55" in result["note"]
    assert "does not say whether one was there" in result["note"]
    assert context.bot.set_message_reaction.await_args.kwargs["reaction"] == []


@pytest.mark.parametrize(
    "refusal", ["Message is not modified", "Bad Request: MESSAGE_NOT_MODIFIED", "Bad Request: REACTION_EMPTY"]
)
async def test_clearing_a_reaction_that_is_not_there_is_not_a_failure(make_context, make_update, refusal):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=BadRequest(refusal))
    tool = reaction_tool(make_update(text="undo that", message_id=77), context)

    result = await tool.invoke({"action": "clear"})

    # Nothing changed in the chat, so it is neither delivered nor failed.
    assert result["status"] == "success"
    assert result["action"] == "clear"
    assert result["reaction"] == {"message_id": 77, "status": "not_set"}
    assert "nothing changed" in result["note"]
    assert context.bot.set_message_reaction.await_count == 1


async def test_a_not_modified_refusal_of_a_set_is_still_a_failure(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=BadRequest("Message is not modified"))
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"emoji": "👍"})

    assert result["status"] == "delivery_failed"
    assert "not modified" in result["reaction"]["error"]


async def test_clear_with_the_matching_emoji_removes_it(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "❤"})

    # Any accepted spelling names the same reaction.
    result = await tool.invoke({"action": "clear", "emoji": "❤️"})

    assert result["status"] == "delivered"
    assert result["reaction"] == {"emoji": "❤", "message_id": 77, "status": "cleared"}
    assert context.bot.set_message_reaction.await_args.kwargs["reaction"] == []


async def test_clear_with_another_emoji_removes_nothing(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})

    result = await tool.invoke({"action": "clear", "emoji": "🔥"})

    assert result["status"] == "error"
    assert result["action"] == "clear"
    assert "is 👍, not 🔥" in result["error"]
    assert "no emoji" in result["error"]
    assert result["target"]["sender"]["username"] == "testuser"
    assert context.bot.set_message_reaction.await_count == 1
    assert own_reaction(context, 77) == "👍"


async def test_clear_with_an_emoji_it_has_no_record_of_removes_nothing(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"action": "clear", "emoji": "🔥"})

    assert result["status"] == "error"
    assert "no record of a 🔥 reaction" in result["error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_clear_rejects_an_unsupported_emoji_and_an_unknown_action(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    emoji = await tool.invoke({"action": "clear", "emoji": "not-an-emoji"})
    action = await tool.invoke({"action": "remove", "emoji": "👍"})

    assert emoji["status"] == "error"
    assert "omit emoji" in emoji["error"]
    assert action["status"] == "error"
    assert "Unknown action" in action["error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_set_without_an_emoji_is_refused_and_points_at_clear(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({})

    assert result["status"] == "error"
    assert "emoji is required" in result["error"]
    assert "clear" in result["error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_clear_reports_a_rejected_target(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"action": "clear", "target": "reply_to"})

    assert result["status"] == "error"
    assert "not a reply" in result["error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_clear_on_its_own_message_is_labeled(make_context, make_update):
    context = make_context()
    context.remember_sent(SimpleNamespace(message_id=55))
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "🔥", "message_id": 55})

    result = await tool.invoke({"action": "clear", "message_id": 55})

    assert result["target"]["own_message"] is True
    assert "removed from your own message 55" in result["note"]


async def test_a_new_reaction_replaces_the_earlier_one_and_says_so(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})

    same = await tool.invoke({"emoji": "👍"})
    result = await tool.invoke({"emoji": "🔥"})

    assert "replaced" not in same["reaction"]
    assert result["reaction"] == {"emoji": "🔥", "message_id": 77, "replaced": "👍", "status": "delivered"}
    assert "replaced your earlier 👍 reaction" in result["note"]
    assert own_reaction(context, 77) == "🔥"


@pytest.mark.parametrize(
    ("refusal", "expected"),
    [
        (BadRequest("Reactions are disabled"), "reactions are disabled"),
        (BadRequest("REACTION_INVALID"), "not allowed in this chat"),
        (BadRequest("Message to react not found"), "may have been deleted"),
        (BadRequest("MESSAGE_ID_INVALID"), "may have been deleted"),
        (BadRequest("Not enough rights to react"), "does not have permission"),
        (BadRequest("Message can't be reacted"), "Message can't be reacted"),
        (Forbidden("bot was kicked from the supergroup chat"), "removed or blocked"),
    ],
)
@pytest.mark.parametrize("action", ["set", "clear"])
async def test_a_refusal_is_explained_and_keeps_the_record(make_context, make_update, refusal, expected, action):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})
    context.bot.set_message_reaction = AsyncMock(side_effect=refusal)

    result = await tool.invoke({"action": "clear"} if action == "clear" else {"emoji": "🔥"})

    assert result["status"] == "delivery_failed"
    assert result["reaction"]["status"] == "delivery_failed"
    assert expected in result["reaction"]["error"]
    assert result.get("action") == ("clear" if action == "clear" else None)
    # A definite refusal changed nothing, so the earlier reaction is still known.
    assert own_reaction(context, 77) == "👍"
    assert context.bot.set_message_reaction.await_count == 1


async def test_an_unexplained_refusal_is_bounded(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=BadRequest("odd\nreason " + "x" * 500))
    tool = reaction_tool(make_update(text="react", message_id=77), context)

    result = await tool.invoke({"action": "clear"})

    error = result["reaction"]["error"]
    assert error.startswith("Telegram rejected removing the reaction: odd reason x")
    assert len(error) < 220


async def test_clear_retries_a_network_failure_once(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(side_effect=[NetworkError("lost"), True])
    tool = reaction_tool(make_update(text="undo", message_id=77), context)

    result = await tool.invoke({"action": "clear"})

    assert result["status"] == "delivered"
    assert result["reaction"]["status"] == "cleared"
    assert context.bot.set_message_reaction.await_count == 2


async def test_a_retried_clear_that_finds_the_reaction_gone_reports_it_removed(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="undo", message_id=77), context)
    await tool.invoke({"emoji": "👍"})
    # The first attempt landed but its answer was lost.
    context.bot.set_message_reaction = AsyncMock(
        side_effect=[NetworkError("lost"), BadRequest("Message is not modified")]
    )

    result = await tool.invoke({"action": "clear"})

    assert result["status"] == "delivered"
    assert result["reaction"] == {"emoji": "👍", "message_id": 77, "status": "cleared"}
    assert own_reaction(context, 77) is None


async def test_a_refusal_after_a_lost_first_attempt_forgets_the_record(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})
    # The lost attempt may have replaced the reaction before the retry was refused.
    context.bot.set_message_reaction = AsyncMock(side_effect=[NetworkError("lost"), BadRequest("REACTION_INVALID")])

    result = await tool.invoke({"emoji": "🔥"})

    assert result["status"] == "delivery_failed"
    assert own_reaction(context, 77) is None


async def test_a_retried_clear_with_no_record_reports_nothing_to_remove(make_context, make_update):
    context = make_context()
    context.bot.set_message_reaction = AsyncMock(
        side_effect=[NetworkError("lost"), BadRequest("Message is not modified")]
    )
    tool = reaction_tool(make_update(text="undo", message_id=77), context)

    result = await tool.invoke({"action": "clear"})

    assert result["status"] == "success"
    assert result["reaction"]["status"] == "not_set"


@pytest.mark.parametrize("action", ["set", "clear"])
async def test_an_uncertain_outcome_forgets_the_record(make_context, make_update, action):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})
    context.bot.set_message_reaction = AsyncMock(side_effect=NetworkError("lost"))

    result = await tool.invoke({"action": "clear"} if action == "clear" else {"emoji": "🔥"})

    assert result["status"] == "delivery_uncertain"
    assert "do not automatically" in result["reaction"]["error"]
    # Which reaction is on the message is unknown now, so no later receipt or
    # emoji-specific clear may rely on the old record.
    assert own_reaction(context, 77) is None
    context.bot.set_message_reaction = AsyncMock(return_value=True)
    guarded = await tool.invoke({"action": "clear", "emoji": "👍"})
    assert guarded["status"] == "error"
    context.bot.set_message_reaction.assert_not_awaited()


async def test_clear_reports_a_false_confirmation_and_an_unexpected_error(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="undo", message_id=77), context)
    context.bot.set_message_reaction = AsyncMock(return_value=False)

    unconfirmed = await tool.invoke({"action": "clear"})

    assert unconfirmed["status"] == "delivery_failed"
    assert "did not confirm removing" in unconfirmed["reaction"]["error"]
    context.bot.set_message_reaction = AsyncMock(side_effect=RuntimeError("boom"))
    for arguments, expected in (({"action": "clear"}, "Could not remove"), ({"emoji": "👍"}, "Could not set")):
        failed = await tool.invoke(arguments)
        assert failed["status"] == "delivery_failed"
        assert expected in failed["reaction"]["error"]
        assert "boom" not in failed["reaction"]["error"]


async def test_clear_records_an_interrupted_removal(make_context, make_update):
    context = make_context()
    context.conversation_data["active_tool_call_id"] = "call-1"
    tool = reaction_tool(make_update(text="undo", message_id=77), context)
    await tool.invoke({"emoji": "👍"})
    context.bot.set_message_reaction = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await tool.invoke({"action": "clear"})

    interrupted = context.conversation_data["interrupted_delivery"]
    assert interrupted["tool_call_id"] == "call-1"
    assert interrupted["result"]["status"] == "delivery_uncertain"
    assert interrupted["result"]["action"] == "clear"
    assert "Removing the reaction was interrupted" in interrupted["result"]["reaction"]["error"]
    assert own_reaction(context, 77) is None


async def test_clear_on_a_message_without_an_id_is_refused(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="undo"), context)

    result = await tool.invoke({"action": "clear"})

    assert result["status"] == "error"
    context.bot.set_message_reaction.assert_not_awaited()


async def test_own_reactions_are_bounded_and_ignore_a_malformed_record(make_context, make_update):
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    for message_id in range(1, MAX_OWN_REACTIONS + 3):
        await tool.invoke({"emoji": "👍", "message_id": message_id})

    records = context.conversation_data["own_reactions"]
    assert len(records) == MAX_OWN_REACTIONS
    assert own_reaction(context, 1) is None
    assert own_reaction(context, MAX_OWN_REACTIONS + 2) == "👍"
    # Re-setting an old one makes it the newest, so it outlives the next eviction.
    await tool.invoke({"emoji": "🔥", "message_id": 3})
    await tool.invoke({"emoji": "👍", "message_id": 9000})
    assert own_reaction(context, 3) == "🔥"

    context.conversation_data["own_reactions"] = "broken"
    assert own_reaction(context, 3) is None
    assert (await tool.invoke({"action": "clear", "message_id": 3}))["status"] == "delivered"
    assert (await tool.invoke({"emoji": "👍", "message_id": 3}))["status"] == "delivered"
    assert own_reaction(context, 3) == "👍"


def test_own_reactions_survive_a_restart_with_integer_message_ids():
    from sector_ai.storage.codec import decode_topic, encode_topic

    restored = decode_topic(encode_topic({"own_reactions": {77: "👍", 55: "🔥"}}), {})

    assert restored["own_reactions"] == {77: "👍", 55: "🔥"}
    assert list(restored["own_reactions"]) == [77, 55]


async def test_the_record_outlives_a_clear_of_the_conversation(make_context, make_update):
    # /clear forgets the conversation, not what is on Telegram: the reaction is
    # still on the message, so the bot can still take it back by emoji.
    context = make_context()
    tool = reaction_tool(make_update(text="react", message_id=77), context)
    await tool.invoke({"emoji": "👍"})

    context.clear_history()

    assert own_reaction(context, 77) == "👍"


async def test_the_model_can_set_then_clear_a_reaction_in_one_turn(make_context, make_update):
    import json

    from langchain_core.messages import ToolMessage

    from sector_ai.agent import run_agent
    from tests.test_agent import ToolModel, tool_call

    context = make_context(
        model=ToolModel(
            responses=[
                tool_call("react_to_message", emoji="👍", identifier="call-set"),
                tool_call("react_to_message", action="clear", identifier="call-clear"),
                AIMessage(content=""),
            ]
        )
    )
    update = make_update(text="react, then take it back", message_id=77)

    await run_agent(update, context, force=True)

    assert context.bot.set_message_reaction.await_count == 2
    assert context.bot.set_message_reaction.await_args.kwargs["reaction"] == []
    receipts = [item for item in context.chat_message_history if isinstance(item, ToolMessage)]
    assert [item.status for item in receipts] == ["success", "success"]
    cleared = json.loads(receipts[-1].content)
    assert cleared["action"] == "clear"
    assert cleared["reaction"] == {"emoji": "👍", "message_id": 77, "status": "cleared"}
    # A removal is a visible change, so a turn that ends on it posts nothing else.
    assert update.message.shown() == []
