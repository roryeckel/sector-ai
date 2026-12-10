"""Passive edits, known-poll finals, reaction observations, and chat-wide bot permissions."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage
from telegram import Update

from sector_ai.agent import run_agent
from sector_ai.autoreply import should_respond
from sector_ai.chat_events import (
    MESSAGE_EDIT_FILTER,
    handle_bot_membership,
    handle_message_edit,
    handle_message_reaction,
    handle_poll_answer,
    handle_poll_result,
)
from sector_ai.poll import poll_cmd
from sector_ai.poll_tracking import MAX_TRACKED_POLLS, track_delivered_poll
from sector_ai.sector_context import SectorContext

CHAT = {"id": 1, "type": "supergroup", "title": "Design club"}
USER = {"id": 99, "first_name": "Alice", "username": "alice", "is_bot": False}
BOT = {"id": 42, "first_name": "Sector", "username": "testbot", "is_bot": True}


@pytest.mark.parametrize("cancel_message", (False, True))
async def test_memory_only_reaction_waits_for_queued_message_acceptance(make_context, cancel_message):
    ctx = make_context()
    original = text_update(thread=7)
    ctx.bind_topic(7)
    async with ctx.conversation_lock:
        queued = asyncio.create_task(run_agent(original, ctx, engage=False))
        await asyncio.sleep(0)
        reaction = asyncio.create_task(
            handle_message_reaction(reaction_count_update(message_id=10, reactions=[("👍", 1)]), ctx)
        )
        await asyncio.sleep(0)
        if cancel_message:
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
    if not cancel_message:
        await queued
    await asyncio.wait_for(reaction, 5)
    if cancel_message:
        assert ctx.message_route(10) is None
        assert ctx.chat_message_history == []
    else:
        original, observed = ctx.chat_message_history
        assert original.content == "alice: original"
        assert event_payload(observed)["total_count"] == 1


def text_update(
    text="original",
    *,
    edited=False,
    update_id=501,
    message_id=10,
    thread=0,
    edit_at=1795348900,
    chat=CHAT,
):
    message = {
        "message_id": message_id,
        "date": 1795348800,
        "chat": chat,
        "from": USER,
        "text": text,
    }
    if text and text.startswith("/"):
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    if thread:
        message["message_thread_id"] = thread
        message["is_topic_message"] = True
    if edited:
        message["edit_date"] = edit_at
    return Update.de_json({"update_id": update_id, "edited_message" if edited else "message": message}, None)


def poll_update(*, closed=True, update_id=601, poll_id="our-poll", votes=(3, 2)):
    return Update.de_json(
        {
            "update_id": update_id,
            "poll": {
                "id": poll_id,
                "question": "Which color?",
                "type": "regular",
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
            },
        },
        None,
    )


def poll_answer_update(*, update_id=801, poll_id="our-poll", option_ids=(1,), persistent_ids=("1",), user=USER):
    return Update.de_json(
        {
            "update_id": update_id,
            "poll_answer": {
                "poll_id": poll_id,
                "user": user,
                "option_ids": list(option_ids),
                "option_persistent_ids": list(persistent_ids),
            },
        },
        None,
    )


def reaction_emoji(value):
    return {"type": "emoji", "emoji": value}


def reaction_update(*, update_id=901, message_id=10, user=USER, actor_chat=None, old=(), new=(), date=1795348900):
    payload = {
        "chat": CHAT,
        "message_id": message_id,
        "date": date,
        "old_reaction": list(old),
        "new_reaction": list(new),
    }
    if user is not None:
        payload["user"] = user
    if actor_chat is not None:
        payload["actor_chat"] = actor_chat
    return Update.de_json({"update_id": update_id, "message_reaction": payload}, None)


def reaction_count_update(*, update_id=950, message_id=10, reactions=(), date=1795348900):
    return Update.de_json(
        {
            "update_id": update_id,
            "message_reaction_count": {
                "chat": CHAT,
                "message_id": message_id,
                "date": date,
                "reactions": [
                    {"type": {"type": "emoji", "emoji": emoji}, "total_count": count} for emoji, count in reactions
                ],
            },
        },
        None,
    )


def member(status, **permissions):
    data = {"status": status, "user": BOT}
    if status == "administrator":
        data.update(
            {
                key: False
                for key in (
                    "can_be_edited",
                    "is_anonymous",
                    "can_manage_chat",
                    "can_delete_messages",
                    "can_manage_video_chats",
                    "can_restrict_members",
                    "can_promote_members",
                    "can_change_info",
                    "can_invite_users",
                    "can_post_stories",
                    "can_edit_stories",
                    "can_delete_stories",
                )
            }
        )
    data.update(permissions)
    return data


def membership_update(old, new, *, update_id=701, date=1795348900):
    return Update.de_json(
        {
            "update_id": update_id,
            "my_chat_member": {
                "chat": CHAT,
                "from": USER,
                "date": date,
                "old_chat_member": old,
                "new_chat_member": new,
            },
        },
        None,
    )


def event_payload(message):
    return json.loads(message.content.split(": ", 1)[1])


async def test_edit_replaces_retained_text_and_records_correction_without_a_model_call(make_context):
    context = make_context("must not run")
    original = text_update()
    context.bind_update(original)
    context.save_user_message(original.message)
    edited = text_update("corrected", edited=True)
    assert MESSAGE_EDIT_FILTER.check_update(edited)
    await handle_message_edit(edited, context)
    await handle_message_edit(edited, context)
    assert len(context.chat_message_history) == 2
    assert context.chat_message_history[0].content == "alice: corrected"
    assert "edited_at" in context.chat_message_history[0].additional_kwargs["telegram"]
    event = event_payload(context.chat_message_history[-1])
    assert event["event"] == "message_edited"
    assert event["message_id"] == 10
    assert event["previous_excerpt"] == "alice: original"
    assert event["prior_actions_reexecuted"] is False
    assert context.bot_llm.call_count == 0
    context.application.bot.send_message.assert_not_awaited()


@pytest.mark.parametrize("text", ["/poll a new poll", "/svg a new image", "/html a new page"])
async def test_edit_of_a_command_cannot_execute_tools_even_through_agent_entry(text, make_context):
    context = make_context("must not run")
    await run_agent(text_update(text, edited=True), context, force=True)
    assert context.bot_llm.call_count == 0
    assert len(context.chat_message_history) == 1
    assert event_payload(context.chat_message_history[0])["new_content"] == text


async def test_edit_of_legacy_content_command_is_passive(make_context):
    from sector_ai.emoji import emoji_cmd

    context = make_context("must not run")
    await emoji_cmd(text_update("/emoji hello", edited=True), context)
    assert context.bot_llm.call_count == 0
    assert event_payload(context.chat_message_history[-1])["event"] == "message_edited"


async def test_late_older_edit_does_not_overwrite_newer_text(make_context):
    context = make_context()
    original = text_update()
    context.bind_update(original)
    context.save_user_message(original.message)
    await handle_message_edit(text_update("newest", edited=True, edit_at=1795349000, update_id=503), context)
    await handle_message_edit(text_update("older", edited=True, edit_at=1795348900, update_id=502), context)
    assert context.chat_message_history[0].content == "alice: newest"
    assert len(context.chat_message_history) == 2


async def test_distinct_edits_within_one_second_are_recorded(make_context):
    context = make_context()
    await handle_message_edit(text_update("first", edited=True, update_id=501), context)
    await handle_message_edit(text_update("second", edited=True, update_id=502), context)
    assert len(context.chat_message_history) == 2
    assert event_payload(context.chat_message_history[-1])["new_content"] == "second"


async def test_removing_a_caption_does_not_leave_stale_text(make_context):
    context = make_context()
    original = text_update("old caption")
    context.bind_update(original)
    context.save_user_message(original.message)
    edited = text_update(None, edited=True)
    await handle_message_edit(edited, context)
    assert "old caption" not in context.chat_message_history[0].content
    assert event_payload(context.chat_message_history[-1])["new_excerpt"] == "[non-text message edited]"


async def test_edit_is_scoped_to_original_topic(make_context):
    context = make_context()
    topic = text_update("topic text", thread=22)
    context.bind_update(topic)
    context.save_user_message(topic.message)
    await handle_message_edit(text_update("updated topic", edited=True, thread=22), context)
    assert len(context.chat_message_history) == 2
    other = SectorContext(context.application, chat_id=1)
    assert other.chat_message_history == []


async def test_poll_delivery_registers_origin_and_closed_results_return_to_that_topic(
    make_context,
    make_settings,
    make_update,
):
    context = make_context(
        '{"question":"Which color?","options":["Blue","Green"]}',
        settings=make_settings(context_length=8192),
    )
    update = make_update(text="/poll colors")
    update.message.message_thread_id = 22
    sent = SimpleNamespace(chat_id=1, message_id=200, poll=poll_update(closed=False).poll)
    update.message.reply_poll = AsyncMock(return_value=sent)
    await poll_cmd(update, context)
    origin = context.bot_data["tracked_polls"]["our-poll"]
    assert origin["chat_id"] == 1
    assert origin["thread_id"] == 22
    assert origin["message_id"] == 200
    assert origin["question"] == "Which color?"
    assert origin["options"] == [
        {"text": "Blue", "persistent_id": "0"},
        {"text": "Green", "persistent_id": "1"},
    ]
    calls = context.bot_llm.call_count
    wrong_chat_context = SectorContext(context.application, chat_id=2)
    await handle_poll_result(poll_update(closed=False), wrong_chat_context)
    assert len(context.chat_message_history) == 3
    await handle_poll_result(poll_update(), wrong_chat_context)
    await handle_poll_result(poll_update(update_id=602), wrong_chat_context)
    assert len(context.chat_message_history) == 4
    event = event_payload(context.chat_message_history[-1])
    assert event["event"] == "poll_closed"
    assert event["total_voter_count"] == 5
    assert event["options"] == [{"text": "Blue", "voter_count": 3}, {"text": "Green", "voter_count": 2}]
    assert wrong_chat_context.chat_message_history == []
    assert SectorContext(context.application, chat_id=1).chat_message_history == []
    assert context.bot_llm.call_count == calls


async def test_untracked_polls_are_ignored(make_context):
    context = make_context()
    await handle_poll_result(poll_update(), context)
    assert context.chat_message_history == []
    assert "tracked_polls" not in context.bot_data
    assert context.bot_llm.call_count == 0


async def poll_in_topic(make_context, make_settings, make_update):
    context = make_context(
        '{"question":"Which color?","options":["Blue","Green"]}',
        settings=make_settings(context_length=8192),
    )
    update = make_update(text="/poll colors")
    update.message.message_thread_id = 22
    update.message.reply_poll = AsyncMock(
        return_value=SimpleNamespace(chat_id=1, message_id=200, poll=poll_update(closed=False).poll)
    )
    await poll_cmd(update, context)
    return context


async def test_poll_votes_are_recorded_with_voter_and_option_text(
    make_context,
    make_settings,
    make_update,
):
    context = await poll_in_topic(make_context, make_settings, make_update)
    calls = context.bot_llm.call_count
    await handle_poll_answer(poll_answer_update(), context)
    await handle_poll_answer(poll_answer_update(), context)  # Same update ID.
    await handle_poll_answer(poll_answer_update(update_id=802, poll_id="foreign"), context)
    assert len(context.chat_message_history) == 4
    event = event_payload(context.chat_message_history[-1])
    assert event["event"] == "poll_vote"
    assert event["question"] == "Which color?"
    assert event["voter"]["id"] == 99
    assert event["voter"]["username"] == "alice"
    assert event["options"] == ["Green"]
    assert context.bot_llm.call_count == calls
    assert SectorContext(context.application, chat_id=2).chat_message_history == []


async def test_retracted_poll_vote_records_an_empty_choice(make_context, make_settings, make_update):
    context = await poll_in_topic(make_context, make_settings, make_update)
    await handle_poll_answer(poll_answer_update(update_id=803), context)
    await handle_poll_answer(poll_answer_update(update_id=804, option_ids=(), persistent_ids=()), context)
    event = event_payload(context.chat_message_history[-1])
    assert event["event"] == "poll_vote_retracted"
    assert event["voter"]["id"] == 99
    assert event["options"] == []


async def test_vote_options_prefer_persistent_ids_over_positions(make_context, make_settings, make_update):
    context = await poll_in_topic(make_context, make_settings, make_update)
    await handle_poll_answer(poll_answer_update(update_id=805, option_ids=(1,), persistent_ids=("0",)), context)
    event = event_payload(context.chat_message_history[-1])
    assert event["options"] == ["Blue"]


async def test_untracked_poll_votes_are_ignored(make_context):
    context = make_context()
    await handle_poll_answer(poll_answer_update(), context)
    assert context.chat_message_history == []
    assert context.bot_llm.call_count == 0


async def test_clear_unregisters_only_polls_in_the_current_conversation(make_context):
    context = make_context()
    context.bot_data["tracked_polls"] = {
        "here": {"chat_id": 1, "thread_id": 0, "message_id": 1},
        "other-topic": {"chat_id": 1, "thread_id": 22, "message_id": 2},
        "other-chat": {"chat_id": 2, "thread_id": 0, "message_id": 3},
    }
    context.clear_history()
    assert set(context.bot_data["tracked_polls"]) == {"other-topic", "other-chat"}


def test_poll_registry_is_bounded(make_context, make_update):
    context = make_context()
    update = make_update()
    for index in range(MAX_TRACKED_POLLS + 1):
        sent = SimpleNamespace(chat_id=1, message_id=index, poll=SimpleNamespace(id=str(index)))
        track_delivered_poll(sent, update, context)
    assert len(context.bot_data["tracked_polls"]) == MAX_TRACKED_POLLS
    assert "0" not in context.bot_data["tracked_polls"]


def stored_context(make_context, *, text="hello", message_id=10, thread=0, settings=None):
    context = make_context(settings=settings) if settings is not None else make_context()
    update = text_update(text, message_id=message_id, thread=thread)
    context.bind_update(update)
    context.save_user_message(update.message)
    return context


async def test_reaction_change_is_recorded_as_context_without_a_model_call(make_context):
    context = stored_context(make_context)
    calls = context.bot_llm.call_count

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    assert len(context.chat_message_history) == 2
    event = event_payload(context.chat_message_history[-1])
    assert event["event"] == "message_reaction"
    assert event["change"] == "added"
    assert event["actor"]["id"] == 99
    assert event["actor"]["username"] == "alice"
    assert event["old_reaction"] == []
    assert event["new_reaction"] == [reaction_emoji("👍")]
    assert event["added"] == [reaction_emoji("👍")]
    assert event["removed"] == []
    assert event["target"]["excerpt"] == "alice: hello"
    assert event["target"]["in_recent_history"] is True
    assert context.bot_llm.call_count == calls
    context.application.bot.send_message.assert_not_awaited()


async def test_reaction_removal_and_switch_record_what_changed(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(
        reaction_update(update_id=902, old=[reaction_emoji("👍")], new=[]),
        context,
    )
    removed = event_payload(context.chat_message_history[-1])
    assert removed["change"] == "removed"
    assert removed["new_reaction"] == []
    assert removed["removed"] == [reaction_emoji("👍")]

    await handle_message_reaction(
        reaction_update(update_id=903, old=[reaction_emoji("👍")], new=[reaction_emoji("❤")]),
        context,
    )
    changed = event_payload(context.chat_message_history[-1])
    assert changed["change"] == "changed"
    assert changed["added"] == [reaction_emoji("❤")]
    assert changed["removed"] == [reaction_emoji("👍")]


async def test_reactions_are_deduplicated_by_update_id(make_context):
    context = stored_context(make_context)
    update = reaction_update(new=[reaction_emoji("👍")])

    await handle_message_reaction(update, context)
    await handle_message_reaction(update, context)

    assert len(context.chat_message_history) == 2


async def test_a_reaction_no_op_is_not_recorded(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(
        reaction_update(old=[reaction_emoji("👍")], new=[reaction_emoji("👍")]),
        context,
    )

    assert len(context.chat_message_history) == 1


async def test_reordered_reaction_sets_are_still_a_no_op(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(
        reaction_update(
            old=[reaction_emoji("👍"), reaction_emoji("❤")],
            new=[reaction_emoji("❤"), reaction_emoji("👍")],
        ),
        context,
    )

    assert len(context.chat_message_history) == 1


async def test_reaction_to_an_unseen_message_is_dropped(make_context):
    context = make_context()

    await handle_message_reaction(reaction_update(message_id=999, new=[reaction_emoji("👍")]), context)

    assert context.chat_message_history == []


async def test_reaction_routes_to_the_topic_that_saw_the_message(make_context):
    context = make_context()
    update = text_update("topic text", thread=22, message_id=10)
    context.bind_update(update)
    context.save_user_message(update.message)

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    root = SectorContext(context.application, chat_id=1)
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    assert root.chat_message_history == []
    assert len(topic.chat_message_history) == 2
    assert event_payload(topic.chat_message_history[-1])["target"]["excerpt"] == "alice: topic text"


async def test_the_same_message_id_in_two_chats_routes_to_the_updating_chat(make_context):
    first = make_context(chat_id=1)
    first_update = text_update("chat one", message_id=10)
    first.bind_update(first_update)
    first.save_user_message(first_update.message)
    second = make_context(chat_id=2)
    second_update = text_update(
        "chat two",
        message_id=10,
        chat={"id": 2, "type": "supergroup", "title": "Other"},
    )
    second.bind_update(second_update)
    second.save_user_message(second_update.message)

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), first)

    assert len(first.chat_message_history) == 2
    assert len(second.chat_message_history) == 1


async def test_reaction_to_an_album_sibling_reaches_the_album_entry(make_context):
    context = make_context()
    first = text_update("first", message_id=10).message
    second = text_update("second", message_id=11).message
    context.bind_update(text_update("first", message_id=10))
    context.save_user_message(first, album=[first, second])

    await handle_message_reaction(reaction_update(message_id=11, new=[reaction_emoji("👍")]), context)

    event = event_payload(context.chat_message_history[-1])
    assert event["target"]["in_recent_history"] is True
    assert event["target"]["album_message_id"] == 10
    # The album's entry holds every caption.
    assert event["target"]["excerpt"] == "alice: first\nsecond"


async def test_reaction_to_a_bot_message_uses_the_sent_route(make_context):
    context = make_context()
    context.remember_sent(SimpleNamespace(message_id=500, chat_id=1))

    await handle_message_reaction(reaction_update(message_id=500, new=[reaction_emoji("👍")]), context)

    event = event_payload(context.chat_message_history[-1])
    assert event["target"]["message_id"] == 500
    assert event["target"]["in_recent_history"] is False
    assert event["target"]["own_message"] is True


async def test_reaction_to_a_retained_assistant_message_names_it(make_context):
    context = make_context()
    sent = SimpleNamespace(message_id=500)
    context.save_assistant_message("hello there", sent)
    context.remember_sent(sent)

    await handle_message_reaction(reaction_update(message_id=500, new=[reaction_emoji("👍")]), context)

    event = event_payload(context.chat_message_history[-1])
    assert event["target"]["in_recent_history"] is True
    assert event["target"]["own_message"] is True
    assert "hello there" in event["target"]["excerpt"]


async def test_a_bot_message_route_stays_in_its_topic(make_context):
    context = make_context()
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    topic.remember_sent(SimpleNamespace(message_id=500, chat_id=1))

    await handle_message_reaction(reaction_update(message_id=500, new=[reaction_emoji("👍")]), context)

    root = SectorContext(context.application, chat_id=1)
    routed = SectorContext(context.application, chat_id=1)
    routed.bind_topic(22)
    assert root.chat_message_history == []
    assert len(routed.chat_message_history) == 1
    assert event_payload(routed.chat_message_history[-1])["target"]["message_id"] == 500


async def test_anonymous_reaction_uses_the_actor_chat(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(
        reaction_update(
            user=None,
            actor_chat={"id": 55, "type": "channel", "title": "News"},
            new=[reaction_emoji("👍")],
        ),
        context,
    )

    event = event_payload(context.chat_message_history[-1])
    assert event["anonymous"] is True
    assert event["actor"]["id"] == 55
    assert event["actor"]["display_name"] == "News"


async def test_custom_and_paid_reactions_are_named(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(
        reaction_update(
            new=[
                reaction_emoji("👍"),
                {"type": "custom_emoji", "custom_emoji_id": "5368324170671202286"},
                {"type": "paid"},
            ]
        ),
        context,
    )

    event = event_payload(context.chat_message_history[-1])
    assert event["new_reaction"] == [
        reaction_emoji("👍"),
        {"type": "custom_emoji", "custom_emoji_id": "5368324170671202286"},
        {"type": "paid"},
    ]


async def test_anonymous_counts_are_ignored_when_disabled(make_context, make_settings):
    context = stored_context(make_context, settings=make_settings(observe_reaction_counts=False))

    await handle_message_reaction(reaction_count_update(reactions=[("👍", 3)]), context)

    assert len(context.chat_message_history) == 1


async def test_anonymous_counts_replace_the_previous_snapshot(make_context):
    context = stored_context(make_context)
    calls = context.bot_llm.call_count

    await handle_message_reaction(reaction_count_update(reactions=[("👍", 3)]), context)
    assert len(context.chat_message_history) == 2
    first = event_payload(context.chat_message_history[-1])
    assert first["event"] == "message_reaction_counts"
    assert first["total_count"] == 3
    assert first["reactions"] == [{"type": "emoji", "emoji": "👍", "count": 3}]
    assert context.bot_llm.call_count == calls
    context.application.bot.send_message.assert_not_awaited()

    await handle_message_reaction(reaction_count_update(update_id=951, reactions=[("👍", 3)]), context)
    assert len(context.chat_message_history) == 2

    await handle_message_reaction(reaction_count_update(update_id=952, reactions=[("👍", 4), ("❤", 1)]), context)
    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["total_count"] == 5
    assert latest["reactions"] == [
        {"type": "emoji", "emoji": "👍", "count": 4},
        {"type": "emoji", "emoji": "❤", "count": 1},
    ]


async def test_counts_route_to_the_topic_that_saw_the_message(make_context):
    context = make_context()
    update = text_update("topic text", thread=22, message_id=10)
    context.bind_update(update)
    context.save_user_message(update.message)

    await handle_message_reaction(reaction_count_update(reactions=[("👍", 3)]), context)

    root = SectorContext(context.application, chat_id=1)
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    assert root.chat_message_history == []
    assert len(topic.chat_message_history) == 2
    assert event_payload(topic.chat_message_history[-1])["total_count"] == 3


async def test_anonymous_counts_can_fall_to_zero(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(reaction_count_update(reactions=[("👍", 3)]), context)
    await handle_message_reaction(reaction_count_update(update_id=953, reactions=[]), context)

    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["reactions"] == []
    assert latest["total_count"] == 0


async def test_an_identical_count_snapshot_restores_a_trimmed_totals_event(make_context):
    context = stored_context(make_context)
    await handle_message_reaction(reaction_count_update(reactions=[("👍", 3)]), context)
    context.chat_message_history = [
        item for item in context.chat_message_history if not item.additional_kwargs.get("reaction_key")
    ]

    await handle_message_reaction(reaction_count_update(update_id=960, reactions=[("👍", 3)]), context)

    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["total_count"] == 3


async def test_an_older_count_snapshot_does_not_replace_a_newer_one(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(reaction_count_update(update_id=970, date=2000, reactions=[("👍", 5)]), context)
    await handle_message_reaction(reaction_count_update(update_id=969, date=1000, reactions=[("👍", 2)]), context)

    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["total_count"] == 5


async def test_a_newer_identical_count_snapshot_advances_the_watermark(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(reaction_count_update(update_id=20, date=1000, reactions=[("👍", 3)]), context)
    await handle_message_reaction(reaction_count_update(update_id=30, date=1100, reactions=[("👍", 3)]), context)
    await handle_message_reaction(reaction_count_update(update_id=25, date=1050, reactions=[("👍", 2)]), context)

    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["total_count"] == 3


async def test_count_ordering_survives_state_eviction(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(reaction_count_update(update_id=40, date=2000, reactions=[("👍", 5)]), context)
    context.conversation_data["reaction_count_state"].clear()
    await handle_message_reaction(reaction_count_update(update_id=39, date=1000, reactions=[("👍", 2)]), context)

    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["total_count"] == 5

    await handle_message_reaction(reaction_count_update(update_id=41, date=2100, reactions=[("👍", 5)]), context)
    assert len(context.chat_message_history) == 2


async def test_a_suppressed_identical_snapshot_keeps_its_watermark_on_the_event(make_context):
    context = stored_context(make_context)

    await handle_message_reaction(reaction_count_update(update_id=50, date=500, reactions=[("👍", 5)]), context)
    await handle_message_reaction(reaction_count_update(update_id=60, date=1000, reactions=[("👍", 5)]), context)
    context.conversation_data["reaction_count_state"].clear()
    await handle_message_reaction(reaction_count_update(update_id=55, date=700, reactions=[("👍", 3)]), context)

    assert len(context.chat_message_history) == 2
    latest = event_payload(context.chat_message_history[-1])
    assert latest["total_count"] == 5


async def test_a_changed_count_snapshot_moves_to_the_current_end(make_context):
    context = stored_context(make_context)
    await handle_message_reaction(reaction_count_update(reactions=[("👍", 1)]), context)
    context.chat_message_history.append(HumanMessage(content="alice: later"))

    await handle_message_reaction(reaction_count_update(update_id=980, reactions=[("👍", 2)]), context)

    assert len(context.chat_message_history) == 3
    assert context.chat_message_history[-1].additional_kwargs.get("reaction_key") == "counts:10"


async def test_clear_forgets_routes_so_old_reactions_cannot_repopulate(make_context):
    context = make_context()
    update = text_update("topic text", thread=22, message_id=10)
    context.bind_update(update)
    context.save_user_message(update.message)
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    topic.clear_history()

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    assert topic.chat_message_history == []


async def test_clear_does_not_route_old_sent_messages(make_context):
    context = make_context()
    context.remember_sent(SimpleNamespace(message_id=500, chat_id=1))
    context.clear_history()

    await handle_message_reaction(reaction_update(message_id=500, new=[reaction_emoji("👍")]), context)

    assert context.chat_message_history == []


async def test_a_clear_that_wins_the_lock_before_recording_drops_the_reaction(make_context, monkeypatch):
    context = stored_context(make_context)
    lock_property = SectorContext.conversation_lock
    cleared = False

    def lock_after_clear(self):
        nonlocal cleared
        if not cleared:
            cleared = True
            context.clear_history()
        return lock_property.fget(self)

    monkeypatch.setattr(SectorContext, "conversation_lock", property(lock_after_clear))

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    assert context.chat_message_history == []


async def test_a_textless_edit_after_clear_does_not_restore_a_route(make_context):
    context = stored_context(make_context)
    context.clear_history()

    context.bind_update(text_update(None, edited=True, message_id=10))

    assert context.message_route(10) is None
    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)
    assert context.chat_message_history == []


async def test_a_cleared_root_does_not_drop_topic_reactions(make_context):
    context = make_context()
    update = text_update("topic text", thread=22, message_id=10)
    context.bind_update(update)
    context.save_user_message(update.message)
    root = SectorContext(context.application, chat_id=1)
    root.clear_history()

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    assert root.chat_message_history == []
    assert len(topic.chat_message_history) == 2


async def test_a_cleared_topic_does_not_drop_root_reactions(make_context):
    context = make_context()
    update = text_update("root text", message_id=10)
    context.bind_update(update)
    context.save_user_message(update.message)
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    topic.clear_history()

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    root = SectorContext(context.application, chat_id=1)
    assert len(root.chat_message_history) == 2
    assert topic.chat_message_history == []


async def test_trimming_while_waiting_does_not_drop_an_accepted_reaction(make_context, monkeypatch):
    context = stored_context(make_context)
    original = SectorContext.message_route
    trimmed = False

    def route_then_trim(self, message_id):
        nonlocal trimmed
        found = original(self, message_id)
        if not trimmed:
            trimmed = True
            context.chat_data["message_routes"].clear()
            context.chat_message_history.clear()
        return found

    monkeypatch.setattr(SectorContext, "message_route", route_then_trim)

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    assert len(context.chat_message_history) == 1
    event = event_payload(context.chat_message_history[-1])
    assert event["target"]["in_recent_history"] is False


def test_clear_removes_only_the_current_conversations_routes(make_context):
    context = make_context()
    root = SectorContext(context.application, chat_id=1)
    root.remember_message_route(10)
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    topic.remember_message_route(11)

    topic.clear_history()

    assert root.message_route(10) == 0
    assert topic.message_route(11) is None


async def test_reaction_routes_from_history_after_route_eviction(make_context):
    from sector_ai.sector_context import MAX_MESSAGE_ROUTES

    context = make_context()
    update = text_update("topic text", thread=22, message_id=10)
    context.bind_update(update)
    context.save_user_message(update.message)
    for message_id in range(MAX_MESSAGE_ROUTES + 1):
        context.remember_message_route(100000 + message_id)

    assert 10 not in context.chat_data["message_routes"]

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    root = SectorContext(context.application, chat_id=1)
    topic = SectorContext(context.application, chat_id=1)
    topic.bind_topic(22)
    assert root.chat_message_history == []
    assert len(topic.chat_message_history) == 2


async def test_album_route_recovers_from_history_after_eviction(make_context):
    context = make_context()
    first = text_update("first", message_id=10).message
    second = text_update("second", message_id=11).message
    context.bind_update(text_update("first", message_id=10))
    context.save_user_message(first, album=[first, second])
    context.chat_data["message_routes"].clear()

    await handle_message_reaction(reaction_update(message_id=11, new=[reaction_emoji("👍")]), context)

    event = event_payload(context.chat_message_history[-1])
    assert event["target"]["album_message_id"] == 10


def test_message_routes_are_bounded(make_context):
    from sector_ai.sector_context import MAX_MESSAGE_ROUTES

    context = make_context()
    for message_id in range(MAX_MESSAGE_ROUTES + 10):
        context.remember_message_route(message_id)

    assert len(context.chat_data["message_routes"]) == MAX_MESSAGE_ROUTES
    assert context.message_route(0) is None


def test_message_route_refreshes_eviction_order(make_context):
    context = make_context()
    context.remember_message_route(1)
    context.remember_message_route(2)

    assert context.message_route(1) == 0
    assert list(context.chat_data["message_routes"]) == [2, 1]


def test_routes_are_not_recorded_when_reactions_are_off(make_context, make_settings):
    context = make_context(settings=make_settings(observe_reactions=False, observe_reaction_counts=False))
    context.remember_message_route(1)

    assert "message_routes" not in context.chat_data


def test_unknown_reaction_types_are_named_generically():
    from sector_ai.chat_events import _reaction_records

    assert _reaction_records([SimpleNamespace(type="mystery")]) == [{"type": "mystery"}]
    assert _reaction_records([SimpleNamespace(type="m" * 100)]) == [{"type": "m" * 32}]


def test_reactions_without_a_type_are_ignored():
    from sector_ai.chat_events import _reaction_records

    assert _reaction_records([SimpleNamespace(type=None)]) == []


def test_bad_reaction_count_entries_are_ignored():
    from sector_ai.chat_events import _reaction_count_records

    emoji = SimpleNamespace(type="emoji", emoji="👍")
    assert (
        _reaction_count_records(
            [
                SimpleNamespace(type=emoji, total_count=-1),
                SimpleNamespace(type=emoji, total_count=None),
            ]
        )
        == []
    )
    assert _reaction_count_records([SimpleNamespace(type=SimpleNamespace(type="mystery"), total_count=2)]) == [
        {"type": "mystery", "count": 2}
    ]


def test_reactions_without_a_usable_actor_are_ignored():
    from sector_ai.chat_events import _direct_reaction_event

    assert (
        _direct_reaction_event(
            SimpleNamespace(user=None, actor_chat=None, old_reaction=(), new_reaction=()),
            10,
        )
        is None
    )
    assert (
        _direct_reaction_event(
            SimpleNamespace(user=SimpleNamespace(), actor_chat=None, old_reaction=(), new_reaction=()),
            10,
        )
        is None
    )


def test_oversized_reaction_lists_are_bounded():
    from sector_ai.chat_events import MAX_REACTIONS_IN_EVENT, _direct_reaction_event

    reaction = SimpleNamespace(
        user=SimpleNamespace(id=99, username="alice", full_name="Alice", is_bot=False),
        actor_chat=None,
        old_reaction=(),
        new_reaction=[SimpleNamespace(type="emoji", emoji=str(index)) for index in range(MAX_REACTIONS_IN_EVENT + 1)],
    )

    event = _direct_reaction_event(reaction, 10)

    assert event["message_id"] == 10
    assert len(event["new_reaction"]) == MAX_REACTIONS_IN_EVENT
    assert event["omitted_reactions"] == 1
    assert event["added"] == event["new_reaction"]
    assert event["removed"] == []


async def test_reaction_target_does_not_borrow_another_message(make_context):
    context = stored_context(make_context)
    context.remember_message_route(11)

    await handle_message_reaction(reaction_update(message_id=11, new=[reaction_emoji("👍")]), context)

    event = event_payload(context.chat_message_history[-1])
    assert event["target"]["message_id"] == 11
    assert event["target"]["in_recent_history"] is False
    assert "excerpt" not in event["target"]


async def test_oversized_count_snapshots_are_bounded(make_context):
    from sector_ai.chat_events import MAX_REACTIONS_IN_EVENT

    context = stored_context(make_context)
    reactions = [(str(index), index + 1) for index in range(MAX_REACTIONS_IN_EVENT + 1)]

    await handle_message_reaction(reaction_count_update(reactions=reactions), context)

    event = event_payload(context.chat_message_history[-1])
    assert len(event["reactions"]) == MAX_REACTIONS_IN_EVENT
    assert event["omitted_reactions"] == 1
    assert event["total_count"] == sum(count for _, count in reactions)
    assert event["other_count"] == reactions[-1][1]


def test_count_totals_explain_unlisted_reactions(make_context):
    from sector_ai.chat_events import _record_reaction_counts

    context = make_context()
    counts = SimpleNamespace(reactions=[SimpleNamespace(type=SimpleNamespace(type="emoji", emoji=None), total_count=2)])

    assert _record_reaction_counts(context, counts, 10, "2026-01-01T00:00:00Z", "test", 1)

    event = event_payload(context.chat_message_history[-1])
    assert event["reactions"] == []
    assert event["total_count"] == 2
    assert event["other_count"] == 2


def test_reaction_count_states_are_bounded(make_context):
    from sector_ai.chat_events import MAX_REACTION_COUNT_STATES, _record_reaction_counts

    context = make_context()
    counts = SimpleNamespace(reactions=[])
    for message_id in range(MAX_REACTION_COUNT_STATES + 1):
        assert _record_reaction_counts(context, counts, message_id, "2026-01-01T00:00:00Z", "test", message_id)

    assert len(context.conversation_data["reaction_count_state"]) == MAX_REACTION_COUNT_STATES


async def test_reaction_handler_ignores_other_updates(make_context):
    await handle_message_reaction(
        SimpleNamespace(message_reaction=None, message_reaction_count=None),
        make_context(),
    )


async def test_reaction_without_a_chat_is_ignored(make_context):
    update = SimpleNamespace(
        message_reaction=SimpleNamespace(message_id=10, date=None, user=USER, old_reaction=(), new_reaction=()),
        message_reaction_count=None,
        effective_chat=None,
    )

    await handle_message_reaction(update, make_context())


async def test_direct_reactions_can_be_disabled(make_context, make_settings):
    context = stored_context(make_context, settings=make_settings(observe_reactions=False))

    await handle_message_reaction(reaction_update(new=[reaction_emoji("👍")]), context)

    assert len(context.chat_message_history) == 1


async def test_reaction_without_a_message_id_is_ignored(make_context):
    update = SimpleNamespace(
        message_reaction=SimpleNamespace(message_id=None, date=None, user=USER, old_reaction=(), new_reaction=()),
        message_reaction_count=None,
        effective_chat=SimpleNamespace(id=1),
    )

    await handle_message_reaction(update, make_context())


async def test_bot_permission_changes_are_chat_wide_observations_not_authorization(make_context, make_update):
    context = make_context()
    policy = context.settings.model_dump()
    update = membership_update(member("member"), member("administrator", can_pin_messages=True))
    await handle_bot_membership(update, context)
    await handle_bot_membership(update, context)
    assert len(context.chat_message_history) == 1
    event = event_payload(context.chat_message_history[-1])
    assert event["event"] == "bot_membership_changed"
    assert event["new_status"] == "administrator"
    assert event["permissions_changed"]["can_pin_messages"] == {"old": None, "new": True}
    other = SectorContext(context.application, chat_id=1)
    other.bind_topic(22)
    metadata = other.context_metadata_message().content
    assert '"status":"administrator"' in metadata
    assert '"can_pin_messages":true' in metadata
    prompt = other.get_templated_messages().format_messages(USERNAME="bot", MAX_LEN=4096)
    assert any("bot_membership_changed" in item.content for item in prompt)
    assert context.settings.model_dump() == policy
    assert context.bot_llm.call_count == 0


async def test_permission_change_with_same_status_is_recorded_and_stale_state_ignored(make_context):
    context = make_context()
    await handle_bot_membership(
        membership_update(
            member("administrator", can_pin_messages=False),
            member("administrator", can_pin_messages=True),
            date=1795349000,
        ),
        context,
    )
    await handle_bot_membership(
        membership_update(
            member("administrator", can_pin_messages=True),
            member("member"),
            date=1795348900,
            update_id=702,
        ),
        context,
    )
    assert context.chat_data["bot_membership"]["status"] == "administrator"
    assert context.chat_data["bot_membership"]["permissions"]["can_pin_messages"] is True
    assert len(context.chat_message_history) == 1


async def test_restriction_expiry_change_is_recorded_without_a_status_change(make_context):
    context = make_context()
    await handle_bot_membership(
        membership_update(
            member("kicked", until_date=1795349000),
            member("kicked", until_date=1795359000),
        ),
        context,
    )
    event = event_payload(context.chat_message_history[-1])
    assert event["old_status"] == event["new_status"] == "kicked"
    assert event["restriction_until_changed"]["old"] != event["restriction_until_changed"]["new"]
    assert context.chat_data["bot_membership"]["until_date"].endswith("Z")


async def test_updates_about_other_users_are_not_bot_membership(make_context):
    context = make_context()
    wrong = member("administrator")
    wrong["user"] = {**BOT, "id": 777}
    await handle_bot_membership(membership_update(member("member"), wrong), context)
    assert context.chat_message_history == []
    assert "bot_membership" not in context.chat_data


async def test_topic_clear_hides_previous_shared_events_but_keeps_current_permissions(make_context):
    context = make_context()
    await handle_bot_membership(membership_update(member("member"), member("administrator")), context)
    other = SectorContext(context.application, chat_id=1)
    other.bind_topic(22)
    assert other.shared_chat_events()
    other.clear_history()
    assert other.shared_chat_events() == []
    assert "administrator" in other.context_metadata_message().content
    assert len(context.chat_message_history) == 1


async def test_engagement_in_another_topic_sees_bot_permission_event(make_context, make_settings, make_update):
    context = make_context('{"result": true}', settings=make_settings(context_length=8192))
    await handle_bot_membership(membership_update(member("administrator"), member("member")), context)
    other = SectorContext(context.application, chat_id=1)
    update = make_update(text="Why can't you pin messages anymore?")
    update.message.message_thread_id = 22
    assert await should_respond(update, other) is True
    prompt = "\n".join(item.content for item in context.bot_llm.received[0])
    assert "bot_membership_changed" in prompt
    assert '"status":"member"' in prompt


def location_edit(update_id):
    message = {
        "message_id": 30,
        "date": 1795348800,
        "edit_date": 1795348800 + update_id,
        "chat": CHAT,
        "from": USER,
        "location": {"latitude": 1.0, "longitude": 2.0, "live_period": 3600},
    }
    return Update.de_json({"update_id": update_id, "edited_message": message}, None)


def test_live_location_updates_never_reach_the_edit_handler():
    from sector_ai.chat_events import MESSAGE_EDIT_FILTER

    assert not MESSAGE_EDIT_FILTER.check_update(location_edit(900))
    assert MESSAGE_EDIT_FILTER.check_update(text_update("changed", edited=True))


async def test_textless_edits_of_unstored_messages_add_nothing(make_context):
    context = make_context()
    for update_id in range(900, 950):
        assert await handle_message_edit(location_edit(update_id), context) is False

    assert list(context.chat_message_history) == []


async def test_a_caption_removal_still_applies_after_the_id_is_evicted(make_context):
    context = make_context()
    original = text_update("old caption")
    context.bind_update(original)
    context.save_user_message(original.message)
    context.conversation_data["ingested_messages"] = []  # older than the cap

    assert await handle_message_edit(text_update(None, edited=True), context) is True
    assert "old caption" not in context.chat_message_history[0].content


def test_poll_voter_reads_the_legacy_voter_payload():
    from sector_ai.chat_events import poll_voter

    answer = SimpleNamespace(
        user=None,
        api_kwargs={"voter": {"id": 7, "username": "bob", "first_name": "Bob", "is_bot": False}},
        voter_chat=None,
    )

    assert poll_voter(answer) == {"id": 7, "username": "bob", "display_name": "Bob", "is_bot": False}


def test_poll_voter_reads_an_anonymous_voter_chat():
    from sector_ai.chat_events import poll_voter

    answer = SimpleNamespace(
        user=None, api_kwargs=None, voter_chat=SimpleNamespace(id=9, username="chan", title="The Channel")
    )

    assert poll_voter(answer) == {"id": 9, "username": "chan", "display_name": "The Channel"}


def test_poll_voter_without_any_voter_is_empty():
    from sector_ai.chat_events import poll_voter

    assert poll_voter(SimpleNamespace(user=None, api_kwargs=None, voter_chat=None)) == {}


async def test_a_poll_answer_update_without_an_answer_is_ignored(make_context):
    from sector_ai.chat_events import handle_poll_answer

    update = SimpleNamespace(poll_answer=None)

    await handle_poll_answer(update, make_context())


def test_poll_snapshots_skip_blank_options():
    from sector_ai.poll_tracking import poll_option_snapshot

    poll = SimpleNamespace(options=[SimpleNamespace(text="", voter_count=1), SimpleNamespace(text="ok", voter_count=2)])

    assert poll_option_snapshot(poll) == [{"text": "ok"}]


def test_an_edit_without_a_message_id_changes_nothing(make_context):
    from sector_ai.chat_events import edit_changes_message

    update = SimpleNamespace(effective_message=SimpleNamespace(message_id=None), update_id=900)

    assert edit_changes_message(update, make_context()) is False
