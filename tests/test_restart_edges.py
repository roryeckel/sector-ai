"""Updates interrupted or interleaved around a restart, through the real handlers."""

import asyncio
import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from langchain_core.messages import AIMessage
from sqlalchemy import event
from sqlalchemy.util import await_only
from telegram import Update
from telegram.error import Forbidden, RetryAfter
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    PollHandler,
    filters,
)
from telegram.request import HTTPXRequest

import sector_ai.agent as agent_module
import sector_ai.sector_context as sector_context_module
import sector_ai.storage.erase as erase_module
from sector_ai.__main__ import PollingApplication, error_handler, handle_message, help_cmd, polling_stopped
from sector_ai.admin import clear_cmd, compact_cmd
from sector_ai.agent import run_agent
from sector_ai.characterize import characterize_cmd
from sector_ai.chat_events import (
    handle_chat_event,
    handle_edited_message,
    handle_message_reaction,
    handle_poll_answer,
    handle_poll_result,
)
from sector_ai.chat_metadata import utc_timestamp
from sector_ai.errors import StoreStopped
from sector_ai.images import handle_photo
from sector_ai.interactions import encode_callback, handle_interaction_callback, interaction_registry
from sector_ai.sector_context import LABEL_FIELDS, MAX_MESSAGE_ROUTES, SectorContext
from sector_ai.storage.hooks import bind_update, load_topic, persist
from sector_ai.storage.migrate import engine_for, upgrade
from sector_ai.storage.store import ChatStore
from tests.conftest import TEST_TOKEN
from tests.test_additional_events import (
    CHAT,
    USER,
    event_payload,
    poll_answer_update,
    poll_update,
    reaction_count_update,
    text_update,
)
from tests.test_agent import POLL, agent_context, tool_call
from tests.test_interactions import callback_message, callback_update, state_for
from tests.test_persistence import boot, database_url, topic_photo

# Shared fixtures, injected by name: both backends through ``database_url``.
FIXTURES = (agent_context, boot, database_url, topic_photo)
WAITING_FOR_OWNERS = "select count(*) from pg_locks where relation = 'sector_owners'::regclass and not granted"


def handler(ctx):
    """A fresh per-update context, as python-telegram-bot builds one for each handler call."""
    return SectorContext(ctx.application, chat_id=1)


def presses(history):
    return [event_payload(m) for m in history if m.name == "telegram_event" and "button_pressed" in m.content]


async def until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 5)


def registered(ctx, message_id):
    """A message handler registers its pending route right before it queues on the topic's lock."""
    return message_id in ctx.chat_data.get("pending_message_routes", {})


@pytest.mark.parametrize("route", ["recent", "evicted"])
async def test_question_right_after_a_cold_reaction_sees_it(boot, make_update, route):
    """A reaction's root load, route lookup and routed load hold one place in the chat's load order."""
    first = await boot()
    await run_agent(text_update("Proposal", thread=7), first, engage=False)
    if route == "evicted":
        # Newer routes push message 10 out of the chat body, so the reaction
        # finds its topic through the addresses table.
        other = handler(first)
        await load_topic(other, 8)
        other.bind_topic(8)
        for message_id in range(100, 100 + MAX_MESSAGE_ROUTES):
            other.remember_message_route(message_id)
        await persist(other)
    cold = await boot("Three so far.")
    cold.settings.agent_tools_enabled = False
    reaction = reaction_count_update(message_id=10, reactions=[("👍", 3)])
    question = make_update(text="@testbot How many reactions so far?", message_id=11, thread_id=7)
    question.update_id = 951
    # Both are the first updates after the restart, the reaction first.
    await asyncio.gather(handle_message_reaction(reaction, handler(cold)), handle_message(question, handler(cold)))
    assert question.message.shown() == ["Three so far."]
    assert any("message_reaction_counts" in str(m.content) for m in cold.bot_llm.received[-1])


async def test_question_after_a_reaction_to_a_queued_message_sees_it(boot, make_update):
    """A reaction to a message still queued on its topic's lock queues right behind it, ahead of a later question."""
    first = await boot()
    await run_agent(text_update("Earlier", thread=7, message_id=5, update_id=50), first, engage=False)
    cold = await boot("Three so far.")
    cold.settings.agent_tools_enabled = False
    busy = handler(cold)
    await bind_update(busy, text_update("Busy", thread=7, message_id=6, update_id=60))
    proposal = text_update("Proposal", thread=7, message_id=10, update_id=100)
    reaction = reaction_count_update(message_id=10, reactions=[("👍", 3)])
    question = make_update(text="@testbot How many reactions so far?", message_id=11, thread_id=7)
    question.update_id = 951
    async with busy.conversation_lock:  # Another answer in topic 7 is running.
        tasks = [
            asyncio.create_task(run_agent(proposal, handler(cold), engage=False)),
            asyncio.create_task(handle_message_reaction(reaction, handler(cold))),
            asyncio.create_task(handle_message(question, handler(cold))),
        ]
        await until(lambda: registered(cold, 11))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert question.message.shown() == ["Three so far."]
    assert any("message_reaction_counts" in str(m.content) for m in cold.bot_llm.received[-1])


@pytest.mark.parametrize("outcome", ["stored", "cleared"])
async def test_reaction_to_a_collecting_album_is_recorded_only_with_its_photo(boot, topic_photo, make_update, outcome):
    """The reaction gets the lock before the album's flush queues there: it steps aside until the photo is kept or retired."""
    ctx = await boot()
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = True
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first, second = topic_photo(25, 101, "a", album="g"), topic_photo(26, 102, "b", album="g")
    await bind_update(ctx, first)
    ctx.chat_autoreply_mode = False
    await handle_photo(first, handler(ctx))
    await handle_photo(second, handler(ctx))
    waiting = asyncio.Event()

    class Watched(asyncio.Event):
        async def wait(self):
            waiting.set()
            return await super().wait()

    ctx.chat_data["pending_message_routes"][25].ready = Watched()
    reaction = reaction_count_update(message_id=25, reactions=[("👍", 2)])
    reacting = asyncio.create_task(handle_message_reaction(reaction, handler(ctx)))
    await asyncio.wait_for(waiting.wait(), 5)
    clearing = None
    if outcome == "cleared":
        # Sent after the reaction, it runs after it, in arrival order: the
        # album ingests nothing before its line, so the reaction finds its
        # photo given up and records nothing.
        clearing = asyncio.create_task(clear_cmd(make_update(text="/clear", message_id=27, thread_id=7), handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    await held.pop()
    await asyncio.wait_for(reacting, 5)
    if clearing is not None:
        await asyncio.wait_for(clearing, 5)
    fresh = await boot()
    await load_topic(fresh, 7)
    fresh.bind_topic(7)
    if outcome == "stored":
        album, observed = fresh.chat_message_history
        assert album.additional_kwargs["album_message_ids"] == [25, 26]
        assert event_payload(observed)["total_count"] == 2
    else:
        assert not fresh.chat_message_history
        assert not fresh.is_processed(reaction)


async def test_reaction_to_a_running_command_precedes_a_later_question(boot, make_update, monkeypatch):
    """The command records its message's route when it starts, as any accepted update does."""
    first = await boot("I read the question.")
    first.settings.admin_user_ids = [99]
    first.settings.agent_tools_enabled = False
    command = make_update(text="/compact", message_id=23, thread_id=7)
    command.update_id = 601
    question = make_update(text="@testbot How many reactions?", message_id=24, thread_id=7)
    question.update_id = 604
    entered, resume = asyncio.Event(), asyncio.Event()

    async def counting(self):
        entered.set()
        await resume.wait()
        return 500

    monkeypatch.setattr(SectorContext, "count_context_tokens", counting)
    await load_topic(first, 0)
    running = asyncio.create_task(compact_cmd(command, handler(first)))
    await asyncio.wait_for(entered.wait(), 5)
    reaction = reaction_count_update(update_id=603, message_id=23, reactions=[("👍", 3)])
    reacting = asyncio.create_task(handle_message_reaction(reaction, handler(first)))
    asking = asyncio.create_task(handle_message(question, handler(first)))
    await until(lambda: registered(first, 24))
    resume.set()
    await asyncio.wait_for(asyncio.gather(running, reacting, asking), 10)
    assert question.message.shown() == ["I read the question."]
    assert any("message_reaction_counts" in str(m.content) for m in first.bot_llm.received[-1])


@pytest.mark.parametrize("name", ["compact", "characterize"])
async def test_rename_while_a_command_runs_is_kept(boot, make_update, monkeypatch, name):
    """A command observes its update when it starts, not after its model or token-count calls."""
    first = await boot()
    first.settings.admin_user_ids = [99]
    text = "/compact" if name == "compact" else "/characterize be brief"
    # Sent before the rename below, as a command still running when it happens is.
    command = make_update(text=text, message_id=23, thread_id=7, date=datetime.fromtimestamp(1795348900, UTC))
    command.update_id = 601
    command.effective_chat.title = "Old title"
    command.effective_chat.type = "supergroup"
    entered, resume = asyncio.Event(), asyncio.Event()

    async def paused(*args, **kwargs):
        entered.set()
        await resume.wait()
        return 500 if name == "compact" else AIMessage(content="Be brief.")

    if name == "compact":
        monkeypatch.setattr(SectorContext, "count_context_tokens", paused)
    else:
        monkeypatch.setattr(SectorContext, "bind_cache", lambda *args, **kwargs: SimpleNamespace(ainvoke=paused))
    running = asyncio.create_task((compact_cmd if name == "compact" else characterize_cmd)(command, handler(first)))
    await asyncio.wait_for(entered.wait(), 5)
    await handle_chat_event(rename(), handler(first))
    resume.set()
    await running
    assert await saved_title(boot) == "New title"


def rename(title="New title", **chat):
    return Update.de_json(
        {
            "update_id": 602,
            "message": {
                "message_id": 24,
                "from": USER,
                "chat": {**CHAT, "title": title, **chat},
                "date": 1795348910,
                "new_chat_title": title,
            },
        },
        None,
    )


async def saved_title(boot):
    fresh = await boot()
    await load_topic(fresh, 0)
    return fresh.chat_data["chat_metadata"]["title"]


@pytest.mark.parametrize("name", ["compact", "characterize"])
@pytest.mark.parametrize("scenario", ["queued", "redelivered"])
async def test_command_sent_before_a_rename_cannot_restore_the_old_title(
    boot, make_update, monkeypatch, name, scenario
):
    """Labels are ordered by the update that saw them, whenever the command runs."""
    first = await boot()
    first.settings.admin_user_ids = [99]
    monkeypatch.setattr(SectorContext, "count_context_tokens", AsyncMock(return_value=100))
    # Neither run takes effect, so a redelivery runs again: nothing to compact, no prompt.
    sent = datetime.fromtimestamp(1795348900, UTC)
    command = make_update(text=f"/{name}", message_id=23, thread_id=7, date=sent)
    command.update_id = 601
    command.effective_chat.title = "Old title"
    command.effective_chat.type = "supergroup"
    run = compact_cmd if name == "compact" else characterize_cmd
    if scenario == "queued":
        await load_topic(first, 7)
        first.bind_topic(7)
        async with first.conversation_lock:
            running = asyncio.create_task(run(command, handler(first)))
            await until(lambda: registered(first, 23))
            await handle_chat_event(rename(), handler(first))
        await running
    else:
        await run(command, handler(first))
        await handle_chat_event(rename(), handler(first))
        second = await boot()
        await run(command, handler(second))
        assert not second.is_processed(command)
    assert await saved_title(boot) == "New title"


async def test_message_sent_before_a_rename_cannot_restore_the_old_title(boot):
    first = await boot()
    await run_agent(text_update("Earlier", thread=7, message_id=5, update_id=500), first, engage=False)
    first.bind_topic(7)
    old_label = {**CHAT, "title": "Old title"}
    queued = text_update("Sent before the rename", thread=7, message_id=11, update_id=601, chat=old_label)
    async with first.conversation_lock:  # Another answer in topic 7 is running.
        storing = asyncio.create_task(run_agent(queued, handler(first), engage=False))
        await until(lambda: registered(first, 11))
        await handle_chat_event(rename(), handler(first))
    await storing
    assert await saved_title(boot) == "New title"
    # A newer update still records the labels it saw.
    second = await boot()
    later = Update.de_json(
        {
            "update_id": 603,
            "message": {
                "message_id": 25,
                "from": USER,
                "chat": {**CHAT, "title": "Newest title"},
                "date": 1795348920,
                "text": "after",
            },
        },
        None,
    )
    await run_agent(later, second, engage=False)
    assert await saved_title(boot) == "Newest title"


def handled_at(monkeypatch, timestamp):
    """Pin the clock that stamps what the bot records; Telegram's own times are in the updates."""
    monkeypatch.setattr(sector_context_module, "utc_now", lambda: utc_timestamp(datetime.fromtimestamp(timestamp, UTC)))


async def test_tap_never_sets_chat_labels(boot, recording_message, monkeypatch):
    """A tap has no event time of its own; when it is handled says nothing about when the chat looked like that."""
    handled_at(monkeypatch, 1795348940)  # Backlogged: handled after the rename below was sent (…910).
    first = await boot("More detail.")
    await run_agent(text_update(chat={**CHAT, "username": "oldname"}, thread=7), first, engage=False)  # Sent at …800.
    state = interaction_registry(first).add(state_for(thread_id=7, created_at=time.time()))
    await persist(first)
    message = callback_message(recording_message, thread_id=7)
    message.chat = SimpleNamespace(**{**CHAT, "title": "Title at the tap", "username": "newname"})
    tap = callback_update(message, encode_callback(state.token, 0))
    tap.update_id = 601
    await handle_interaction_callback(tap, handler(first))
    tap.callback_query.answer.assert_awaited_once()
    # Update 602, sent at …910; the chat still has its username.
    await handle_chat_event(rename("Renamed", username="oldname"), handler(first))
    fresh = await boot()
    await load_topic(fresh, 0)
    labels = fresh.chat_data["chat_metadata"]
    assert (labels["title"], labels["username"]) == ("Renamed", "oldname")
    # The next update with its own time refreshes them.
    later = Update.de_json(
        {
            "update_id": 603,
            "message": {
                "message_id": 25,
                "from": USER,
                "chat": {**CHAT, "title": "Renamed", "username": "newname"},
                "date": 1795348920,
                "text": "after",
            },
        },
        None,
    )
    await run_agent(later, fresh, engage=False)
    await load_topic(fresh, 0)
    assert fresh.chat_data["chat_metadata"]["username"] == "newname"


@pytest.mark.parametrize("kind", ["answer", "closed"])
async def test_poll_update_cannot_hide_a_rename_waiting_behind_an_answer(boot, monkeypatch, kind):
    """A poll answer or result carries no chat and no time of its own, so it never moves the labels' order."""
    handled_at(monkeypatch, 1795348940)
    first = await boot()
    await run_agent(text_update(chat={**CHAT, "title": "Old title"}, thread=7), first, engage=False)
    first.bot_data["tracked_polls"]["our-poll"] = {
        "chat_id": 1,
        "thread_id": 7,
        "message_id": 55,
        "question": "Color?",
        "options": [{"text": "Blue"}, {"text": "Green"}],
    }
    await persist(first)
    busy = handler(first)
    await load_topic(busy, 0)
    busy.bind_topic(0)
    async with busy.conversation_lock:  # An answer in the general topic is running.
        renaming = asyncio.create_task(handle_chat_event(rename(), handler(first)))  # 602, sent at …910.
        await until(lambda: registered(first, 24))
        if kind == "answer":
            await handle_poll_answer(poll_answer_update(update_id=603), handler(first))
        else:
            await handle_poll_result(poll_update(update_id=603), handler(first))
    await renaming
    assert await saved_title(boot) == "New title"


def dated(update_id, title, *, username=None, thread=0, kind="message", edit_date=None):
    """A real update with Telegram's full Chat, sent at …800 plus its update ID."""
    chat = {**CHAT, "title": title, "type": "channel" if "channel" in kind else "supergroup"}
    if username:
        chat["username"] = username
    message = {"message_id": update_id, "chat": chat, "from": USER, "text": "hi", "date": 1795348800 + update_id}
    if thread:
        message.update(message_thread_id=thread, is_topic_message=True)
    if edit_date is not None:
        message["edit_date"] = edit_date
    return Update.de_json({"update_id": update_id, kind: message}, None)


async def restarted(boot):
    """A new process (it takes over the database) and the chat labels it loaded."""
    fresh = await boot()
    await load_topic(fresh, 0)
    return fresh, fresh.chat_data["chat_metadata"]


async def saved_labels(boot):
    return (await restarted(boot))[1]


async def test_each_label_is_ordered_on_its_own(boot, make_update):
    """An update carrying only some labels cannot hold back another field from an update handled after it."""
    first = await boot()
    await run_agent(dated(10, "A", username="first_handle"), first, engage=False)
    # Sent at …830, but its object carries no username: not one of Telegram's full Chats.
    partial = make_update(text="hi", message_id=30, date=datetime.fromtimestamp(1795348830, UTC))
    partial.update_id = 30
    partial.effective_chat = SimpleNamespace(id=1, type="supergroup", title="C")
    await load_topic(first, 7)
    first.bind_topic(7)
    async with first.conversation_lock:  # Update 20 (…820) waits in topic 7 while 30 is handled.
        waiting = asyncio.create_task(
            run_agent(dated(20, "B", username="second_handle", thread=7), handler(first), engage=False)
        )
        await until(lambda: registered(first, 20))
        await run_agent(partial, handler(first), engage=False)
    await waiting
    labels = await saved_labels(boot)
    assert (labels["title"], labels["username"]) == ("C", "second_handle")


async def test_a_dropped_username_is_cleared_in_order(boot, make_update):
    """Telegram's full Chat without a username means the chat has none now; an older one cannot bring it back."""
    first = await boot()
    await run_agent(dated(10, "Club", username="old_handle"), first, engage=False)
    await load_topic(first, 7)
    first.bind_topic(7)
    async with first.conversation_lock:  # Update 15 (…815, still with the username) waits in topic 7.
        waiting = asyncio.create_task(
            run_agent(dated(15, "Club", username="old_handle", thread=7), handler(first), engage=False)
        )
        await until(lambda: registered(first, 15))
        await run_agent(dated(20, "Club"), handler(first), engage=False)  # …820, the username dropped.
    await waiting
    assert "username" not in await saved_labels(boot)
    # An object that is not this chat's full Chat says nothing about the username.
    second = await boot()
    await run_agent(dated(30, "Club", username="new_handle"), second, engage=False)
    partial = make_update(text="hi", message_id=40, date=datetime.fromtimestamp(1795348840, UTC))
    partial.update_id = 40
    partial.effective_chat = SimpleNamespace(id=1, type="supergroup", title="Club")
    await run_agent(partial, second, engage=False)
    assert (await saved_labels(boot))["username"] == "new_handle"


@pytest.mark.parametrize("kind", ["edited_message", "edited_channel_post"])
async def test_edit_without_its_own_edit_date_sets_no_labels(boot, kind):
    """Without ``edit_date`` an edit has only the original send time, not the time it saw the chat."""
    first = await boot()
    await run_agent(dated(10, "Last dated", kind=kind.removeprefix("edited_")), first, engage=False)
    edit = dated(20, "Undated edit", kind=kind)
    assert edit.effective_message.edit_date is None
    await handle_edited_message(edit, first)
    second, labels = await restarted(boot)
    assert labels["title"] == "Last dated"
    await handle_edited_message(dated(21, "Dated edit", kind=kind, edit_date=1795348900), second)
    assert (await saved_labels(boot))["title"] == "Dated edit"


async def test_a_single_chat_label_marker_from_before_orders_every_field(boot):
    """A chat body stored with one marker for all labels seeds each field's own marker."""
    first = await boot()
    await run_agent(dated(10, "Club", username="old_handle"), first, engage=False)
    first.chat_data["chat_labels_seen"] = {"at": "2026-11-22T12:01:40Z", "sequence": 100}  # …900, as first stored.
    await persist(first)
    second = await boot()
    await run_agent(dated(50, "Older", username="older_handle"), second, engage=False)  # …850: before it.
    third, labels = await restarted(boot)
    assert (labels["title"], labels["username"]) == ("Club", "old_handle")
    # The old marker was migrated, not just honoured: each field now carries its own copy.
    seed = {"at": "2026-11-22T12:01:40Z", "sequence": 100}
    assert third.chat_data["chat_labels_seen"] == {field: seed for field in LABEL_FIELDS}
    await run_agent(dated(150, "Newer", username="newer_handle"), third, engage=False)  # …950: after it.
    labels = await saved_labels(boot)
    assert (labels["title"], labels["username"]) == ("Newer", "newer_handle")


@pytest.mark.parametrize("name", ["compact", "characterize"])
async def test_failed_command_whose_reply_is_rejected_runs_when_redelivered(boot, make_update, monkeypatch, name):
    """Only a command's effect marks it processed; a failure or refusal leaves it retryable."""
    first = await boot()  # The characterizer answers with an empty prompt.
    first.settings.admin_user_ids = [99]
    command = make_update(
        text="/compact" if name == "compact" else "/characterize be brief", message_id=35, thread_id=7
    )
    command.update_id = 606
    with monkeypatch.context() as patch:
        if name == "compact":
            patch.setattr(SectorContext, "count_context_tokens", AsyncMock(return_value=500))
            patch.setattr(SectorContext, "compact", AsyncMock(side_effect=TimeoutError("summarizer timed out")))
        patch.setattr(command.message, "reply_text", AsyncMock(side_effect=RetryAfter(1)))
        with pytest.raises(RetryAfter):
            await (compact_cmd if name == "compact" else characterize_cmd)(command, first)
    # A later save of the topic would commit a processed key left in memory.
    await run_agent(text_update("checkpoint", thread=7, message_id=36, update_id=607), first, engage=False)
    if name == "compact":
        monkeypatch.setattr(SectorContext, "count_context_tokens", AsyncMock(return_value=300))
        second = await boot("Older lines.")
        await compact_cmd(command, second)
        assert command.message.shown() == ["Not enough history to compact yet."]
    else:
        second = await boot("Be brief.")
        await characterize_cmd(command, second)
        assert second.chat_system_prompt == "Be brief."


async def test_cancelled_characterize_runs_when_redelivered_after_a_restart(boot, make_update, monkeypatch):
    first = await boot()
    first.settings.admin_user_ids = [99]
    await run_agent(text_update(thread=7), first, engage=False)
    command = make_update(text="/characterize answer in French", message_id=25, thread_id=7)
    command.update_id = 201
    entered = asyncio.Event()

    async def waiting_model(messages):
        entered.set()
        await asyncio.Future()

    with monkeypatch.context() as patch:
        patch.setattr(SectorContext, "bind_cache", lambda *args, **kwargs: SimpleNamespace(ainvoke=waiting_model))
        running = asyncio.create_task(characterize_cmd(command, handler(first)))
        await asyncio.wait_for(entered.wait(), 5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    # Any later save of the topic would commit a processed key left in memory.
    await run_agent(text_update("checkpoint", thread=7, message_id=26, update_id=202), first, engage=False)
    second = await boot("Answer in French.")
    await characterize_cmd(command, second)
    assert second.chat_system_prompt == "Answer in French."
    third = await boot()
    await characterize_cmd(command, third)
    assert third.bot_llm.call_count == 0
    assert command.message.shown() == ["Update the system prompt to generated characterization:\nAnswer in French."]


async def test_cancelled_compact_runs_when_redelivered_after_a_restart(boot, make_update, monkeypatch):
    first = await boot()
    first.settings.admin_user_ids = [99]
    first.settings.compaction_keep_messages = 2
    for index in range(4):
        update = text_update(f"line {index}", thread=7, message_id=10 + index, update_id=100 + index)
        await run_agent(update, first, engage=False)
    command = make_update(text="/compact", message_id=25, thread_id=7)
    command.update_id = 201
    entered = asyncio.Event()

    async def waiting_count(self):
        entered.set()
        await asyncio.Future()

    with monkeypatch.context() as patch:
        patch.setattr(SectorContext, "count_context_tokens", waiting_count)
        running = asyncio.create_task(compact_cmd(command, handler(first)))
        await asyncio.wait_for(entered.wait(), 5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    await run_agent(text_update("checkpoint", thread=7, message_id=26, update_id=202), first, engage=False)
    monkeypatch.setattr(SectorContext, "count_context_tokens", AsyncMock(return_value=300))
    second = await boot("Lines 0 to 2 were read.")
    await compact_cmd(command, second)
    assert second.context_summary == "Lines 0 to 2 were read."
    third = await boot()
    await compact_cmd(command, third)
    assert third.bot_llm.call_count == 0
    assert len(command.message.shown()) == 1


async def test_click_waiting_behind_an_answer_runs_once_when_redelivered_after_a_restart(boot, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(state_for(thread_id=7, created_at=time.time()))
    await persist(first)
    message = callback_message(recording_message, thread_id=7)
    click = callback_update(message, encode_callback(state.token, 0))
    click.update_id = 301
    removed = asyncio.Event()

    async def remove(**kwargs):
        removed.set()

    message.edit_reply_markup = remove
    second = await boot()
    await bind_update(second, click)
    async with second.conversation_lock:  # Another answer is running in the topic.
        clicking = asyncio.create_task(handle_interaction_callback(click, handler(second)))
        await asyncio.wait_for(removed.wait(), 5)
        double_tap = callback_update(message, encode_callback(state.token, 0))
        double_tap.update_id = 302
        await handle_interaction_callback(double_tap, handler(second))
        clicking.cancel()  # The bot stops before the follow-up runs.
        with pytest.raises(asyncio.CancelledError):
            await clicking
    click.callback_query.answer.assert_awaited_once()
    double_tap.callback_query.answer.assert_awaited_once_with()
    assert second.bot_llm.call_count == 0

    third = await boot("Here is more detail.")
    await handle_interaction_callback(click, third)
    assert interaction_registry(third).get(state.token).used
    fourth = await boot()
    await handle_interaction_callback(click, fourth)
    assert fourth.bot_llm.call_count == 0
    await load_topic(fourth, 7)
    fourth.bind_topic(7)
    assert [press["label"] for press in presses(fourth.chat_message_history)] == ["Tell me more"]
    assert interaction_registry(fourth).get(state.token).used


async def test_process_taken_over_cannot_acknowledge_a_click(boot, recording_message):
    """A fenced process fails its first write before answering the click or removing the keyboard."""
    old = await boot()
    await bind_update(old, text_update(thread=7))
    state = interaction_registry(old).add(state_for(thread_id=7, created_at=time.time()))
    await persist(old)
    current = await boot("Here is more detail.")  # A newer process takes over.
    message = callback_message(recording_message, thread_id=7)
    message.edit_reply_markup = AsyncMock()
    click = callback_update(message, encode_callback(state.token, 0))
    click.update_id = 301
    with pytest.raises(RuntimeError, match="another process"):
        await handle_interaction_callback(click, handler(old))
    click.callback_query.answer.assert_not_awaited()
    message.edit_reply_markup.assert_not_awaited()
    # The current owner's button still works.
    await handle_interaction_callback(click, handler(current))
    message.edit_reply_markup.assert_awaited_once()
    assert interaction_registry(current).get(state.token).used
    current.bind_topic(7)
    assert [press["label"] for press in presses(current.chat_message_history)] == ["Tell me more"]


@pytest.mark.parametrize("case", ["double tap", "unknown button"])
async def test_process_taken_over_answers_no_tap(boot, recording_message, case):
    """The first tap after a takeover fails its own fence write before any answer.

    A double tap finds the first click in flight; an unknown button was created
    by the newer process. Either would otherwise be answered from memory.
    """
    old = await boot()
    await bind_update(old, text_update(thread=7))
    state = interaction_registry(old).add(state_for(thread_id=7, created_at=time.time()))
    await persist(old)
    message = callback_message(recording_message, thread_id=7)
    removed = asyncio.Event()

    async def remove(**kwargs):
        removed.set()

    message.edit_reply_markup = remove
    first = callback_update(message, encode_callback(state.token, 0))
    first.update_id = 301
    tap = callback_update(message, encode_callback(state.token if case == "double tap" else "NewerButton1", 0))
    tap.update_id = 302
    busy = handler(old)
    busy.bind_topic(7)
    async with busy.conversation_lock:  # The first click waits behind another answer, claimed in flight.
        clicking = asyncio.create_task(handle_interaction_callback(first, handler(old)))
        await asyncio.wait_for(removed.wait(), 5)
        current = await boot()  # A newer process takes over.
        assert not old.bot_data["chat_store"].failed  # This tap is the first to find out.
        with pytest.raises(StoreStopped, match="another process"):
            await handle_interaction_callback(tap, handler(old))
    await asyncio.wait_for(clicking, 5)  # Its follow-up fails at the stopped store, already answered.
    first.callback_query.answer.assert_awaited_once()
    tap.callback_query.answer.assert_not_awaited()
    assert not interaction_registry(current).get(state.token).used


@pytest.fixture
def telegram_calls(monkeypatch):
    """Telegram's Bot API answered locally; lists every method the process calls."""
    calls = []

    async def api(self, url, *args, **kwargs):
        method = url.rsplit("/", 1)[1]
        calls.append(method)
        if method == "getMe":
            result = {
                "id": 42,
                "is_bot": True,
                "first_name": "Bot",
                "username": "testbot",
                "can_read_all_group_messages": True,
            }
        elif method.startswith("send"):
            result = {"message_id": 900, "date": 1795349000, "chat": CHAT}
        else:
            result = True
        return 200, json.dumps({"ok": True, "result": result}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", api)
    return calls


async def test_polling_shutdown_yields_to_finished_handler_callbacks(telegram_calls, monkeypatch):
    """An open poll's handler returns before its done callbacks get their first chance to run."""
    application = Application.builder().application_class(PollingApplication).token(TEST_TOKEN).build()
    application.add_handler(PollHandler(handle_poll_result, block=False))
    await application.initialize()
    await application.start()
    gather = asyncio.gather
    seen = set()

    def bounded(*tasks, **kwargs):
        # wait_for cannot stop an event loop spinning on synchronously completed gathers.
        if tasks and all(task.done() for task in tasks):
            assert not seen.intersection(tasks), "Shutdown is waiting on the same finished task repeatedly"
            seen.update(tasks)
        return gather(*tasks, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "gather", bounded)
            await application.update_queue.put(poll_update(closed=False))
            await application.stop()
        assert not application.bot_data["update_tasks"]
    finally:
        if application.running:
            await asyncio.sleep(0)
            await application.stop()
        await application.shutdown()


@pytest.mark.parametrize("media", [False, True])
async def test_failed_help_reply_preserves_clean_stop_but_lost_media_does_not(
    media, telegram_calls, monkeypatch, make_settings
):
    application = (
        Application.builder()
        .application_class(PollingApplication)
        .token(TEST_TOKEN)
        .context_types(ContextTypes(context=SectorContext))
        .build()
    )
    await application.initialize()
    application.bot_data["settings"] = make_settings()
    failed = AsyncMock(side_effect=Forbidden("unavailable"))
    errors = AsyncMock()
    application.add_error_handler(errors)
    msg = {"message_id": 8, "date": int(time.time()), "chat": CHAT, "from": USER}
    if media:
        application.add_handler(MessageHandler(filters.PHOTO, failed, block=False))
        msg["photo"] = [{"file_id": "new", "file_unique_id": "new", "height": 5, "width": 5}]
    else:
        application.add_handler(CommandHandler("help", help_cmd, block=False))
        monkeypatch.setattr(type(application.bot), "send_message", failed)
        msg.update(text="/help", entities=[{"type": "bot_command", "offset": 0, "length": 5}])
    try:
        await application.start()
        await application.process_update(Update.de_json({"update_id": 8, "message": msg}, application.bot))
        await application.stop()
        failed.assert_awaited_once()
        errors.assert_awaited_once()
        store = application.bot_data["chat_store"] = AsyncMock()
        await polling_stopped(application)
        assert store.mark_polling_stopped.await_count == (0 if media else 1)
    finally:
        if application.running:
            await application.stop()
        await application.shutdown()


@pytest.mark.parametrize("failed_after_save", [False, True])
async def test_polling_shutdown_waits_for_album_flush_created_after_hydration(
    database_url, make_settings, fake_model, telegram_calls, monkeypatch, failed_after_save
):
    """Late handlers can create album tasks after PTB has stopped tracking new work."""
    await upgrade(database_url)
    settings = make_settings(
        context_length=8192,
        default_model_vision=False,
        album_wait=0.05,
        image_generation_provider="openai",
        image_generation_base_url="https://example.invalid",
        image_generation_model="painter",
        image_edit_openai_enabled=True,
    )
    application = (
        Application.builder()
        .application_class(PollingApplication)
        .token(TEST_TOKEN)
        .context_types(ContextTypes(context=SectorContext))
        .build()
    )
    await application.initialize()
    store = ChatStore(database_url, uuid4().int % (1 << 60))
    application.bot_data.update(settings=settings, llm=fake_model("unused"), model_name="fake-model")
    await store.start(application.bot_data, can_read_all_group_messages=True)
    application.bot_data["chat_store"] = store
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo, block=False))
    errors = AsyncMock()
    application.add_error_handler(errors)
    if failed_after_save:
        application.bot_data.pop("llm")
        monkeypatch.setattr(SectorContext, "load_model", Mock(side_effect=RuntimeError("invalid chat endpoint")))
    admitted, release = asyncio.Event(), asyncio.Event()
    load = store.load

    async def gate(*args, **kwargs):
        admitted.set()
        await release.wait()
        await load(*args, **kwargs)

    ctx = SectorContext(application, chat_id=1)
    await load_topic(ctx, 0)
    ctx.chat_autoreply_mode = False
    await persist(ctx)
    monkeypatch.setattr(store, "load", gate)
    try:
        await application.start()
        for mid in (11, 12):
            msg = {
                "message_id": mid,
                "date": int(time.time()),
                "chat": CHAT,
                "from": USER,
                "media_group_id": "album",
                "photo": [{"file_id": str(mid), "file_unique_id": str(mid), "height": 10, "width": 10}],
            }
            await application.update_queue.put(Update.de_json({"update_id": mid, "message": msg}, application.bot))
        await asyncio.wait_for(admitted.wait(), 5)
        shutdown = asyncio.create_task(application.stop())
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(shutdown, 5)
        await polling_stopped(application)
        assert ctx.conversation_data.get("latest_media_id") == 12
        assert ctx.has_ingested_album_member(11) and ctx.has_ingested_album_member(12)
        assert errors.await_count == int(failed_after_save)
        assert not application.bot_data.get("incomplete_media_updates")
        assert not application.bot_data.get("pending_albums")
    finally:
        release.set()
        if application.running:
            await application.stop()
        await application.shutdown()
        await store.engine.dispose()


@pytest.mark.parametrize("case", ["tap", "message", "store stops mid-turn"])
async def test_stopped_store_says_nothing_through_dispatch_and_the_error_handler(
    database_url, make_settings, fake_model, telegram_calls, monkeypatch, case
):
    """Through python-telegram-bot's own dispatch: a fenced process answers, replies and apologizes for nothing."""
    await upgrade(database_url)
    bot_id = uuid4().int % (1 << 60)
    settings = make_settings(context_length=8192, debounce_max_restarts=0, agent_tools_enabled=False)
    application = Application.builder().token(TEST_TOKEN).context_types(ContextTypes(context=SectorContext)).build()
    await application.initialize()
    stores = [ChatStore(database_url, bot_id)]
    application.bot_data.update(settings=settings, llm=fake_model("An answer."), model_name="fake-model")
    await stores[0].start(application.bot_data)
    application.bot_data["chat_store"] = stores[0]
    application.add_handler(CallbackQueryHandler(handle_interaction_callback, pattern=r"^sector:"))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error_handler)

    async def take_over():
        stores.append(ChatStore(database_url, bot_id))
        await stores[-1].start({"settings": settings})

    topic = {"chat": CHAT, "date": 1795348890, "message_thread_id": 7, "is_topic_message": True}
    try:
        if case == "tap":
            await take_over()
            data = encode_callback("NewerButton1", 0)  # A button only the newer process knows.
            payload = {
                "id": "1",
                "from": USER,
                "chat_instance": "1",
                "data": data,
                "message": {"message_id": 50, **topic},
            }
            update = Update.de_json({"update_id": 304, "callback_query": payload}, application.bot)
        else:
            if case == "message":
                await take_over()
            else:
                compact = SectorContext.maybe_compact

                async def taken_over_first(self, *args, **kwargs):
                    if len(stores) == 1:
                        await take_over()
                    return await compact(self, *args, **kwargs)

                monkeypatch.setattr(SectorContext, "maybe_compact", taken_over_first)
            # Addressed to the bot and recent: older messages are not answered.
            mention = [{"type": "mention", "offset": 0, "length": 8}]
            text = {"message_id": 60, "from": USER, "text": "@testbot hello", "entities": mention, **topic}
            text["date"] = int(time.time())
            update = Update.de_json({"update_id": 305, "message": text}, application.bot)
        await application.process_update(update)
        assert stores[0].failed
        # Typing may start before the process learns it lost the database; nothing is said.
        assert [method for method in telegram_calls if method not in {"getMe", "sendChatAction"}] == []
    finally:
        await application.shutdown()
        for store in stores:
            await store.engine.dispose()


async def test_store_stopped_at_a_tool_start_ends_the_turn(agent_context, make_update, monkeypatch):
    """The write before a tool runs fails: the turn neither runs the tool nor asks the model again."""
    context = agent_context(tool_call("create_poll"), AIMessage(content=json.dumps(POLL)), AIMessage(content=""))
    write = agent_module.persist
    stopped = False

    async def stops_at_tool_start(ctx, **kwargs):
        nonlocal stopped
        if stopped or ctx.conversation_data.get("active_tool_call_id"):
            stopped = True
            raise StoreStopped("Chat database write refused: another process now owns it.")
        return await write(ctx, **kwargs)

    monkeypatch.setattr(agent_module, "persist", stops_at_tool_start)
    update = make_update(text="/chat ask us to choose a color")
    with pytest.raises(StoreStopped):
        await run_agent(update, context, force=True)
    assert len(context.bot_llm.received) == 1
    assert update.message.calls_to("reply_poll") == []
    assert update.message.shown() == []
    # The failed write is not turned into a tool result for the model to read.
    assert [message.type for message in context.chat_message_history if message.type == "tool"] == []


async def test_erase_fences_a_bot_that_starts_for_the_first_time_during_it(
    database_url, make_context, make_settings, monkeypatch
):
    """A first claim that commits after the erase's fence must not keep writing against rows it then deletes."""
    if not database_url.startswith("postgresql"):
        pytest.skip("SQLite admits one writer at a time, so a first claim cannot commit inside an erase")
    await upgrade(database_url)
    bot_id = uuid4().int % (1 << 60)
    settings = make_settings(context_length=8192, debounce_max_restarts=0)
    stores = []
    fenced, resume = asyncio.Event(), asyncio.Event()

    def pausing_engine(url):
        engine = engine_for(url)

        @event.listens_for(engine.sync_engine, "after_cursor_execute")
        def pause_after_fence(conn, cursor, statement, *args):
            if statement.lstrip().upper().startswith("UPDATE SECTOR_OWNERS"):
                fenced.set()
                await_only(resume.wait())

        return engine

    async def start():
        ctx = make_context(settings=settings)
        store = ChatStore(database_url, bot_id)
        stores.append(store)
        await store.start(ctx.bot_data)
        ctx.bot_data["chat_store"] = store
        return ctx

    async def start_and_write():
        ctx = await start()
        await run_agent(text_update("before the erase ends", thread=7), ctx, engage=False)
        return ctx

    async def claim_waits_or_finishes(task):
        engine = engine_for(database_url)
        try:
            while not task.done():
                async with engine.connect() as conn:
                    if await conn.scalar(sa.text(WAITING_FOR_OWNERS)):
                        return
                await asyncio.sleep(0.02)
        finally:
            await engine.dispose()

    monkeypatch.setattr(erase_module, "engine_for", pausing_engine)
    try:
        erasing = asyncio.create_task(erase_module.erase_chat(database_url, 1, bot_id))
        await asyncio.wait_for(fenced.wait(), 5)  # Fenced, nothing deleted yet.
        starting = asyncio.create_task(start_and_write())
        await asyncio.wait_for(claim_waits_or_finishes(starting), 10)
        waited = not starting.done()
        resume.set()
        await erasing
        ctx = await starting
        await run_agent(text_update("after it", thread=7, message_id=11, update_id=502), ctx, engage=False)
        fresh = await start()
        await load_topic(fresh, 7)
        fresh.bind_topic(7)
        # What the bot saved after the erase is what the database holds.
        assert [m.content for m in fresh.chat_message_history] == [m.content for m in ctx.chat_message_history]
        assert waited
    finally:
        resume.set()
        for store in stores:
            await store.engine.dispose()
