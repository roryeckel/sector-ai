"""Updates interrupted or interleaved around a restart, through the real handlers."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.util import await_only

import sector_ai.storage.erase as erase_module
from sector_ai.__main__ import handle_message
from sector_ai.admin import compact_cmd
from sector_ai.agent import run_agent
from sector_ai.characterize import characterize_cmd
from sector_ai.chat_events import handle_message_reaction
from sector_ai.interactions import encode_callback, handle_interaction_callback, interaction_registry
from sector_ai.sector_context import MAX_MESSAGE_ROUTES, SectorContext
from sector_ai.storage.hooks import bind_update, load_topic, persist
from sector_ai.storage.migrate import engine_for, upgrade
from sector_ai.storage.store import ChatStore
from tests.test_additional_events import event_payload, reaction_count_update, text_update
from tests.test_interactions import callback_message, callback_update, state_for
from tests.test_persistence import boot, database_url

# Shared fixtures, injected by name: both backends through ``database_url``.
FIXTURES = (boot, database_url)
WAITING_FOR_OWNERS = "select count(*) from pg_locks where relation = 'sector_owners'::regclass and not granted"


def handler(ctx):
    """A fresh per-update context, as python-telegram-bot builds one for each handler call."""
    return SectorContext(ctx.application, chat_id=1)


def presses(history):
    return [event_payload(m) for m in history if m.name == "telegram_event" and "button_pressed" in m.content]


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
