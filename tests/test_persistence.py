"""Restart contracts. Each boot uses a separate application, registry, SQL engine and cache."""

import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, call
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from telegram.error import BadRequest

from sector_ai.admin import clear_cmd, compact_cmd, system_prompt_cmd
from sector_ai.agent import run_agent
from sector_ai.artifacts import ARTIFACT_SOURCE, ArtifactSource, reply_artifact
from sector_ai.autoreply import autoreply_cmd
from sector_ai.characterize import characterize_cmd
from sector_ai.chat_events import (
    handle_edited_message,
    handle_message_reaction,
    handle_poll_answer,
    handle_poll_result,
    record_poll_closed,
)
from sector_ai.coding import code_cmd, html_cmd, svg_cmd
from sector_ai.images import handle_photo, load_photos
from sector_ai.interactions import (
    DELETE_PARTIAL_TEXT,
    EXPIRED_TEXT,
    InteractionAction,
    encode_callback,
    handle_interaction_callback,
    interaction_registry,
)
from sector_ai.poll import stop_poll_cmd
from sector_ai.poll_tracking import find_open_poll
from sector_ai.sector_context import SectorContext
from sector_ai.storage.codec import encode_message, unpack
from sector_ai.storage.hooks import bind_update, load_topic, persist
from sector_ai.storage.migrate import upgrade
from sector_ai.storage.store import ChatStore
from tests.test_additional_events import (
    event_payload,
    poll_answer_update,
    poll_update,
    reaction_count_update,
    text_update,
)
from tests.test_agent import SVG
from tests.test_interactions import ToolModel, callback_message, callback_update, state_for


@pytest.fixture(params=["sqlite", "postgresql"] if os.getenv("SECTOR_TEST_POSTGRES_URL") else ["sqlite"])
async def boot(request, tmp_path, make_context, make_settings):
    url = (
        os.environ["SECTOR_TEST_POSTGRES_URL"] if request.param == "postgresql" else f"sqlite:///{tmp_path / 'chat.db'}"
    )
    await upgrade(url)
    bot_id = uuid4().int % (1 << 60)
    settings = make_settings(context_length=8192, debounce_max_restarts=0, interaction_cooldown_sec=0)
    stores = []

    async def restart(*responses, **kwargs):
        if stores:
            await stores[-1].engine.dispose()
        ctx = make_context(*responses, settings=settings, **kwargs)
        store = ChatStore(url, bot_id)
        stores.append(store)
        await store.start(ctx.bot_data)
        ctx.bot_data["chat_store"] = store
        return ctx

    yield restart
    for store in stores:
        await store.engine.dispose()


@pytest.fixture
def topic_photo(make_update, make_photo):
    def make(message_id, update_id, file_id, caption=None, *, album=None, edited=False):
        update = make_update(
            text=None,
            caption=caption,
            photos=[make_photo(file_unique_id=file_id, data=file_id.encode())],
            message_id=message_id,
            thread_id=7,
        )
        update.update_id = update_id
        update.message.media_group_id = album
        if edited:
            update.edited_message = update.message
            update.message = None
        return update

    return make


@pytest.mark.parametrize("restarts", [0, 2])
async def test_clear_discards_earlier_album_even_on_redelivery(boot, make_update, topic_photo, restarts):
    first = await boot()
    first.settings.debounce_max_restarts = restarts
    first.settings.album_wait = 0
    held = []
    first.application.create_task = lambda coro, **kw: held.append(coro)
    original = topic_photo(25, 101, "A", "old caption", album="collecting")
    await handle_photo(original, first)
    edit = topic_photo(25, 102, "A", "corrected caption", album="collecting", edited=True)
    await handle_edited_message(edit, SectorContext(first.application, chat_id=1))
    await clear_cmd(make_update(text="/clear", message_id=27, thread_id=7), SectorContext(first.application, chat_id=1))
    await asyncio.wait_for(held.pop(), 5)
    fresh = await boot()
    await handle_photo(original, fresh)
    await handle_edited_message(edit, fresh)
    assert not fresh.bot_data.get("pending_albums")
    assert not fresh.chat_message_history
    assert fresh.message_route(25) is None


async def test_queued_clear_keeps_later_message_and_its_reaction(boot, make_update):
    ctx = await boot()
    original = text_update(thread=7, message_id=25, update_id=26)
    await load_topic(ctx, 0)
    await bind_update(ctx, original)
    reaction = reaction_count_update(message_id=25, reactions=[("👍", 1)])
    async with ctx.conversation_lock:
        clearing = asyncio.create_task(clear_cmd(make_update(text="/clear", message_id=24, thread_id=7), ctx))
        storing = asyncio.create_task(run_agent(original, SectorContext(ctx.application, chat_id=1), engage=False))
        reacting = asyncio.create_task(handle_message_reaction(reaction, SectorContext(ctx.application, chat_id=1)))
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(clearing, storing, reacting), 5)
    fresh = await boot()
    await bind_update(fresh, original)
    message, observed = fresh.chat_message_history
    assert message.content == "alice: original"
    assert event_payload(observed)["message_id"] == 25
    assert fresh.is_processed(reaction)


async def test_album_straddling_queued_clear_retains_only_later_member(boot, make_update, topic_photo):
    ctx = await boot()
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kw: held.append(coro)
    older = topic_photo(25, 101, "A", "old caption", album="split")
    newer = topic_photo(27, 103, "B", "new caption", album="split")
    await handle_photo(older, ctx)
    ctx.chat_autoreply_mode = False
    async with ctx.conversation_lock:
        clearing = asyncio.create_task(clear_cmd(make_update(text="/clear", message_id=26, thread_id=7), ctx))
        await asyncio.sleep(0)
        await handle_photo(newer, SectorContext(ctx.application, chat_id=1))
    await clearing
    await asyncio.wait_for(held.pop(), 5)
    fresh = await boot()
    await bind_update(fresh, newer)
    assert [m.content for m in fresh.chat_message_history] == ["testuser: new caption"]
    assert fresh.message_route(25) is None and fresh.message_route(27) == 7


async def test_cancelled_photo_remains_retryable_after_waiting_reaction(boot, topic_photo, monkeypatch):
    ctx = await boot()
    original = topic_photo(25, 101, "A", "original photo")
    await load_topic(ctx, 0)
    await bind_update(ctx, original)
    started = asyncio.Event()

    async def download(*args):
        started.set()
        await asyncio.Future()

    reaction = reaction_count_update(message_id=25, reactions=[("👍", 1)])
    with monkeypatch.context() as patch:
        patch.setattr("sector_ai.agent.load_photos", download)
        async with ctx.conversation_lock:
            storing = asyncio.create_task(handle_photo(original, SectorContext(ctx.application, chat_id=1)))
            reacting = asyncio.create_task(handle_message_reaction(reaction, SectorContext(ctx.application, chat_id=1)))
            await asyncio.sleep(0)
        await asyncio.wait_for(started.wait(), 5)
        storing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await storing
        await asyncio.wait_for(reacting, 5)
    fresh = await boot()
    await bind_update(fresh, original)
    assert not fresh.is_processed(original)
    assert not fresh.chat_message_history
    fresh.chat_autoreply_mode = False
    await handle_photo(original, fresh)
    assert fresh.chat_message_history[0].additional_kwargs["images"][0]["id"] == "A"


@pytest.mark.parametrize("restarts", [0, 2])
async def test_photo_replaced_during_download_commits_matching_bytes_and_receipts(
    boot, topic_photo, monkeypatch, restarts
):
    ctx = await boot()
    ctx.settings.debounce_max_restarts = restarts
    ctx.settings.default_model_vision = True
    original = topic_photo(25, 101, "A", "original")
    await bind_update(ctx, original)
    ctx.chat_autoreply_mode = False
    started, release = asyncio.Event(), asyncio.Event()

    async def download(messages, settings):
        started.set()
        await release.wait()
        return await load_photos(messages, settings)

    monkeypatch.setattr("sector_ai.agent.load_photos", download)
    storing = asyncio.create_task(handle_photo(original, ctx))
    await asyncio.wait_for(started.wait(), 5)
    first = topic_photo(25, 102, "B", "corrected", edited=True)
    last = topic_photo(25, 103, "C", "corrected", edited=True)
    for edit in (first, last):
        edit.edited_message.edit_date = datetime(2026, 1, 1, tzinfo=UTC)
        await handle_edited_message(edit, SectorContext(ctx.application, chat_id=1))
    release.set()
    await asyncio.wait_for(storing, 5)

    fresh = await boot()
    await handle_edited_message(last, fresh)
    assert all(fresh.is_processed(item) for item in (original, first, last))
    (saved,) = fresh.chat_message_history
    (image,) = saved.additional_kwargs["images"]
    assert saved.content == "testuser: corrected"
    assert image["id"] == "C" and image["data"] == "Qw=="


@pytest.mark.parametrize("restarts", [0, 2])
async def test_album_keeps_only_caption_added_to_second_photo_before_flush(boot, topic_photo, restarts):
    ctx = await boot()
    ctx.settings.debounce_max_restarts = restarts
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kw: held.append(coro)
    for message_id, file_id in [(25, "A"), (26, "B")]:
        await handle_photo(topic_photo(message_id, message_id, file_id, album="captioned"), ctx)
    ctx.chat_autoreply_mode = False
    edit = topic_photo(26, 27, "B", "only caption", album="captioned", edited=True)
    await handle_edited_message(edit, SectorContext(ctx.application, chat_id=1))
    await asyncio.wait_for(held.pop(), 5)

    fresh = await boot()
    await handle_edited_message(edit, fresh)
    (saved,) = fresh.chat_message_history
    assert fresh.is_processed(edit)
    assert saved.content == "testuser: only caption"
    assert saved.additional_kwargs["telegram"]["message_id"] == 26
    assert saved.additional_kwargs["album_message_ids"] == [25, 26]
    assert [item["id"] for item in saved.additional_kwargs["images"]] == ["A", "B"]


async def test_silent_ingestion_then_cold_edit_deduplicates_and_isolates_topics(boot):
    first = await boot()
    await run_agent(text_update(thread=7), first, engage=False)
    await run_agent(text_update("sibling", thread=9, message_id=11, update_id=502), first, engage=False)

    second = await boot()
    edit = text_update("corrected", thread=7, edited=True, update_id=503)
    await handle_edited_message(edit, second)
    assert second.chat_message_history[0].content == "alice: corrected"
    assert event_payload(second.chat_message_history[-1])["previous_excerpt"] == "alice: original"
    assert 9 not in second.chat_data["topics"]

    third = await boot()
    await handle_edited_message(edit, third)
    assert len(third.chat_message_history) == 2
    assert third.bot_llm.call_count == 0
    await load_topic(third, 9)
    third.bind_topic(9)
    assert [m.content for m in third.chat_message_history] == ["alice: sibling"]


async def test_cold_reaction_uses_retained_album_index_and_ignores_stale_counts(boot):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    first.chat_message_history.append(HumanMessage(content="album", additional_kwargs={"album_message_ids": [10, 11]}))
    assert not first.chat_data.get("message_routes")  # Routable only through retained history.
    await persist(first)

    second = await boot()
    await handle_message_reaction(reaction_count_update(message_id=11, reactions=[("👍", 3)]), second)
    third = await boot()
    await handle_message_reaction(
        reaction_count_update(message_id=11, update_id=951, date=1795348899, reactions=[("👍", 1)]), third
    )
    third.bind_topic(7)
    assert len(third.chat_message_history) == 2
    assert event_payload(third.chat_message_history[-1])["total_count"] == 3


async def test_edit_arriving_during_ingestion_commit_is_not_lost(boot, monkeypatch):
    ctx = await boot()
    ctx.settings.debounce_max_restarts = 2
    ctx.chat_autoreply_mode = False
    store = ctx.bot_data["chat_store"]
    writing, release = asyncio.Event(), asyncio.Event()
    save_bindings = store._save_bindings

    async def delayed(*args, **kwargs):
        writing.set()
        await release.wait()
        return await save_bindings(*args, **kwargs)

    monkeypatch.setattr(store, "_save_bindings", delayed)
    original = asyncio.create_task(run_agent(text_update(), ctx, engage=False, debounce=True))
    await asyncio.wait_for(writing.wait(), 5)
    edit = text_update("corrected during commit", edited=True, update_id=502)
    editing = asyncio.create_task(handle_edited_message(edit, SectorContext(ctx.application, chat_id=1)))
    await asyncio.sleep(0)  # Let the edit reach the still-blocked writer.
    release.set()
    await asyncio.wait_for(asyncio.gather(original, editing), 10)
    fresh = await boot()
    await load_topic(fresh, 0)
    assert fresh.is_processed(edit)
    assert fresh.chat_message_history[0].content == "alice: corrected during commit"
    assert len(fresh.chat_message_history) == 2


async def test_cold_and_warm_commands_cannot_pass_each_other(boot, make_update):
    ctx = await boot()
    ctx.settings.admin_user_ids = [99]
    store = ctx.bot_data["chat_store"]
    blocked, release = asyncio.Event(), asyncio.Event()

    async def other_work():
        async with store.lock:
            blocked.set()
            await release.wait()

    def command(text, index):
        update = make_update(text="/system " + text, thread_id=7, message_id=index)
        return system_prompt_cmd(update, SectorContext(ctx.application, chat_id=1))

    # One load hydrates topic 7. Unrelated work holds the store lock while
    # an earlier cold arrival and a later warm arrival compete for topic 7.
    async with store.lock:
        initial = asyncio.create_task(load_topic(ctx, 7))
        unrelated = asyncio.create_task(other_work())
        older = asyncio.create_task(command("older", 22))
        await asyncio.sleep(0)
    await asyncio.wait_for(blocked.wait(), 5)
    newer = asyncio.create_task(command("newer", 23))
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(initial, unrelated, older, newer), 10)
    fresh = await boot()
    await load_topic(fresh, 7)
    fresh.bind_topic(7)
    assert fresh.chat_system_prompt == "newer"
    assert fresh.conversation_data["processed_updates"] == [("message", 22), ("message", 23)]


async def test_cold_edit_cannot_pass_a_later_clear(boot, make_update):
    first = await boot()
    await run_agent(text_update(thread=7), first, engage=False)
    second = await boot()
    edit = text_update("corrected before clear", thread=7, edited=True, update_id=503)
    clear = make_update(text="/clear", thread_id=7, message_id=30)
    async with second.bot_data["chat_store"].topic_admission[1, 7]:
        editing = asyncio.create_task(handle_edited_message(edit, second))
        clearing = asyncio.create_task(clear_cmd(clear, SectorContext(second.application, chat_id=1)))
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(editing, clearing), 5)
    third = await boot()
    await handle_edited_message(edit, third)
    assert third.chat_message_history == []
    assert third.message_route(10) is None


async def test_queued_edit_is_checkpointed_only_with_its_text(boot):
    first = await boot()
    first.settings.debounce_max_restarts = 2
    original = text_update(thread=7)
    edit = text_update("corrected while queued", edited=True, thread=7, update_id=503)
    await bind_update(first, original)
    async with first.conversation_lock:
        queued = asyncio.create_task(run_agent(original, first, engage=False, debounce=True))
        await asyncio.sleep(0)
        await handle_edited_message(edit, SectorContext(first.application, chat_id=1))
        # The previous turn checkpoints its own history, then the process stops.
        await persist(first)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
    second = await boot()
    await run_agent(original, second, engage=False)
    assert not second.is_processed(edit)
    await handle_edited_message(edit, second)
    third = await boot()
    await handle_edited_message(edit, third)
    assert third.is_processed(edit)
    assert third.chat_message_history[0].content == "alice: corrected while queued"
    assert len(third.chat_message_history) == 2


async def test_multiple_queued_edits_commit_with_the_winning_version(boot):
    ctx = await boot()
    ctx.settings.debounce_max_restarts = 2
    original = text_update(thread=7)
    older = text_update("first correction", edited=True, thread=7, update_id=502)
    newer = text_update("latest correction", edited=True, thread=7, update_id=503)
    await bind_update(ctx, original)
    async with ctx.conversation_lock:
        storing = asyncio.create_task(run_agent(original, ctx, engage=False, debounce=True))
        await asyncio.sleep(0)
        for edit in (older, newer, older):
            await handle_edited_message(edit, SectorContext(ctx.application, chat_id=1))
    await storing
    fresh = await boot()
    for edit in (older, newer):
        await handle_edited_message(edit, fresh)
        assert fresh.is_processed(edit)
    assert [m.content for m in fresh.chat_message_history] == ["alice: latest correction"]
    assert fresh.conversation_data["message_edits"][10]["sequence"] == 503


async def test_reaction_to_a_queued_topic_message_survives_restart(boot, monkeypatch):
    ctx = await boot()
    original = text_update(thread=7)
    await load_topic(ctx, 0)
    await bind_update(ctx, original)
    # With a cold route miss, no retained entry is available to SQL yet.
    monkeypatch.setattr(ctx.bot_data["chat_store"], "route", AsyncMock(return_value=None))
    async with ctx.conversation_lock:
        queued = asyncio.create_task(run_agent(original, ctx, engage=False))
        await asyncio.sleep(0)
        reaction = asyncio.create_task(
            handle_message_reaction(reaction_count_update(message_id=10, reactions=[("👍", 1)]), ctx)
        )
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(queued, reaction), 5)
    fresh = await boot()
    await bind_update(fresh, original)
    assert [m.content for m in fresh.chat_message_history[:1]] == ["alice: original"]
    assert event_payload(fresh.chat_message_history[1])["total_count"] == 1
    assert not fresh.chat_data.get("message_history")


async def test_replayed_message_and_expired_callback_cannot_revive_cleared_routes(boot, make_update, recording_message):
    first = await boot()
    message = text_update(thread=7)
    await run_agent(message, first, engage=False)
    state = interaction_registry(first).add(state_for(thread_id=7, created_at=time.time()))
    first.remember_message_route(state.message_id)
    await persist(first)
    await clear_cmd(make_update(text="/clear", thread_id=7, message_id=60), first)
    second = await boot()
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    await handle_interaction_callback(click, second)
    await run_agent(message, second, engage=False)
    third = await boot()
    for identifier in (state.message_id, message.message.message_id):
        await handle_message_reaction(reaction_count_update(message_id=identifier, reactions=[("👍", 1)]), third)
        assert third.message_route(identifier) is None
    await load_topic(third, 7)
    third.bind_topic(7)
    assert third.chat_message_history == []


async def test_poll_and_button_can_be_first_update_and_clear_is_scoped(
    boot, recording_message, make_update, monkeypatch
):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    origin = {
        "chat_id": 1,
        "thread_id": 7,
        "message_id": 55,
        "question": "Color?",
        "options": [{"text": "A"}, {"text": "B"}],
    }
    first.bot_data["tracked_polls"]["our-poll"] = origin
    registry = interaction_registry(first)
    state = state_for(thread_id=7, created_at=time.time(), message_ids=[49, 50], source_user_id=99)
    registry.add(state)
    await persist(first)

    second = await boot()
    await handle_poll_answer(poll_answer_update(), second)
    second.bind_topic(7)
    assert find_open_poll(second) == origin
    assert event_payload(second.chat_message_history[-1])["options"] == ["B"]
    await handle_poll_result(poll_update(), second)

    third = await boot()
    follow_up = AsyncMock()
    monkeypatch.setattr("sector_ai.interactions._run_follow_up", follow_up)
    query = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    await handle_interaction_callback(query, third)
    follow_up.assert_awaited_once()
    assert find_open_poll(third) is None
    await handle_poll_result(poll_update(update_id=602), third)
    assert [event_payload(msg)["event"] for msg in third.chat_message_history] == ["poll_vote", "poll_closed"]

    fourth = await boot()
    await handle_interaction_callback(query, fourth)
    follow_up.assert_awaited_once()
    clear = make_update(text="/clear", thread_id=7, message_id=88)
    clear.message.is_topic_message = True
    await clear_cmd(clear, fourth)
    last = await boot()
    await handle_poll_answer(poll_answer_update(update_id=802), last)
    await handle_interaction_callback(query, last)
    assert last.chat_message_history == []
    assert last.conversation_data["interaction_generation"] == 1
    assert not last.bot_data["tracked_polls"]
    assert interaction_registry(last).get(state.token) is None


async def test_typed_history_and_real_artifact_delivery_survive(boot, make_update):
    source = "<html><body>{keep} 🐈\r\n</body></html>"
    first = await boot(source)
    request = make_update(text="/html cat", message_id=21)
    request.message.reply_document = AsyncMock(return_value=make_update(text=None, message_id=22).message)
    await html_cmd(request, first)
    tool = next(msg for msg in first.chat_message_history if isinstance(msg, ToolMessage))
    original = tool.additional_kwargs[ARTIFACT_SOURCE]
    assert isinstance(original, ArtifactSource)
    assert original.source == source
    first.chat_system_prompt = "{literal} persona"
    first.chat_autoreply_mode = False
    first.context_summary = "earlier summary"
    first.chat_message_history.append(
        HumanMessage(
            content="media\x00",
            additional_kwargs={
                "telegram": {"message_id": 99, "sender": {"id": 6}},
                "images": [{"id": "photo", "data": "anBlZw==", "width": 64, "height": 64}, {"status": "detached"}],
                "media_pending": True,
                "documents": [{"status": "failed", "error": "unsupported"}],
                "audio": [{"status": "transcribed", "transcript": "hello"}],
                "stickers": [{"file_id": "telegram-file"}],
            },
        )
    )
    await persist(first)
    second = await boot()
    await bind_update(second, make_update(text="follow up"))
    assert [encode_message(m) for m in first.chat_message_history] == [
        encode_message(m) for m in second.chat_message_history
    ]
    assert (second.chat_system_prompt, second.chat_autoreply_mode, second.context_summary) == (
        "{literal} persona",
        False,
        "earlier summary",
    )
    assert (
        reply_artifact(
            second.chat_message_history,
            SimpleNamespace(reply_to_message=SimpleNamespace(message_id=original.message_id)),
        )
        == original
    )
    second._context_time = first._context_time
    for tool_history in (False, True):

        def prompt(ctx):
            return ctx.get_templated_messages(tool_history=tool_history).format_messages(USERNAME="bot", MAX_LEN=4096)

        assert prompt(second) == prompt(first)
    # An eviction must also remove its former source on disk.
    second.chat_message_history = second.chat_message_history[-1:]
    await persist(second)
    last = await boot()
    await load_topic(last, 0)
    assert len(last.chat_message_history) == 1
    assert last.chat_message_history[0].content == "media\x00"


@pytest.mark.parametrize(
    ("command", "source", "method"),
    [
        (code_cmd, "print('猫')", "reply_text"),
        (code_cmd, "# " + "x" * 5000, "reply_document"),
        (svg_cmd, SVG, "reply_photo"),
        (svg_cmd, SVG.replace('height="20"', 'height="1"').replace('width="20"', 'width="200"'), "reply_document"),
    ],
)
async def test_reply_to_retained_source_after_restart(boot, make_update, command, source, method):
    first = await boot(source)
    kind = command.__name__.removesuffix("_cmd")
    request = make_update(text=f"/{kind} generate", message_id=31, thread_id=7)
    delivered = make_update(text=None, message_id=32, thread_id=7).message
    delivered.from_user.id = first.bot.id
    setattr(request.message, method, AsyncMock(return_value=delivered))
    await command(request, first)
    getattr(request.message, method).assert_awaited_once()

    second = await boot("I can revise it.")
    reply = make_update(text="Revise this", message_id=33, thread_id=7, reply_to_message=delivered)
    await run_agent(reply, second, force=True)
    assert any(isinstance(m.content, str) and m.content.endswith("\n\n" + source) for m in second.bot_llm.received[-1])


@pytest.mark.parametrize(("command", "method"), [(code_cmd, "reply_text"), (html_cmd, "reply_document")])
async def test_artifact_opt_out_applies_before_first_reply_and_is_durable(boot, make_update, command, method):
    source = "<html>retained-source-canary</html>"
    first = await boot(source)
    kind = command.__name__.removesuffix("_cmd")
    request = make_update(text=f"/{kind} generate", message_id=31, thread_id=7)
    delivered = make_update(text=None, message_id=32, thread_id=7).message
    delivered.from_user.id = first.bot.id
    setattr(request.message, method, AsyncMock(return_value=delivered))
    await command(request, first)
    assert any(ARTIFACT_SOURCE in m.additional_kwargs for m in first.chat_message_history)
    first.settings.artifact_history_max_chars = 0
    second = await boot("What's next?")
    reply = make_update(text="Revise this", message_id=33, thread_id=7, reply_to_message=delivered)
    await run_agent(reply, second, force=True)
    assert source not in str(second.bot_llm.received[-1])
    second.settings.artifact_history_max_chars = 8000
    third = await boot()
    await bind_update(third, reply)
    assert source not in str([encode_message(m) for m in third.chat_message_history])


@pytest.mark.parametrize("retention_at_delivery", [0, 128])
async def test_code_file_receipt_keeps_filename_when_source_is_disabled(boot, make_update, retention_at_delivery):
    first = await boot("[[filename:Report.py]]\n" + "x" * 5000)
    first.settings.artifact_history_max_chars = retention_at_delivery
    request = make_update(text="/code generate", message_id=25, thread_id=7)
    await code_cmd(request, first)
    saved = first.chat_message_history[-1]
    if not retention_at_delivery:
        assert saved.content == "Delivered as Report.py."
        # Exercise the format emitted before filenames were stored separately.
        del saved.additional_kwargs["telegram"]["filename"]
        await persist(first)

    first.settings.artifact_history_max_chars = 0
    second = await boot()
    await bind_update(second, request)
    receipt = second.chat_message_history[-1]
    assert receipt.content == "Delivered as Report.py."
    assert ARTIFACT_SOURCE not in receipt.additional_kwargs
    second.settings.artifact_history_max_chars = 8000
    third = await boot()
    await bind_update(third, request)
    assert encode_message(third.chat_message_history[-1]) == encode_message(receipt)


async def test_cancelled_html_generation_retains_known_not_sent_outcome(boot, make_update, monkeypatch):
    first = await boot()
    generating = asyncio.Event()

    async def wait_for_cancel(*args):
        generating.set()
        await asyncio.Future()

    monkeypatch.setattr("sector_ai.generation.GenerationRequest.ainvoke", wait_for_cancel)
    request = make_update(text="/html generate", message_id=31, thread_id=7)
    request.message.reply_document = AsyncMock()
    generating_html = asyncio.create_task(html_cmd(request, first))
    await asyncio.wait_for(generating.wait(), 5)
    generating_html.cancel()
    with pytest.raises(asyncio.CancelledError):
        await generating_html
    second = await boot()
    await html_cmd(request, second)
    receipt = next(m for m in second.chat_message_history if isinstance(m, ToolMessage))
    assert json.loads(receipt.content)["status"] == "not_executed"
    request.message.reply_document.assert_not_awaited()


async def test_real_media_ingestion_is_not_repeated(
    boot, make_update, make_document, make_photo, make_sticker, make_voice, make_animation
):
    first = await boot()
    photo = make_photo()
    doc = make_document(data=b"retained words")
    inputs = [
        ("documents", {"document": doc}),
        ("photos", {"photos": [photo]}),
        ("audios", {"voice": make_voice()}),
        ("stickers", {"sticker": make_sticker()}),
        ("animations", {"animation": make_animation()}),
    ]
    for index, (kind, kwargs) in enumerate(inputs):
        update = make_update(text=None, caption="caption", message_id=40 + index, **kwargs)
        await run_agent(update, first, engage=False, **{kind: [update.message]})
    second = await boot()
    await load_topic(second, 0)
    assert [m.additional_kwargs for m in second.chat_message_history] == [
        m.additional_kwargs for m in first.chat_message_history
    ]
    assert "retained words" in str(second.chat_message_history[0].additional_kwargs["documents"])
    assert len(doc.downloads) == len(photo.downloads) == 1
    assert second.bot_llm.call_count == 0


async def test_completed_album_straggler_stays_silent_after_restart(boot, make_update, make_photo, monkeypatch):
    first = await boot()
    first.settings.album_wait = 0.01
    tasks = []
    first.application.create_task = lambda coro, **kwargs: tasks.append(asyncio.create_task(coro))

    def photo(index):
        update = make_update(text=None, photos=[make_photo(file_unique_id=str(index))], message_id=index, thread_id=7)
        update.update_id = 500 + index
        update.message.media_group_id = "album"
        return update

    first.chat_data["topics"] = {7: {"autoreply_mode": False}}
    await asyncio.gather(
        handle_photo(photo(12), first), handle_photo(photo(13), SectorContext(first.application, chat_id=1))
    )
    assert len(tasks) == 1
    await tasks[0]
    assert first.chat_data["topics"][7]["album_expiries"]["album"] > time.time()
    second = await boot()
    await handle_photo(photo(14), second)
    assert [m.additional_kwargs.get("album_message_ids") for m in second.chat_message_history] == [[12, 13], None]
    assert second.bot_llm.call_count == 0
    duplicate = photo(13)
    assert second.is_processed(duplicate)
    monkeypatch.setattr("sector_ai.images.time", lambda: time.time() + 600)
    third = await boot()
    await handle_photo(duplicate, third)
    assert not third.bot_data.get("pending_albums")
    assert duplicate.message.photo[0].downloads == []
    assert third.bot_llm.call_count == 0
    # Older stores may not have saved a non-primary member's update ID;
    # retained history must still rule out executing it again.
    third.conversation_data.pop("processed_updates")
    third.conversation_data.pop("ingested_messages")
    await persist(third)
    legacy = await boot()
    await handle_photo(duplicate, legacy)
    assert not legacy.bot_data.get("pending_albums")
    assert len(legacy.chat_message_history) == 2


async def test_compaction_and_clear_survive_and_do_not_clear_shared_context(boot, make_update, monkeypatch):
    from sector_ai.chat_events import handle_bot_membership
    from tests.test_additional_events import member, membership_update

    first = await boot("older messages folded together")
    await handle_bot_membership(
        membership_update(member("member"), member("administrator", can_delete_messages=True)), first
    )
    await bind_update(first, text_update(thread=7))
    first.chat_message_history.extend(HumanMessage(content=f"line {i}") for i in range(8))
    first.settings.admin_user_ids = [99]
    first.settings.compaction_keep_messages = 2
    monkeypatch.setattr(first, "count_context_tokens", AsyncMock(return_value=300))
    first.chat_autoreply_mode = False
    await persist(first)
    await compact_cmd(make_update(text="/compact", thread_id=7), first)
    second = await boot()
    await load_topic(second, 7)
    second.bind_topic(7)
    assert second.context_summary == "older messages folded together"
    assert [m.content for m in second.chat_message_history] == ["line 6", "line 7"]
    assert len(second.shared_chat_events()) == 1
    await clear_cmd(make_update(text="/clear", thread_id=7), second)
    third = await boot()
    await load_topic(third, 7)
    third.bind_topic(7)
    assert not third.context_summary and not third.chat_message_history and not third.shared_chat_events()
    assert third.chat_autoreply_mode is False
    third.bind_topic(8)
    assert len(third.shared_chat_events()) == 1
    assert third.chat_data["bot_membership"]["permissions"]["can_delete_messages"]


async def test_interrupted_batch_repairs_once_without_executing(boot):
    first = await boot()
    await bind_update(first, text_update())
    calls = [{"id": value, "name": "send_file", "args": {}} for value in ("confirmed", "started", "queued")]
    first.chat_message_history.extend(
        [
            AIMessage(content="", tool_calls=calls),
            ToolMessage(content='{"status":"delivered"}', tool_call_id="confirmed"),
        ]
    )
    first.conversation_data["started_tool_call_ids"] = ["confirmed", "started"]
    await persist(first)
    for _ in range(2):
        recovered = await boot()
        await load_topic(recovered, 0)
        results = [(m.tool_call_id, json.loads(m.content)["status"]) for m in recovered.chat_message_history[1:]]
        assert results == [("confirmed", "delivered"), ("started", "execution_uncertain"), ("queued", "not_executed")]
        recovered.bot.send_message.assert_not_called()
        assert recovered.bot_llm.call_count == 0


async def test_unstarted_batch_has_results_even_without_a_start_marker(boot):
    first = await boot()
    await bind_update(first, text_update())
    first.chat_message_history.append(
        AIMessage(content="", tool_calls=[{"id": "pending", "name": "send_file", "args": {}}])
    )
    first.chat_message_history.append(HumanMessage(content="already retained event"))
    await persist(first)
    second = await boot()
    await run_agent(text_update("later", message_id=11, update_id=504), second, engage=False)
    result = second.chat_message_history[1]
    assert result.tool_call_id == "pending"
    assert json.loads(result.content)["status"] == "not_executed"
    assert second.chat_message_history[2].content == "already retained event"
    assert second.chat_message_history[-1].content == "alice: later"


async def test_stoppoll_and_mutating_controls_deduplicate_across_restarts(boot, make_update):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    for identifier in ("old", "new"):
        first.bot_data["tracked_polls"][identifier] = {
            "chat_id": 1,
            "thread_id": 7,
            "message_id": 40 if identifier == "old" else 41,
            "question": identifier,
        }
    await persist(first)
    stop = make_update(text="/stoppoll", thread_id=7, message_id=51)
    toggle = make_update(text="/autoreply", thread_id=7, message_id=52)
    second = await boot()
    second.bot.stop_poll.return_value = poll_update(poll_id="new").poll
    await stop_poll_cmd(stop, second)
    second.bot.stop_poll.assert_awaited_once_with(chat_id=1, message_id=41)
    await autoreply_cmd(toggle, second)
    third = await boot()
    await stop_poll_cmd(stop, third)
    await autoreply_cmd(toggle, third)
    assert find_open_poll(third)["question"] == "old"
    assert third.chat_autoreply_mode is False
    assert event_payload(third.chat_message_history[-1])["event"] == "poll_closed"
    third.bot.stop_poll.assert_not_awaited()


@pytest.mark.parametrize("restart_capacity", [2, 1])
async def test_button_eviction_uses_creation_order_across_topics(boot, restart_capacity):
    first = await boot()
    registry = interaction_registry(first)
    registry.max_entries = 2
    now = registry.now()
    # Two registrations on the same wall-clock tick still have a FIFO order.
    older = registry.add(state_for(thread_id=7, created_at=now, message_id=None))
    newer = registry.add(state_for(thread_id=9, created_at=now, message_id=None))
    # The second keyboard reaches Telegram and gets a database row first.
    for state, message_id in ((newer, 51), (older, 52)):
        await bind_update(first, text_update(thread=state.message_thread_id))
        registry.update(state.token, message_id=message_id)
        await persist(first)

    first.settings.interaction_max = restart_capacity
    second = await boot()
    restored = interaction_registry(second)
    if restart_capacity == 2:
        assert restored.get(older.token) == older
        restored.add(state_for(thread_id=11, created_at=restored.now()))
    assert restored.get(older.token) is None
    assert restored.get(newer.token) == newer


@pytest.mark.parametrize("spent_action", ["follow-up", "unconfirmed-delete"])
async def test_reduced_capacity_restores_live_button_over_newer_spent_one(
    boot, recording_message, monkeypatch, spent_action
):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    registry = interaction_registry(first)
    delete = (InteractionAction("Delete", "delete"),)
    active = registry.add(state_for(thread_id=7, message_id=51, actions=delete, created_at=registry.now()))
    actions = delete if spent_action == "unconfirmed-delete" else None
    spent = registry.add(state_for(thread_id=7, actions=actions, created_at=registry.now()))
    await persist(first)
    follow_up = AsyncMock()
    monkeypatch.setattr("sector_ai.agent.run_agent", follow_up)
    first.bot.delete_message.side_effect = NetworkError("timeout")
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(spent.token, 0))
    await handle_interaction_callback(click, first)
    if spent_action == "follow-up":
        follow_up.assert_awaited_once()
    else:
        first.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=50)
    follow_up.reset_mock()

    first.settings.interaction_max = 1
    second = await boot()
    assert interaction_registry(second).get(active.token) == active
    assert interaction_registry(second).get(spent.token) is None
    # Reopening capacity must not make the evicted action runnable again.
    second.settings.interaction_max = 2
    third = await boot()
    await handle_interaction_callback(click, third)
    assert click.callback_query.answer.await_args == call(EXPIRED_TEXT, show_alert=True)
    follow_up.assert_not_awaited()
    third.bot.delete_message.assert_not_awaited()


async def test_legacy_button_eviction_uses_creation_time(boot):
    from dataclasses import asdict

    from sector_ai.storage.codec import pack
    from sector_ai.storage.schema import bindings

    first = await boot()
    store = first.bot_data["chat_store"]
    now = interaction_registry(first).now()
    older = state_for(thread_id=7, created_at=now - 1)
    newer = state_for(thread_id=9, created_at=now)
    async with store.engine.begin() as conn:
        await conn.execute(
            bindings.insert(),
            [
                {"bot_id": store.bot_id, "kind": "button", "identifier": state.token, "body": pack(asdict(state))}
                for state in (newer, older)
            ],
        )

    first.settings.interaction_max = 1
    restored = interaction_registry(await boot())
    assert restored.get(older.token) is None
    assert restored.get(newer.token) is not None


async def test_expiry_and_cross_topic_button_eviction_survive(boot):
    from dataclasses import replace

    first = await boot()
    await bind_update(first, text_update(thread=7))
    registry = interaction_registry(first)
    registry.max_entries = 2
    evicted = registry.add(state_for(thread_id=7, created_at=time.time()))
    await persist(first)
    await bind_update(first, text_update(thread=9))
    expired = registry.add(state_for(thread_id=9, created_at=time.time()))
    retained = registry.add(state_for(thread_id=9, created_at=time.time()))
    await persist(first)
    # Only the expiry policy changes between boots. The other topic's
    # evicted binding must already be gone, even if capacity increases.
    expired.created_at -= 30
    await persist(first)
    first.settings.interaction_ttl_sec = 10
    second = await boot()
    registry = interaction_registry(second)
    assert registry.get(evicted.token) is None
    assert registry.get(expired.token) is None
    assert registry.get(retained.token) == replace(retained, expires_at=retained.created_at + 10)


async def test_model_generated_delete_button_still_checks_owner(boot, make_update, recording_message):
    model = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "offer_actions",
                        "id": "actions",
                        "args": {"buttons": [{"label": "Delete", "action": "delete"}]},
                    }
                ],
            ),
            AIMessage(content="Here is the answer."),
        ]
    )
    first = await boot(model=model)
    request = make_update(text="hello", message_id=75, thread_id=7)
    await run_agent(request, first, force=True)
    sent = first.bot.edit_message_reply_markup.await_args.kwargs
    data = sent["reply_markup"].inline_keyboard[0][0].callback_data
    owner = request.effective_message.from_user.id
    message = callback_message(recording_message, message_id=sent["message_id"], thread_id=7)
    second = await boot()
    await handle_interaction_callback(callback_update(message, data, user_id=owner + 1), second)
    second.bot.delete_message.assert_not_awaited()
    await handle_interaction_callback(callback_update(message, data, user_id=owner), second)
    second.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=sent["message_id"])
    third = await boot()
    await handle_interaction_callback(callback_update(message, data, user_id=owner), third)
    third.bot.delete_message.assert_not_awaited()
    assert event_payload(third.chat_message_history[-1])["event"] == "message_deleted"


async def test_recovery_flushes_staged_poll_after_tool_results_once(boot, monkeypatch):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    origin = {"chat_id": 1, "thread_id": 7, "message_id": 123, "options": [{"text": "A"}, {"text": "B"}]}
    first.bot_data["tracked_polls"]["our-poll"] = origin
    first.chat_message_history.append(
        AIMessage(content="", tool_calls=[{"id": "stop", "name": "stop_poll", "args": {}}])
    )
    first.conversation_data["started_tool_call_ids"] = ["stop"]
    record_poll_closed(first, poll_update().poll, origin, defer=True)
    await persist(first)
    interrupted = await boot()
    store = interrupted.bot_data["chat_store"]
    monkeypatch.setattr(store, "_save_bindings", AsyncMock(side_effect=RuntimeError("injected during recovery")))
    with pytest.raises(RuntimeError, match="database write failed"):
        await handle_poll_result(poll_update(), interrupted)
    with pytest.raises(RuntimeError, match="restart"):
        await load_topic(interrupted, 7)
    for _ in range(2):
        second = await boot()
        await handle_poll_result(poll_update(), second)
        second.bind_topic(7)
        request, result, event = second.chat_message_history
        assert request.tool_calls[0]["id"] == result.tool_call_id == "stop"
        assert event_payload(event)["event"] == "poll_closed"
        assert second.bot_data["tracked_polls"]["our-poll"]["final_signature"]


async def test_split_delete_claims_each_part_and_records_confirmations_before_toast(boot, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(
        state_for(
            thread_id=7,
            message_id=50,
            message_ids=[48, 49, 50],
            created_at=time.time(),
            source_user_id=99,
            actions=(InteractionAction("Delete", "delete"),),
        )
    )
    await persist(first)
    message = callback_message(recording_message, thread_id=7)
    data = encode_callback(state.token, 0)
    original = callback_update(message, data)
    original.update_id = 111
    first.bot.delete_message.side_effect = [True, asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        await handle_interaction_callback(original, first)

    second = await boot()
    await handle_interaction_callback(original, second)
    second.bot.delete_message.assert_not_awaited()
    assert event_payload(second.chat_message_history[-1])["message_ids"] == [48]
    retry = callback_update(message, data)
    retry.update_id = 112
    retry.callback_query.answer.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await handle_interaction_callback(retry, second)
    second.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=50)
    third = await boot()
    await handle_interaction_callback(original, third)
    third.bot.delete_message.assert_not_awaited()
    assert [event_payload(m)["message_ids"] for m in third.chat_message_history] == [[48], [50]]


async def test_definitely_rejected_delete_allows_new_click_but_not_redelivery(boot, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(
        state_for(
            thread_id=7, message_ids=[50], actions=(InteractionAction("Delete", "delete"),), created_at=time.time()
        )
    )
    await persist(first)
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    click.update_id = 120
    first.bot.delete_message.side_effect = BadRequest("definite rejection")
    await handle_interaction_callback(click, first)
    second = await boot()
    await handle_interaction_callback(click, second)
    second.bot.delete_message.assert_not_awaited()
    click.update_id += 1
    await handle_interaction_callback(click, second)
    second.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=50)


async def test_characterize_is_durable_before_telegram_confirmation(boot, make_update):
    first = await boot("Use short answers.")
    first.settings.admin_user_ids = [99]
    await run_agent(text_update(thread=7), first, engage=False)
    command = make_update(text="/characterize concise", message_id=52, thread_id=7)
    command.message.reply_text = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await characterize_cmd(command, first)
    second = await boot()
    await characterize_cmd(command, second)
    assert second.chat_system_prompt == "Use short answers."
    assert second.chat_message_history == []
    assert second.bot_llm.call_count == 0
    command.message.reply_text.assert_awaited_once()


async def test_memory_only_characterize_preserves_history_on_confirmation_rejection(make_context, make_update):
    ctx = make_context("Use short answers.")
    ctx.settings.admin_user_ids = [99]
    ctx.chat_system_prompt = "Old persona"
    await run_agent(text_update(), ctx, engage=False)
    command = make_update(text="/characterize concise", message_id=52)
    command.message.reply_text = AsyncMock(side_effect=BadRequest("definitely rejected"))
    with pytest.raises(BadRequest):
        await characterize_cmd(command, ctx)
    assert ctx.chat_system_prompt == "Old persona"
    assert [m.content for m in ctx.chat_message_history] == ["alice: original"]


async def test_disabling_reply_buttons_expires_old_bindings(boot, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(
        state_for(thread_id=7, actions=(InteractionAction("Delete", "delete"),), created_at=time.time())
    )
    await persist(first)
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    first.settings.reply_buttons = False
    await handle_interaction_callback(click, first)
    first.bot.delete_message.assert_not_awaited()
    second = await boot()
    await handle_interaction_callback(click, second)
    second.bot.delete_message.assert_not_awaited()
    second.settings.reply_buttons = True
    third = await boot()
    await handle_interaction_callback(click, third)
    third.bot.delete_message.assert_not_awaited()
    assert click.callback_query.answer.await_args_list == [call(EXPIRED_TEXT, show_alert=True)] * 3


async def test_partial_delete_preserves_keyboard_and_retries_only_rejected_parts(boot, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(
        state_for(
            thread_id=7,
            message_ids=[48, 49, 50],
            actions=(InteractionAction("Delete", "delete"),),
            created_at=time.time(),
        )
    )
    await persist(first)
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    click.update_id = 45
    first.bot.delete_message.side_effect = [BadRequest("rejected"), True]
    await handle_interaction_callback(click, first)
    assert first.bot.delete_message.await_args_list == [call(chat_id=1, message_id=i) for i in (48, 49)]
    click.callback_query.answer.assert_awaited_once_with(DELETE_PARTIAL_TEXT, show_alert=True)
    second = await boot()
    await handle_interaction_callback(click, second)
    second.bot.delete_message.assert_not_awaited()
    click.update_id += 1
    await handle_interaction_callback(click, second)
    assert second.bot.delete_message.await_args_list == [call(chat_id=1, message_id=i) for i in (48, 50)]
    assert [event_payload(m)["message_ids"] for m in second.chat_message_history] == [[49], [48, 50]]


async def test_delete_answers_while_turn_is_busy_and_recovers_confirmation(boot, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(
        state_for(thread_id=7, actions=(InteractionAction("Delete", "delete"),), created_at=time.time())
    )
    await persist(first)
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    answered = asyncio.Event()
    click.callback_query.answer.side_effect = lambda *args, **kwargs: answered.set()
    async with first.conversation_lock:
        deleting = asyncio.create_task(handle_interaction_callback(click, first))
        await asyncio.wait_for(answered.wait(), 5)
        first.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=50)
        assert not first.chat_message_history
        # Interrupt while waiting to record the event, after confirmation and the toast.
        deleting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await deleting
    for _ in range(2):
        fresh = await boot()
        await handle_interaction_callback(click, fresh)
        fresh.bot.delete_message.assert_not_awaited()
        assert [event_payload(m)["message_ids"] for m in fresh.chat_message_history] == [[50]]


async def test_clear_during_delete_removes_receipt_and_stops_before_next_part(boot, make_update, recording_message):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    state = interaction_registry(first).add(
        state_for(
            thread_id=7, message_ids=[49, 50], actions=(InteractionAction("Delete", "delete"),), created_at=time.time()
        )
    )
    await persist(first)
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    sending, release = asyncio.Event(), asyncio.Event()

    async def delete(**kwargs):
        sending.set()
        await release.wait()
        return True

    first.bot.delete_message.side_effect = delete
    deleting = asyncio.create_task(handle_interaction_callback(click, first))
    try:
        await asyncio.wait_for(sending.wait(), 5)
        await clear_cmd(make_update(text="/clear", thread_id=7), SectorContext(first.application, chat_id=1))
    finally:
        release.set()
        await deleting
    first.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=49)
    fresh = await boot()
    await handle_interaction_callback(click, fresh)
    assert not fresh.chat_message_history
    assert not fresh.bot_data["delete_receipts"]


async def test_debug_logging_does_not_emit_sqlite_parameters_or_rows(tmp_path, caplog, make_context):
    text, media = "retained-chat-canary", "bWVkaWEtY2FuYXJ5"
    url = f"sqlite:///{tmp_path / 'debug.db'}"
    caplog.set_level(logging.DEBUG)
    for logger in ("aiosqlite", "sqlalchemy.engine.Engine.sector_chat"):
        caplog.set_level(logging.DEBUG, logger=logger)
    await upgrade(url)
    for writing in (True, False):
        ctx = make_context()
        store = ChatStore(url, 10)
        try:
            await store.start(ctx.bot_data)
            await store.load(ctx, 0)
            if writing:
                ctx.chat_message_history.append(
                    HumanMessage(content=text, additional_kwargs={"images": [{"data": media}]})
                )
                await store.save(ctx)
            else:
                assert ctx.chat_message_history[0].content == text
        finally:
            await store.engine.dispose()
    assert text not in caplog.text
    assert media not in caplog.text


async def test_concurrent_topics_and_failed_write(boot, monkeypatch):
    ctx = await boot()
    sibling = SectorContext(ctx.application, chat_id=1)
    await asyncio.gather(
        run_agent(text_update(thread=7), ctx, engage=False),
        run_agent(text_update("other", thread=8, message_id=12, update_id=502), sibling, engage=False),
    )
    store = ctx.bot_data["chat_store"]
    with monkeypatch.context() as patch:
        patch.setattr(store, "_save_bindings", AsyncMock(side_effect=RuntimeError("simulate DB failure")))
        with pytest.raises(RuntimeError, match="database write failed"):
            await run_agent(text_update("uncommitted", thread=7, message_id=13, update_id=503), ctx, engage=False)
    with pytest.raises(RuntimeError, match="restart"):
        await run_agent(text_update(thread=7), ctx, force=True)
    fresh = await boot()
    await load_topic(fresh, 7)
    fresh.bind_topic(7)
    assert [m.content for m in fresh.chat_message_history] == ["alice: original"]
    assert not fresh.is_processed(text_update(update_id=503))
    await load_topic(fresh, 8)
    fresh.bind_topic(8)
    assert fresh.chat_message_history[0].content == "alice: other"


async def test_missing_schema_refused_and_migration_idempotent(tmp_path, make_settings):
    url = f"sqlite:///{tmp_path / 'fresh.db'}"
    store = ChatStore(url, 10)
    try:
        with pytest.raises(RuntimeError, match="sector-ai-migrate"):
            await store.start({"settings": make_settings()})
        await upgrade(url)
        await upgrade(url)
        await store.start({"settings": make_settings()})
    finally:
        await store.engine.dispose()
    with pytest.raises(ValueError, match="version"):
        unpack('{"v":2}')


def test_migration_cli_uses_dotenv_or_environment_without_leaking_credentials(monkeypatch, tmp_path):
    import sqlite3

    from sector_ai.storage.migrate import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SECTOR_AI_DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="Set SECTOR_AI_DATABASE_URL"):
        main()
    (tmp_path / ".env").write_text("SECTOR_AI_DATABASE_URL=sqlite:///chat.db\n")
    main()
    with sqlite3.connect("file:chat.db?mode=ro", uri=True) as conn:
        assert conn.execute("select version_num from alembic_version").fetchone() == ("0001_chat",)
    monkeypatch.setenv("SECTOR_AI_DATABASE_URL", "mysql://user:private@host/chat")
    with pytest.raises(SystemExit, match="Chat database migration failed") as error:
        main()
    assert "private" not in str(error.value)


async def test_managed_postgres_url_passes_tls_verification_mode_to_driver():
    from sector_ai.storage.migrate import engine_for

    engine = engine_for("postgresql://example.invalid/chat?sslmode=verify-full")
    try:
        _, options = engine.dialect.create_connect_args(engine.url)
        assert options["ssl"] == "verify-full"
        assert "sslmode" not in options
    finally:
        await engine.dispose()


async def test_application_lifecycle_and_secret_safe_startup(tmp_path, make_context, make_settings, monkeypatch):
    from sector_ai.__main__ import start_storage, stop_storage

    profile = AsyncMock()
    monkeypatch.setattr("sector_ai.__main__.schedule_bot_profile", profile)
    url = f"sqlite:///{tmp_path / 'bot.db'}"
    app = make_context(settings=make_settings(database_url=url)).application
    with pytest.raises(RuntimeError, match="sector-ai-migrate"):
        await start_storage(app)
    await upgrade(url)
    await start_storage(app)
    profile.assert_awaited_once_with(app)
    assert app.bot_data["chat_store"].bot_id == app.bot.id
    await stop_storage(app)
    assert "chat_store" not in app.bot_data
    invalid = make_context(settings=make_settings(database_url="postgresql://user:private@host:private/db"))
    with pytest.raises(RuntimeError, match="SECTOR_AI_DATABASE_URL") as error:
        await start_storage(invalid.application)
    assert "private" not in str(error.value)


async def remove_saved_button_deadline(context, token):
    from sqlalchemy import select

    from sector_ai.storage.schema import bindings

    store = context.bot_data["chat_store"]
    where = (bindings.c.bot_id == store.bot_id) & (bindings.c.kind == "button") & (bindings.c.identifier == token)
    async with store.engine.begin() as conn:
        payload = json.loads(await conn.scalar(select(bindings.c.body).where(where)))
        del payload["data"]["expires_at"]
        await conn.execute(bindings.update().where(where).values(body=json.dumps(payload)))


@pytest.mark.parametrize("legacy", [False, True], ids=["saved-deadline", "missing-deadline"])
async def test_longer_ttl_after_restart_cannot_revive_button_or_evict_active_one(
    boot, recording_message, monkeypatch, legacy
):
    now = 100_000
    monkeypatch.setattr("sector_ai.storage.store.time", SimpleNamespace(time=lambda: now))
    first = await boot()
    await bind_update(first, text_update(thread=7))
    registry = interaction_registry(first)
    delete = (InteractionAction("Delete", "delete"),)
    active = registry.add(state_for(thread_id=7, message_id=51, actions=delete, created_at=now))
    await persist(first)
    # The second row reaches its saved or legacy deadline exactly at restart.
    created_at = now if legacy else now + 60 - registry.ttl_sec
    expired = registry.add(state_for(thread_id=7, actions=delete, created_at=created_at))
    await persist(first)
    if legacy:
        await remove_saved_button_deadline(first, expired.token)
    first.settings.interaction_ttl_sec = 172800
    first.settings.interaction_max = 1
    now += 60

    second = await boot()
    for state in (expired, active):
        click = callback_update(
            callback_message(recording_message, thread_id=7, message_id=state.message_id),
            encode_callback(state.token, 0),
        )
        await handle_interaction_callback(click, second)
        if state is expired:
            click.callback_query.answer.assert_awaited_once_with(EXPIRED_TEXT, show_alert=True)
            second.bot.delete_message.assert_not_awaited()
    second.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=51)


@pytest.mark.parametrize("short_ttl", [30, 60])
async def test_shorter_ttl_is_durable_for_current_and_legacy_buttons(boot, monkeypatch, short_ttl):
    now = 100_000
    monkeypatch.setattr("sector_ai.storage.store.time", SimpleNamespace(time=lambda: now))
    first = await boot()
    await bind_update(first, text_update(thread=7))
    registry = interaction_registry(first)
    current = registry.add(state_for(thread_id=7, created_at=now))
    legacy = registry.add(state_for(thread_id=7, created_at=now))
    await persist(first)
    await remove_saved_button_deadline(first, legacy.token)

    first.settings.interaction_ttl_sec = short_ttl
    now += short_ttl - 1
    second = await boot()
    for state in (current, legacy):
        assert interaction_registry(second).get(state.token).expires_at == state.created_at + short_ttl
    second.settings.interaction_ttl_sec = 600
    now += 1
    third = await boot()
    assert interaction_registry(third).get(current.token) is None
    assert interaction_registry(third).get(legacy.token) is None
