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
from telegram.error import BadRequest, NetworkError

from sector_ai.admin import clear_cmd, compact_cmd, system_prompt_cmd, usage_cmd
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
from sector_ai.chat_metadata import render_metadata
from sector_ai.coding import code_cmd, html_cmd, svg_cmd
from sector_ai.images import handle_photo, load_photos
from sector_ai.interactions import (
    DELETE_PARTIAL_TEXT,
    EXPIRED_TEXT,
    InteractionAction,
    _run_follow_up,
    encode_callback,
    handle_interaction_callback,
    interaction_registry,
)
from sector_ai.poll import stop_poll_cmd
from sector_ai.poll_tracking import find_open_poll
from sector_ai.sector_context import SectorContext
from sector_ai.storage.codec import encode_message, unpack
from sector_ai.storage.hooks import bind_update, changing, load_topic, persist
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
def database_url(request, tmp_path):
    if request.param == "postgresql":
        return os.environ["SECTOR_TEST_POSTGRES_URL"]
    return f"sqlite:///{tmp_path / 'chat.db'}"


@pytest.fixture
async def boot(database_url, make_context, make_settings):
    url = database_url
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
    unchanged = topic_photo(25, 104, "A", "corrected caption", album="collecting", edited=True)
    late = topic_photo(25, 103, "A", "@testbot stale question", album="collecting", edited=True)
    for snapshot in (edit, unchanged, late):
        snapshot.edited_message.edit_date = original.message.date
    await handle_edited_message(edit, SectorContext(first.application, chat_id=1))
    await clear_cmd(make_update(text="/clear", message_id=27, thread_id=7), SectorContext(first.application, chat_id=1))
    # The original turn still exists, but cannot ingest after the clear.
    # Its unchanged snapshot must advance the durable receipt directly, in its
    # place: once that album, sent before it, has flushed (storing nothing).
    snapshot = asyncio.create_task(handle_edited_message(unchanged, SectorContext(first.application, chat_id=1)))
    await asyncio.wait_for(held.pop(), 5)
    await asyncio.wait_for(snapshot, 5)
    fresh = await boot()
    await handle_photo(original, fresh)
    assert fresh.is_processed(unchanged)
    await handle_edited_message(edit, fresh)
    await handle_edited_message(late, fresh)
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


@pytest.mark.parametrize(
    ("new_caption", "cancel_edit"), [("after clear", False), ("before clear", False), ("after clear", True)]
)
async def test_collecting_album_edit_after_queued_clear_has_its_own_receipt(
    boot, make_update, topic_photo, new_caption, cancel_edit
):
    ctx = await boot()
    ctx.settings.admin_user_ids = [99]
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kw: held.append(coro)

    def handler_context():
        return SectorContext(ctx.application, chat_id=1)

    original = topic_photo(25, 101, "A", "original", album="collecting")
    before = topic_photo(25, 102, "A", "before clear", album="collecting", edited=True)
    after = topic_photo(25, 104, "A", new_caption, album="collecting", edited=True)
    late = topic_photo(25, 103, "A", "stale", album="collecting", edited=True)
    for edit in (before, after, late):
        edit.effective_message.edit_date = original.message.date

    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_reply(*args, **kwargs):
        entered.set()
        await release.wait()

    usage = make_update(text="/usage", message_id=24, thread_id=7)
    usage.message.reply_text = slow_reply
    busy = asyncio.create_task(usage_cmd(usage, handler_context()))
    await asyncio.wait_for(entered.wait(), 5)
    await handle_photo(original, ctx)
    await handle_edited_message(before, handler_context())
    clear = make_update(text="/clear", message_id=26, thread_id=7)
    clear.update_id = 105
    at_confirmation = []

    async def confirm(*args, **kwargs):
        at_confirmation.append((ctx.is_processed(after), ctx.conversation_data["message_edits"][25]["sequence"]))

    clear.message.reply_text = confirm
    clearing = asyncio.create_task(clear_cmd(clear, handler_context()))
    await asyncio.sleep(0)
    flushing = asyncio.create_task(held.pop())
    await asyncio.sleep(0)
    editing = asyncio.create_task(handle_edited_message(after, handler_context()))
    await asyncio.sleep(0)
    if cancel_edit:
        editing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await editing
    release.set()
    await asyncio.wait_for(asyncio.gather(busy, clearing, flushing), 5)
    if not cancel_edit:
        await editing
    assert at_confirmation == [(False, 102)]

    fresh = await boot()
    await handle_photo(original, fresh)
    assert all(fresh.is_processed(update) for update in (original, before, clear))
    assert fresh.is_processed(after) == (not cancel_edit)
    for edit in (before, after, late, after):
        await handle_edited_message(edit, fresh)
    receipt = fresh.conversation_data["message_edits"][25]
    assert set(receipt) == {"at", "sequence", "digest"} and receipt["sequence"] == 104
    assert not fresh.bot_data.get("pending_albums") and fresh.bot_llm.call_count == 0
    if new_caption == "before clear":
        assert fresh.chat_message_history == []
    else:
        (correction,) = fresh.chat_message_history
        event = event_payload(correction)
        assert event["new_content"] == new_caption and not event["original_in_recent_history"]
        assert "previous_excerpt" not in event and "images" not in correction.additional_kwargs


@pytest.mark.parametrize(
    ("command_handler", "outcome"),
    [
        (None, "no reset"),
        (clear_cmd, "cancelled"),
        (characterize_cmd, "cancelled"),
        (characterize_cmd, "no prompt"),
        (characterize_cmd, "send failed"),
        (characterize_cmd, "unauthorized"),
        (clear_cmd, "other topic"),
    ],
)
@pytest.mark.parametrize("barrier", [True, False], ids=["barrier", "safety-net"])
async def test_collector_keeps_edits_when_reset_does_not_clear(
    boot, request, make_update, topic_photo, monkeypatch, command_handler, outcome, barrier
):
    """An edit made while a reset that does not clear is queued counts for the album collector it edits.

    Unless the reset runs first: a /characterize cancels nothing, and runs in
    its place in line, after the album sent before it. The album is answered
    first, as its caption read then, and the edit sent after the reset is a
    correction after that answer. A reset cancelled before it ran leaves the
    edit to the collector: with the reset barrier, the edit goes on before the
    album's flush queued behind it; without it (the safety net), the reset
    hands the waiting edit back to the collector as it ends.
    """
    if not barrier:
        request.getfixturevalue("without_reset_barrier")
    ctx = await boot("Answer to the withdrawn mention.")
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.admin_user_ids = [] if outcome == "unauthorized" else [99]
    monkeypatch.setattr("sector_ai.agent.should_respond", AsyncMock(return_value=False))
    held = []
    ctx.application.create_task = lambda coro, **kw: held.append(coro)

    def handler_context():
        return SectorContext(ctx.application, chat_id=1)

    original = topic_photo(25, 101, "A", "original", album="collecting")
    before = topic_photo(25, 102, "A", "@testbot answer this", album="collecting", edited=True)
    edit = topic_photo(25, 104, "A", "withdrawn", album="collecting", edited=True)
    late = topic_photo(25, 103, "A", "@testbot stale mention", album="collecting", edited=True)
    cancelled = topic_photo(25, 105, "A", "@testbot cancelled edit", album="collecting", edited=True)
    for snapshot in (before, edit, late, cancelled):
        snapshot.effective_message.edit_date = original.message.date
    await handle_photo(original, ctx)
    await handle_edited_message(before, handler_context())
    other = handler_context()
    await load_topic(other, 8)
    other.bind_topic(8)
    async with ctx.conversation_lock, other.conversation_lock:
        resetting = None
        if command_handler is not None:
            command = make_update(
                text="/clear" if command_handler is clear_cmd else "/characterize",
                message_id=26,
                thread_id=8 if outcome == "other topic" else 7,
                fail_times=1 if outcome == "send failed" else 0,
            )
            resetting = asyncio.create_task(command_handler(command, handler_context()))
            await asyncio.sleep(0)
        # The album timer expires before the edit handler takes its FIFO place.
        flushing = asyncio.create_task(held.pop())
        await asyncio.sleep(0)
        editing = asyncio.create_task(handle_edited_message(edit, handler_context()))
        await asyncio.sleep(0)
        delayed = asyncio.create_task(handle_edited_message(late, handler_context()))
        await asyncio.sleep(0)
        if outcome == "cancelled":
            withdrawing = asyncio.create_task(handle_edited_message(cancelled, handler_context()))
            await asyncio.sleep(0)
            # The reset unwinds first; it must not hand off an edit whose
            # cancellation hasn't yet run its waiting_edit cleanup.
            resetting.cancel()
            withdrawing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await resetting
            with pytest.raises(asyncio.CancelledError):
                await withdrawing
        elif outcome in {"no reset", "unauthorized", "other topic"}:
            assert editing.done() and delayed.done()
    if outcome == "send failed":
        with pytest.raises(BadRequest):
            await resetting
    elif resetting is not None and not resetting.cancelled():
        await resetting
    await asyncio.wait_for(asyncio.gather(flushing, editing, delayed), 5)
    answered_first = command_handler is characterize_cmd and outcome in {"no prompt", "send failed"}
    if answered_first:
        # Its mention, made before the reset, is answered before the reset.
        assert before.effective_message.shown() == ["Answer to the withdrawn mention."]
        assert not any(snapshot.effective_message.shown() for snapshot in (original, edit, late, cancelled))
    else:
        assert ctx.bot_llm.call_count == 0
        assert not any(snapshot.effective_message.shown() for snapshot in (original, before, edit, late, cancelled))
    fresh = await boot()
    await handle_photo(original, fresh)
    assert all(fresh.is_processed(snapshot) for snapshot in (original, before, edit))
    assert not fresh.is_processed(cancelled)
    for snapshot in (before, late, edit):
        await handle_edited_message(snapshot, fresh)
    assert fresh.conversation_data["message_edits"][25]["sequence"] == 104
    history = [message.content for message in fresh.chat_message_history]
    if answered_first:
        # Then corrected, after the answer.
        assert history[:2] == ["testuser: withdrawn", "Answer to the withdrawn mention."]
        assert len(history) == 3 and '"event": "message_edited"' in history[2]
    else:
        assert history == ["testuser: withdrawn"]
    assert not fresh.conversation_data.get("clear_epoch")


async def test_retry_of_cancelled_pre_clear_input_cannot_claim_post_clear_edit(boot, make_update):
    from sector_ai.__main__ import handle_message

    ctx = await boot()
    ctx.settings.debounce_max_restarts = 2

    def handler_context():
        return SectorContext(ctx.application, chat_id=1)

    original = text_update(thread=7, update_id=101)
    before = text_update("before clear", edited=True, thread=7, update_id=102)
    after = text_update("after clear", edited=True, thread=7, update_id=104)
    await bind_update(ctx, original)
    async with ctx.conversation_lock:
        storing = asyncio.create_task(handle_message(original, handler_context()))
        await asyncio.sleep(0)
        await handle_edited_message(before, handler_context())
        clearing = asyncio.create_task(
            clear_cmd(make_update(text="/clear", message_id=11, thread_id=7), handler_context())
        )
        await asyncio.sleep(0)
        storing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await storing
        retrying = asyncio.create_task(handle_message(original, handler_context()))
        await asyncio.sleep(0)
        editing = asyncio.create_task(handle_edited_message(after, handler_context()))
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(clearing, retrying, editing), 5)
    fresh = await boot()
    await bind_update(fresh, original)
    assert all(fresh.is_processed(update) for update in (original, before, after))
    await handle_message(original, fresh)
    await handle_edited_message(after, fresh)
    (correction,) = fresh.chat_message_history
    assert event_payload(correction)["new_content"] == "after clear"


@pytest.mark.usefixtures("without_reset_barrier")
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
        patch.setattr("sector_ai.media.load_photos", download)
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

    async def download(messages, settings, **kwargs):
        started.set()
        await release.wait()
        return await load_photos(messages, settings, **kwargs)

    monkeypatch.setattr("sector_ai.media.load_photos", download)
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


@pytest.mark.parametrize(
    ("texts", "answers", "queue_behind_usage"),
    [
        (["@testbot corrected question"], True, False),
        (["Spelling correction", "@testbot corrected question"], True, False),
        (["@testbot earlier mention", "No longer a question"], False, False),
        (["Spelling correction", "@testbot corrected question"], True, True),
        (["@testbot earlier mention", "No longer a question"], False, True),
    ],
)
async def test_edit_during_ingestion_commit_answers_only_the_new_mention(
    boot, make_update, monkeypatch, texts, answers, queue_behind_usage
):
    from sector_ai.__main__ import handle_message

    ctx = await boot("Answer to the corrected question.")
    ctx.settings.debounce_max_restarts = 1
    ctx.settings.admin_user_ids = [99]
    ctx.settings.agent_tools_enabled = False
    monkeypatch.setattr("sector_ai.agent.should_respond", AsyncMock(return_value=False))
    store = ctx.bot_data["chat_store"]
    original = make_update(text="Just a note.", message_id=25, thread_id=7)
    original.update_id = 100
    edits = []
    for index, text in enumerate(texts, 101):
        edit = make_update(text=text, message_id=25, thread_id=7)
        edit.update_id = index
        edit.message.edit_date = original.message.date
        edit.edited_message, edit.message = edit.message, None
        edits.append(edit)

    writing, release = asyncio.Event(), asyncio.Event()
    save_bindings = store._save_bindings

    async def delayed(*args, **kwargs):
        writing.set()
        await release.wait()
        return await save_bindings(*args, **kwargs)

    monkeypatch.setattr(store, "_save_bindings", delayed)
    storing = asyncio.create_task(handle_message(original, ctx))
    await asyncio.wait_for(writing.wait(), 5)

    def submit_edit(edit):
        return asyncio.create_task(handle_edited_message(edit, SectorContext(ctx.application, chat_id=1)))

    editing = [submit_edit(edits[0])]
    await asyncio.sleep(0)
    usage_release = asyncio.Event()
    if queue_behind_usage:
        # Something takes the lock after the first edit's correction but
        # before its replacement does (a control no longer can: it waits for
        # that earlier turn). Later corrections queue behind that turn.
        usage_entered = asyncio.Event()
        holder = SectorContext(ctx.application, chat_id=1)

        async def hold_the_lock():
            await bind_update(holder, original)
            async with changing(holder):
                usage_entered.set()
                await usage_release.wait()

        editing.append(asyncio.create_task(hold_the_lock()))
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(usage_entered.wait(), 5)
    # A redelivery of the earlier edit must not become the replacement's trigger.
    for edit in [*edits[1:], edits[0]]:
        editing.append(submit_edit(edit))
        await asyncio.sleep(0)
    if queue_behind_usage:
        # 104 repeats the content of 102; 103 arrives out of order, in the
        # same Telegram second. It must not replace 102 as the reply trigger.
        for sequence, text in [(104, texts[-1]), (103, "@testbot stale question")]:
            snapshot = make_update(text=text, message_id=25, thread_id=7)
            snapshot.update_id = sequence
            snapshot.message.edit_date = original.message.date
            snapshot.edited_message, snapshot.message = snapshot.message, None
            editing.append(submit_edit(snapshot))
            await asyncio.sleep(0)
    usage_release.set()
    release.set()
    await asyncio.wait_for(asyncio.gather(storing, *editing), 10)

    assert not original.effective_message.calls_to("reply_text")
    assert not any(edit.effective_message.calls_to("reply_text") for edit in edits[:-1])
    assert len(edits[-1].effective_message.calls_to("reply_text")) == int(answers)
    assert bool(ctx.bot_llm.received) == answers
    assert all(any(texts[-1] in str(message.content) for message in call) for call in ctx.bot_llm.received)
    fresh = await boot()
    await bind_update(fresh, original)
    assert all(fresh.is_processed(edit) for edit in edits)
    if queue_behind_usage:
        assert fresh.conversation_data["message_edits"][25]["sequence"] == 104
    for edit in edits:
        await handle_edited_message(edit, fresh)
    assert fresh.bot_llm.call_count == 0
    assert fresh.chat_message_history[0].content == f"testuser: {texts[-1]}"
    assert sum(message.name == "telegram_event" for message in fresh.chat_message_history) == len(edits)


@pytest.mark.parametrize("clear_first", [True, False])
async def test_waiting_edit_replacement_respects_clear_order(boot, make_update, clear_first):
    from sector_ai.debounce import register

    ctx = await boot()
    ctx.settings.debounce_max_restarts = 1
    await run_agent(text_update(thread=7), ctx, engage=False)
    first = text_update("@testbot first edit", thread=7, edited=True, update_id=502)
    await handle_edited_message(first, ctx)
    replacement = register(first, ctx, edited=True, restarts=1)
    last = text_update("@testbot latest edit", thread=7, edited=True, update_id=503)
    clear = make_update(text="/clear", thread_id=7, message_id=12)
    clearing = clear_cmd(clear, SectorContext(ctx.application, chat_id=1))
    editing = handle_edited_message(last, SectorContext(ctx.application, chat_id=1))
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(run_agent(first, ctx, edited=True, ingest=False, turn=replacement, engage=True))]
        await asyncio.sleep(0)
        for handler in (clearing, editing) if clear_first else (editing, clearing):
            tasks.append(asyncio.create_task(handler))
            await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(*tasks), 5)

    assert ctx.bot_llm.call_count == 0
    fresh = await boot()
    await bind_update(fresh, last)
    assert all(fresh.is_processed(update) for update in (first, last, clear))
    if clear_first:
        (event,) = fresh.chat_message_history
        assert event_payload(event)["new_content"] == "@testbot latest edit"
    else:
        assert fresh.chat_message_history == []


async def test_edit_during_straggler_ingestion_commit_stays_silent(boot, topic_photo, monkeypatch):
    ctx = await boot("One album reply.", "Unexpected second reply.")
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.vision_model = ""
    tasks = []
    ctx.application.create_task = lambda coro, **kw: tasks.append(coro)
    first = topic_photo(25, 101, "A", "@testbot first photo", album="answered")
    await handle_photo(first, ctx)
    await asyncio.wait_for(tasks.pop(), 5)
    assert len(first.effective_message.calls_to("reply_text")) == 1
    calls_before = ctx.bot_llm.call_count

    late = topic_photo(26, 102, "B", "late photo", album="answered")
    edit = topic_photo(26, 103, "B", "@testbot corrected caption", album="answered", edited=True)
    writing, release = asyncio.Event(), asyncio.Event()
    store = ctx.bot_data["chat_store"]
    save_bindings = store._save_bindings

    async def delayed(*args, **kwargs):
        writing.set()
        await release.wait()
        return await save_bindings(*args, **kwargs)

    monkeypatch.setattr(store, "_save_bindings", delayed)
    storing = asyncio.create_task(handle_photo(late, ctx))
    await asyncio.wait_for(writing.wait(), 5)
    editing = asyncio.create_task(handle_edited_message(edit, SectorContext(ctx.application, chat_id=1)))
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(storing, editing), 10)

    assert ctx.bot_llm.call_count == calls_before
    assert not late.effective_message.shown() and not edit.effective_message.shown()
    fresh = await boot()
    await handle_edited_message(edit, fresh)
    assert fresh.is_processed(edit) and fresh.bot_llm.call_count == 0
    assert any(message.content == "testuser: @testbot corrected caption" for message in fresh.chat_message_history)


@pytest.mark.parametrize("during_download", [False, True])
async def test_queued_photo_replaced_by_document_extracts_latest_file_once(
    boot, make_update, make_photo, make_document, monkeypatch, during_download
):
    ctx = await boot()
    ctx.settings.default_model_vision = True
    photo = make_photo()
    original = make_update(text=None, photos=[photo], message_id=25, thread_id=7)
    original.update_id = 101
    await bind_update(ctx, original)
    ctx.chat_autoreply_mode = False
    document = make_document(data=b"replacement contents", file_name="notes.txt")
    edit = make_update(text=None, document=document, message_id=25, thread_id=7)
    edit.update_id = 102
    edit.edited_message, edit.message = edit.message, None

    started, release = asyncio.Event(), asyncio.Event()

    async def download(messages, settings, **kwargs):
        started.set()
        await release.wait()
        return await load_photos(messages, settings, **kwargs)

    monkeypatch.setattr("sector_ai.media.load_photos", download)
    async with ctx.conversation_lock:
        storing = asyncio.create_task(handle_photo(original, ctx))
        await asyncio.sleep(0)
        if not during_download:
            await asyncio.wait_for(handle_edited_message(edit, SectorContext(ctx.application, chat_id=1)), 5)
    if during_download:
        await asyncio.wait_for(started.wait(), 5)
        await handle_edited_message(edit, SectorContext(ctx.application, chat_id=1))
    release.set()
    await asyncio.wait_for(storing, 5)

    fresh = await boot()
    await handle_photo(original, fresh)
    await handle_edited_message(edit, fresh)
    (saved,) = fresh.chat_message_history
    assert fresh.is_processed(original) and fresh.is_processed(edit)
    assert not saved.additional_kwargs.get("images")
    (record,) = saved.additional_kwargs["documents"]
    assert record["status"] == "extracted" and record["text"] == "replacement contents"
    assert len(photo.downloads) == int(during_download)
    assert len(document.downloads) == 1


async def test_album_replacement_reuses_sibling_download_and_rechecks_byte_budget(boot, topic_photo, monkeypatch):
    ctx = await boot()
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = True
    tasks = []
    ctx.application.create_task = lambda coro, **kw: tasks.append(coro)
    first = topic_photo(25, 101, "A", album="edited")
    second = topic_photo(26, 102, "BC", album="edited")
    edit = topic_photo(25, 103, "XYZ", album="edited", edited=True)
    for message in (first.effective_message, second.effective_message, edit.effective_message):
        message.photo[0].file_size = 0  # Telegram did not declare the sizes.
    monkeypatch.setattr("sector_ai.images.MAX_ALBUM_BYTES", 4)
    await handle_photo(first, ctx)
    await handle_photo(second, SectorContext(ctx.application, chat_id=1))
    ctx.chat_autoreply_mode = False

    # The original pass fits (1+2). While it fetches the second member, the
    # first becomes 3 bytes. The unchanged second member no longer fits.
    sibling = second.effective_message.photo[0]
    get_file = sibling.get_file

    async def fetch_after_edit(**kwargs):
        await handle_edited_message(edit, SectorContext(ctx.application, chat_id=1))
        return await get_file(**kwargs)

    sibling.get_file = fetch_after_edit
    await asyncio.wait_for(tasks.pop(), 5)
    sibling.get_file = get_file
    fresh = await boot()
    await handle_edited_message(edit, fresh)
    (saved,) = fresh.chat_message_history
    replaced, kept = saved.additional_kwargs["images"]
    assert replaced["id"] == "XYZ" and replaced["data"] == "WFla"
    assert kept["id"] == "BC" and "data" not in kept and kept["status"] == "failed"
    assert len(sibling.downloads) == len(edit.effective_message.photo[0].downloads) == 1
    assert fresh.is_processed(edit)
    # Replying to the over-budget member must not restore the same pixels
    # alongside the replacement that exhausted the album's budget.
    assert not await fresh.refresh_replied_media(second.effective_message)
    assert not fresh.media_available(26)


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


@pytest.fixture
def queue_album_with_video(topic_photo, make_update):
    async def queue(ctx, *, replace_both=False):
        ctx.settings.default_model_vision = True
        ctx.settings.album_wait = 0
        held = []
        ctx.application.create_task = lambda coro, **kw: held.append(coro)
        first = topic_photo(25, 101, "A", album="revised")
        second = topic_photo(26, 102, "B", album="revised")
        await handle_photo(first, ctx)
        await handle_photo(second, ctx)
        ctx.chat_autoreply_mode = False
        for identifier in [25, 26] if replace_both else [25]:
            video = make_update(text=None, message_id=identifier, thread_id=7)
            video.message.video = SimpleNamespace(file_unique_id=f"video-{identifier}")
            video.message.media_group_id = "revised"
            video.update_id = identifier + 100
            video.edited_message, video.message = video.message, None
            await handle_edited_message(video, ctx)
        return first, second, held.pop()

    return queue


@pytest.mark.parametrize("replace_both", [False, True])
async def test_captionless_album_video_keeps_its_member_slot_in_memory(
    make_context, queue_album_with_video, replace_both
):
    ctx = make_context()
    first, _, flush = await queue_album_with_video(ctx, replace_both=replace_both)
    await asyncio.wait_for(flush, 5)
    (saved,) = ctx.chat_message_history
    assert saved.additional_kwargs["album_message_ids"] == [25, 26]
    video, sibling = saved.additional_kwargs["images"]
    assert video == {"type": "non_image"}
    assert not ctx.media_available(25)
    assert not await ctx.refresh_replied_media(first.effective_message)
    assert not first.effective_message.photo[0].downloads
    assert ctx.media_available(26) == (not replace_both)
    rendered = render_metadata(saved).content
    if replace_both:
        assert sibling == video
        assert "[photo" not in rendered
    else:
        assert sibling["id"] == "B" and sibling["data"] == "Qg=="
        assert "[album member: non-image media]\n[photo, 1280x960: attached]" in rendered


async def test_cold_sibling_edit_after_queued_photo_becomes_video(boot, topic_photo, queue_album_with_video):
    ctx = await boot()
    first, _, flush = await queue_album_with_video(ctx)
    await asyncio.wait_for(flush, 5)
    fresh = await boot()
    await bind_update(fresh, first)
    assert not fresh.media_available(25) and fresh.media_available(26)

    edit = topic_photo(26, 150, "C", album="revised", edited=True)
    await handle_edited_message(edit, fresh)
    restarted = await boot()
    await handle_edited_message(edit, restarted)
    saved, correction = restarted.chat_message_history
    assert event_payload(correction)["message_id"] == 26
    assert saved.additional_kwargs["album_message_ids"] == [25, 26]
    video, sibling = saved.additional_kwargs["images"]
    assert video == {"type": "non_image"}
    assert sibling["id"] == "C" and sibling["data"] == "Qw=="
    assert not restarted.media_available(25) and restarted.media_available(26)
    assert len(edit.effective_message.photo[0].downloads) == 1


async def test_queued_reply_cannot_restore_album_photo_from_before_edit(
    boot, topic_photo, make_update, queue_album_with_video
):
    from sector_ai.__main__ import handle_message

    ctx = await boot("One reply.")
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.agent_tools_enabled = False
    _, second, flush = await queue_album_with_video(ctx)
    ctx.chat_autoreply_mode = True
    reply = make_update(text="@testbot describe this", message_id=27, thread_id=7, reply_to_message=second.message)
    reply.update_id = 149
    answering = asyncio.create_task(handle_message(reply, SectorContext(ctx.application, chat_id=1)))
    await asyncio.sleep(0)  # The reply quotes B and is waiting for the album.
    edit = topic_photo(26, 150, "C", album="revised", edited=True)
    edit.effective_message.photo[0].get_file = AsyncMock(side_effect=NetworkError("download interrupted"))
    await handle_edited_message(edit, ctx)
    await asyncio.wait_for(asyncio.gather(flush, answering), 5)
    edit.effective_message.photo[0].get_file.assert_awaited_once()

    restarted = await boot()
    await handle_edited_message(edit, restarted)
    saved = restarted.chat_message_history[0]
    assert saved.additional_kwargs["album_message_ids"] == [25, 26]
    video, photo = saved.additional_kwargs["images"]
    assert video == {"type": "non_image"}
    assert photo["id"] == "C" and photo["status"] == "failed" and "data" not in photo
    assert restarted.is_processed(edit) and not second.message.photo[0].downloads
    assert reply.message.shown() == ["One reply."]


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


async def test_cold_photo_to_document_edit_replaces_pixels_with_extracted_text(
    boot, topic_photo, make_document, make_update
):
    first = await boot()
    first.settings.default_model_vision = True
    original = topic_photo(25, 101, "A", "old photo")
    await bind_update(first, original)
    first.chat_autoreply_mode = False
    await handle_photo(original, first)
    assert first.chat_message_history[0].additional_kwargs["images"][0]["data"] == "QQ=="

    document = make_document(data=b"replacement contents", file_name="notes.txt")
    edit = make_update(text=None, document=document, message_id=25, thread_id=7)
    edit.update_id = 102
    edit.edited_message, edit.message = edit.message, None
    second = await boot()
    await handle_edited_message(edit, second)

    third = await boot()
    await handle_edited_message(edit, third)
    saved, correction = third.chat_message_history
    assert "images" not in saved.additional_kwargs and "media_pending" not in saved.additional_kwargs
    (record,) = saved.additional_kwargs["documents"]
    assert record["status"] == "extracted" and record["text"] == "replacement contents"
    assert event_payload(correction)["document_replaced"] and third.is_processed(edit)
    assert len(document.downloads) == 1

    # Editing the same message back into a photo must also remove the old text.
    back = topic_photo(25, 103, "B", edited=True)
    await handle_edited_message(back, third)
    saved = third.chat_message_history[0]
    assert "documents" not in saved.additional_kwargs
    assert saved.additional_kwargs["images"][0]["data"] == "Qg=="


@pytest.mark.parametrize("reported_size", [0, 2])
async def test_cold_album_edit_budgets_replacement_against_retained_siblings(
    boot, topic_photo, monkeypatch, reported_size
):
    first = await boot()
    first.settings.album_wait = 0
    first.settings.default_model_vision = True
    monkeypatch.setattr("sector_ai.images.MAX_PHOTO_BYTES", 2)
    monkeypatch.setattr("sector_ai.images.MAX_ALBUM_BYTES", 4)
    held = []
    first.application.create_task = lambda coro, **kw: held.append(coro)
    for message_id, data in enumerate(("A", "B", "CC"), 25):
        member = topic_photo(message_id, 100 + message_id, data, "album" if message_id == 25 else None, album="g")
        member.effective_message.photo[0].file_size = len(data)
        await handle_photo(member, first)
    first.chat_autoreply_mode = False
    await asyncio.wait_for(held.pop(), 5)
    original_images = first.chat_message_history[0].additional_kwargs["images"]
    assert all(image.get("data") for image in original_images)

    edit = topic_photo(26, 200, "DD", album="g", edited=True)
    edited_size = edit.effective_message.photo[0]
    edited_size.file_size = reported_size
    second = await boot()
    await handle_edited_message(edit, second)

    third = await boot()
    await handle_edited_message(edit, third)
    saved, correction = third.chat_message_history
    left, replaced, right = saved.additional_kwargs["images"]
    assert (left, right) == (original_images[0], original_images[2])
    assert replaced["id"] == "DD" and replaced["status"] == "failed" and "data" not in replaced
    assert saved.additional_kwargs["album_message_ids"] == [25, 26, 27]
    assert event_payload(correction)["photo_replaced"] and third.is_processed(edit)
    assert len(edited_size.downloads) == int(not reported_size)


async def test_cold_album_photo_to_video_keeps_sibling_in_its_slot(boot, topic_photo, make_update):
    first = await boot()
    first.settings.default_model_vision = True
    first.settings.album_wait = 0
    held = []
    first.application.create_task = lambda coro, **kw: held.append(coro)
    await handle_photo(topic_photo(25, 101, "A", album="g"), first)
    await handle_photo(topic_photo(26, 102, "B", "album caption", album="g"), first)
    first.chat_autoreply_mode = False
    await asyncio.wait_for(held.pop(), 5)

    video = make_update(text=None, message_id=25, thread_id=7)
    video.message.media_group_id = "g"
    video.message.video = SimpleNamespace(file_unique_id="video")
    video.update_id = 103
    video.edited_message, video.message = video.message, None
    await handle_edited_message(video, await boot())

    next_edit = topic_photo(26, 104, "C", "updated caption", album="g", edited=True)
    third = await boot()
    await handle_edited_message(next_edit, third)
    saved = third.chat_message_history[0]
    assert saved.additional_kwargs["album_message_ids"] == [25, 26]
    non_image, sibling = saved.additional_kwargs["images"]
    assert non_image == {"type": "non_image"}
    assert sibling["id"] == "C" and sibling["data"] == "Qw=="
    assert saved.content == "testuser: updated caption"
    assert third.is_processed(video) and third.is_processed(next_edit)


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
    async with second.bot_data["chat_store"].chat_admission[1]:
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
    older = text_update("first correction", edited=True, thread=7, update_id=101)
    newer = text_update("latest correction", edited=True, thread=7, update_id=102)
    unchanged = text_update("latest correction", edited=True, thread=7, update_id=104)
    intervening = text_update("stale correction", edited=True, thread=7, update_id=103)
    await bind_update(ctx, original)
    async with ctx.conversation_lock:
        storing = asyncio.create_task(run_agent(original, ctx, engage=False, debounce=True))
        await asyncio.sleep(0)
        for edit in (older, newer, unchanged, intervening, older):
            await handle_edited_message(edit, SectorContext(ctx.application, chat_id=1))
        assert not ctx.is_processed(unchanged)
        assert "message_edits" not in ctx.conversation_data
    await storing
    fresh = await boot()
    await bind_update(fresh, original)
    assert all(fresh.is_processed(edit) for edit in (older, newer, unchanged))
    for edit in (unchanged, intervening):
        await handle_edited_message(edit, fresh)
    assert [m.content for m in fresh.chat_message_history] == ["alice: latest correction"]
    assert fresh.conversation_data["message_edits"][10]["sequence"] == 104


async def test_passive_unchanged_edit_blocks_intervening_snapshot_after_restart_and_clear(boot, make_update):
    from sector_ai.chat_events import handle_message_edit

    ctx = await boot()
    await run_agent(text_update(thread=7), ctx, engage=False)
    first = text_update("No question", edited=True, thread=7, update_id=102)
    unchanged = text_update("No question", edited=True, thread=7, update_id=104)
    late = text_update("@testbot stale question", edited=True, thread=7, update_id=103)
    assert await handle_message_edit(first, ctx)
    assert not await handle_message_edit(unchanged, ctx)

    fresh = await boot()
    await bind_update(fresh, late)
    assert fresh.is_processed(unchanged)
    assert not await handle_message_edit(late, fresh)
    assert not await handle_message_edit(unchanged, fresh)
    assert fresh.chat_message_history[0].content == "alice: No question"
    assert len(fresh.chat_message_history) == 2

    await clear_cmd(make_update(text="/clear", message_id=11, thread_id=7), fresh)
    restarted = await boot()
    for edit in (unchanged, late):
        assert not await handle_message_edit(edit, restarted)
    assert restarted.chat_message_history == []
    assert restarted.message_route(10) is None
    assert restarted.bot_llm.call_count == 0


@pytest.mark.parametrize("arrival", ["cold", "warm", "late album member"])
async def test_reaction_to_a_queued_topic_message_survives_restart(boot, monkeypatch, topic_photo, arrival):
    ctx = await boot()
    if arrival == "late album member":
        await load_topic(ctx, 7)
        ctx.bind_topic(7)
        ctx.conversation_data["album_expiries"] = {"flushed": time.time() + 120}
        await persist(ctx)
        ctx = await boot()
        original = topic_photo(10, 502, "late-photo", "original", album="flushed")
        ingest = handle_photo(original, ctx)
    else:
        original = text_update(thread=7)
        ingest = run_agent(original, ctx, engage=False)
    await load_topic(ctx, 0)
    if arrival == "warm":
        await load_topic(ctx, 7)
    ctx.bind_topic(7)
    store = ctx.bot_data["chat_store"]
    # The message has no SQL address yet. An unrelated write can hold up a
    # cold topic load, and a previous turn can hold up ingestion in a warm one.
    monkeypatch.setattr(store, "route", AsyncMock(return_value=None))
    async with ctx.conversation_lock, store.lock:
        queued = asyncio.create_task(ingest)
        await asyncio.sleep(0)
        reaction = asyncio.create_task(
            handle_message_reaction(reaction_count_update(message_id=10, reactions=[("👍", 1)]), ctx)
        )
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(queued, reaction), 5)
    fresh = await boot()
    await bind_update(fresh, original)
    assert "original" in fresh.chat_message_history[0].content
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

    third = await boot("More detail.")
    # The follow-up spends its button when it records the press.
    follow_up = AsyncMock(side_effect=_run_follow_up)
    monkeypatch.setattr("sector_ai.interactions._run_follow_up", follow_up)
    query = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    await handle_interaction_callback(query, third)
    follow_up.assert_awaited_once()
    assert find_open_poll(third) is None
    await handle_poll_result(poll_update(update_id=602), third)
    events = [event_payload(msg)["event"] for msg in third.chat_message_history if msg.name == "telegram_event"]
    assert events == ["poll_vote", "poll_closed", "button_pressed"]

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
    window = first.chat_data["topics"][7]["album_expiries"]["album"]
    # Nothing answered the album (autoreply is off): a late item is judged, silently.
    assert window["until"] > time.time() and window["answered"] is False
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
    first = await boot("More detail.")
    await bind_update(first, text_update(thread=7))
    registry = interaction_registry(first)
    delete = (InteractionAction("Delete", "delete"),)
    active = registry.add(state_for(thread_id=7, message_id=51, actions=delete, created_at=registry.now()))
    actions = delete if spent_action == "unconfirmed-delete" else None
    spent = registry.add(state_for(thread_id=7, actions=actions, created_at=registry.now()))
    await persist(first)
    # The follow-up spends its button when it records the press.
    follow_up = AsyncMock(side_effect=run_agent)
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


async def test_clear_sent_during_a_delete_waits_for_it_and_forgets_its_event(boot, make_update, recording_message):
    """A /clear sent while a Delete is still deleting runs after it, in arrival order.

    The Delete was pressed first: it deletes every part (the deletion itself
    stays done) and records its event; the /clear then forgets that event
    with the conversation (rule 1), and its receipt with it.
    """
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
    clearing = None
    try:
        await asyncio.wait_for(sending.wait(), 5)
        clearing = asyncio.create_task(
            clear_cmd(make_update(text="/clear", thread_id=7), SectorContext(first.application, chat_id=1))
        )
        for _ in range(50):
            await asyncio.sleep(0)
        assert not clearing.done()  # It waits for the Delete sent before it.
    finally:
        release.set()
        await deleting
    await asyncio.wait_for(clearing, 5)
    assert [call.kwargs["message_id"] for call in first.bot.delete_message.await_args_list] == [49, 50]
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
        main([])
    # The Compose start step: memory-only configuration is not an error there.
    main(["--if-configured"])
    assert not (tmp_path / "chat.db").exists()
    (tmp_path / ".env").write_text("SECTOR_AI_DATABASE_URL=sqlite:///chat.db\n")
    main(["--if-configured"])
    with sqlite3.connect("file:chat.db?mode=ro", uri=True) as conn:
        assert conn.execute("select version_num from alembic_version").fetchone() == ("0003_skills",)
    main([])
    # The bot's settings accept the name in any case, with the last spelling winning.
    (tmp_path / ".env").write_text("SECTOR_AI_DATABASE_URL=sqlite:///old.db\nsector_ai_database_url=sqlite:///new.db\n")
    main(["--if-configured"])
    assert (tmp_path / "new.db").exists()
    assert not (tmp_path / "old.db").exists()
    monkeypatch.setenv("SECTOR_AI_DATABASE_URL", "mysql://user:private@host/chat")
    with pytest.raises(SystemExit, match="Chat database migration failed") as error:
        main([])
    assert "private" not in str(error.value)


def test_erase_chat_cli_takes_negative_ids_and_requires_a_migrated_database(monkeypatch, tmp_path, capsys):
    from sector_ai.storage.erase import main as erase
    from sector_ai.storage.migrate import main as migrate

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SECTOR_AI_DATABASE_URL", raising=False)
    (tmp_path / ".env").write_text("SECTOR_AI_DATABASE_URL=sqlite:///chat.db\n")
    with pytest.raises(SystemExit, match="sector-ai-migrate"):
        erase(["-1001234567890"])
    migrate([])
    erase(["-1001234567890", "--bot-id", "10"])
    assert "Erased chat -1001234567890: 0 sector_messages" in capsys.readouterr().out


async def test_concurrent_migrations_of_one_sqlite_file_both_succeed(tmp_path):
    """Two deployments sharing a database may migrate at once: the second must wait, not fail."""
    import sys

    from alembic import command

    from sector_ai.storage.migrate import config, engine_for

    url = f"sqlite:///{tmp_path / 'shared.db'}"
    engine = engine_for(url)
    try:
        async with engine.begin() as conn:

            def first_revision(connection):
                cfg = config()
                cfg.attributes["connection"] = connection
                command.upgrade(cfg, "0001_chat")

            await conn.run_sync(first_revision)
    finally:
        await engine.dispose()
    # Each process pauses after first reading the revision until the other has
    # read it too. Without an up-front write lock both read, then one fails to
    # upgrade its read lock; with it, the second waits at BEGIN (so the pause
    # times out) and then finds the schema at head.
    script = """
import sys, time
from pathlib import Path
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sector_ai.storage.migrate import main

paused = []

@event.listens_for(Engine, "after_cursor_execute")
def overlap(conn, cursor, statement, *args):
    if not paused and "alembic_version" in statement and statement.lstrip().upper().startswith("SELECT"):
        paused.append(True)
        Path(sys.argv[1]).touch()
        deadline = time.monotonic() + 1.5
        while not Path(sys.argv[2]).exists() and time.monotonic() < deadline:
            time.sleep(0.01)

main([])
"""

    async def migrate(own, other):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            str(tmp_path / own),
            str(tmp_path / other),
            cwd=tmp_path,
            env={**os.environ, "SECTOR_AI_DATABASE_URL": url},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, error = await process.communicate()
        return process.returncode, error.decode()

    assert await asyncio.gather(migrate("a", "b"), migrate("b", "a")) == [(0, ""), (0, "")]


@pytest.mark.parametrize("command", ["/clear", "/system"])
async def test_resetting_the_prompt_follows_a_later_default_after_restart(boot, make_update, command):
    first = await boot()
    first.settings.admin_user_ids = [99]
    await system_prompt_cmd(make_update(text="/system Be terse.", message_id=39, thread_id=7), first)
    reset = clear_cmd if command == "/clear" else system_prompt_cmd
    await reset(make_update(text=command, message_id=40, thread_id=7), first)
    # The operator (or a release) changes the default, then restarts.
    settings = first.settings
    settings.system_prompts = settings.system_prompts.model_copy(update={"default": "New default prompt."})
    second = await boot()
    await load_topic(second, 7)
    second.bind_topic(7)
    assert second.chat_system_prompt == "New default prompt."


async def test_schema_module_matches_migrations(database_url):
    """schema.py and the Alembic revisions are written separately; autogenerate relies on them agreeing."""
    from alembic.autogenerate import compare_metadata
    from alembic.runtime.migration import MigrationContext

    from sector_ai.storage.migrate import engine_for
    from sector_ai.storage.schema import metadata

    await upgrade(database_url)
    engine = engine_for(database_url)
    try:
        async with engine.connect() as conn:
            diff = await conn.run_sync(
                lambda sync: compare_metadata(MigrationContext.configure(sync, opts={"compare_type": True}), metadata)
            )
    finally:
        await engine.dispose()
    assert diff == []


async def test_upgrade_from_first_revision_keeps_history(tmp_path, make_context):
    import sqlalchemy as sa
    from alembic import command

    from sector_ai.storage.migrate import config, engine_for

    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = engine_for(url)
    try:
        async with engine.begin() as conn:

            def first_revision(connection):
                cfg = config()
                cfg.attributes["connection"] = connection
                command.upgrade(cfg, "0001_chat")

            await conn.run_sync(first_revision)
            await conn.execute(
                sa.text("insert into sector_chats (bot_id, chat_id, body) values (10, 1, :body)"),
                {
                    "body": json.dumps(
                        {"v": 1, "data": {"message_routes": [], "shared_chat_events": [], "svg_size": 77}}
                    )
                },
            )
    finally:
        await engine.dispose()
    store = ChatStore(url, 10)
    ctx = make_context()
    try:
        with pytest.raises(RuntimeError, match="sector-ai-migrate"):
            await store.start(ctx.bot_data)
        await upgrade(url)
        await store.start(ctx.bot_data)
        await store.load(ctx, 0)
        assert ctx.chat_data["svg_size"] == 77
        ctx.chat_message_history.append(HumanMessage(content="after upgrade"))
        await store.save(ctx)
    finally:
        await store.engine.dispose()


@pytest.mark.parametrize("buttons_only", [False, True], ids=["history", "buttons"])
async def test_newer_process_fences_out_an_older_writer(boot, buttons_only):
    first = await boot()
    await run_agent(text_update(thread=7), first, engage=False)
    second = await boot()  # Starts while the first process is still running.
    first.chat_message_history.append(HumanMessage(content="stale writer"))
    with pytest.raises(RuntimeError, match="another process"):
        await persist(first, buttons_only=buttons_only)
    assert first.bot_data["chat_store"].failed
    with pytest.raises(RuntimeError, match="restart"):
        await run_agent(text_update("after takeover", thread=7, message_id=13, update_id=503), first, engage=False)

    await run_agent(text_update("current", thread=7, message_id=14, update_id=504), second, engage=False)
    third = await boot()
    await load_topic(third, 7)
    third.bind_topic(7)
    assert [m.content for m in third.chat_message_history] == ["alice: original", "alice: current"]


async def wait_until_blocked(url):
    """Return once a transaction waits on a PostgreSQL lock; SQLite's busy wait cannot be observed, so pause."""
    import sqlalchemy as sa

    from sector_ai.storage.migrate import engine_for

    if not url.startswith("postgresql"):
        await asyncio.sleep(0.3)
        return
    engine = engine_for(url)
    try:
        for _ in range(200):
            async with engine.connect() as conn:
                waiting = await conn.scalar(
                    sa.text(
                        "select count(*) from pg_stat_activity"
                        " where datname = current_database() and wait_event_type = 'Lock'"
                    )
                )
            if waiting:
                return
            await asyncio.sleep(0.025)
    finally:
        await engine.dispose()
    raise AssertionError("No transaction is waiting for the owner row")


async def test_takeover_waits_for_an_in_flight_write(boot, database_url, monkeypatch):
    """The fence locks the owner row, so a claim cannot slip between an old writer's check and its commit."""
    first = await boot()
    await bind_update(first, text_update(thread=7))
    store = first.bot_data["chat_store"]
    inside, release, claiming = asyncio.Event(), asyncio.Event(), asyncio.Event()
    save_bindings = store._save_bindings
    claim_owner = ChatStore._claim_owner

    async def paused(*args, **kwargs):
        inside.set()
        await release.wait()
        return await save_bindings(*args, **kwargs)

    async def announced(self, conn):
        claiming.set()
        return await claim_owner(self, conn)

    monkeypatch.setattr(store, "_save_bindings", paused)
    monkeypatch.setattr(ChatStore, "_claim_owner", announced)
    first.chat_message_history.append(HumanMessage(content="in flight"))
    writing = asyncio.create_task(persist(first))
    await inside.wait()  # Fenced, rows written, not yet committed.
    starting = asyncio.create_task(boot())
    await claiming.wait()
    await wait_until_blocked(database_url)
    assert not starting.done()
    release.set()
    await writing
    second = await starting
    await load_topic(second, 7)
    second.bind_topic(7)
    assert [m.content for m in second.chat_message_history] == ["in flight"]
    first.chat_message_history.append(HumanMessage(content="after takeover"))
    with pytest.raises(RuntimeError, match="another process"):
        await persist(first)


async def test_simultaneous_first_starts_both_succeed_and_the_later_claim_wins(database_url, make_context, monkeypatch):
    await upgrade(database_url)
    bot_id = uuid4().int % (1 << 60)
    contexts = [make_context(), make_context()]
    stores = [ChatStore(database_url, bot_id), ChatStore(database_url, bot_id)]
    claimed, release, second_claiming = asyncio.Event(), asyncio.Event(), asyncio.Event()
    claim_owner = ChatStore._claim_owner

    async def interleaved(self, conn):
        if self is stores[0]:
            await claim_owner(self, conn)
            claimed.set()
            await release.wait()  # Keep the first claim uncommitted.
        else:
            second_claiming.set()
            await claim_owner(self, conn)

    monkeypatch.setattr(ChatStore, "_claim_owner", interleaved)
    try:
        first = asyncio.create_task(stores[0].start(contexts[0].bot_data))
        await claimed.wait()
        second = asyncio.create_task(stores[1].start(contexts[1].bot_data))
        await second_claiming.wait()
        await wait_until_blocked(database_url)
        assert not second.done()
        release.set()
        await asyncio.gather(first, second)
        outcomes = []
        for store, ctx in zip(stores, contexts, strict=True):
            ctx.bot_data["chat_store"] = store
            await store.load(ctx, 0)
            ctx.chat_message_history.append(HumanMessage(content="write"))
            try:
                await store.save(ctx)
                outcomes.append("saved")
            except RuntimeError as error:
                assert "another process" in str(error)
                outcomes.append("fenced")
        # The later claim owns the database; nothing depends on scheduling.
        assert outcomes == ["fenced", "saved"]
    finally:
        for store in stores:
            await store.engine.dispose()


async def test_erase_chat_leaves_nothing_of_that_chat_and_fences_the_running_bot(boot, database_url):
    from sector_ai.storage.erase import erase_chat

    first = await boot()
    await run_agent(text_update(thread=7), first, engage=False)
    # Escaped NULs and lone surrogates are valid payloads that PostgreSQL's JSON operators reject.
    awkward = "question \x00 \ud800"
    first.bot_data["tracked_polls"]["erased"] = {"chat_id": 1, "thread_id": 7, "question": awkward}
    first.bot_data["delete_receipts"]["receipt"] = {"chat_id": 1, "thread_id": 7}
    interaction_registry(first).add(state_for(thread_id=7, created_at=time.time()))
    await persist(first)
    other = SectorContext(first.application, chat_id=2)
    await load_topic(other, 0)
    other.bind_topic(0)
    other.chat_message_history.append(HumanMessage(content="other chat"))
    other.bot_data["tracked_polls"]["kept"] = {"chat_id": 2, "thread_id": 0, "question": awkward}
    await persist(other)
    store = first.bot_data["chat_store"]

    counts = await erase_chat(database_url, 1, store.bot_id)
    assert counts["sector_messages"] == 1
    assert counts["sector_bindings"] == 3
    first.chat_message_history.append(HumanMessage(content="from memory"))
    with pytest.raises(RuntimeError, match="another process"):
        await persist(first)

    fresh = await boot()
    assert list(fresh.bot_data["tracked_polls"]) == ["kept"]
    assert fresh.bot_data["tracked_polls"]["kept"]["question"] == awkward
    assert not fresh.bot_data["delete_receipts"]
    assert not interaction_registry(fresh).delivered_states()
    await load_topic(fresh, 7)
    fresh.bind_topic(7)
    assert not fresh.chat_message_history
    assert not fresh.chat_data.get("message_routes")
    kept = SectorContext(fresh.application, chat_id=2)
    await load_topic(kept, 0)
    kept.bind_topic(0)
    assert [m.content for m in kept.chat_message_history] == ["other chat"]


async def test_payloads_round_trip_any_unicode_and_non_finite_metadata(boot):
    first = await boot()
    await bind_update(first, text_update(thread=7))
    text = "emoji 😀, CJK 漢字, lone surrogate \ud800, NUL \x00"
    first.chat_message_history.extend(
        [
            HumanMessage(content=text),
            AIMessage(
                content="ok",
                additional_kwargs={"nested": {"values": [float("inf"), 1.5]}},
                response_metadata={"score": float("nan")},
            ),
        ]
    )
    await persist(first)
    fresh = await boot()
    await load_topic(fresh, 7)
    fresh.bind_topic(7)
    human, ai = fresh.chat_message_history
    assert human.content == text
    assert ai.additional_kwargs["nested"] == {"values": [None, 1.5]}
    assert ai.response_metadata["score"] is None
    # Saving again finds nothing changed: non-finite values cannot defeat the diff.
    store = fresh.bot_data["chat_store"]
    before = dict(store.topics[1, 7].entries)
    await persist(fresh)
    assert store.topics[1, 7].entries == before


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
    from sector_ai.__main__ import STORAGE_STOPPED, start_storage, stop_storage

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
    assert STORAGE_STOPPED not in app.bot_data
    # A store that stopped polling leaves a marker so main() exits non-zero.
    await start_storage(app)
    app.bot_data["chat_store"].failed = True
    await stop_storage(app)
    assert app.bot_data[STORAGE_STOPPED] is True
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
