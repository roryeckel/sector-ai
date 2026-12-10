"""Handler ordering across /clear, album edits and replayed updates, through the real handlers."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from telegram import Update

import sector_ai.agent as agent_module
from sector_ai.__main__ import handle_message
from sector_ai.admin import clear_cmd
from sector_ai.agent import run_agent
from sector_ai.chat_events import handle_chat_event, handle_edited_message, handle_message_reaction
from sector_ai.images import handle_photo
from sector_ai.sector_context import SectorContext
from sector_ai.storage.hooks import bind_update, persist
from tests.test_additional_events import (
    CHAT,
    USER,
    reaction_count_update,
    reaction_emoji,
    reaction_update,
    text_update,
)
from tests.test_persistence import boot, database_url, topic_photo

# Shared fixtures, injected by name: both backends through ``database_url``.
FIXTURES = (boot, database_url, topic_photo)
CLEARED = "Cleared context and set the default system prompt."


def handler(ctx):
    """A fresh per-update context, as python-telegram-bot builds one for each handler call."""
    return SectorContext(ctx.application, chat_id=1)


def image_ids(messages) -> set[str]:
    return {
        block["extras"]["id"]
        for message in messages
        if isinstance(message.content, list)
        for block in message.content
        if block.get("type") == "image"
    }


def stored_image_ids(history) -> list[str]:
    return [image.get("id") for item in history for image in item.additional_kwargs.get("images") or []]


@pytest.mark.parametrize(
    ("text", "clear", "decision", "answered"),
    [
        pytest.param("@testbot hello", True, None, True, id="mention-after-clear"),
        pytest.param("ok thanks", True, False, False, id="same-sender-after-clear-declines"),
        pytest.param("ok thanks", True, True, True, id="same-sender-after-clear-accepts"),
        pytest.param("ok thanks", False, None, True, id="no-clear-inherits"),
    ],
)
async def test_takeover_inherits_nothing_across_a_queued_clear(
    boot, make_update, make_photo, recording_message, monkeypatch, text, clear, decision, answered
):
    """A message after a queued /clear may supersede the pre-clear answer, but must not inherit it.

    It is kept as post-clear input, and decides for itself against the cleared
    conversation: the pre-clear reply target (a photo) never returns to the
    prompt or the database, and the pre-clear engagement does not answer it.
    Without a clear in between, the takeover still inherits both.
    """
    ctx = await boot(*(["Post-clear answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 2
    photo = recording_message(photos=[make_photo(file_unique_id="PRE-CLEAR", data=b"pre-clear pixels")])
    photo.message_id, photo.message_thread_id = 5, 7
    question = make_update(text="@testbot what is in this photo?", reply_to_message=photo, message_id=10, thread_id=7)
    question.update_id = 101
    reset = make_update(text="/clear", message_id=11, thread_id=7)
    reset.update_id = 102
    later = make_update(text=text, message_id=12, thread_id=7)
    later.update_id = 103
    await bind_update(ctx, question)

    decisions = []

    async def should_respond(update, context):
        # The history this decision sees, by message ID.
        decisions.append(
            [item.additional_kwargs.get("telegram", {}).get("message_id") for item in context.chat_message_history]
        )
        return decision

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    preparing = asyncio.Event()
    compact = SectorContext.maybe_compact

    async def hold_first_answer(self, *args, **kwargs):
        # The pre-clear answer is engaged and preparing, before its reply
        # target is put in the prompt; nothing has been sent yet.
        if not preparing.is_set():
            preparing.set()
            await asyncio.Future()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_first_answer)
    handlers = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(preparing.wait(), 5)
    if clear:
        handlers.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        for _ in range(100):
            if ctx.conversation_data.get("pending_history_resets"):
                break
            await asyncio.sleep(0)
        assert ctx.conversation_data.get("pending_history_resets"), "the /clear must arrive before the next message"
    handlers.append(asyncio.create_task(handle_message(later, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*handlers), 10)

    assert not question.message.shown()
    assert reset.message.shown() == ([CLEARED] if clear else [])
    assert later.message.shown() == (["Post-clear answer"] if answered else [])
    if clear:
        # Its own decision, on the cleared conversation holding only itself;
        # a mention needs no model decision.
        assert decisions == ([[12]] if decision is not None else [])
    else:
        assert decisions == []
    if answered:
        assert image_ids(ctx.bot_llm.received[-1]) == (set() if clear else {"PRE-CLEAR"})
    restored = await boot()
    await bind_update(restored, later)
    history = restored.chat_message_history
    assert any(item.type == "ai" for item in history) == answered
    if clear:
        assert [item.additional_kwargs["telegram"]["message_id"] for item in history if item.type == "human"] == [12]
        assert "PRE-CLEAR" not in stored_image_ids(history)
        assert not restored.media_available(5)
    else:
        assert "PRE-CLEAR" in stored_image_ids(history)


async def test_album_answer_restarted_by_a_member_edit_owns_sibling_edits(boot, topic_photo, monkeypatch):
    """An edit restart of an album answer tracks every member, so a sibling's edit restarts it again."""
    ctx = await boot(*(["Answer about the newest photos"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = True
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(25, 101, "imageA", "@testbot describe", album="g")
    second = topic_photo(26, 102, "imageB", album="g")
    await handle_photo(first, ctx)
    await handle_photo(second, handler(ctx))
    entered = [asyncio.Event(), asyncio.Event()]
    releases = [asyncio.Event(), asyncio.Event()]
    calls = []
    compact = SectorContext.maybe_compact

    async def hold_two_answers(self, *args, **kwargs):
        index = len(calls)
        calls.append(index)
        if index < 2:
            entered[index].set()
            await releases[index].wait()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_two_answers)
    original = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered[0].wait(), 5)
    # The caption edit restarts the album answer ...
    caption_edit = topic_photo(25, 103, "imageA", "@testbot describe both", album="g", edited=True)
    replacing = asyncio.create_task(handle_edited_message(caption_edit, handler(ctx)))
    await asyncio.wait_for(entered[1].wait(), 5)
    # ... and replacing the other photo before it answers must restart it again.
    sibling_edit = topic_photo(26, 104, "imageC", album="g", edited=True)
    applying = asyncio.create_task(handle_edited_message(sibling_edit, handler(ctx)))
    await asyncio.sleep(0)
    releases[1].set()
    await asyncio.wait_for(asyncio.gather(original, replacing, applying), 10)

    assert ctx.is_processed(sibling_edit)
    assert not first.message.shown() and not caption_edit.effective_message.shown()
    assert sibling_edit.effective_message.shown() == ["Answer about the newest photos"]
    assert image_ids(ctx.bot_llm.received[-1]) == {"imageA", "imageC"}
    restored = await boot()
    await bind_update(restored, first)
    album = next(item for item in restored.chat_message_history if item.additional_kwargs.get("album_message_ids"))
    assert [image["id"] for image in album.additional_kwargs["images"]] == ["imageA", "imageC"]


async def test_album_member_edits_are_ordered_per_message(boot, topic_photo):
    """An earlier edit of one member is not stale merely because another member was edited later."""
    ctx = await boot()
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = True
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    primary = topic_photo(25, 200, "a", "caption", album="g")
    member = topic_photo(26, 201, "b", album="g")
    await handle_photo(primary, ctx)
    await handle_photo(member, handler(ctx))
    ctx.chat_autoreply_mode = False
    await held.pop()
    edited_at = datetime.now(UTC) + timedelta(seconds=4)
    caption_edit = topic_photo(25, 203, "a", "new caption", album="g", edited=True)
    caption_edit.effective_message.edit_date = edited_at
    member_edit = topic_photo(26, 202, "new-b", album="g", edited=True)
    member_edit.effective_message.edit_date = edited_at - timedelta(seconds=3)
    stale_member_edit = topic_photo(26, 204, "old-b", album="g", edited=True)
    stale_member_edit.effective_message.edit_date = edited_at - timedelta(seconds=4)
    # Delivered out of order, the member's edit across a restart.
    await handle_edited_message(caption_edit, ctx)
    cold = await boot()
    await handle_edited_message(member_edit, cold)
    # The member's own older snapshot is still refused, by its own receipt.
    await handle_edited_message(stale_member_edit, cold)

    restored = await boot()
    await bind_update(restored, primary)
    album = restored.chat_message_history[0]
    assert "new caption" in album.content
    assert [image["id"] for image in album.additional_kwargs["images"]] == ["a", "new-b"]
    assert restored.is_processed(member_edit)
    assert not restored.is_processed(stale_member_edit)


async def test_caption_edit_after_image_max_side_changed_keeps_the_photo(boot, make_photo, make_update):
    """Any rendition of the edited photo identifies the stored one; no re-download replaces its pixels."""
    ctx = await boot()
    ctx.settings.image_max_side = 1280
    ctx.settings.default_model_vision = True
    small, large = (
        make_photo(width=side, height=side, file_unique_id=f"rendition-{side}", fail=side == 320)
        for side in (320, 1280)
    )
    photo = make_update(text=None, caption="original", photos=[small, large], message_id=10, thread_id=7)
    photo.update_id = 120
    await bind_update(ctx, photo)
    ctx.chat_autoreply_mode = False
    await handle_photo(photo, ctx)
    assert ctx.chat_message_history[0].additional_kwargs["images"][0]["id"] == "rendition-1280"
    ctx.settings.image_max_side = 320
    cold = await boot()
    edit = make_update(text=None, caption="updated", photos=[small, large], message_id=10, thread_id=7)
    edit.update_id = 121
    edit.edited_message, edit.message = edit.message, None
    await handle_edited_message(edit, cold)

    assert small.downloads == []
    restored = await boot()
    await bind_update(restored, edit)
    entry, event = restored.chat_message_history
    assert "updated" in entry.content
    (image,) = entry.additional_kwargs["images"]
    assert image["id"] == "rendition-1280" and image.get("data")
    assert "photo_replaced" not in event.content


@pytest.mark.parametrize(
    "reaction",
    [
        pytest.param(lambda: reaction_count_update(message_id=10, reactions=[("👍", 1)]), id="count"),
        pytest.param(lambda: reaction_update(message_id=10, new=[reaction_emoji("👍")]), id="direct"),
    ],
)
async def test_replayed_reaction_keeps_a_later_group_rename(boot, reaction):
    """A redelivered reaction is rejected before its (older) chat title can be recorded."""
    ctx = await boot()
    await run_agent(text_update(thread=7), ctx, engage=False)
    update = reaction()
    await handle_message_reaction(update, ctx)
    title = "New group title"
    renamed = Update.de_json(
        {
            "update_id": 951,
            "message": {
                "message_id": 12,
                "from": USER,
                "chat": {**CHAT, "title": title},
                "date": 1795348910,
                "new_chat_title": title,
            },
        },
        None,
    )
    await handle_chat_event(renamed, ctx)
    assert ctx.chat_data["chat_metadata"]["title"] == title

    cold = await boot()
    await handle_message_reaction(update, cold)
    restored = await boot()
    await bind_update(restored, renamed)
    assert restored.chat_data["chat_metadata"]["title"] == title
    await bind_update(restored, text_update(thread=7))
    assert sum("message_reaction" in item.content for item in restored.chat_message_history) == 1


async def test_default_svg_size_follows_configuration_until_set(boot, make_update):
    """Reading the SVG size never stores the default; only an explicit size persists."""
    first = await boot()
    await bind_update(first, make_update(text="hi", message_id=50, thread_id=7))
    assert first.chat_svg_size == first.settings.default_svg_size == 250
    assert "svg_size" not in first.chat_data
    await persist(first)

    first.settings.default_svg_size = 512
    second = await boot()
    await bind_update(second, make_update(text="hi", message_id=51, thread_id=7))
    assert second.chat_svg_size == 512
    second.chat_svg_size = 300
    await persist(second)

    second.settings.default_svg_size = 1024
    third = await boot()
    await bind_update(third, make_update(text="hi", message_id=52, thread_id=7))
    assert third.chat_svg_size == 300
    other = SectorContext(third.application, chat_id=2)
    await bind_update(other, make_update(text="hi", message_id=53))
    assert other.chat_svg_size == 1024
