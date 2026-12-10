"""Handler ordering across /clear, album edits and replayed updates, through the real handlers."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from telegram import Update

import sector_ai.agent as agent_module
import sector_ai.autoreply as autoreply_module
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


def message_ids(history) -> list[int]:
    """The user messages a history holds, by message ID."""
    return [
        item.additional_kwargs.get("telegram", {}).get("message_id")
        for item in history
        if item.type == "human" and item.name != "telegram_event"
    ]


async def until(check, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not check() and loop.time() < deadline:
        await asyncio.sleep(0.001)
    assert check()


def turn_for(ctx, message_id):
    return next((turn for turn in ctx.conversation_data.get("turns", []) if message_id in turn.message_ids), None)


def record_decisions(monkeypatch, decision) -> list[list[int]]:
    """Stub the engagement decision; record the history each one sees, by message ID."""
    decisions = []

    async def should_respond(update, context):
        decisions.append(
            [item.additional_kwargs.get("telegram", {}).get("message_id") for item in context.chat_message_history]
        )
        return decision

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    return decisions


def judge(monkeypatch, verdict) -> list[tuple[int, list[int]]]:
    """Stub every engagement decision, a takeover's outside the lock included.

    Records each as (message ID, the history it saw by message ID).
    """
    seen = []

    async def should_respond(update, context):
        message_id = update.effective_message.message_id
        history = message_ids(context.chat_message_history)
        seen.append((message_id, history))
        return verdict(message_id, history)

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    monkeypatch.setattr(autoreply_module, "should_respond", should_respond)
    return seen


async def send_engaged(ctx, tasks, handle, update):
    """Send ``update`` and wait until its turn has taken over the one before it."""
    tasks.append(asyncio.create_task(handle(update, handler(ctx))))
    message_id = update.effective_message.message_id
    await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.engaged)


async def hold_answer_then(ctx, monkeypatch, first, reset, *later):
    """Hold the answer to ``first`` while it prepares, queue ``reset`` behind it, then send ``later``.

    Each later message is engaged before the next is sent, so each takes over
    the one before it.
    """
    preparing = asyncio.Event()
    compact = SectorContext.maybe_compact

    async def hold_first_answer(self, *args, **kwargs):
        # Engaged and preparing, before its reply target is put in the
        # prompt; nothing has been sent yet.
        if not preparing.is_set():
            preparing.set()
            await asyncio.Future()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_first_answer)
    handlers = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await asyncio.wait_for(preparing.wait(), 5)
    if reset is not None:
        handlers.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    for index, update in enumerate(later):
        handlers.append(asyncio.create_task(handle_message(update, handler(ctx))))
        if index < len(later) - 1:
            message_id = update.effective_message.message_id
            await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.engaged)
    await asyncio.wait_for(asyncio.gather(*handlers), 10)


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
    decisions = record_decisions(monkeypatch, decision)
    await hold_answer_then(ctx, monkeypatch, question, reset if clear else None, later)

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
        assert message_ids(history) == [12]
        assert "PRE-CLEAR" not in stored_image_ids(history)
        assert not restored.media_available(5)
    else:
        assert "PRE-CLEAR" in stored_image_ids(history)


@pytest.mark.parametrize(
    ("autoreply", "second", "follow_up", "decision", "answerer"),
    [
        pytest.param(True, "mention", True, False, 13, id="mention-then-follow-up"),
        pytest.param(True, "mention", False, False, 12, id="mention-alone"),
        pytest.param(False, "reply-to-bot", True, False, 13, id="reply-to-bot-then-follow-up-autoreply-off"),
        pytest.param(True, None, True, False, None, id="unaddressed-then-follow-up-declines"),
        pytest.param(True, None, True, True, 13, id="unaddressed-then-follow-up-accepts"),
    ],
)
async def test_takeover_keeps_engagement_owed_to_input_after_the_clear(
    boot, make_update, make_photo, recording_message, monkeypatch, autoreply, second, follow_up, decision, answerer
):
    """Only what came from input a /clear retired is dropped from a takeover chain.

    A pre-clear question is preparing, /clear is queued, then a second message
    takes it over and a same-sender "ok thanks" takes the second over. When the
    second message is addressed to the bot on its own merit, that engagement
    survives the clear and the follow-up answers without deciding again. When
    the second owed its engagement to the retired question, the follow-up
    decides for itself, on the cleared conversation. The retired question's
    reply target (a photo) never comes back through the chain.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    earlier_answer = recording_message(text="An earlier answer", user_id=ctx.bot.id)
    earlier_answer.message_id, earlier_answer.message_thread_id = 3, 7
    photo = recording_message(photos=[make_photo(file_unique_id="PRE-CLEAR", data=b"pre-clear pixels")])
    photo.message_id, photo.message_thread_id = 5, 7
    if autoreply:
        first = make_update(text="@testbot what is in this photo?", reply_to_message=photo, message_id=10, thread_id=7)
    else:
        first = make_update(text="what is in it?", reply_to_message=earlier_answer, message_id=10, thread_id=7)
    reset = make_update(text="/clear", message_id=11, thread_id=7)
    if second == "mention":
        then = make_update(text="@testbot what is the capital of France?", message_id=12, thread_id=7)
    elif second == "reply-to-bot":
        then = make_update(
            text="and the capital of France?", reply_to_message=earlier_answer, message_id=12, thread_id=7
        )
    else:
        then = make_update(text="and what about Spain?", message_id=12, thread_id=7)
    thanks = make_update(text="ok thanks", message_id=13, thread_id=7)
    first.update_id, reset.update_id, then.update_id, thanks.update_id = 101, 102, 103, 104
    await bind_update(ctx, first)
    ctx.chat_autoreply_mode = autoreply
    decisions = record_decisions(monkeypatch, decision)
    later = (then, thanks) if follow_up else (then,)
    await hold_answer_then(ctx, monkeypatch, first, reset, *later)

    assert reset.message.shown() == [CLEARED]
    shown = {update.effective_message.message_id: update.message.shown() for update in (first, *later)}
    assert shown == {item: (["Answer"] if item == answerer else []) for item in shown}
    # Owed engagement answers without a decision; otherwise the follow-up
    # decides on the cleared conversation: the second message and itself.
    assert decisions == ([] if second else [[12, 13]])
    if answerer is not None:
        assert image_ids(ctx.bot_llm.received[-1]) == set()
    restored = await boot()
    await bind_update(restored, then)
    history = restored.chat_message_history
    assert message_ids(history) == [12, 13][: len(later)]
    assert sum(item.type == "ai" for item in history) == (answerer is not None)
    assert "PRE-CLEAR" not in stored_image_ids(history)


@pytest.mark.parametrize("follow_up", [False, True], ids=["question-alone", "with-follow-up"])
async def test_takeover_after_a_clear_queued_before_all_of_it_loses_nothing(
    boot, make_update, topic_photo, monkeypatch, follow_up
):
    """A /clear queued behind a busy topic retires nothing that arrives after it.

    A photo, a question about it and a same-sender "thanks" all arrive after the
    /clear; the takeovers between them keep their engagement, and the answer
    marks the photo answered, also through two takeovers.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    photo = topic_photo(11, 111, "new-photo", "the photo")
    ask = make_update(text="@testbot what color is it?", message_id=12, thread_id=7)
    thanks = make_update(text="thanks", message_id=13, thread_id=7)
    reset.update_id, ask.update_id, thanks.update_id = 110, 112, 113
    await bind_update(ctx, reset)
    decisions = record_decisions(monkeypatch, False)
    async with ctx.conversation_lock:  # A busy topic: the /clear queues.
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        tasks.append(asyncio.create_task(handle_message(ask, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.engaged)
        if follow_up:
            tasks.append(asyncio.create_task(handle_message(thanks, handler(ctx))))
            await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.engaged)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert ask.message.shown() == ([] if follow_up else ["Answer"])
    assert thanks.message.shown() == (["Answer"] if follow_up else [])
    assert decisions == []
    assert image_ids(ctx.bot_llm.received[-1]) == {"new-photo"}
    restored = await boot()
    await bind_update(restored, photo)
    assert message_ids(restored.chat_message_history) == [11, 12, 13][: 3 if follow_up else 2]
    assert restored.chat_message_history[0].additional_kwargs["media_pending"] is False


@pytest.mark.parametrize(
    "chain",
    [
        pytest.param((None, "okay"), id="photo-then-okay"),
        pytest.param(("nice", "what do you think?"), id="another-sender"),
        pytest.param(("nice", "what do you think?", "and why?"), id="another-sender-then-same-sender-follow-up"),
    ],
)
async def test_takeover_decided_on_cleared_history_decides_again(boot, make_update, topic_photo, monkeypatch, chain):
    """A takeover judged relevant on history a queued /clear then erases decides again.

    Nothing it took over is retired: the messages arrive after the /clear. But
    the relevance decision ran outside the lock, on the old history, and says
    yes only because of a cleared message. Under the lock it decides again, on
    the cleared conversation, and so does a same-sender follow-up that took it
    over in turn.
    """
    ctx = await boot(*(["Unexpected answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    old = make_update(text="Please answer when I next say okay", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    old.update_id, reset.update_id = 108, 110
    if chain[0] is None:
        first, handle_first = topic_photo(11, 111, "new-photo", "a quiet photo"), handle_photo
    else:
        first, handle_first = make_update(text=chain[0], message_id=11, thread_id=7), handle_message
        first.update_id = 111
        first.effective_message.from_user.id = 201
    later = [make_update(text=text, message_id=12 + index, thread_id=7) for index, text in enumerate(chain[1:])]
    for index, update in enumerate(later):
        update.update_id = 112 + index
        if chain[0] is not None:
            update.effective_message.from_user.id = 202
    await bind_update(ctx, old)
    await run_agent(old, handler(ctx), engage=False)
    seen = judge(monkeypatch, lambda message_id, history: 8 in history)
    async with ctx.conversation_lock:  # A busy topic: the /clear queues.
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_first(first, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        for update in later:
            await send_engaged(ctx, tasks, handle_message, update)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not any(update.message.shown() for update in (first, *later))
    last = 11 + len(later)
    assert seen == [(12, [8]), (last, list(range(11, last + 1)))]
    restored = await boot()
    await bind_update(restored, old)
    assert message_ids(restored.chat_message_history) == list(range(11, last + 1))
    assert not any(item.type == "ai" for item in restored.chat_message_history)


@pytest.mark.parametrize("clear", [True, False], ids=["after-clear", "no-clear"])
async def test_follow_up_answers_about_the_media_its_question_replied_to(boot, make_update, topic_photo, clear):
    """A takeover's reply target is the latest a surviving turn's own message replied to.

    The follow-up takes over the question before the question stores its
    message and learns its reply target; the answer still shows that photo.
    """
    ctx = await boot("Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    photo = topic_photo(11, 111, "new-photo", "a quiet photo")
    target = topic_photo(7, 107, "target", "previously unseen photo").message
    ask = make_update(text="@testbot what color is this photo?", reply_to_message=target, message_id=12, thread_id=7)
    more = make_update(text="what about the background?", message_id=13, thread_id=7)
    reset.update_id, ask.update_id, more.update_id = 110, 112, 113
    await bind_update(ctx, reset)
    tasks = []
    async with ctx.conversation_lock:
        if clear:
            tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        await send_engaged(ctx, tasks, handle_message, ask)
        await send_engaged(ctx, tasks, handle_message, more)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not ask.message.shown()
    assert more.message.shown() == ["Answer"]
    assert image_ids(ctx.bot_llm.received[-1]) == {"new-photo", "target"}


async def test_follow_up_keeps_engagement_decided_on_the_cleared_history(boot, make_update, monkeypatch):
    """A relevance decision made after the /clear ran stands, even with a retired turn further back.

    An addressed message takes over a retired one; another sender's question
    is judged relevant on the cleared history and takes it over; that sender's
    follow-up takes over the question and answers on its engagement.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    old = make_update(text="old", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    mention = make_update(text="@testbot a question", message_id=11, thread_id=7)
    ask = make_update(text="what do you think about this?", message_id=12, thread_id=7)
    follow = make_update(text="in one sentence please", message_id=13, thread_id=7)
    for update in (old, reset, mention, ask, follow):
        update.update_id = 100 + update.message.message_id
    for update in (ask, follow):
        update.effective_message.from_user.id = 77
    await bind_update(ctx, old)
    seen = judge(monkeypatch, lambda message_id, history: message_id == 12)
    preparing, release = asyncio.Event(), asyncio.Event()
    compact = SectorContext.maybe_compact

    async def hold_first_answer(self, *args, **kwargs):
        # The mention's answer keeps the lock, even once superseded, until released.
        if not preparing.is_set():
            preparing.set()
            try:
                await asyncio.Future()
            finally:
                await release.wait()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_first_answer)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(old, handler(ctx)))]
        await until(lambda: turn_for(ctx, 8) is not None)
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await send_engaged(ctx, tasks, handle_message, mention)
    await asyncio.wait_for(preparing.wait(), 5)
    assert reset.message.shown() == [CLEARED]
    await send_engaged(ctx, tasks, handle_message, ask)
    await send_engaged(ctx, tasks, handle_message, follow)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert seen == [(12, [11])]
    assert not mention.message.shown() and not ask.message.shown()
    assert follow.message.shown() == ["Owed answer"]


@pytest.mark.parametrize(
    ("addressed_before_clear", "addressed_after_clear"),
    [
        pytest.param(False, True, id="kept-member-addressed"),
        pytest.param(True, False, id="cleared-member-addressed"),
        pytest.param(True, True, id="both-members-addressed"),
    ],
)
async def test_album_straddling_clear_keeps_only_engagement_its_kept_member_earned(
    boot, make_update, topic_photo, monkeypatch, addressed_before_clear, addressed_after_clear
):
    """An album the /clear partly retires keeps engagement its later member earned, and only that.

    While the /clear is queued, an album whose first photo arrived before it
    takes over an older message because its captions mention the bot; a
    same-sender follow-up takes over the album. The follow-up answers on that
    engagement if the photo that arrived after the /clear mentions the bot,
    whatever the cleared one says; otherwise it decides for itself, on the
    cleared conversation.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    mention = "@testbot what color?"
    old = make_update(text="incoming", message_id=8, thread_id=7)
    before = topic_photo(9, 109, "old", mention if addressed_before_clear else None, album="two")
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    after = topic_photo(11, 111, "kept", mention if addressed_after_clear else None, album="two")
    more = make_update(text="a bit more detail please", message_id=12, thread_id=7)
    old.update_id, reset.update_id, more.update_id = 108, 110, 112
    await bind_update(ctx, reset)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(old, handler(ctx)))]
        await until(lambda: turn_for(ctx, 8) is not None)
        await handle_photo(before, handler(ctx))
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await send_engaged(ctx, tasks, handle_message, more)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not after.message.shown()
    assert more.message.shown() == (["Owed answer"] if addressed_after_clear else [])
    assert seen == ([] if addressed_after_clear else [(12, [11, 12])])
    restored = await boot()
    await bind_update(restored, more)
    assert message_ids(restored.chat_message_history) == [11, 12]
    assert stored_image_ids(restored.chat_message_history) == ["kept"]


async def test_takeover_decision_that_read_the_cleared_history_stands(boot, make_update, topic_photo, monkeypatch):
    """A relevance decision stands on the history it read, though the /clear ran while it waited.

    The decision waits for its context budget while the queued /clear runs, then
    builds its prompt from the cleared conversation: its verdict holds after the
    /clear, and a same-sender follow-up answers on it.
    """
    ctx = await boot('{"result": true}', "Owed answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    old = make_update(text="OLD HISTORY", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    photo = topic_photo(11, 111, "cat", None, album="delayed")
    ask = make_update(text="what animal is that?", message_id=12, thread_id=7)
    more = make_update(text="in Spanish please", message_id=13, thread_id=7)
    old.update_id, reset.update_id, ask.update_id, more.update_id = 108, 110, 112, 113
    await run_agent(old, handler(ctx), engage=False)
    await bind_update(ctx, old)
    decisions = record_decisions(monkeypatch, False)  # Only decisions under the lock.
    budgeting, release = asyncio.Event(), asyncio.Event()
    budget = SectorContext.get_context_budget

    async def delay_first_budget(self):
        if not budgeting.is_set():
            budgeting.set()
            await release.wait()
        return await budget(self)

    monkeypatch.setattr(SectorContext, "get_context_budget", delay_first_budget)
    async with ctx.conversation_lock:
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(photo, handler(ctx))
        tasks = [asyncio.create_task(handle_message(ask, handler(ctx)))]
        await asyncio.wait_for(budgeting.wait(), 5)
    await clearing
    assert not ctx.chat_message_history
    release.set()
    await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.engaged)
    prompt = str(ctx.bot_llm.received[0])
    assert "OLD HISTORY" not in prompt and "what animal is that?" in prompt
    await send_engaged(ctx, tasks, handle_message, more)
    await asyncio.wait_for(asyncio.gather(held.pop(), *tasks), 10)

    assert not ask.message.shown()
    assert more.message.shown() == ["Owed answer"]
    assert decisions == []


async def test_takeover_decision_that_read_history_on_both_sides_of_a_clear_decides_again(
    boot, make_update, monkeypatch
):
    """A relevance decision that read history before and after a /clear ran decides nothing."""
    ctx = await boot(*(["Unexpected answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    old = make_update(text="Please answer what I ask next", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    nice = make_update(text="nice", message_id=11, thread_id=7)
    ask = make_update(text="what do you think?", message_id=12, thread_id=7)
    old.update_id, reset.update_id, nice.update_id, ask.update_id = 108, 110, 111, 112
    nice.effective_message.from_user.id, ask.effective_message.from_user.id = 201, 202
    await bind_update(ctx, old)
    await run_agent(old, handler(ctx), engage=False)
    reading, cleared, taken_over = asyncio.Event(), asyncio.Event(), asyncio.Event()
    decisions = []

    async def reads_across_the_clear(update, context):
        message_ids(context.chat_message_history)
        reading.set()
        await cleared.wait()
        message_ids(context.chat_message_history)
        return True

    async def decide_under_the_lock(update, context):
        message_id = update.effective_message.message_id
        decisions.append((message_id, message_ids(context.chat_message_history)))
        if message_id == 11:
            await taken_over.wait()  # Still live when the takeover lands.
        return False

    monkeypatch.setattr(autoreply_module, "should_respond", reads_across_the_clear)
    monkeypatch.setattr(agent_module, "should_respond", decide_under_the_lock)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(nice, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        tasks.append(asyncio.create_task(handle_message(ask, handler(ctx))))
        await asyncio.wait_for(reading.wait(), 5)
    await until(lambda: reset.message.shown() and decisions)
    cleared.set()
    await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.engaged)
    taken_over.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not nice.message.shown() and not ask.message.shown()
    assert decisions == [(11, [11]), (12, [11, 12])]


@pytest.mark.parametrize("edit", [False, True], ids=["no-edit", "edit-restart"])
async def test_edit_restart_answer_covers_what_its_turn_took_over(boot, make_update, topic_photo, monkeypatch, edit):
    """An edit restart answers for everything the restarted turn took over: that photo is answered."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    photo = topic_photo(11, 111, "new-photo", "the photo")
    ask = make_update(text="@testbot what color is it?", message_id=12, thread_id=7)
    ask.update_id = 112
    await bind_update(ctx, photo)
    record_decisions(monkeypatch, False)
    entered, release = asyncio.Event(), asyncio.Event()
    compact = SectorContext.maybe_compact

    async def hold_first_answer(self, *args, **kwargs):
        if not entered.is_set():
            entered.set()
            await release.wait()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_first_answer)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_photo(photo, handler(ctx)))]
        await until(lambda: turn_for(ctx, 11) is not None)
        await send_engaged(ctx, tasks, handle_message, ask)
    await asyncio.wait_for(entered.wait(), 5)
    answerer = ask
    if edit:
        answerer = make_update(text="@testbot what color is it exactly?", message_id=12, thread_id=7)
        answerer.update_id = 113
        answerer.edited_message, answerer.message = answerer.message, None
        answerer.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        tasks.append(asyncio.create_task(handle_edited_message(answerer, handler(ctx))))
        await until(lambda: any(not turn.ingests for turn in ctx.conversation_data.get("turns", [])))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert answerer.effective_message.shown() == ["Answer"]
    assert image_ids(ctx.bot_llm.received[-1]) == {"new-photo"}
    restored = await boot()
    await bind_update(restored, photo)
    assert message_ids(restored.chat_message_history)[:2] == [11, 12]
    assert restored.chat_message_history[0].additional_kwargs["media_pending"] is False


async def test_retired_middle_turn_does_not_hide_an_album_member_kept_after_the_clear(boot, make_update, topic_photo):
    """A turn the /clear retired still leads to what it took over that the /clear kept.

    A message takes over a collecting album before the /clear; another photo of
    the album arrives after it, replying to an earlier photo; a question takes
    over the message. The answer covers the kept photo and the photo it replied
    to, and nothing of the cleared one.
    """
    ctx = await boot("Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(8, 108, "old", None, album="pair")
    middle = make_update(text="@testbot look here", message_id=9, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    kept = topic_photo(11, 111, "kept", "compare this to the photo I replied to", album="pair")
    kept.effective_message.reply_to_message = topic_photo(3, 103, "target").message
    last = make_update(text="@testbot how do those compare?", message_id=12, thread_id=7)
    middle.update_id, reset.update_id, last.update_id = 109, 110, 112
    await bind_update(ctx, first)
    tasks = []
    async with ctx.conversation_lock:
        await handle_photo(first, handler(ctx))
        await send_engaged(ctx, tasks, handle_message, middle)
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(kept, handler(ctx))
        await send_engaged(ctx, tasks, handle_message, last)
    await asyncio.wait_for(asyncio.gather(held.pop(), *tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not middle.message.shown() and not kept.message.shown()
    assert last.message.shown() == ["Answer"]
    assert image_ids(ctx.bot_llm.received[-1]) == {"kept", "target"}
    restored = await boot()
    await bind_update(restored, last)
    history = restored.chat_message_history
    # The photo it replied to was put back for the answer, before the question.
    assert message_ids(history) == [11, 3, 12]
    assert stored_image_ids(history) == ["kept", "target"]
    assert history[0].additional_kwargs["media_pending"] is False


async def test_takeover_through_a_retired_turn_reaches_nothing_from_before_the_clear(
    boot, make_update, make_photo, recording_message, monkeypatch
):
    """What a retired turn took over before the /clear arrived is retired with it.

    A question about a photo is answered no further: a follow-up takes it over,
    and the question's turn has left before the /clear arrives. A post-clear
    mention then takes over the follow-up; its answer must not bring back the
    photo the question replied to.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    photo = recording_message(photos=[make_photo(file_unique_id="PRE-CLEAR", data=b"pre-clear pixels")])
    photo.message_id, photo.message_thread_id = 5, 7
    question = make_update(text="@testbot what is in this photo?", reply_to_message=photo, message_id=9, thread_id=7)
    also = make_update(text="and what about the colours?", message_id=10, thread_id=7)
    reset = make_update(text="/clear", message_id=11, thread_id=7)
    mention = make_update(text="@testbot something else entirely", message_id=12, thread_id=7)
    question.update_id, also.update_id, reset.update_id, mention.update_id = 109, 110, 111, 112
    await bind_update(ctx, question)
    record_decisions(monkeypatch, False)
    preparing = [asyncio.Event(), asyncio.Event()]
    compact = SectorContext.maybe_compact

    async def hold_two_answers(self, *args, **kwargs):
        index = sum(event.is_set() for event in preparing)
        if index < 2:
            preparing[index].set()
            await asyncio.Future()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_two_answers)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(preparing[0].wait(), 5)
    await send_engaged(ctx, tasks, handle_message, also)
    await asyncio.wait_for(preparing[1].wait(), 5)
    assert turn_for(ctx, 9) is None  # The question's turn has left.
    tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    tasks.append(asyncio.create_task(handle_message(mention, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not question.message.shown() and not also.message.shown()
    assert mention.message.shown() == ["Answer"]
    assert image_ids(ctx.bot_llm.received[-1]) == set()
    restored = await boot()
    await bind_update(restored, mention)
    assert message_ids(restored.chat_message_history) == [12]
    assert "PRE-CLEAR" not in stored_image_ids(restored.chat_message_history)


@pytest.mark.parametrize("judged_member_kept", [False, True], ids=["judged-caption-cleared", "judged-caption-kept"])
async def test_album_decision_stands_only_if_the_caption_it_judged_was_kept(
    boot, make_update, topic_photo, monkeypatch, judged_member_kept
):
    """An album's takeover decision, made on the cleared history, stands only on a caption the /clear kept.

    The album is judged by its first caption while the /clear is queued; the
    decision waits for its budget while the /clear runs, so it reads the
    cleared history. If the caption it judged was on the photo the /clear
    retired, the album decides again, on the photo it kept.
    """
    ctx = await boot('{"result": true}', *(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    judged = "Please explain this picture"
    older = topic_photo(8, 108, "older", None, album="first")
    before = topic_photo(9, 109, "old", None if judged_member_kept else judged, album="second")
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    reset.update_id = 110
    after = topic_photo(11, 111, "kept", judged if judged_member_kept else "never mind", album="second")
    await bind_update(ctx, reset)
    decisions = record_decisions(monkeypatch, False)  # Only decisions under the lock.
    budgeting, release = asyncio.Event(), asyncio.Event()
    budget = SectorContext.get_context_budget

    async def delay_first_budget(self):
        if not budgeting.is_set():
            budgeting.set()
            await release.wait()
        return await budget(self)

    monkeypatch.setattr(SectorContext, "get_context_budget", delay_first_budget)
    async with ctx.conversation_lock:
        await handle_photo(older, handler(ctx))
        await handle_photo(before, handler(ctx))
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        album = asyncio.create_task(held.pop())
        await asyncio.wait_for(budgeting.wait(), 5)
    await clearing
    assert reset.message.shown() == [CLEARED]
    release.set()
    await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
    assert judged in str(ctx.bot_llm.received[0][-1])
    await asyncio.wait_for(asyncio.gather(held.pop(), album), 10)

    assert not before.message.shown()
    assert after.message.shown() == (["Answer"] if judged_member_kept else [])
    assert decisions == ([] if judged_member_kept else [[11]])
    assert message_ids(ctx.chat_message_history) == [11]


@pytest.mark.parametrize("kept_member_addressed", [True, False], ids=["kept-caption-mentions", "kept-caption-plain"])
async def test_album_owes_an_answer_to_a_kept_caption_mention_whatever_its_takeover_judged(
    boot, make_update, topic_photo, monkeypatch, kept_member_addressed
):
    """An album taken over by a follow-up owes an answer to its kept photo's mention.

    The album takes over an engaged question by the same-sender rule, judged by
    its first, ordinary caption; its second photo arrives after the /clear was
    queued. If that photo's caption mentions the bot, the follow-up answers it;
    otherwise the follow-up decides for itself.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 6
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = make_update(text="hi", message_id=7, thread_id=7)
    question = make_update(text="@testbot a question", message_id=8, thread_id=7)
    before = topic_photo(9, 109, "old", "first photo", album="pair")
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    caption = "what colour is this?"
    after = topic_photo(11, 111, "kept", "@testbot " + caption if kept_member_addressed else caption, album="pair")
    last = make_update(text="in Spanish please", message_id=12, thread_id=7)
    first.update_id, question.update_id, reset.update_id, last.update_id = 107, 108, 110, 112
    await bind_update(ctx, first)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
        await until(lambda: turn_for(ctx, 7) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
        await handle_photo(before, handler(ctx))
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await send_engaged(ctx, tasks, handle_message, last)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not after.message.shown()
    assert last.message.shown() == (["Owed answer"] if kept_member_addressed else [])
    assert seen == ([] if kept_member_addressed else [(12, [11, 12])])
    assert message_ids(ctx.chat_message_history) == [11, 12]


@pytest.mark.parametrize("kept_member_addressed", [True, False], ids=["kept-caption-mentions", "kept-caption-plain"])
async def test_superseded_collecting_album_owes_an_answer_to_a_caption_mention_after_the_clear(
    boot, make_update, topic_photo, monkeypatch, kept_member_addressed
):
    """A collecting album superseded before its mention arrives is still owed that answer.

    A question takes over a collecting album; /clear is queued; the album's next
    photo arrives, then a same-sender follow-up takes over the question. The
    /clear retires the question and the album's first photo; if the kept photo
    mentions the bot, the follow-up answers it, otherwise it decides for itself.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(8, 108, "old", None, album="pair")
    middle = make_update(text="@testbot first question", message_id=9, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    caption = "how old is this painting?"
    after = topic_photo(11, 111, "kept", "@testbot " + caption if kept_member_addressed else caption, album="pair")
    last = make_update(text="in Spanish please", message_id=12, thread_id=7)
    middle.update_id, reset.update_id, last.update_id = 109, 110, 112
    await bind_update(ctx, first)
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    async with ctx.conversation_lock:
        await handle_photo(first, handler(ctx))
        await send_engaged(ctx, tasks, handle_message, middle)
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        await send_engaged(ctx, tasks, handle_message, last)
    await asyncio.wait_for(asyncio.gather(held.pop(), *tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not middle.message.shown() and not after.message.shown()
    assert last.message.shown() == (["Owed answer"] if kept_member_addressed else [])
    assert seen == ([] if kept_member_addressed else [(12, [11, 12])])
    assert message_ids(ctx.chat_message_history) == [11, 12]


@pytest.mark.parametrize("addressed", ["first-caption", "second-caption", "second-replies-to-bot", "none"])
@pytest.mark.parametrize(
    "scenario", ["standalone", "after-taking-over-a-cleared-question", "followed-up-after-a-clear"]
)
async def test_album_is_judged_by_its_caption_bearing_item(
    boot, make_update, topic_photo, recording_message, monkeypatch, scenario, addressed
):
    """An album is addressed to the bot only through the item it is filed under, its first caption.

    The model sees only that caption's text, so a mention of the bot on, or a
    reply to it from, a later item does not answer without a decision: the
    album goes through the normal decision on its caption-bearing item, with or
    without a /clear. Nor does such a mention make a follow-up that took the
    album over answer after a /clear; it decides for itself.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 6
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = make_update(text="hi", message_id=7, thread_id=7)
    question = make_update(text="@testbot a question", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    more = make_update(text="in Spanish please", message_id=13, thread_id=7)
    first.update_id, question.update_id, reset.update_id, more.update_id = 107, 108, 110, 113
    filed = topic_photo(
        11, 111, "a", ("@testbot " if addressed == "first-caption" else "") + "look at this", album="pair"
    )
    caption = "what colour is this?"
    other = topic_photo(12, 112, "b", ("@testbot " if addressed == "second-caption" else "") + caption, album="pair")
    if addressed == "second-replies-to-bot":
        earlier_answer = recording_message(text="An earlier answer", user_id=ctx.bot.id)
        earlier_answer.message_id, earlier_answer.message_thread_id = 3, 7
        other.effective_message.reply_to_message = earlier_answer
    await bind_update(ctx, first)
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    async with ctx.conversation_lock:
        if scenario != "standalone":
            tasks.append(asyncio.create_task(handle_message(first, handler(ctx))))
            await until(lambda: turn_for(ctx, 7) is not None)
            await send_engaged(ctx, tasks, handle_message, question)
            tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(filed, handler(ctx))
        await handle_photo(other, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        if scenario != "standalone":
            await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        if scenario == "followed-up-after-a-clear":
            await send_engaged(ctx, tasks, handle_message, more)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if scenario != "standalone":
        assert reset.message.shown() == [CLEARED]
        assert not question.message.shown()
    answered = addressed == "first-caption"
    answerer, decider = (more, 13) if scenario == "followed-up-after-a-clear" else (filed, 11)
    assert answerer.message.shown() == (["Owed answer"] if answered else [])
    assert not other.message.shown()
    history = [11, 13] if scenario == "followed-up-after-a-clear" else [11]
    assert seen == ([] if answered else [(decider, history)])
    assert message_ids(ctx.chat_message_history) == history


@pytest.mark.parametrize(
    ("clear", "edited_caption", "answered"),
    [
        pytest.param(True, "withdrawn", False, id="withdrawn-after-clear"),
        pytest.param(True, "@testbot later question, reworded", True, id="still-mentions-after-clear"),
        pytest.param(False, "withdrawn", True, id="withdrawn-without-clear"),
    ],
)
async def test_mention_withdrawn_before_storage_cannot_outlive_a_clear(
    boot, make_update, topic_photo, monkeypatch, clear, edited_caption, answered
):
    """What a turn stores decides its own mentions, not the versions its takeover saw.

    An album with a mention on each side of a queued /clear takes over an
    earlier message; before it stores, the later caption is edited. Once the
    /clear retires the first photo, the album answers only if the stored
    caption still mentions the bot, and otherwise decides for itself. Without
    a /clear, the takeover's mention on the first photo stands, as before.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    older = make_update(text="hi", message_id=7, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    older.update_id, reset.update_id = 107, 110
    before = topic_photo(8, 108, "a", "@testbot first question", album="pair")
    after = topic_photo(11, 111, "b", "@testbot later question", album="pair")
    edit = topic_photo(11, 112, "b", edited_caption, album="pair", edited=True)
    await bind_update(ctx, older)
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    async with ctx.conversation_lock:
        tasks.append(asyncio.create_task(handle_message(older, handler(ctx))))
        await until(lambda: turn_for(ctx, 7) is not None)
        await handle_photo(before, handler(ctx))
        if clear:
            tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await handle_edited_message(edit, handler(ctx))
        assert turn_for(ctx, 11).edits[11].caption == edited_caption
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert ctx.is_processed(edit)
    # Without a /clear the album is filed under its first photo; after it,
    # under the edited one it kept.
    answerer = edit.effective_message if clear else before.message
    assert answerer.shown() == (["Answer"] if answered else [])
    assert not older.message.shown()
    assert seen == ([] if answered else [(11, [11])])
    if clear:
        assert reset.message.shown() == [CLEARED]
        assert message_ids(ctx.chat_message_history) == [11]
        assert edited_caption in ctx.chat_message_history[0].content


async def test_context_only_straggler_cannot_cause_a_reply_after_a_clear(boot, make_update, topic_photo, monkeypatch):
    """A late photo of an answered album is context only, even if it mentions the bot.

    While /clear is queued behind a question, the straggler arrives; a plain
    follow-up takes over the question and the straggler. Once the /clear
    retires the question, the follow-up decides for itself: the straggler's
    mention owes nothing.
    """
    ctx = await boot(*(["Unexpected answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 6
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(5, 105, "original", "@testbot photo", album="answered")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    await held.pop()
    assert original.message.shown() == ["Unexpected answer"]
    first = make_update(text="hi", message_id=7, thread_id=7)
    question = make_update(text="@testbot a question", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    late = topic_photo(11, 111, "late", "@testbot late caption", album="answered")
    last = make_update(text="never mind", message_id=12, thread_id=7)
    first.update_id, question.update_id, reset.update_id, last.update_id = 107, 108, 110, 112
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
        await until(lambda: turn_for(ctx, 7) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged is False)
        await send_engaged(ctx, tasks, handle_message, last)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not late.message.shown() and not last.message.shown()
    assert seen == [(12, [11, 12])]
    assert message_ids(ctx.chat_message_history) == [11, 12]


@pytest.mark.parametrize(
    ("filed_caption", "edited", "edited_caption", "answered"),
    [
        pytest.param("@testbot a question", 12, "second photo", True, id="other-item-edited-plain"),
        pytest.param("travel photos", 12, "@testbot second photo", False, id="other-item-edited-to-mention"),
        pytest.param("travel photos", 11, "@testbot travel photos", True, id="filed-item-edited-to-mention"),
        pytest.param("@testbot a question", 11, "a question", False, id="filed-item-edited-plain"),
    ],
)
@pytest.mark.parametrize("clear", [False, True], ids=["no-clear", "after-clear"])
async def test_album_edit_restart_is_judged_by_its_caption_bearing_item(
    boot, make_update, topic_photo, monkeypatch, clear, filed_caption, edited, edited_caption, answered
):
    """An album's edit restart is judged by its caption-bearing item, as edited, whichever item was edited.

    The album has stored its photos but not yet decided whether to answer when
    one of them is edited. An edit of its other photo neither silences the
    mention on the caption-bearing one nor makes a plain album answer; an edit
    of the caption-bearing photo itself is what the album is judged by.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    before = topic_photo(9, 109, "old", None, album="pair")
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    reset.update_id = 110
    filed = topic_photo(11, 111, "a", filed_caption, album="pair")
    other = topic_photo(12, 112, "b", "another one", album="pair")
    edit = topic_photo(edited, 113, "a" if edited == 11 else "b", edited_caption, album="pair", edited=True)
    await bind_update(ctx, filed)
    if clear:
        # The album's first photo arrives before the /clear, which retires it.
        await handle_photo(before, handler(ctx))
        await clear_cmd(reset, handler(ctx))
    await handle_photo(filed, handler(ctx))
    await handle_photo(other, handler(ctx))
    seen = judge(monkeypatch, lambda message_id, history: False)
    stored, release = asyncio.Event(), asyncio.Event()
    persist = agent_module.persist

    async def hold_first_store(context):
        if not stored.is_set():
            stored.set()
            await release.wait()
        await persist(context)

    monkeypatch.setattr(agent_module, "persist", hold_first_store)
    album = asyncio.create_task(held.pop())
    await asyncio.wait_for(stored.wait(), 5)
    original = turn_for(ctx, 11)
    assert original.stored and original.engaged is None  # Stored, not yet decided.
    restarting = asyncio.create_task(handle_edited_message(edit, handler(ctx)))
    await until(lambda: original.superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(album, restarting), 10)

    if clear:
        assert reset.message.shown() == [CLEARED]
    assert ctx.is_processed(edit)
    assert not other.message.shown()
    assert filed.message.shown() + edit.effective_message.shown() == (["Answer"] if answered else [])
    assert seen == ([] if answered else [(11, [11])])
    assert message_ids(ctx.chat_message_history) == [11]


async def test_album_answer_restarted_by_a_member_edit_owns_sibling_edits(boot, topic_photo, monkeypatch):
    """An edit restart of an album answer tracks every member, so a sibling's edit restarts it again.

    The answer still replies to the album's caption-bearing photo, as last edited.
    """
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
    assert not first.message.shown() and not sibling_edit.effective_message.shown()
    assert caption_edit.effective_message.shown() == ["Answer about the newest photos"]
    assert image_ids(ctx.bot_llm.received[-1]) == {"imageA", "imageC"}
    restored = await boot()
    await bind_update(restored, first)
    album = next(item for item in restored.chat_message_history if item.additional_kwargs.get("album_message_ids"))
    assert [image["id"] for image in album.additional_kwargs["images"]] == ["imageA", "imageC"]


async def test_album_member_retired_by_clear_cannot_restart_the_survivors_answer(
    boot, topic_photo, make_update, monkeypatch
):
    """An album straddling /clear answers only its later member, and so does an edit restart of that answer.

    An edit of the member /clear retired is a passive correction: it neither
    restarts the answer nor receives it.
    """
    ctx = await boot(*(["Post-clear answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    before = topic_photo(25, 101, "cleared", "old caption", album="split")
    after = topic_photo(27, 103, "retained", "@testbot new question", album="split")
    reset = make_update(text="/clear", message_id=26, thread_id=7)
    reset.update_id = 102
    await handle_photo(before, ctx)
    async with ctx.conversation_lock:
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
    await clearing
    entered = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()
    calls = []
    compact = SectorContext.maybe_compact

    async def hold_two_answers(self, *args, **kwargs):
        index = len(calls)
        calls.append(index)
        if index < 2:
            entered[index].set()
            await release.wait()
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", hold_two_answers)
    original = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered[0].wait(), 5)
    edit_after = topic_photo(27, 104, "retained", "@testbot new question, edited", album="split", edited=True)
    restarting = asyncio.create_task(handle_edited_message(edit_after, handler(ctx)))
    await asyncio.wait_for(entered[1].wait(), 5)
    await original
    edit_before = topic_photo(25, 105, "cleared", "a passive correction", album="split", edited=True)
    correcting = asyncio.create_task(handle_edited_message(edit_before, handler(ctx)))
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(restarting, correcting), 10)

    assert not after.message.shown() and not edit_before.effective_message.shown()
    assert edit_after.effective_message.shown() == ["Post-clear answer"]
    assert ctx.is_processed(edit_before)
    restored = await boot()
    await bind_update(restored, after)
    history = restored.chat_message_history
    assert message_ids(history) == [27]
    assert stored_image_ids(history) == ["retained"]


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
