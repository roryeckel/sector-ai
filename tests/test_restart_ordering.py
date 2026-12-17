"""Handler ordering across /clear, album edits and replayed updates, through the real handlers."""

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import Update

import sector_ai.agent as agent_module
import sector_ai.autoreply as autoreply_module
import sector_ai.debounce as debounce_module
import sector_ai.media as media_module
from sector_ai.__main__ import handle_message
from sector_ai.admin import clear_cmd, system_prompt_cmd, usage_cmd
from sector_ai.agent import run_agent
from sector_ai.audio import handle_audio
from sector_ai.autoreply import autoreply_cmd
from sector_ai.characterize import characterize_cmd
from sector_ai.chat import chat_cmd
from sector_ai.chat_events import (
    handle_bot_membership,
    handle_chat_event,
    handle_edited_message,
    handle_message_reaction,
    handle_poll_answer,
    observed_event,
)
from sector_ai.coding import code_cmd, html_cmd
from sector_ai.documents import handle_document
from sector_ai.images import handle_photo
from sector_ai.interactions import InteractionAction, encode_callback, handle_interaction_callback, interaction_registry
from sector_ai.poll import poll_cmd, stop_poll_cmd
from sector_ai.sector_context import RESET_BARRIER, SectorContext
from sector_ai.storage.hooks import bind_update, load_topic, persist
from sector_ai.summarize import summarize_cmd
from tests.test_additional_events import (
    CHAT,
    USER,
    membership_update,
    reaction_count_update,
    reaction_emoji,
    reaction_update,
    text_update,
)
from tests.test_additional_events import member as chat_member
from tests.test_interactions import callback_message, callback_update, state_for
from tests.test_persistence import boot, database_url, topic_photo
from tests.test_poll_tools import origin as poll_origin
from tests.test_poll_tools import poll_answer_update

# Shared fixtures, injected by name: both backends through ``database_url``.
FIXTURES = (boot, database_url, topic_photo)
CLEARED = "Cleared context and set the default system prompt."


def characterize(ctx, make_update, message_id, update_id):
    """A /characterize from an admin: a reset that clears history only once it succeeds.

    Unlike /clear it cancels no answer at its arrival (it may not clear), so a
    message after it can still take over one before it; if it clears, that
    takeover keeps nothing of what it retired (rule 2).
    """
    ctx.settings.admin_user_ids = [99]
    update = make_update(text="/characterize concise", message_id=message_id, thread_id=7)
    update.update_id = update_id
    return update


def characterized(update) -> bool:
    return any(text.startswith("Update the system prompt") for text in update.message.shown())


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


def model_inputs(ctx, since=0) -> list[str]:
    """What each model call from the ``since``-th on read, as one string per call."""
    return [repr([message.content for message in call]) for call in ctx.bot_llm.received[since:]]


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
    """Stub every engagement decision (only ever made under the lock).

    Records each as (message ID, the history it saw by message ID).
    """
    seen = []

    async def should_respond(update, context):
        message_id = update.effective_message.message_id
        history = message_ids(context.chat_message_history)
        seen.append((message_id, history))
        return verdict(message_id, history)

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    return seen


async def send_engaged(ctx, tasks, handle, update):
    """Send ``update`` and wait until its turn has taken over the one before it."""
    tasks.append(asyncio.create_task(handle(update, handler(ctx))))
    message_id = update.effective_message.message_id
    await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.engaged)


def hold_first_answer(monkeypatch, *, keep_lock=False):
    """The first answer waits, before its first visible effect, until ``release`` is set.

    With ``keep_lock`` it also keeps the conversation lock once cancelled,
    until released: what queues behind it (an edit restart) waits meanwhile.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    compact = SectorContext.maybe_compact

    async def held(self, *args, **kwargs):
        if not entered.is_set():
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                if keep_lock:
                    await release.wait()
                raise
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", held)
    return entered, release


def hold_answers(monkeypatch, count):
    """The first ``count`` answers each wait, before their first visible effect, until their ``release`` is set.

    Like ``hold_first_answer(keep_lock=True)``, one by one: a held answer
    that is cancelled keeps the conversation lock until it is released.
    """
    entered = [asyncio.Event() for _ in range(count)]
    release = [asyncio.Event() for _ in range(count)]
    compact = SectorContext.maybe_compact

    async def held(self, *args, **kwargs):
        for start, finish in zip(entered, release):
            if not start.is_set():
                start.set()
                try:
                    await finish.wait()
                except asyncio.CancelledError:
                    await finish.wait()
                    raise
                break
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", held)
    return entered, release


def edit_of(make_update, message_id, update_id, text):
    """A text edit of ``message_id``, made just now."""
    edit = make_update(text=text, message_id=message_id, thread_id=7)
    edit.update_id = update_id
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    return edit


def restarts_of(ctx):
    return [turn for turn in ctx.conversation_data.get("turns", []) if not turn.ingests]


async def hold_answer_then(ctx, monkeypatch, first, reset, *later, command=clear_cmd):
    """Hold the answer to ``first`` while it prepares, queue ``reset`` (a ``command``) behind it, then send ``later``.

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
        handlers.append(asyncio.create_task(command(reset, handler(ctx))))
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
@pytest.mark.usefixtures("without_reset_barrier")
async def test_takeover_keeps_engagement_owed_to_input_after_a_reset_line(
    boot, make_update, make_photo, recording_message, monkeypatch, autoreply, second, follow_up, decision, answerer
):
    """Only what came from input a reset retired is dropped from a takeover chain.

    A question is preparing, /characterize is queued (it cancels nothing at its
    arrival: it may not clear), then a second message takes the question over
    and a same-sender "ok thanks" takes the second over. When the second
    message is addressed to the bot on its own merit, that engagement survives
    the reset and the follow-up answers without deciding again. When the second
    owed its engagement to the retired question, the follow-up decides for
    itself, on the cleared conversation. The retired question's reply target (a
    photo) never comes back through the chain.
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
    reset = characterize(ctx, make_update, 11, 102)
    if second == "mention":
        then = make_update(text="@testbot what is the capital of France?", message_id=12, thread_id=7)
    elif second == "reply-to-bot":
        then = make_update(
            text="and the capital of France?", reply_to_message=earlier_answer, message_id=12, thread_id=7
        )
    else:
        then = make_update(text="and what about Spain?", message_id=12, thread_id=7)
    thanks = make_update(text="ok thanks", message_id=13, thread_id=7)
    first.update_id, then.update_id, thanks.update_id = 101, 103, 104
    await bind_update(ctx, first)
    ctx.chat_autoreply_mode = autoreply
    decisions = record_decisions(monkeypatch, decision)
    later = (then, thanks) if follow_up else (then,)
    await hold_answer_then(ctx, monkeypatch, first, reset, *later, command=characterize_cmd)

    assert characterized(reset)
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
@pytest.mark.usefixtures("without_reset_barrier")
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


@pytest.mark.usefixtures("without_reset_barrier")
async def test_messages_sent_while_a_clear_is_queued_are_judged_on_the_cleared_history(
    boot, make_update, topic_photo, monkeypatch
):
    """Messages sent while a /clear is queued are judged under the lock, on the cleared conversation (rule 4).

    A photo, another member's comment and that member's follow-up arrive while
    the /clear waits; none addresses the bot. The follow-up combines with the
    comment (the same person), not with the photo. The photo and the combined
    pair are each judged once they hold the lock, after the /clear ran: never
    on the cleared message that alone would make them worth answering.
    """
    ctx = await boot(*(["Unexpected answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    old = make_update(text="Please answer when I next say okay", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    old.update_id, reset.update_id = 108, 110
    photo = topic_photo(11, 111, "new-photo", "a quiet photo")
    later = [make_update(text=text, message_id=12 + index, thread_id=7) for index, text in enumerate(("okay", "why?"))]
    for index, update in enumerate(later):
        update.update_id = 112 + index
        update.effective_message.from_user.id = 202
    await bind_update(ctx, old)
    await run_agent(old, handler(ctx), engage=False)
    seen = judge(monkeypatch, lambda message_id, history: 8 in history)
    async with ctx.conversation_lock:  # A busy topic: the /clear queues.
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for update, handle in ((photo, handle_photo), *((update, handle_message) for update in later)):
            tasks.append(asyncio.create_task(handle(update, handler(ctx))))
            identifier = update.effective_message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await settle_loop()
        assert seen == []  # Nothing is judged outside the lock.
        assert turn_for(ctx, 12).superseded and not turn_for(ctx, 11).superseded
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not any(update.message.shown() for update in (photo, *later))
    assert seen == [(11, [11]), (13, [11, 12, 13])]  # The pair once, on both messages.
    restored = await boot()
    await bind_update(restored, old)
    assert message_ids(restored.chat_message_history) == [11, 12, 13]
    assert not any(item.type == "ai" for item in restored.chat_message_history)


@pytest.mark.parametrize("clear", [True, False], ids=["after-clear", "no-clear"])
async def test_follow_up_answers_about_the_media_its_question_replied_to(
    boot, request, make_update, topic_photo, clear
):
    """A takeover's reply target is the latest a surviving turn's own message replied to.

    The follow-up takes over the question before the question stores its
    message and learns its reply target; the answer still shows that photo.
    """
    if clear:
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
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


@pytest.mark.usefixtures("without_reset_barrier")
async def test_follow_up_keeps_engagement_decided_on_the_cleared_history(boot, make_update, monkeypatch):
    """A relevance decision made after a reset ran stands for a same-sender follow-up, even with a retired turn further back.

    An addressed message takes over one that /characterize retires. Another
    sender's question, which does not address the bot, combines with nothing:
    it is judged relevant once the mention is answered, on the cleared
    history. That sender's follow-up takes over the question while its answer
    prepares, and answers on its decision.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    old = make_update(text="old", message_id=8, thread_id=7)
    reset = characterize(ctx, make_update, 10, 110)
    mention = make_update(text="@testbot a question", message_id=11, thread_id=7)
    ask = make_update(text="what do you think about this?", message_id=12, thread_id=7)
    follow = make_update(text="in one sentence please", message_id=13, thread_id=7)
    for update in (old, mention, ask, follow):
        update.update_id = 100 + update.message.message_id
    for update in (ask, follow):
        update.effective_message.from_user.id = 77
    await bind_update(ctx, old)
    seen = judge(monkeypatch, lambda message_id, history: message_id == 12)
    entered, release = hold_answers(monkeypatch, 2)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(old, handler(ctx)))]
        await until(lambda: turn_for(ctx, 8) is not None)
        tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await send_engaged(ctx, tasks, handle_message, mention)
    await asyncio.wait_for(entered[0].wait(), 5)  # The mention's answer, preparing.
    assert characterized(reset)
    tasks.append(asyncio.create_task(handle_message(ask, handler(ctx))))
    await until(lambda: turn_for(ctx, 12) is not None)
    await settle_loop()
    assert not turn_for(ctx, 11).superseded and seen == []  # Combines with nothing; not judged yet.
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 5)  # The question's answer, preparing on its decision.
    await send_engaged(ctx, tasks, handle_message, follow)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert seen == [(12, [11, 12])]
    assert mention.message.shown() == ["Owed answer"] and not ask.message.shown()
    assert follow.message.shown() == ["Owed answer"]


@pytest.mark.parametrize(
    ("addressed_before_clear", "addressed_after_clear"),
    [
        pytest.param(False, True, id="kept-member-addressed"),
        pytest.param(True, False, id="cleared-member-addressed"),
        pytest.param(True, True, id="both-members-addressed"),
    ],
)
@pytest.mark.usefixtures("without_reset_barrier")
async def test_album_straddling_clear_keeps_only_engagement_its_kept_member_earned(
    boot, make_update, topic_photo, monkeypatch, addressed_before_clear, addressed_after_clear
):
    """An album the /clear partly retires is judged by the photo it kept, and only that.

    An album still collecting when a /clear arrives keeps collecting: its photo
    sent after the /clear joins it, its photo before is dropped. It answers if
    the kept photo mentions the bot, whatever the cleared one says; otherwise
    it decides for itself, on the cleared conversation.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    mention = "@testbot what color?"
    before = topic_photo(9, 109, "old", mention if addressed_before_clear else None, album="two")
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    after = topic_photo(11, 111, "kept", mention if addressed_after_clear else None, album="two")
    reset.update_id = 110
    await bind_update(ctx, reset)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        await handle_photo(before, handler(ctx))
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        assert not turn_for(ctx, 9).superseded  # Still collecting: not cancelled.
        await handle_photo(after, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: any(key[1] == "two" for key in ctx.bot_data.get("flushed_albums", {})))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert after.message.shown() == (["Owed answer"] if addressed_after_clear else [])
    assert not before.message.shown()
    assert seen == ([] if addressed_after_clear else [(11, [11])])
    restored = await boot()
    await bind_update(restored, after)
    assert message_ids(restored.chat_message_history) == [11]
    assert stored_image_ids(restored.chat_message_history) == ["kept"]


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


@pytest.mark.usefixtures("without_reset_barrier")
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


@pytest.mark.parametrize("carried", ["caption", "reply"])
@pytest.mark.usefixtures("without_reset_barrier")
async def test_nothing_from_a_retired_album_item_reaches_a_decision_or_an_answer(
    boot, make_update, make_photo, recording_message, topic_photo, monkeypatch, carried
):
    """Nothing from an album item a /clear retires reaches a decision or answer after it.

    An album straddles the /clear (only without the reset barrier): its first
    photo, sent before it, carries a caption or a reply to an earlier message;
    its kept photo says only "nice". No caption addresses the bot; the same
    person's older album, entirely before the /clear, is retired by it, so
    combining with it (only this safety net lets a message reach across a
    queued /clear) keeps nothing (rule 2). The album is judged under the lock,
    after the /clear ran: on its kept photo alone, never on the retired one
    (rules 1 and 4).
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    secret = "forgotten-sensitive-excerpt"
    older = topic_photo(8, 108, "older", None, album="first")
    before = topic_photo(9, 109, "old", secret if carried == "caption" else None, album="second")
    if carried == "reply":
        quoted = recording_message(photos=[make_photo(file_unique_id="quoted")], caption=secret)
        quoted.message_id, quoted.message_thread_id = 4, 7
        before.message.reply_to_message = quoted
    after = topic_photo(11, 111, "kept", "nice", album="second")
    reset, command = make_update(text="/clear", message_id=10, thread_id=7), clear_cmd
    reset.update_id = 110
    await bind_update(ctx, reset)
    judged = []

    async def decision(update, context):
        message = update.effective_message
        members = getattr(message, "album_messages", None) or [message]
        replies = [getattr(member, "reply_to_message", None) for member in members]
        judged.append(
            f"{message.caption} | {[getattr(reply, 'caption', None) for reply in replies]}"
            f" | {message_ids(context.chat_message_history)} | {context.conversation_data.get('clear_epoch', 0)}"
        )
        return True

    monkeypatch.setattr(agent_module, "should_respond", decision)
    async with ctx.conversation_lock:
        await handle_photo(older, handler(ctx))
        await handle_photo(before, handler(ctx))
        resetting = asyncio.create_task(command(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        album = asyncio.create_task(held.pop())
        await until(lambda: turn_for(ctx, 11) is not None)
        await settle_loop()
        assert judged == []  # Not judged yet: nothing asks the model outside the lock.
    await asyncio.wait_for(asyncio.gather(resetting, held.pop(), album), 10)

    assert len(judged) == 1 and secret not in judged[0]
    assert judged[0].endswith(" | [11] | 1")  # Under the lock, on the cleared conversation.
    assert not before.message.shown()
    assert after.message.shown() == ["Answer"]
    assert message_ids(ctx.chat_message_history) == [11]
    assert "reply_to" not in ctx.chat_message_history[0].additional_kwargs["telegram"]
    assert not any(secret in str(messages) for messages in ctx.bot_llm.received)


@pytest.mark.parametrize("kept_member_addressed", [True, False], ids=["kept-caption-mentions", "kept-caption-plain"])
@pytest.mark.usefixtures("without_reset_barrier")
async def test_album_owes_an_answer_to_a_kept_caption_mention_whatever_its_takeover_judged(
    boot, make_update, topic_photo, monkeypatch, kept_member_addressed
):
    """An album taken over by a follow-up owes an answer to its kept photo's mention.

    The album takes over an engaged question by the same-sender rule, judged by
    its first, ordinary caption; its second photo arrives after /characterize
    was queued. If that photo's caption mentions the bot, the follow-up answers
    it; otherwise the follow-up decides for itself.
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
    reset = characterize(ctx, make_update, 10, 110)
    caption = "what colour is this?"
    after = topic_photo(11, 111, "kept", "@testbot " + caption if kept_member_addressed else caption, album="pair")
    last = make_update(text="in Spanish please", message_id=12, thread_id=7)
    first.update_id, question.update_id, last.update_id = 107, 108, 112
    await bind_update(ctx, first)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
        await until(lambda: turn_for(ctx, 7) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
        await handle_photo(before, handler(ctx))
        tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await send_engaged(ctx, tasks, handle_message, last)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert characterized(reset)
    assert not after.message.shown()
    assert last.message.shown() == (["Owed answer"] if kept_member_addressed else [])
    assert seen == ([] if kept_member_addressed else [(12, [11, 12])])
    assert message_ids(ctx.chat_message_history) == [11, 12]


@pytest.mark.parametrize("kept_member_addressed", [True, False], ids=["kept-caption-mentions", "kept-caption-plain"])
@pytest.mark.usefixtures("without_reset_barrier")
async def test_collecting_album_taken_over_before_a_clear_answers_its_kept_mention_itself(
    boot, make_update, topic_photo, monkeypatch, kept_member_addressed
):
    """A collecting album taken over before a /clear is released by it, and answers its kept photo on its own.

    A question takes over a collecting album; /clear arrives and cancels the
    question's unsent answer (rule 1); the album's next photo arrives after it.
    What took the album over is before the line, so it owes nothing through
    it: the album answers its kept photo's mention itself (rule 7), or decides
    for itself if the kept photo is plain (rule 2).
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
    middle.update_id, reset.update_id = 109, 110
    await bind_update(ctx, first)
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    async with ctx.conversation_lock:
        await handle_photo(first, handler(ctx))
        await send_engaged(ctx, tasks, handle_message, middle)
        assert turn_for(ctx, 8).superseded
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        assert turn_for(ctx, 9).superseded and not turn_for(ctx, 8).superseded
        await handle_photo(after, handler(ctx))
    await asyncio.wait_for(asyncio.gather(held.pop(), *tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not middle.message.shown()
    assert after.message.shown() == (["Owed answer"] if kept_member_addressed else [])
    assert seen == ([] if kept_member_addressed else [(11, [11])])
    assert message_ids(ctx.chat_message_history) == [11]


@pytest.mark.parametrize("addressed", ["first-caption", "second-caption", "second-replies-to-bot", "none"])
@pytest.mark.parametrize(
    "scenario", ["standalone", "after-taking-over-a-retired-question", "followed-up-after-a-reset"]
)
async def test_album_is_addressed_by_any_of_its_captions(
    boot, request, make_update, topic_photo, recording_message, monkeypatch, scenario, addressed
):
    """An album is one message with all its captions: a mention or reply to the bot on any of them addresses it.

    Every caption is stored, so the model sees them all. The album answers
    without a decision, also after taking over a question that a reset then
    retires (/characterize: a /clear would have cancelled that question at its
    arrival), and so does a follow-up that took the album over. An album
    addressed by none of its captions goes through the normal decision.
    """
    if scenario != "standalone":
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 6
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = make_update(text="hi", message_id=7, thread_id=7)
    question = make_update(text="@testbot a question", message_id=8, thread_id=7)
    reset = characterize(ctx, make_update, 10, 110)
    more = make_update(text="in Spanish please", message_id=13, thread_id=7)
    first.update_id, question.update_id, more.update_id = 107, 108, 113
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
            tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(filed, handler(ctx))
        await handle_photo(other, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        if scenario != "standalone":
            await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        if scenario == "followed-up-after-a-reset":
            await send_engaged(ctx, tasks, handle_message, more)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if scenario != "standalone":
        assert characterized(reset)
        assert not question.message.shown()
    answered = addressed != "none"
    answerer, decider = (more, 13) if scenario == "followed-up-after-a-reset" else (filed, 11)
    assert answerer.message.shown() == (["Owed answer"] if answered else [])
    assert not other.message.shown()
    history = [11, 13] if scenario == "followed-up-after-a-reset" else [11]
    assert seen == ([] if answered else [(decider, history)])
    assert message_ids(ctx.chat_message_history) == history
    # Every caption is stored, and the answer's prompt holds them all.
    assert "look at this" in ctx.chat_message_history[0].content
    assert caption in ctx.chat_message_history[0].content
    if answered:
        assert caption in str(ctx.bot_llm.received[-1])


@pytest.mark.parametrize(
    ("clear", "edited_caption", "answered"),
    [
        pytest.param(False, "withdrawn", True, id="withdrawn-without-reset"),
    ],
)
async def test_mention_withdrawn_before_storage_cannot_outlive_a_reset(
    boot, request, make_update, topic_photo, monkeypatch, clear, edited_caption, answered
):
    """What a turn stores decides its own mentions, not the versions its takeover saw.

    An album takes over an earlier message; before it stores, its later
    caption is edited. The album keeps the first photo, whose mention stands.
    (Its cases with a /characterize queued between the two photos are gone: a
    reset runs in its place in line, after the album sent before it, so it
    never retires that album's first photo before the album answers; see
    ``test_takeover_whose_mention_is_withdrawn_before_storage_decides_with_or_without_a_clear``.)
    """
    if clear:
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    older = make_update(text="hi", message_id=7, thread_id=7)
    reset = characterize(ctx, make_update, 10, 110)
    older.update_id = 107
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
            tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(after, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await handle_edited_message(edit, handler(ctx))
        assert turn_for(ctx, 11).edits[11].caption == edited_caption
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert ctx.is_processed(edit)
    # Without a reset the album is filed under its first photo; after it,
    # under the edited one it kept.
    answerer = edit.effective_message if clear else before.message
    assert answerer.shown() == (["Answer"] if answered else [])
    assert not older.message.shown()
    assert seen == ([] if answered else [(11, [11])])
    if clear:
        assert characterized(reset)
        assert message_ids(ctx.chat_message_history) == [11]
        assert edited_caption in ctx.chat_message_history[0].content


@pytest.mark.parametrize("mentions", [True, False], ids=["mentions-the-bot", "plain"])
@pytest.mark.parametrize("arrives", ["while-clear-queued", "after-clear"])
async def test_late_photo_of_an_album_answered_before_a_clear_is_new_conversation(
    boot, request, make_update, topic_photo, monkeypatch, arrives, mentions
):
    """A /clear forgets an album answered before it: a later photo of that album is new conversation.

    It is no longer context of the forgotten album. Addressed to the bot, it is
    answered; otherwise it decides for itself, like any new message. Whether
    the /clear has run or is still queued (it always clears), it starts an
    album of its own.
    """
    if arrives == "while-clear-queued":
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(5, 105, "original", "@testbot photo", album="answered")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    await held.pop()
    assert original.message.shown() == ["Answer"]
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    reset.update_id = 110
    late = topic_photo(11, 111, "late", ("@testbot " if mentions else "") + "late caption", album="answered")
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    if arrives == "after-clear":
        await clear_cmd(reset, handler(ctx))
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
    else:
        async with ctx.conversation_lock:  # A busy topic: the /clear queues.
            tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
            tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
            await until(lambda: turn_for(ctx, 11) is not None)
    assert turn_for(ctx, 11).engaged is None  # Not context only: an album of its own.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    await asyncio.wait_for(held.pop(), 10)
    assert not held

    assert reset.message.shown() == [CLEARED]
    assert late.message.shown() == (["Answer"] if mentions else [])
    assert seen == ([] if mentions else [(11, [11])])
    assert message_ids(ctx.chat_message_history) == [11]


async def test_late_photo_of_an_answered_album_stays_context_without_a_clear(boot, topic_photo, monkeypatch):
    """With no /clear since its album was answered, a late photo is context only, even mentioning the bot."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(5, 105, "original", "@testbot photo", album="answered")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    await held.pop()
    late = topic_photo(11, 111, "late", "@testbot late caption", album="answered")
    seen = judge(monkeypatch, lambda message_id, history: True)
    await handle_photo(late, handler(ctx))

    assert original.message.shown() == ["Answer"]
    assert not late.message.shown() and not held
    assert seen == []
    assert message_ids(ctx.chat_message_history) == [5, 11]


@pytest.mark.usefixtures("without_reset_barrier")
async def test_album_edited_before_it_is_stored_is_judged_as_edited(boot, make_update, topic_photo, monkeypatch):
    """An album is judged once, under the lock, as edited: an edit that moves its first caption counts.

    While a /clear is queued, an album whose only caption asks a question
    waits behind another album the /clear retires. Before it is stored, its
    other photo gains a caption, so another photo now carries the album's
    first caption. It is judged on the album as edited, never as sent.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    older = topic_photo(8, 108, "old", None, album="earlier")
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    reset.update_id = 110
    first = topic_photo(11, 111, "a", None, album="pair")
    question = topic_photo(12, 112, "b", "Please explain the diagram", album="pair")
    edited = topic_photo(11, 113, "a", "Memories from our trip", album="pair", edited=True)
    await bind_update(ctx, older)
    seen = judge(monkeypatch, lambda message_id, history: message_id == 12)
    async with ctx.conversation_lock:
        await handle_photo(older, handler(ctx))
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(first, handler(ctx))
        await handle_photo(question, handler(ctx))
        album = asyncio.create_task(held.pop())
        await until(lambda: turn_for(ctx, 11) is not None)
    await clearing
    # Still waiting behind the older album's flush: not stored, not judged.
    await handle_edited_message(edited, handler(ctx))
    assert seen == []
    await asyncio.wait_for(asyncio.gather(held.pop(), album), 10)

    assert reset.message.shown() == [CLEARED]
    assert not first.message.shown() and not edited.effective_message.shown()
    # Judged once, on the cleared history, on the album as edited.
    assert seen == [(11, [11])]
    assert message_ids(ctx.chat_message_history) == [11]
    assert ctx.chat_message_history[0].content.endswith("Memories from our trip\nPlease explain the diagram")


@pytest.mark.usefixtures("without_reset_barrier")
async def test_cancelled_album_owes_nothing_after_a_reset(boot, make_update, topic_photo, monkeypatch):
    """An album cancelled before it was stored counts for nothing, whatever its captions said.

    It took over a message that /characterize retires, mentioning the bot in a
    caption; a follow-up took it over. Cancelled, it never reaches history, so
    the follow-up decides for itself.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    older = make_update(text="hi", message_id=7, thread_id=7)
    reset = characterize(ctx, make_update, 10, 110)
    more = make_update(text="have a nice day", message_id=13, thread_id=7)
    older.update_id, more.update_id = 107, 113
    old = topic_photo(8, 108, "old", "@testbot retired", album="pair")
    first = topic_photo(11, 111, "a", "holiday snaps", album="pair")
    other = topic_photo(12, 112, "b", "@testbot a later caption", album="pair")
    await bind_update(ctx, reset)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(older, handler(ctx)))]
        await until(lambda: turn_for(ctx, 7) is not None)
        await handle_photo(old, handler(ctx))
        tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await handle_photo(first, handler(ctx))
        await handle_photo(other, handler(ctx))
        album = asyncio.create_task(held.pop())
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await send_engaged(ctx, tasks, handle_message, more)
        album.cancel()
        with pytest.raises(asyncio.CancelledError):
            await album
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert characterized(reset)
    assert not more.message.shown()
    assert seen == [(13, [13])]
    assert message_ids(ctx.chat_message_history) == [13]


@pytest.mark.parametrize(
    ("text", "edited_text", "owed"),
    [
        pytest.param("@testbot a question", "a question", False, id="mention-withdrawn"),
        pytest.param("a question", "@testbot a question", True, id="mention-added"),
    ],
)
async def test_edit_of_a_saved_superseded_message_counts_in_its_edited_form(
    boot, make_update, topic_photo, monkeypatch, text, edited_text, owed
):
    """A message already saved but not yet answered counts as edited, though its turn was superseded.

    A question is engaged (its answer preparing) when a same-sender follow-up
    takes it over. The question is saved, then edited before the follow-up
    answers (an album still collecting between them holds the follow-up
    back): the edit of a message in its batch restarts the follow-up's answer
    (rule 5). It answers without a decision only if the question, as edited,
    mentions the bot (its own decision was on the text before the edit).
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    question = make_update(text=text, message_id=11, thread_id=7)
    photo = topic_photo(12, 112, "pic", None, album="between")
    more = make_update(text="and another thing", message_id=13, thread_id=7)
    question.update_id, more.update_id = 111, 113
    edit = make_update(text=edited_text, message_id=11, thread_id=7)
    edit.update_id = 114
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await bind_update(ctx, question)
    seen = judge(monkeypatch, lambda message_id, history: message_id == 11)
    entered, release = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # The question is engaged, its answer preparing.
    await handle_photo(photo, handler(ctx))  # Collecting: its flush is held.
    await send_engaged(ctx, tasks, handle_message, more)  # The same sender: it takes the question over.
    follow_up = turn_for(ctx, 13)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: follow_up.superseded)  # Restarted before it stored, let alone answered.
    assert not follow_up.stored
    release.set()
    await asyncio.wait_for(held.pop(), 10)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not question.message.shown() and not photo.message.shown()
    assert more.message.shown() == (["Answer"] if owed else [])
    assert [entry for entry in seen if entry[0] == 13] == ([] if owed else [(13, [11, 12, 13])])
    assert message_ids(ctx.chat_message_history)[:3] == [11, 12, 13]
    assert edited_text in ctx.chat_message_history[0].content


@pytest.mark.parametrize("clear", [False, True], ids=["no-clear", "clear-before-both"])
async def test_takeover_whose_mention_is_withdrawn_before_storage_decides_with_or_without_a_clear(
    boot, request, make_update, monkeypatch, clear
):
    """A takeover's withdrawn mention leaves nothing owed, and a /clear before every message of it changes nothing.

    A mention takes over a plain message, then is edited to drop the mention
    before it is stored. The edited message counts only as edited (rule 5,
    everywhere): nothing is owed, and the takeover decides for itself. A
    /clear before both messages retires nothing it rests on: the same (rule 3).
    """
    if clear:
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    question = make_update(text="a question", message_id=11, thread_id=7)
    more = make_update(text="@testbot more", message_id=12, thread_id=7)
    reset.update_id, question.update_id, more.update_id = 110, 111, 112
    edit = make_update(text="more", message_id=12, thread_id=7)
    edit.update_id = 113
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await bind_update(ctx, question)
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    async with ctx.conversation_lock:
        if clear:
            tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        await send_engaged(ctx, tasks, handle_message, more)
        await handle_edited_message(edit, handler(ctx))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if clear:
        assert reset.message.shown() == [CLEARED]
    assert not question.message.shown()
    assert more.message.shown() + edit.effective_message.shown() == []
    assert seen == [(12, [11, 12])]
    assert message_ids(ctx.chat_message_history) == [11, 12]


async def test_album_emptied_by_a_clear_lets_a_later_photo_start_its_own_turn(boot, make_update, topic_photo):
    """An album whose photos a /clear retired before it was stored counts for nothing.

    A later photo of it is new conversation: it starts its own album and, mentioning the bot, is answered.
    """
    ctx = await boot(*(["I can see it."] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    old = topic_photo(25, 101, "a", album="g")
    await handle_photo(old, ctx)
    reset = make_update(text="/clear", message_id=26, thread_id=7)
    reset.update_id = 102
    await clear_cmd(reset, handler(ctx))
    await held.pop()
    assert not ctx.chat_message_history and not old.message.shown()
    late = topic_photo(27, 103, "b", "@testbot describe me", album="g")
    await handle_photo(late, handler(ctx))
    assert len(held) == 1  # A new album, not context of the emptied one.
    await asyncio.wait_for(held.pop(), 10)

    assert ctx.is_processed(late)
    assert late.message.shown() == ["I can see it."]


async def test_album_retried_after_a_cancelled_download_is_answered(boot, topic_photo):
    """An album cancelled while downloading counts for nothing: its redelivery is answered as a new album."""
    ctx = await boot(*(["Answer to album question."] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    tasks = []
    ctx.application.create_task = lambda coro, **kwargs: tasks.append(asyncio.create_task(coro))
    first = topic_photo(25, 101, "a", "@testbot describe this", album="g")
    second = topic_photo(26, 102, "b", album="g")
    size = first.message.photo[0]
    get_file = size.get_file
    downloading = asyncio.Event()

    async def stalled(**kwargs):
        downloading.set()
        await asyncio.Future()

    size.get_file = stalled
    await handle_photo(first, ctx)
    await handle_photo(second, handler(ctx))
    await asyncio.wait_for(downloading.wait(), 5)
    tasks[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]
    size.get_file = get_file
    assert not ctx.is_processed(first)
    for member in (first, second):
        await handle_photo(member, handler(ctx))
    await asyncio.wait_for(asyncio.gather(*tasks[1:]), 10)

    assert first.message.shown() == ["Answer to album question."]
    assert message_ids(ctx.chat_message_history) == [25]


async def test_album_decision_sees_every_caption(boot, topic_photo, monkeypatch):
    """The engagement decision on an album, like its answer, reads every caption."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(11, 111, "a", "holiday snapshots", album="pair")
    second = topic_photo(12, 112, "b", "which city is this?", album="pair")
    judged = []

    async def should_respond(update, context):
        judged.append(update.effective_message.caption)
        return True

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    await handle_photo(first, ctx)
    await handle_photo(second, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    assert judged == ["holiday snapshots\nwhich city is this?"]
    assert first.message.shown() == ["Answer"]
    assert "which city is this?" in str(ctx.bot_llm.received[-1])


async def test_album_mentioning_the_bot_on_a_later_caption_takes_over(boot, make_update, topic_photo, monkeypatch):
    """An album addressed on any caption takes over an earlier unanswered message and answers both."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    older = make_update(text="@testbot first question", message_id=7, thread_id=7)
    older.update_id = 107
    first = topic_photo(11, 111, "a", "second question follows", album="pair")
    second = topic_photo(12, 112, "b", "@testbot new question", album="pair")
    await bind_update(ctx, older)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(older, handler(ctx)))]
        await until(lambda: turn_for(ctx, 7) is not None)
        await handle_photo(first, handler(ctx))
        await handle_photo(second, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not older.message.shown()
    assert first.message.shown() == ["Answer"]
    assert seen == []
    assert message_ids(ctx.chat_message_history) == [7, 11]


@pytest.mark.usefixtures("without_reset_barrier")
async def test_follow_up_answers_an_album_addressed_on_a_later_caption_after_a_clear(
    boot, make_update, topic_photo, monkeypatch
):
    """A post-clear album that mentions the bot on any caption is answered, combined with a follow-up.

    While a /clear is queued, an album mentioning the bot only on its later
    caption takes over an earlier message sent after the /clear, and a
    same-sender follow-up takes the album over. The follow-up answers all of
    them, without a decision.
    """
    ctx = await boot(*(["Owed answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    reset = make_update(text="/clear", message_id=8, thread_id=7)
    old = make_update(text="incoming", message_id=9, thread_id=7)
    first = topic_photo(11, 111, "a", "holiday snaps", album="pair")
    second = topic_photo(12, 112, "b", "@testbot where is this?", album="pair")
    more = make_update(text="a bit more detail please", message_id=13, thread_id=7)
    reset.update_id, old.update_id, more.update_id = 108, 109, 113
    await bind_update(ctx, reset)
    seen = judge(monkeypatch, lambda message_id, history: False)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(old, handler(ctx))))
        await until(lambda: turn_for(ctx, 9) is not None)
        await handle_photo(first, handler(ctx))
        await handle_photo(second, handler(ctx))
        tasks.append(asyncio.create_task(held.pop()))
        await until(lambda: (turn := turn_for(ctx, 11)) is not None and turn.engaged)
        await send_engaged(ctx, tasks, handle_message, more)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    assert not old.message.shown() and not first.message.shown()
    assert more.message.shown() == ["Owed answer"]
    assert seen == []
    assert message_ids(ctx.chat_message_history) == [9, 11, 13]
    assert "where is this?" in str(ctx.bot_llm.received[-1])


async def test_album_reply_to_the_bot_on_a_later_item_addresses_it_and_brings_the_target(
    boot, topic_photo, recording_message, make_photo, monkeypatch
):
    """A later item's reply to the bot's photo addresses the album, and that photo joins the answer."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(11, 111, "a", "photos from today", album="pair")
    second = topic_photo(12, 112, "b", "compare with your earlier photo", album="pair")
    target = recording_message(photos=[make_photo(file_unique_id="earlier", data=b"earlier")], user_id=ctx.bot.id)
    target.message_id, target.message_thread_id = 3, 7
    second.message.reply_to_message = target
    seen = judge(monkeypatch, lambda message_id, history: False)
    await handle_photo(first, ctx)
    await handle_photo(second, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    assert first.message.shown() == ["Answer"]
    assert seen == []
    assert image_ids(ctx.bot_llm.received[-1]) == {"a", "b", "earlier"}


@pytest.mark.parametrize(
    ("arrival", "cancelled"),
    [
        pytest.param("preparing", True, id="answer-preparing"),
        pytest.param("waiting", True, id="answer-waiting-for-the-lock"),
        pytest.param("sending", False, id="answer-already-sending"),
        pytest.param("redelivered-clear", False, id="redelivered-clear-clears-nothing"),
        pytest.param("characterize", False, id="characterize-may-not-clear"),
    ],
)
async def test_clear_cancels_unsent_answers_to_messages_before_it(boot, make_update, monkeypatch, arrival, cancelled):
    """A /clear cancels, at its arrival, every answer to messages before it that has sent nothing yet (rule 1).

    Preparing or still waiting for the conversation, the answer is cancelled;
    one already sending finishes. A reset that will not clear cancels nothing:
    a redelivered /clear, or a /characterize, which clears only if it succeeds
    (here it has no prompt).
    """
    ctx = await boot(*(["Pre-clear answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    question = make_update(text="@testbot question", message_id=5, thread_id=7)
    question.update_id = 105
    if arrival == "characterize":
        reset, command = characterize(ctx, make_update, 6, 106), characterize_cmd
        reset.message.text = "/characterize"
    else:
        reset, command = make_update(text="/clear", message_id=6, thread_id=7), clear_cmd
        reset.update_id = 106
    await bind_update(ctx, question)
    if arrival == "redelivered-clear":
        await clear_cmd(reset, handler(ctx))  # It ran already; this delivery is a duplicate.
    entered, release = hold_first_answer(monkeypatch)
    if arrival == "waiting":
        async with ctx.conversation_lock:
            answering = asyncio.create_task(handle_message(question, handler(ctx)))
            await until(lambda: turn_for(ctx, 5) is not None)
            clearing = asyncio.create_task(command(reset, handler(ctx)))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
            assert turn_for(ctx, 5).superseded
    else:
        answering = asyncio.create_task(handle_message(question, handler(ctx)))
        await asyncio.wait_for(entered.wait(), 5)
        if arrival == "sending":
            turn_for(ctx, 5).committed = True  # Its first Telegram write has started.
        clearing = asyncio.create_task(command(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        assert turn_for(ctx, 5).superseded == cancelled
    release.set()
    await asyncio.wait_for(asyncio.gather(answering, clearing), 10)

    assert question.message.shown() == ([] if cancelled else ["Pre-clear answer"])
    if arrival == "characterize":
        assert reset.message.shown() == ["No prompt provided."]
    else:
        assert reset.message.shown() == [CLEARED]
    if arrival in ("redelivered-clear", "characterize"):
        assert message_ids(ctx.chat_message_history) == [5]
    else:
        assert not ctx.chat_message_history


@pytest.mark.parametrize("clear", [False, True], ids=["no-clear", "after-a-clear"])
async def test_edit_of_an_earlier_message_in_the_batch_restarts_the_answer(boot, make_update, monkeypatch, clear):
    """Editing any message of a batch being combined, before the reply, restarts the answer with the edit (rule 5).

    A plain message is taken over by a question to the bot, whose answer is
    preparing when the earlier message is edited. The answer starts again, on
    the conversation as edited, and still replies to the question, owed to its
    mention. With or without a /clear before them.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    reset = make_update(text="/clear", message_id=8, thread_id=7)
    original = make_update(text="wrong-city", message_id=10, thread_id=7)
    question = make_update(text="@testbot where shall we go?", message_id=11, thread_id=7)
    reset.update_id, original.update_id, question.update_id = 108, 110, 111
    edit = edit_of(make_update, 10, 112, "correct-city")
    await bind_update(ctx, original)
    if clear:
        await clear_cmd(reset, handler(ctx))
    seen = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(original, handler(ctx)))]
        await until(lambda: turn_for(ctx, 10) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
    await asyncio.wait_for(entered.wait(), 5)
    answer = turn_for(ctx, 11)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: answer.superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() == ["Answer"]
    assert not original.message.shown() and not edit.effective_message.shown()
    assert seen == []
    assert message_ids(ctx.chat_message_history)[:2] == [10, 11]
    assert ctx.chat_message_history[0].content.endswith("correct-city")
    assert "correct-city" in str(ctx.bot_llm.received[-1])


async def test_an_answer_passed_along_is_not_a_decision(boot, make_update, monkeypatch):
    """A follow-up that answers on engagement passed along to it records no relevance decision (rule 5).

    A mention takes over an earlier message, and a same-sender "ok thanks"
    takes the mention over; its answer is preparing when the mention is edited
    away, which restarts it. The follow-up never judged anything itself, so
    nothing is owed any more: the restart decides for itself.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    older = make_update(text="hi", message_id=9, thread_id=7)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    thanks = make_update(text="ok thanks", message_id=12, thread_id=7)
    older.update_id, question.update_id, thanks.update_id = 109, 111, 112
    edit = edit_of(make_update, 11, 113, "a question")
    await bind_update(ctx, older)
    seen = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(older, handler(ctx)))]
        await until(lambda: turn_for(ctx, 9) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
        await send_engaged(ctx, tasks, handle_message, thanks)
    await asyncio.wait_for(entered.wait(), 5)
    follow_up = turn_for(ctx, 12)
    # Engaged on the mention's account: no decision of its own, and not owned.
    assert follow_up.engaged and follow_up.decided_epoch is None and not follow_up.owns_engagement
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: follow_up.superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not any(update.effective_message.shown() for update in (older, question, thanks, edit))
    assert seen == [(12, [9, 11, 12])]
    assert "@testbot" not in ctx.chat_message_history[1].content


@pytest.mark.parametrize("follow_up", [False, True], ids=["restart-alone", "restart-then-follow-up"])
@pytest.mark.parametrize(
    ("edited_text", "owed"),
    [
        pytest.param("a question", False, id="mention-withdrawn"),
        pytest.param("@testbot a question, reworded", True, id="mention-kept"),
    ],
)
async def test_edit_restart_answers_without_deciding_only_while_something_is_owed(
    boot, make_update, monkeypatch, follow_up, edited_text, owed
):
    """An edit restart re-checks, as edited, the answer passed along to it (rule 5; rule 7 after a /clear).

    After a /clear, a mention takes over an earlier message, and its answer is
    preparing when it is edited. Withdrawn, the mention leaves nothing owed:
    the restart, or a same-sender follow-up that takes it over, decides for
    itself. Kept, the answer stands without a decision.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    reset = make_update(text="/clear", message_id=8, thread_id=7)
    older = make_update(text="hi", message_id=9, thread_id=7)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    thanks = make_update(text="ok thanks", message_id=13, thread_id=7)
    reset.update_id, older.update_id, question.update_id, thanks.update_id = 108, 109, 111, 113
    edit = edit_of(make_update, 11, 112, edited_text)
    await bind_update(ctx, older)
    await clear_cmd(reset, handler(ctx))
    seen = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(older, handler(ctx)))]
        await until(lambda: turn_for(ctx, 9) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
    await asyncio.wait_for(entered.wait(), 5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    restart = restarts_of(ctx)[0]
    assert restart.engaged and not restart.owns_engagement  # Passed along, not owned.
    if follow_up:
        await send_engaged(ctx, tasks, handle_message, thanks)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    answered = question.message.shown() + edit.effective_message.shown() + thanks.message.shown()
    assert answered == (["Answer"] if owed else [])
    decided = (13, [9, 11, 13]) if follow_up else (11, [9, 11])
    assert seen == ([] if owed else [decided])
    assert ctx.chat_message_history[1].content.endswith(edited_text)


@pytest.mark.parametrize(
    ("edited", "text", "decides_again"),
    [
        pytest.param(9, "never mind", True, id="judged-message-edited"),
        pytest.param(11, "and in Barcelona?", False, id="follow-up-edited"),
    ],
)
async def test_a_decision_stands_only_for_the_version_it_judged(
    boot, make_update, monkeypatch, edited, text, decides_again
):
    """An edit restart reuses a relevance decision only while the message it judged is unedited (rule 5).

    A question judged relevant under the lock is answering when a same-sender
    follow-up takes it over; the follow-up's answer, on that decision, is
    preparing when one of them is edited. If the question itself changed, the
    restart decides again. If only the follow-up changed, the decision on the
    question stands, and the answer reads the edit.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    question = make_update(text="what about the weather in Madrid?", message_id=9, thread_id=7)
    follow = make_update(text="and tomorrow?", message_id=11, thread_id=7)
    question.update_id, follow.update_id = 109, 111
    edit = edit_of(make_update, edited, 112, text)
    await bind_update(ctx, question)
    seen = []

    async def should_respond(update, context):
        message = update.effective_message
        seen.append((message.message_id, message.text))
        return message.text == "what about the weather in Madrid?"

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    entered, release = hold_answers(monkeypatch, 2)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered[0].wait(), 5)  # Judged relevant; its answer preparing.
    await send_engaged(ctx, tasks, handle_message, follow)  # The same sender: it takes the question over.
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 5)  # The follow-up's answer, on the question's decision.
    answer = turn_for(ctx, 11)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: answer.superseded)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    # The question's decision, then (only for an edited question) the restart's, on what it answers.
    assert seen == [(9, "what about the weather in Madrid?")] + ([(11, "and tomorrow?")] if decides_again else [])
    answered = question.message.shown() + follow.message.shown() + edit.effective_message.shown()
    assert answered == ([] if decides_again else ["Answer"])
    if not decides_again:
        assert "Barcelona" in str(ctx.bot_llm.received[-1])


@pytest.mark.parametrize("case", ["album-sent-after-a-queued-clear", "redelivered-clear-queued"])
@pytest.mark.usefixtures("without_reset_barrier")
async def test_late_photo_stays_context_unless_a_clear_ran_since_its_album(
    boot, make_update, topic_photo, monkeypatch, case
):
    """A late photo of an answered album is context, unless a /clear that ran since put its album before the line.

    An album sent after a queued /clear is after its line, though the /clear
    has not run yet; a redelivered /clear clears nothing. Either way the late
    photo is not new conversation (rule 1). Once its album was answered it is
    context only, even mentioning the bot; while the album, flushed, still
    waits behind the queued /clear and has not stored anything, it is one of
    its items (rule 6), and the album is answered once.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    reset = make_update(text="/clear", message_id=5, thread_id=7)
    reset.update_id = 105
    first = topic_photo(10, 110, "a", "@testbot first", album="g")
    late = topic_photo(11, 111, "b", "@testbot second", album="g")
    await bind_update(ctx, reset)
    seen = judge(monkeypatch, lambda message_id, history: True)
    if case == "redelivered-clear-queued":
        await clear_cmd(reset, handler(ctx))
        await handle_photo(first, handler(ctx))
        await held.pop()
    async with ctx.conversation_lock:  # A busy topic: the /clear queues.
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        if case == "album-sent-after-a-queued-clear":
            await handle_photo(first, handler(ctx))
            tasks.append(asyncio.create_task(held.pop()))  # Its flush waits behind the /clear.
            await until(lambda: any(key[1] == "g" for key in ctx.bot_data.get("flushed_albums", {})))
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        if case == "album-sent-after-a-queued-clear":
            assert turn_for(ctx, 11) is turn_for(ctx, 10)  # One of the album's items, not stored yet.
        else:
            assert turn_for(ctx, 11).engaged is False  # A straggler, not an album of its own.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not held
    assert reset.message.shown() == [CLEARED]
    assert first.message.shown() == ["Answer"]
    assert not late.message.shown()
    assert seen == []
    if case == "album-sent-after-a-queued-clear":
        (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
        assert entry.additional_kwargs["album_message_ids"] == [10, 11]
    else:
        assert message_ids(ctx.chat_message_history) == [10, 11]


@pytest.mark.parametrize("reset_kind", ["clear", "characterize", "characterize-that-fails"])
@pytest.mark.usefixtures("without_reset_barrier")
async def test_restart_allowance_is_not_passed_on_across_a_reset_line(boot, make_update, monkeypatch, reset_kind):
    """A takeover after a reset's line inherits no restarts from what the reset retired (rule 2), and only that.

    With one restart allowed, a question to the bot sent after the reset is
    taken over by a clarification, once the reset has run. An older message
    waited before the line: a /clear cancels its answer at arrival, so the
    question cannot take it over; /characterize does not, so the question
    takes it over, which costs none of the allowance once the reset retires the
    older message. A /characterize that fails retires nothing: the takeover
    used the one restart allowed, and the clarification is answered on its own
    (rule 3).
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1
    old = make_update(text="old", message_id=8, thread_id=7)
    first = make_update(text="@testbot question", message_id=11, thread_id=7)
    last = make_update(text="@testbot clarification", message_id=12, thread_id=7)
    old.update_id, first.update_id, last.update_id = 108, 111, 112
    if reset_kind == "clear":
        reset, command = make_update(text="/clear", message_id=10, thread_id=7), clear_cmd
        reset.update_id = 110
    else:
        reset, command = characterize(ctx, make_update, 10, 110), characterize_cmd
        if reset_kind == "characterize-that-fails":
            reset.message.text = "/characterize"
    await bind_update(ctx, old)
    entered, release = hold_first_answer(monkeypatch)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(old, handler(ctx)))]
        await until(lambda: turn_for(ctx, 8) is not None)
        tasks.append(asyncio.create_task(command(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(first, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        if reset_kind != "clear":
            await until(lambda: turn_for(ctx, 11).engaged)  # It took the older message over.
    await asyncio.wait_for(entered.wait(), 5)  # The reset has run; the question's answer is preparing.
    question = turn_for(ctx, 11)
    tasks.append(asyncio.create_task(handle_message(last, handler(ctx))))
    await until(lambda: turn_for(ctx, 12) is not None)
    cleared = reset_kind != "characterize-that-fails"
    if cleared:
        await until(lambda: question.superseded)
    else:
        for _ in range(20):
            await asyncio.sleep(0)
        assert not question.superseded  # The cap: one restart, already used.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not old.message.shown()
    assert first.message.shown() == ([] if cleared else ["Answer"])
    assert last.message.shown() == ["Answer"]
    assert message_ids(ctx.chat_message_history) == ([11, 12] if cleared else [8, 11, 12])
    if reset_kind == "characterize-that-fails":
        assert reset.message.shown() == ["No prompt provided."]


@pytest.mark.parametrize("shape", ["album", "single-photo"])
async def test_a_caption_is_never_parsed_as_a_command(boot, topic_photo, monkeypatch, shape):
    """A caption starting with "/" is text, never a command: kept whole and judged like any caption (rule 6)."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    decided = []

    async def make_decision(*args, update, **kwargs):
        decided.append(update.effective_message.caption)
        return True

    monkeypatch.setattr(autoreply_module, "make_decision", make_decision)
    if shape == "album":
        first = topic_photo(10, 110, "a", "/etc/passwd", album="g")
        second = topic_photo(11, 111, "b", "what file is this?", album="g")
        await bind_update(ctx, first)
        ctx.chat_autoreply_mode = True
        await handle_photo(first, handler(ctx))
        await handle_photo(second, handler(ctx))
        await held.pop()
        caption = "/etc/passwd\nwhat file is this?"
    else:
        first = topic_photo(10, 110, "a", "/start the engine, what is this?")
        await bind_update(ctx, first)
        ctx.chat_autoreply_mode = True
        await handle_photo(first, handler(ctx))
        caption = "/start the engine, what is this?"

    assert first.message.shown() == ["Answer"]
    assert decided == [caption]
    assert ctx.chat_message_history[0].content.endswith(": " + caption)
    prompt = str(ctx.bot_llm.received[-1])
    assert all(line in prompt for line in caption.split("\n"))


@pytest.mark.parametrize("case", ["takeover", "alone-after-a-clear"])
async def test_staleness_cutoff_applies_to_every_answer_not_asked_for(boot, request, make_update, monkeypatch, case):
    """A message to the bot that waited over two minutes is not answered, however its answer was owed (rule 7).

    The cutoff applies to everything: to a message after a /clear that decides
    for itself, and to one that would take an earlier one over. That one takes
    nothing over, since it will not be answered: the earlier message is
    answered on its own decision.
    """
    if case == "alone-after-a-clear":
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    reset = make_update(text="/clear", message_id=8, thread_id=7)
    older = make_update(text="hi", message_id=9, thread_id=7)
    late = make_update(text="@testbot please help", message_id=11, thread_id=7)
    reset.update_id, older.update_id, late.update_id = 108, 109, 111
    late.message.date = datetime.now(UTC) - timedelta(minutes=3)
    await bind_update(ctx, older)
    seen = judge(monkeypatch, lambda message_id, history: True)
    async with ctx.conversation_lock:  # A busy topic.
        if case == "takeover":
            tasks = [asyncio.create_task(handle_message(older, handler(ctx)))]
            await until(lambda: turn_for(ctx, 9) is not None)
            tasks.append(asyncio.create_task(handle_message(late, handler(ctx))))
            await until(lambda: turn_for(ctx, 11) is not None)
            await settle_loop()
            assert not turn_for(ctx, 9).superseded  # Not taken over by a message that is past the cutoff.
        else:
            tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
            tasks.append(asyncio.create_task(handle_message(late, handler(ctx))))
            await until(lambda: turn_for(ctx, 11) is not None)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not late.message.shown()
    # The earlier message, not taken over, decides for itself (and is answered).
    assert older.message.shown() == (["Answer"] if case == "takeover" else [])
    assert seen == ([(9, [9])] if case == "takeover" else [])
    assert message_ids(ctx.chat_message_history) == ([9, 11] if case == "takeover" else [11])


@pytest.mark.parametrize("edited", ["just-now", "long-ago"])
async def test_an_edit_restart_waits_from_the_edit(boot, make_update, monkeypatch, edited):
    """An edit restart's staleness is measured from the edit: the user's latest word (rule 7's cutoff).

    A question's answer is preparing when it is edited, by then over two
    minutes after it was sent: the restart still answers. An edit made over
    two minutes ago (delivered late) is stale too: the restart does not.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    question.update_id = 111
    edit = edit_of(make_update, 11, 112, "@testbot a better question")
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)
    sent = datetime.now(UTC) - timedelta(minutes=3)
    question.message.date = edit.edited_message.date = sent  # Sent long ago.
    if edited == "long-ago":
        edit.edited_message.edit_date = sent + timedelta(seconds=10)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() + edit.effective_message.shown() == (["Answer"] if edited == "just-now" else [])


@pytest.mark.parametrize("arrival", ["preparing", "waiting"])
async def test_clear_cancels_an_unsent_answer_with_combining_disabled(boot, make_update, monkeypatch, arrival):
    """Rule 1 holds whether or not combining is enabled: a /clear cancels an answer that has sent nothing yet."""
    ctx = await boot(*(["Pre-clear answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 0
    question = make_update(text="@testbot private question", message_id=8, thread_id=7)
    reset = make_update(text="/clear", message_id=9, thread_id=7)
    question.update_id, reset.update_id = 108, 109
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch)
    if arrival == "waiting":
        async with ctx.conversation_lock:
            answering = asyncio.create_task(handle_message(question, handler(ctx)))
            await until(lambda: turn_for(ctx, 8) is not None)
            clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    else:
        answering = asyncio.create_task(handle_message(question, handler(ctx)))
        await asyncio.wait_for(entered.wait(), 5)
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    release.set()
    await asyncio.wait_for(asyncio.gather(answering, clearing), 10)

    assert not question.message.shown()
    assert reset.message.shown() == [CLEARED]
    assert not ctx.chat_message_history


def reset_of(ctx, make_update, kind, message_id, update_id):
    """A /clear, a /characterize, or a /characterize that fails (no prompt), with its command."""
    if kind == "clear":
        update = make_update(text="/clear", message_id=message_id, thread_id=7)
        update.update_id = update_id
        return update, clear_cmd
    update = characterize(ctx, make_update, message_id, update_id)
    if kind == "characterize-that-fails":
        update.message.text = "/characterize"
    return update, characterize_cmd


def registered(ctx, message_id) -> bool:
    """Whether anything was registered for a message: a turn, or a pending route."""
    return turn_for(ctx, message_id) is not None or message_id in ctx.chat_data.get("pending_message_routes", {})


async def settle_loop():
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.mark.parametrize("combining", [True, False], ids=["combining", "combining-disabled"])
@pytest.mark.parametrize("kind", ["clear", "characterize", "characterize-that-fails"])
async def test_messages_sent_while_a_reset_is_queued_wait_for_it(boot, make_update, monkeypatch, kind, combining):
    """The reset barrier: input sent while a reset is queued registers nothing until it finishes.

    Two questions are sent while a reset waits behind a busy topic. Neither
    registers a turn or a route until the reset has run, then they go on in
    arrival order, as messages sent just after it: the second takes the first
    over and answers both, after a reset that cleared or one that failed.
    With combining disabled, each is answered.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3 if combining else 0
    before = make_update(text="something earlier", message_id=8, thread_id=7)
    first = make_update(text="@testbot first question", message_id=11, thread_id=7)
    second = make_update(text="@testbot second question", message_id=12, thread_id=7)
    before.update_id, first.update_id, second.update_id = 108, 111, 112
    reset, command = reset_of(ctx, make_update, kind, 10, 110)
    await bind_update(ctx, before)
    seen = judge(monkeypatch, lambda message_id, history: False)
    await handle_message(before, handler(ctx))
    async with ctx.conversation_lock:  # A busy topic: the reset queues.
        tasks = [asyncio.create_task(command(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for update in (first, second):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
        await settle_loop()
        assert not registered(ctx, 11) and not registered(ctx, 12)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    cleared = kind != "characterize-that-fails"
    answers = ([], ["Answer"]) if combining else (["Answer"], ["Answer"])
    assert (first.message.shown(), second.message.shown()) == answers
    assert seen == [(8, [8])]  # Only the message before the reset was judged.
    assert message_ids(ctx.chat_message_history) == ([11, 12] if cleared else [8, 11, 12])


@pytest.mark.parametrize("kind", ["clear", "characterize-that-fails"])
async def test_edits_and_reactions_sent_while_a_reset_is_queued_wait_for_it(boot, make_update, kind):
    """An edit and a reaction sent while a reset is queued are handled after it, as if sent just after it.

    After a reset that cleared, the edited message is forgotten: the edit is
    only noted, and the reaction to it is dropped. After one that failed, both
    apply to the message as usual.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    stored = text_update("original text", thread=7)
    await run_agent(stored, ctx, engage=False)
    edit = text_update("edited text", thread=7, edited=True, update_id=903)
    reaction = reaction_update(update_id=904, message_id=10, new=[reaction_emoji("👍")])
    reset, command = reset_of(ctx, make_update, kind, 20, 920)
    async with ctx.conversation_lock:  # A busy topic: the reset queues.
        tasks = [asyncio.create_task(command(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
        tasks.append(asyncio.create_task(handle_message_reaction(reaction, handler(ctx))))
        waiting = ctx.conversation_data[RESET_BARRIER].waiting
        await until(lambda: len(waiting) == 2)
        assert {id(entry.update) for entry in waiting.values()} == {id(edit), id(reaction)}
        assert not ctx.is_processed(edit) and not ctx.is_processed(reaction)
        assert not ctx.conversation_data.get("waiting_edits")
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    contents = [item.content for item in ctx.chat_message_history]
    if kind == "clear":
        assert message_ids(ctx.chat_message_history) == []
        assert not any("message_reaction" in content for content in contents)
        assert any('"original_in_recent_history": false' in content for content in contents)
    else:
        assert ctx.chat_message_history[0].content.endswith("edited text")
        assert any("message_reaction" in content for content in contents)


@pytest.mark.parametrize("second", ["clear", "characterize"])
async def test_input_between_two_queued_resets_is_forgotten_by_the_second(boot, make_update, monkeypatch, second):
    """With two resets queued, input between them waits for the first only, and the second forgets it.

    A message and an edit sent between them wait at the barrier for the first
    /clear. A second /clear cancels their answer as it arrives (rule 1): they
    are forgotten as they pass, and it retires them. A second /characterize
    cancels nothing (it may not clear): they go on once the first /clear has
    run, as if sent just after it, and are handled before it, in arrival
    order; it then forgets them as it clears. A message sent after both waits
    for both and is answered.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    before = make_update(text="something earlier", message_id=8, thread_id=7)
    before.update_id = 108
    first_reset, _ = reset_of(ctx, make_update, "clear", 10, 110)
    between = make_update(text="@testbot between the resets", message_id=11, thread_id=7)
    edit = edit_of(make_update, 8, 114, "@testbot an edit between the resets")
    second_reset, second_command = reset_of(ctx, make_update, second, 12, 112)
    after = make_update(text="@testbot after both", message_id=13, thread_id=7)
    between.update_id, after.update_id = 111, 113
    await bind_update(ctx, before)
    seen = judge(monkeypatch, lambda message_id, history: False)
    await handle_message(before, handler(ctx))
    async with ctx.conversation_lock:  # A busy topic: both resets queue.
        tasks = [asyncio.create_task(clear_cmd(first_reset, handler(ctx)))]
        await until(lambda: len(ctx.conversation_data.get("pending_history_resets", {})) == 1)
        for update in (between, edit):
            handle = handle_edited_message if update is edit else handle_message
            tasks.append(asyncio.create_task(handle(update, handler(ctx))))
        await settle_loop()
        tasks.append(asyncio.create_task(second_command(second_reset, handler(ctx))))
        await until(lambda: len(ctx.conversation_data.get("pending_history_resets", {})) == 2)
        tasks.append(asyncio.create_task(handle_message(after, handler(ctx))))
        await settle_loop()
        assert not registered(ctx, 11) and not registered(ctx, 13) and not ctx.is_processed(edit)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert first_reset.message.shown() == [CLEARED]
    if second == "clear":
        assert second_reset.message.shown() == [CLEARED]
    else:
        assert characterized(second_reset)
    # Answered before a /characterize, which cancels nothing; never before a /clear.
    assert between.message.shown() == ([] if second == "clear" else ["Answer"])
    assert not edit.effective_message.shown()
    assert after.message.shown() == ["Answer"]
    assert seen == [(8, [8])]
    assert message_ids(ctx.chat_message_history) == [13]
    assert not any("message_edited" in str(item.content) for item in ctx.chat_message_history)
    assert ctx.is_processed(between) and ctx.is_processed(edit)


def queued(ctx, update) -> bool:
    """Whether an update has taken its place: waiting at the reset barrier, holding a place in line, or registered."""
    barrier = ctx.conversation_data.get(RESET_BARRIER)
    if barrier is not None and any(entry.update is update for entry in barrier.waiting.values()):
        return True
    if any(turn.command and turn.filed_update is update for turn in ctx.conversation_data.get("turns", [])):
        return True
    message = getattr(update, "effective_message", None)
    return message is not None and registered(ctx, message.message_id)


@pytest.mark.parametrize("reset", [True, False], ids=["after-a-queued-clear", "no-reset"])
async def test_a_control_sent_after_a_waiting_message_applies_after_it(boot, make_update, monkeypatch, reset):
    """Arrival order holds across the reset barrier for controls too.

    A question is sent, then a /system that changes the prompt. The question
    is handled first, under the prompt in force when it was sent, and only then
    does the /system apply. Sent while a /clear is queued, the question waits
    for the /clear and is answered under the default prompt the /clear sets;
    the /system waits behind it. Without a reset, it is the prompt already in
    force.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.admin_user_ids = [99]
    before = make_update(text="something earlier", message_id=8, thread_id=7)
    question = make_update(text="@testbot which prompt?", message_id=11, thread_id=7)
    control = make_update(text="/system You are ROBOT-ONE.", message_id=12, thread_id=7)
    before.update_id, question.update_id, control.update_id = 108, 111, 112
    clear, _ = reset_of(ctx, make_update, "clear", 10, 110)
    await bind_update(ctx, before)
    ctx.chat_system_prompt = "You are PIRATE-ZERO."
    judge(monkeypatch, lambda message_id, history: False)
    await handle_message(before, handler(ctx))
    async with ctx.conversation_lock:  # A busy topic.
        tasks = []
        if reset:
            tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
        await until(lambda: queued(ctx, control))
        calls = len(ctx.bot_llm.received)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    answered = [
        messages
        for messages in ctx.bot_llm.received[calls:]
        if any("which prompt?" in str(item.content) for item in messages)
    ]
    prompts = " ".join(str(item.content) for messages in answered for item in messages)
    assert answered and question.message.shown() == ["Answer"]
    assert "ROBOT-ONE" not in prompts  # Answered before the /system applied.
    assert ("PIRATE-ZERO" in prompts) is not reset  # The /clear set the default prompt.
    assert control.message.shown() == ["Updated the system prompt."]
    assert ctx.chat_system_prompt == "You are ROBOT-ONE."


@pytest.mark.parametrize("reset", [True, False], ids=["after-a-queued-clear", "no-reset"])
async def test_a_chat_event_after_a_waiting_message_is_recorded_after_it(boot, make_update, monkeypatch, reset):
    """A chat event that arrives after a message is recorded after it, across the reset barrier too.

    Sent while a /clear is queued, the question waits for the /clear, and the
    topic rename that follows it waits behind it rather than being recorded
    first, right after the /clear.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    before = make_update(text="something earlier", message_id=8, thread_id=7)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    before.update_id, question.update_id = 108, 111
    renamed = Update.de_json(
        {
            "update_id": 112,
            "message": {
                "message_id": 12,
                "from": USER,
                "chat": CHAT,
                "date": 1795348910,
                "message_thread_id": 7,
                "is_topic_message": True,
                "forum_topic_edited": {"name": "Renamed topic"},
            },
        },
        None,
    )
    clear, _ = reset_of(ctx, make_update, "clear", 10, 110)
    await bind_update(ctx, before)
    judge(monkeypatch, lambda message_id, history: False)
    await handle_message(before, handler(ctx))
    async with ctx.conversation_lock:  # A busy topic.
        tasks = []
        if reset:
            tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(handle_chat_event(renamed, handler(ctx))))
        await until(lambda: queued(ctx, renamed))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    history = ctx.chat_message_history
    asked = next(index for index, item in enumerate(history) if "a question" in str(item.content))
    event = next(index for index, item in enumerate(history) if "topic_edited" in str(item.content))
    assert asked < event
    assert question.message.shown() == ["Answer"]
    assert message_ids(history) == ([11] if reset else [8, 11])


async def test_a_control_between_two_queued_clears_runs_between_them(boot, make_update):
    """A control sent between two queued /clears, with nothing waiting at the barrier, runs between them.

    It need not wait for the first /clear: that one is already ahead of it in
    the lock queue, as the second is behind it. So the second /clear resets
    the prompt the control set.
    """
    ctx = await boot()
    ctx.settings.admin_user_ids = [99]
    first, _ = reset_of(ctx, make_update, "clear", 10, 110)
    control = make_update(text="/system You are ROBOT-ONE.", message_id=11, thread_id=7)
    control.update_id = 111
    second, _ = reset_of(ctx, make_update, "clear", 12, 112)
    await bind_update(ctx, control)
    async with ctx.conversation_lock:  # A busy topic: both resets queue.
        tasks = [asyncio.create_task(clear_cmd(first, handler(ctx)))]
        await until(lambda: len(ctx.conversation_data.get("pending_history_resets", {})) == 1)
        tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
        await until(lambda: registered(ctx, 11))  # On the lock, behind the first /clear.
        tasks.append(asyncio.create_task(clear_cmd(second, handler(ctx))))
        await until(lambda: len(ctx.conversation_data.get("pending_history_resets", {})) == 2)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert first.message.shown() == [CLEARED] and second.message.shown() == [CLEARED]
    assert control.message.shown() == ["Updated the system prompt."]
    assert "system_prompt" not in ctx.conversation_data  # The second /clear reset it.


CONTENT_COMMANDS = {"chat": chat_cmd, "summarize": summarize_cmd, "code": code_cmd, "html": html_cmd}


@pytest.mark.parametrize("command", ["autoreply", "usage"])
async def test_a_settings_control_before_a_later_clear_runs_before_it(boot, make_update, command):
    """A reset forgets what adds to the conversation, never what a settings or report control did.

    A /clear is queued; a question sent after it waits at the barrier, and a
    control sent after the question waits behind it; then a second /clear is
    queued. The second /clear cancels the question's answer as it arrives (it
    is forgotten as it passes), and runs only after the control, in arrival
    order: an /autoreply toggle persists, /usage replies.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.admin_user_ids = [99]
    first, _ = reset_of(ctx, make_update, "clear", 10, 110)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    question.update_id = 111
    sent = make_update(text=f"/{command}", message_id=12, thread_id=7)
    sent.update_id = 112
    handle = {"autoreply": autoreply_cmd, "usage": usage_cmd}[command]
    second, _ = reset_of(ctx, make_update, "clear", 13, 113)
    await bind_update(ctx, question)
    autoreply = ctx.chat_autoreply_mode
    resets = ctx.conversation_data.setdefault("pending_history_resets", {})
    async with ctx.conversation_lock:  # A busy topic: both resets queue.
        tasks = [asyncio.create_task(clear_cmd(first, handler(ctx)))]
        await until(lambda: len(resets) == 1)
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(handle(sent, handler(ctx))))
        await until(lambda: queued(ctx, sent))
        tasks.append(asyncio.create_task(clear_cmd(second, handler(ctx))))
        await until(lambda: len(resets) == 2)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert first.message.shown() == [CLEARED] and second.message.shown() == [CLEARED]
    assert not question.message.shown()  # Forgotten by the second /clear.
    assert 11 not in message_ids(ctx.chat_message_history)
    shown = sent.message.shown()
    if command == "autoreply":
        assert shown == [f"Autoreply mode is now {'disabled' if autoreply else 'enabled'}."]
        restored = await boot()
        await bind_update(restored, question)
        assert restored.chat_autoreply_mode is not autoreply
    else:
        assert len(shown) == 1 and shown[0].startswith("Usage for")


@pytest.mark.parametrize("command", sorted(CONTENT_COMMANDS))
async def test_a_content_command_before_a_later_clear_is_forgotten(boot, make_update, monkeypatch, command):
    """A content command adds to the conversation: a reset sent after it forgets it, text and answer (rule 1).

    A /clear is queued; a question sent after it waits at the barrier, and a
    content command sent after the question waits behind it; then a second
    /clear is queued. Both would be answered, so the second /clear cancels
    them as it arrives: they stop as the first /clear lets them go, and
    neither the command nor its answer reaches the conversation after it.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.admin_user_ids = [99]
    judge(monkeypatch, lambda message_id, history: False)
    first, _ = reset_of(ctx, make_update, "clear", 10, 110)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    question.update_id = 111
    sent = make_update(text=f"/{command} SECRET-QUESTION", message_id=12, thread_id=7)
    sent.update_id = 112
    second, _ = reset_of(ctx, make_update, "clear", 13, 113)
    after = make_update(text="@testbot after both", message_id=14, thread_id=7)
    after.update_id = 114
    await bind_update(ctx, question)
    resets = ctx.conversation_data.setdefault("pending_history_resets", {})
    async with ctx.conversation_lock:  # A busy topic: both resets queue.
        tasks = [asyncio.create_task(clear_cmd(first, handler(ctx)))]
        await until(lambda: len(resets) == 1)
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(CONTENT_COMMANDS[command](sent, handler(ctx))))
        await until(lambda: queued(ctx, sent))
        tasks.append(asyncio.create_task(clear_cmd(second, handler(ctx))))
        await until(lambda: len(resets) == 2)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    calls = len(ctx.bot_llm.received)
    await handle_message(after, handler(ctx))

    assert second.message.shown() == [CLEARED]
    assert not question.message.shown() and not sent.message.shown()
    assert message_ids(ctx.chat_message_history) == [14]
    assert not any("SECRET-QUESTION" in str(item.content) for item in ctx.chat_message_history)
    assert not any("SECRET-QUESTION" in str(item.content) for call in ctx.bot_llm.received[calls:] for item in call)
    assert ctx.is_processed(sent)


@pytest.mark.parametrize("command", ["chat", "code"])
@pytest.mark.parametrize("stage", ["queued", "answering"])
async def test_a_content_command_before_a_clear_is_cancelled_until_it_sends(
    boot, make_update, monkeypatch, command, stage
):
    """Rule 1 for content commands: a /clear cancels, at its arrival, an answer to one sent before it that has sent nothing.

    The command waits for the lock behind a busy topic, or is preparing its
    answer, when a /clear arrives. Its answer is cancelled; its text, stored,
    is forgotten with everything before the /clear.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.admin_user_ids = [99]
    sent = make_update(text=f"/{command} SECRET-QUESTION", message_id=12, thread_id=7)
    sent.update_id = 112
    clear, _ = reset_of(ctx, make_update, "clear", 13, 113)
    await bind_update(ctx, sent)
    resets = ctx.conversation_data.setdefault("pending_history_resets", {})
    entered, release = asyncio.Event(), asyncio.Event()
    if command == "chat":
        entered, release = hold_first_answer(monkeypatch)
    else:

        async def preparing(*args, **kwargs):  # /code's typing indicator: it is preparing its answer.
            entered.set()
            await release.wait()

        sent.message.reply_chat_action = preparing
    tasks = []
    if stage == "queued":
        async with ctx.conversation_lock:  # A busy topic.
            tasks.append(asyncio.create_task(CONTENT_COMMANDS[command](sent, handler(ctx))))
            await until(lambda: queued(ctx, sent))
            tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
            await until(lambda: resets)
            release.set()
    else:
        tasks.append(asyncio.create_task(CONTENT_COMMANDS[command](sent, handler(ctx))))
        await asyncio.wait_for(entered.wait(), 5)
        tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
        await until(lambda: resets)
        release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert clear.message.shown() == [CLEARED]
    assert not sent.message.shown()
    assert not any("SECRET-QUESTION" in str(item.content) for item in ctx.chat_message_history)


@pytest.mark.parametrize("first", ["characterize-that-fails", "clear"])
async def test_a_poll_vote_before_a_later_clear_is_forgotten(boot, make_update, first):
    """A vote adds to the conversation: a /clear sent after it forgets it.

    A reset is queued; a question sent after it waits at the barrier, and a
    vote on a poll of the topic waits behind it; then a /clear is queued. It
    cancels the question's answer as it arrives, and runs after the vote, in
    arrival order: the vote is recorded in its place (unless the first reset
    forgot the poll), then forgotten with the conversation.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    first_reset, first_command = reset_of(ctx, make_update, first, 10, 110)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    question.update_id = 111
    vote = poll_answer_update(update_id=112, poll_id="our-poll")
    second, _ = reset_of(ctx, make_update, "clear", 13, 113)
    await bind_update(ctx, question)
    ctx.bot_data["tracked_polls"] = {"our-poll": poll_origin(thread_id=7)}
    resets = ctx.conversation_data.setdefault("pending_history_resets", {})

    def vote_waits():
        barrier = ctx.conversation_data.get(RESET_BARRIER)
        return barrier is not None and any(entry.update is vote for entry in barrier.waiting.values())

    async with ctx.conversation_lock:  # A busy topic: both resets queue.
        tasks = [asyncio.create_task(first_command(first_reset, handler(ctx)))]
        await until(lambda: len(resets) == 1)
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(handle_poll_answer(vote, handler(ctx))))
        await until(vote_waits)
        tasks.append(asyncio.create_task(clear_cmd(second, handler(ctx))))
        await until(lambda: len(resets) == 2)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert second.message.shown() == [CLEARED] and "our-poll" not in ctx.bot_data["tracked_polls"]
    assert not question.message.shown()  # Forgotten by the /clear.
    assert not any('"poll_vote"' in str(item.content) for item in ctx.chat_message_history)


def held_click(ctx, recording_message, action, update_id):
    """A press of a button of an earlier reply in topic 7, whose acknowledgement waits until ``resume`` is set."""
    state = interaction_registry(ctx).add(state_for(thread_id=7, actions=(action,), created_at=time.time()))
    click = callback_update(callback_message(recording_message, thread_id=7), encode_callback(state.token, 0))
    click.update_id = update_id
    acknowledging, resume = asyncio.Event(), asyncio.Event()

    async def acknowledge(*args, **kwargs):
        acknowledging.set()
        await resume.wait()

    click.callback_query.answer.side_effect = acknowledge
    return click, acknowledging, resume


async def test_a_delete_keeps_its_place_before_a_later_message(boot, make_update, recording_message):
    """A Delete takes its place in line when pressed: its event comes before a message sent while it is acknowledged.

    The deletion and its acknowledgement come first; the event recording it is
    stored before the question sent meanwhile, which waits for it.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    question = make_update(text="@testbot a question", message_id=56, thread_id=7)
    question.update_id = 156
    await bind_update(ctx, question)
    click, acknowledging, resume = held_click(ctx, recording_message, InteractionAction("Delete", "delete"), 155)
    await persist(ctx)
    pressing = handler(ctx)
    deleting = asyncio.create_task(handle_interaction_callback(click, pressing))
    await asyncio.wait_for(acknowledging.wait(), 5)
    assert pressing.reset_ticket(click) is not None  # Its place, taken before the deletion.
    asking = asyncio.create_task(handle_message(question, handler(ctx)))
    await until(lambda: registered(ctx, 56))
    await settle_loop()
    assert not question.message.shown()  # It waits for the Delete's place.
    resume.set()
    await asyncio.wait_for(asyncio.gather(deleting, asking), 10)

    ctx.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=50)
    contents = [str(item.content) for item in ctx.chat_message_history]
    deleted = next(index for index, content in enumerate(contents) if '"message_deleted"' in content)
    asked = next(index for index, content in enumerate(contents) if "a question" in content)
    assert deleted < asked
    assert question.message.shown() == ["Answer"]


async def test_a_delete_event_is_forgotten_by_a_clear_sent_after_it(boot, make_update, recording_message):
    """The deletion is done, but a /clear sent after the Delete forgets the event recording it.

    The /clear arrives while the Delete is still being acknowledged: the
    Delete already holds its place before it, so it is the /clear's to forget.
    """
    ctx = await boot()
    reset, _ = reset_of(ctx, make_update, "clear", 55, 157)
    await bind_update(ctx, reset)
    click, acknowledging, resume = held_click(ctx, recording_message, InteractionAction("Delete", "delete"), 154)
    await persist(ctx)
    pressing = handler(ctx)
    async with ctx.conversation_lock:  # A busy topic.
        deleting = asyncio.create_task(handle_interaction_callback(click, pressing))
        await asyncio.wait_for(acknowledging.wait(), 5)
        assert ctx.bot_data["delete_receipts"]
        assert pressing.reset_ticket(click) is not None  # Its place, before the /clear's.
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        resume.set()
    await asyncio.wait_for(asyncio.gather(deleting, clearing), 10)

    ctx.bot.delete_message.assert_awaited_once_with(chat_id=1, message_id=50)
    assert reset.message.shown() == [CLEARED]
    assert not any('"message_deleted"' in str(item.content) for item in ctx.chat_message_history)


async def test_a_follow_up_keeps_its_place_while_its_press_is_acknowledged(boot, make_update, recording_message):
    """A button press takes its place in line when pressed: answered before a question sent while it is acknowledged.

    It is pressed while a /characterize that will fail is queued, and waits
    for it there from its place; the question sent next waits behind it.
    """
    ctx = await boot("first response", "second response")
    ctx.settings.agent_tools_enabled = False
    reset, command = reset_of(ctx, make_update, "characterize-that-fails", 55, 155)
    await bind_update(ctx, reset)
    click, acknowledging, resume = held_click(ctx, recording_message, InteractionAction("More", "ask", "Explain."), 156)
    await persist(ctx)
    question = make_update(text="@testbot what did the button do?", message_id=57, thread_id=7)
    question.update_id = 157
    pressing = handler(ctx)
    async with ctx.conversation_lock:  # A busy topic: the reset queues.
        tasks = [asyncio.create_task(command(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_interaction_callback(click, pressing)))
        await asyncio.wait_for(acknowledging.wait(), 5)
        assert pressing.reset_ticket(click) is not None  # Its place, taken before the acknowledgement.
        tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
        await until(lambda: queued(ctx, question))
        resume.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert click.effective_message.shown() == ["first response"]
    assert question.message.shown() == ["second response"]


@pytest.mark.parametrize("reset", [True, False], ids=["after-a-queued-clear", "no-reset"])
async def test_a_reaction_keeps_its_place_before_a_later_question(boot, make_update, monkeypatch, reset):
    """A reaction takes its place in line on arrival: recorded before a question sent after it, which sees it.

    The reaction is to a question still waiting (for a /clear, or for a busy
    topic); the next question takes the first over, and its answer reads the
    reaction, recorded in between.
    """
    ctx = await boot(*(["Answer"] * 5))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    clear, _ = reset_of(ctx, make_update, "clear", 9, 109)
    first = make_update(text="@testbot first question", message_id=10, thread_id=7)
    second = make_update(text="@testbot what reaction did that get?", message_id=11, thread_id=7)
    first.update_id, second.update_id = 110, 112
    react = reaction_update(update_id=111, message_id=10, new=[reaction_emoji("😀")])
    await bind_update(ctx, first)
    async with ctx.conversation_lock:  # A busy topic.
        tasks = []
        if reset:
            tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(first, handler(ctx))))
        await until(lambda: queued(ctx, first))
        tasks.append(asyncio.create_task(handle_message_reaction(react, handler(ctx))))
        await until(lambda: queued(ctx, react))
        tasks.append(asyncio.create_task(handle_message(second, handler(ctx))))
        await until(lambda: queued(ctx, second))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    contents = [str(item.content) for item in ctx.chat_message_history]
    reacted = next(index for index, content in enumerate(contents) if "message_reaction" in content)
    asked = next(index for index, content in enumerate(contents) if "what reaction" in content)
    assert reacted < asked
    assert (first.message.shown(), second.message.shown()) == ([], ["Answer"])
    assert any("message_reaction" in str(item.content) for item in ctx.bot_llm.received[-1])


@pytest.mark.parametrize("reset", [True, False], ids=["after-a-queued-clear", "no-reset"])
async def test_a_control_never_overtakes_an_earlier_turn_still_to_be_stored(boot, make_update, reset):
    """A control waits for every turn sent before it to be stored: a /system never applies to an earlier question.

    A question and its clarification are sent, then a /system. The
    clarification takes the question over, so it waits for the question to be
    stored before it takes the lock; the /system waits for both, and the
    clarification is answered under the prompt in force when it was sent.
    With or without a reset before them.
    """
    ctx = await boot(*(["Answer"] * 5))
    ctx.settings.admin_user_ids = [99]
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    clear, _ = reset_of(ctx, make_update, "clear", 9, 109)
    first = make_update(text="@testbot first question", message_id=10, thread_id=7)
    second = make_update(text="@testbot clarification", message_id=11, thread_id=7)
    control = make_update(text="/system NEW-PERSONA", message_id=12, thread_id=7)
    first.update_id, second.update_id, control.update_id = 110, 111, 112
    await bind_update(ctx, first)
    async with ctx.conversation_lock:  # A busy topic.
        tasks = []
        if reset:
            tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for handle, update in ((handle_message, first), (handle_message, second), (system_prompt_cmd, control)):
            tasks.append(asyncio.create_task(handle(update, handler(ctx))))
            await until(lambda: queued(ctx, update))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (first.message.shown(), second.message.shown()) == ([], ["Answer"])
    assert control.message.shown() == ["Updated the system prompt."]
    assert not any("NEW-PERSONA" in str(item.content) for call in ctx.bot_llm.received for item in call)
    assert ctx.chat_system_prompt == "NEW-PERSONA"


def waiting_edit(ctx, update) -> bool:
    """Whether an edit is waiting outside the conversation lock (``waiting_edits``)."""
    return any(item.update is update for item in ctx.conversation_data.get("waiting_edits", []))


def topic_renamed(update_id, message_id):
    """A chat event: the forum topic was renamed."""
    return Update.de_json(
        {
            "update_id": update_id,
            "message": {
                "message_id": message_id,
                "from": USER,
                "chat": CHAT,
                "date": 1795348910,
                "message_thread_id": 7,
                "is_topic_message": True,
                "forum_topic_edited": {"name": "Renamed topic"},
            },
        },
        None,
    )


@pytest.mark.parametrize("later", ["message", "chat-event"])
async def test_an_edit_waiting_on_an_earlier_edit_keeps_its_place(boot, make_update, monkeypatch, later):
    """An edit that waits for an earlier edit of its message keeps its place in line: nothing sent after it overtakes it.

    A question's answer is being prepared, holding the conversation lock. An
    unchanged snapshot of the question arrives and queues for the lock; then
    an edit made in the same second but delivered after it, which waits to
    see whether that snapshot commits (that would make it stale). Then a
    message or a chat event is sent. The snapshot is withdrawn (its handler
    cancelled), so the edit applies: before what was sent after it.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    question = make_update(text="@testbot first draft", message_id=10, thread_id=7)
    question.update_id = 110
    made = datetime.now(UTC) + timedelta(seconds=5)

    def edit(update_id, text):
        update = edit_of(make_update, 10, update_id, text)
        update.edited_message.edit_date = made
        return update

    corrected = edit(111, "@testbot corrected")
    snapshot = edit(114, "@testbot corrected")  # Unchanged: it only advances the receipt.
    stale = edit(113, "@testbot corrected again")  # A change, but older than the snapshot.
    if later == "message":
        after, handle_after = make_update(text="@testbot a second question", message_id=12, thread_id=7), handle_message
        after.update_id = 115
    else:
        after, handle_after = topic_renamed(115, 12), handle_chat_event
    entered, release = hold_first_answer(monkeypatch)
    await bind_update(ctx, question)
    async with ctx.conversation_lock:  # A busy topic: the question waits, and takes its correction.
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: registered(ctx, 10))
        await handle_edited_message(corrected, handler(ctx))
    await asyncio.wait_for(entered.wait(), 5)  # Answering the corrected question: nothing sent yet.
    withdrawn = asyncio.create_task(handle_edited_message(snapshot, handler(ctx)))
    await until(lambda: turn_for(ctx, 10).pending_watermarks)
    tasks.append(asyncio.create_task(handle_edited_message(stale, handler(ctx))))
    await until(lambda: waiting_edit(ctx, stale))  # For the snapshot.
    tasks.append(asyncio.create_task(handle_after(after, handler(ctx))))
    await settle_loop()
    withdrawn.cancel()
    await asyncio.gather(withdrawn, return_exceptions=True)
    await settle_loop()
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    contents = [str(item.content) for item in ctx.chat_message_history]
    edited = next(index for index, content in enumerate(contents) if "message_edited" in content)
    sent = next(
        index
        for index, content in enumerate(contents)
        if ("second question" if later == "message" else "topic_edited") in content
    )
    assert edited < sent
    assert "corrected again" in contents[edited] and "@testbot corrected again" in contents[0]
    assert withdrawn.cancelled()
    # Answered once, as corrected before it was stored.
    assert question.message.shown() + corrected.edited_message.shown() == ["Answer"]


async def test_an_edit_never_waits_for_a_snapshot_sent_after_it(boot, make_update, monkeypatch):
    """An edit waits only for an unchanged snapshot sent before it; one sent after it waits for the edit instead.

    As above, an edit waits for an earlier snapshot. Another snapshot, newer
    still, arrives after the edit and waits for the edit's place. When the
    first snapshot is withdrawn the edit goes on, in its place: waiting for
    the later snapshot would wait for itself. Everything is handled, and the
    newest version is the one kept.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    question = make_update(text="@testbot first draft", message_id=10, thread_id=7)
    question.update_id = 110
    made = datetime.now(UTC) + timedelta(seconds=5)

    def edit(update_id, text):
        update = edit_of(make_update, 10, update_id, text)
        update.edited_message.edit_date = made
        return update

    corrected = edit(111, "@testbot corrected")
    snapshot = edit(114, "@testbot corrected")
    stale = edit(113, "@testbot corrected again")
    newer = edit(115, "@testbot corrected")  # Another unchanged snapshot, sent after the stale edit.
    entered, release = hold_first_answer(monkeypatch)
    await bind_update(ctx, question)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: registered(ctx, 10))
        await handle_edited_message(corrected, handler(ctx))
    await asyncio.wait_for(entered.wait(), 5)
    withdrawn = asyncio.create_task(handle_edited_message(snapshot, handler(ctx)))
    await until(lambda: turn_for(ctx, 10).pending_watermarks)
    tasks.append(asyncio.create_task(handle_edited_message(stale, handler(ctx))))
    await until(lambda: waiting_edit(ctx, stale))
    tasks.append(asyncio.create_task(handle_edited_message(newer, handler(ctx))))
    await until(lambda: len(turn_for(ctx, 10).pending_watermarks) == 2)
    withdrawn.cancel()
    await asyncio.gather(withdrawn, return_exceptions=True)
    await settle_loop()
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    stored = str(ctx.chat_message_history[0].content)
    assert "@testbot corrected" in stored and "again" not in stored
    assert not ctx.conversation_data.get("turns") and not ctx.conversation_data.get("waiting_edits")


@pytest.mark.parametrize("made", ["a-second-later", "at-the-same-moment"])
async def test_an_unchanged_edit_costs_no_restart_whatever_its_edit_time(boot, make_update, monkeypatch, made):
    """A snapshot repeating a saved correction changes nothing, whatever its edit time: it only advances the recorded version (rules 3, 5).

    With one restart allowed, a question is corrected before it is stored.
    While its answer is prepared, Telegram sends the correction again,
    unchanged, stamped a second later (or at the same moment, a guard of the
    behaviour before). It restarts nothing, so the questioner's follow-up
    still takes the answer over: one answer, covering both. The version
    recorded is the snapshot's.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1
    question = post(make_update, 10, "@testbot first draft")
    at = datetime.now(UTC) + timedelta(seconds=1)
    correction = edit_of(make_update, 10, 111, "@testbot corrected")
    correction.edited_message.edit_date = at
    snapshot = edit_of(make_update, 10, 114, "@testbot corrected")
    snapshot.edited_message.edit_date = at + timedelta(seconds=1 if made == "a-second-later" else 0)
    follow_up = post(make_update, 16, "@testbot also explain the details")
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    async with ctx.conversation_lock:  # A busy topic: the question waits, and takes its correction.
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: registered(ctx, 10))
        await handle_edited_message(correction, handler(ctx))
    await asyncio.wait_for(entered.wait(), 5)  # Answering the corrected question: nothing sent yet.
    tasks.append(asyncio.create_task(handle_edited_message(snapshot, handler(ctx))))
    await until(lambda: any(turn.filed_update is snapshot for turn in ctx.conversation_data["turns"]))
    await settle_loop()
    assert restarts_of(ctx) == []  # Unchanged: no restart spent.
    tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # The follow-up took the answer over.
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    shown = [update.effective_message.shown() for update in (question, correction, snapshot, follow_up)]
    assert shown == [[], [], [], ["Answer"]]
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("@testbot corrected", "also explain the details"))
    assert ctx.conversation_data["message_edits"][10]["sequence"] == 114  # The snapshot's version, recorded.


async def test_a_first_unchanged_snapshot_of_a_stored_message_costs_no_restart(boot, make_update, monkeypatch):
    """A first snapshot repeating a stored message is compared with the version stored: unchanged, it costs no restart (rules 3, 5).

    With one restart allowed, a question is stored, with no edit receipt, and
    its answer is being prepared when Telegram sends it as an edit, unchanged.
    It restarts nothing, so the questioner's follow-up still takes the answer
    over: one answer, covering both. The version recorded is the snapshot's.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1
    question = post(make_update, 10, "@testbot explain")
    snapshot = edit_of(make_update, 10, 111, "@testbot explain")
    follow_up = post(make_update, 12, "@testbot in French")
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the stored question: nothing sent yet.
    assert 10 not in ctx.conversation_data.get("message_edits", {})  # No receipt of it yet.
    tasks.append(asyncio.create_task(handle_edited_message(snapshot, handler(ctx))))
    await until(lambda: any(turn.filed_update is snapshot for turn in ctx.conversation_data["turns"]))
    await settle_loop()
    assert restarts_of(ctx) == []  # Unchanged: no restart spent.
    tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # The follow-up took the answer over.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    shown = [update.effective_message.shown() for update in (question, snapshot, follow_up)]
    assert shown == [[], [], ["Answer"]]
    assert ctx.conversation_data["message_edits"][10]["sequence"] == 111  # The snapshot's version, recorded.


async def test_a_first_edit_replacing_a_video_under_the_same_caption_is_a_change(boot, make_update, monkeypatch):
    """A video is part of its message's version: replaced under the same caption, it is a change, first edit or not (rule 5).

    An album of one video is decided for and being answered when an edit
    replaces the video, keeping the caption, with no receipt of it yet.
    Compared with the version stored, it is a change: the answer restarts,
    and the bot decides again (against, here). A receipt saved before the
    upgrade (2.4.0's: the caption alone) still matches a video's version.
    """
    from hashlib import sha256

    from sector_ai.chat_metadata import message_metadata, receipt_matches
    from sector_ai.images import handle_video

    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    decisions = judge(monkeypatch, lambda message_id, history: len(decisions) == 1)  # For, then against.
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)

    def clip(identifier, update_id):
        update = post(make_update, 10, None, caption="compare the clips")
        update.update_id = update_id
        update.message.media_group_id = "group"
        update.message.video = SimpleNamespace(
            file_unique_id=identifier, file_id=identifier, width=64, height=64, duration=5
        )
        return update

    original, replaced = clip("original", 110), clip("replacement", 111)
    replaced.edited_message, replaced.message = replaced.message, None
    replaced.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=2)
    await bind_update(ctx, original)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    await handle_video(original, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # Decided for, being answered: nothing sent yet.
    tasks.append(asyncio.create_task(handle_edited_message(replaced, handler(ctx))))
    await until(lambda: any(turn.filed_update is replaced for turn in ctx.conversation_data["turns"]))
    await settle_loop()
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert len(decisions) == 2  # Restarted: decided again, on the replaced video.
    assert original.message.shown() + replaced.effective_message.shown() == []
    version = replaced.edited_message
    released = {"digest": sha256(b"compare the clips").hexdigest(), "at": message_metadata(version)["edited_at"]}
    assert receipt_matches(released, version)  # 2.4.0's form, the caption alone: still matched.


async def test_no_caption_is_never_the_same_content_as_any_caption(boot, make_update, topic_photo, monkeypatch):
    """A version without text never has the digest of one with text, however it is worded (rule 5).

    A photo's caption is edited to "[non-text edit]" (once the receipts'
    placeholder for no text), then removed, two seconds later: removing it is
    a change, not an unchanged snapshot, so history drops the caption. Without
    an attachment, no text is never the digest of any text either.
    """
    from sector_ai.chat_metadata import edit_text_and_digest

    ctx = await boot()
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    picture = topic_photo(10, 110, "a", "initial caption")
    await bind_update(ctx, picture)
    await handle_photo(picture, handler(ctx))
    worded = topic_photo(10, 111, "a", "[non-text edit]", edited=True)
    removed = topic_photo(10, 112, "a", None, edited=True)
    worded.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    removed.edited_message.edit_date = worded.edited_message.edit_date + timedelta(seconds=2)
    await handle_edited_message(worded, handler(ctx))
    await handle_edited_message(removed, handler(ctx))

    (entry,) = [item for item in ctx.chat_message_history if item.name != "telegram_event"]
    assert "[non-text edit]" not in entry.content  # Removed: a change.
    assert edit_text_and_digest(worded.edited_message)[1] != edit_text_and_digest(removed.edited_message)[1]
    worded_text = make_update(text="[non-text edit]", message_id=11, thread_id=7).message
    no_text = make_update(text=None, message_id=11, thread_id=7).message
    assert edit_text_and_digest(worded_text)[1] != edit_text_and_digest(no_text)[1]


@pytest.mark.parametrize("caption", [None, "a caption"])
async def test_no_text_has_the_digest_of_a_version_with_an_attachment(
    boot, make_update, topic_photo, monkeypatch, caption
):
    """A text that reads like a photo's receipt content is text: becoming that photo is a change (rule 5).

    A message's text is edited to read exactly as the receipt content of a
    photo (uncaptioned, or captioned), then the message is edited into that
    photo, a second later: a change, applied with the photo. Plain text hashes
    its UTF-8 bytes, as it always did, in the receipts' form.
    """
    from hashlib import sha256

    from sector_ai.chat_metadata import DIGEST_FORM, edit_text_and_digest

    ctx = await boot()
    judge(monkeypatch, lambda message_id, history: False)
    original = post(make_update, 10, "original")
    await bind_update(ctx, original)
    await handle_message(original, handler(ctx))
    reads_like_a_photo = json.dumps([caption, ["a"]])
    as_text = edit_of(make_update, 10, 120, reads_like_a_photo)
    await handle_edited_message(as_text, handler(ctx))
    as_photo = topic_photo(10, 121, "a", caption, edited=True)
    as_photo.edited_message.edit_date = as_text.edited_message.edit_date + timedelta(seconds=1)
    await handle_edited_message(as_photo, handler(ctx))

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human" and item.name != "telegram_event"]
    assert [image.get("id") for image in entry.additional_kwargs.get("images", [])] == ["a"]  # The photo, applied.
    text_digest = edit_text_and_digest(as_text.edited_message)[1]
    assert text_digest == DIGEST_FORM + sha256(reads_like_a_photo.encode()).hexdigest()  # Plain text: as it was.
    assert text_digest != edit_text_and_digest(as_photo.edited_message)[1]


def pre_upgrade_photo_digest(message, form) -> str:
    """The digest of a photo's version an edit receipt saved before the upgrade holds.

    ``2.4.0``: 2.4.0's (every release's), its text alone (``[non-text edit]``
    without one). ``a3e0645``: JSON of that and the photo's renditions.
    """
    from hashlib import sha256

    content = message.caption or "[non-text edit]"
    if form == "a3e0645":
        content = json.dumps([content, [size.file_unique_id for size in message.photo]])
    return sha256(content.encode()).hexdigest()


@pytest.mark.parametrize("form", ["2.4.0", "a3e0645"])
async def test_each_reply_to_a_photo_edited_before_the_upgrade_brings_it_back(
    boot, make_update, topic_photo, monkeypatch, form
):
    """A receipt saved before the upgrade still matches the version it describes: each reply to it brings the photo back (rule 5).

    A photo's caption is corrected, its receipt saved as before the upgrade
    (the caption alone, as 2.4.0 saved it, or with the photo's identity), and
    the photo leaves history. After a restart, two replies quote its
    corrected version, edited when the receipt says: each answer gets the
    photo.
    """
    ctx = await boot()
    ctx.settings.compaction_max_messages = 1
    ctx.settings.default_model_vision = True
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    photo = topic_photo(10, 110, "photo-a", "original caption")
    await bind_update(ctx, photo)
    await handle_photo(photo, handler(ctx))
    corrected = topic_photo(10, 111, "photo-a", "corrected caption", edited=True)
    corrected.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await handle_edited_message(corrected, handler(ctx))
    receipt = ctx.conversation_data["message_edits"][10]
    receipt["digest"] = pre_upgrade_photo_digest(corrected.edited_message, form)  # As saved before.
    await handle_message(post(make_update, 12, "filler"), handler(ctx))
    assert not any(item.additional_kwargs.get("images") for item in ctx.chat_message_history)  # Evicted.
    await persist(ctx)

    ctx = await boot("one", "two")
    ctx.settings.compaction_max_messages = 1
    ctx.settings.default_model_vision = True
    ctx.settings.agent_tools_enabled = False
    shown = []
    for message_id in (13, 14):
        reply = post(make_update, message_id, "@testbot what is in it?", reply_to_message=corrected.edited_message)
        await bind_update(ctx, reply)
        start = len(ctx.bot_llm.received)
        await handle_message(reply, handler(ctx))
        shown.append(set().union(*(image_ids(call) for call in ctx.bot_llm.received[start:])))
    assert shown == [{"photo-a"}, {"photo-a"}]


@pytest.mark.parametrize("form", ["2.4.0", "a3e0645"])
async def test_a_receipt_saved_before_the_upgrade_matches_only_the_version_it_describes(
    boot, make_update, topic_photo, monkeypatch, form
):
    """A receipt saved before the upgrade is compared as 2.4.0 compared receipts: at its edit time only (rule 5).

    A photo's corrected caption has its receipt saved as before the upgrade.
    The same version, delivered again at that edit time, is unchanged; stamped
    a second later, it is a change (once: its receipt is then in this form).
    The photo replaced under the same caption a second later is a change. And
    a receipt in this form never matches an earlier form of a version: a text
    whose bare hash is the photo's earlier digest is not that photo.
    """
    from sector_ai.chat_events import _edit_status, _edit_version

    ctx = await boot()
    judge(monkeypatch, lambda message_id, history: False)
    photo = topic_photo(10, 110, "photo-a", "original caption")
    await bind_update(ctx, photo)
    await handle_photo(photo, handler(ctx))
    corrected = topic_photo(10, 111, "photo-a", "corrected caption", edited=True)
    corrected.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await handle_edited_message(corrected, handler(ctx))
    receipt = ctx.conversation_data["message_edits"][10]
    receipt["digest"] = pre_upgrade_photo_digest(corrected.edited_message, form)  # As saved before.

    again = topic_photo(10, 112, "photo-a", "corrected caption", edited=True)
    again.edited_message.edit_date = corrected.edited_message.edit_date
    assert _edit_status(again, ctx, _edit_version(again)) == "advance"  # Unchanged at its edit time.
    later = topic_photo(10, 113, "photo-a", "corrected caption", edited=True)
    later.edited_message.edit_date = corrected.edited_message.edit_date + timedelta(seconds=1)
    assert _edit_status(later, ctx, _edit_version(later)) == "changed"  # Stamped later: a change, as in 2.4.0.
    replaced = topic_photo(10, 114, "photo-b", "corrected caption", edited=True)
    replaced.edited_message.edit_date = corrected.edited_message.edit_date + timedelta(seconds=1)
    assert _edit_status(replaced, ctx, _edit_version(replaced)) == "changed"
    if form == "a3e0645":
        from sector_ai.chat_metadata import DIGEST_FORM, edit_text_and_digest, receipt_matches

        reads_like_it = make_update(text=json.dumps(["corrected caption", ["photo-a"]]), message_id=10).message
        text_receipt = {**receipt, "digest": edit_text_and_digest(reads_like_it)[1]}
        assert text_receipt["digest"] == DIGEST_FORM + receipt["digest"]  # Its bare hash: the photo's earlier digest.
        assert not receipt_matches(text_receipt, corrected.edited_message)


async def test_a_text_whose_receipt_was_saved_before_the_upgrade_becomes_a_photo_later(
    boot, make_update, topic_photo, monkeypatch
):
    """A text's receipt saved before the upgrade never matches a photo edited in later, however the text reads (rule 5).

    A message's text is corrected to read as a photo's digest content once did
    (JSON of its caption and renditions), its receipt saved as 2.4.0 saved it.
    Two seconds later the message becomes that photo: a change, applied with
    the photo.
    """
    from hashlib import sha256

    ctx = await boot()
    judge(monkeypatch, lambda message_id, history: False)
    original = post(make_update, 10, "original")
    await bind_update(ctx, original)
    await handle_message(original, handler(ctx))
    reads_like_a_photo = json.dumps(["caption", ["a"]])
    as_text = edit_of(make_update, 10, 120, reads_like_a_photo)
    await handle_edited_message(as_text, handler(ctx))
    ctx.conversation_data["message_edits"][10]["digest"] = sha256(reads_like_a_photo.encode()).hexdigest()  # 2.4.0's.
    as_photo = topic_photo(10, 121, "a", "caption", edited=True)
    as_photo.edited_message.edit_date = as_text.edited_message.edit_date + timedelta(seconds=2)
    await handle_edited_message(as_photo, handler(ctx))

    assert stored_image_ids(ctx.chat_message_history) == ["a"]  # The photo, applied.


async def test_a_stale_edit_never_cancels_the_answer_of_what_took_its_message_over(boot, make_update, monkeypatch):
    """An edit that the snapshot before it may make stale waits for it, wherever the edited message's answer went (rules 5, 7).

    A question, corrected before it was stored, is being answered when an
    unchanged snapshot of the correction arrives and waits to record its
    version, on the question's turn. Another member's mention then takes the
    question's unsent answer over. An edit of the question made in the same
    second as the snapshot, but delivered before it, arrives last: it finds
    the mention's turn, and waits for the snapshot on the question's turn,
    which that turn took over. Once the snapshot recorded its version, the
    edit is stale and restarts nothing: one answer covers both mentions, as
    corrected.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    question = post(make_update, 10, "@testbot first draft")
    made = datetime.now(UTC) + timedelta(seconds=1)

    def edit(update_id, text):
        update = edit_of(make_update, 10, update_id, text)
        update.edited_message.edit_date = made
        return update

    correction = edit(111, "@testbot corrected")
    snapshot = edit(114, "@testbot corrected")  # Unchanged: it only advances the receipt.
    stale = edit(113, "@testbot obsolete")  # A change, but older than the snapshot.
    mention = post(make_update, 16, "@testbot also explain the details", sender=556)
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    async with ctx.conversation_lock:  # A busy topic: the question waits, and takes its correction.
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: registered(ctx, 10))
        await handle_edited_message(correction, handler(ctx))
    await asyncio.wait_for(entered.wait(), 5)  # Answering the corrected question: nothing sent yet.
    tasks.append(asyncio.create_task(handle_edited_message(snapshot, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).pending_watermarks)  # The snapshot, waiting to record its version.
    tasks.append(asyncio.create_task(handle_message(mention, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # The mention took the question's answer over.
    tasks.append(asyncio.create_task(handle_edited_message(stale, handler(ctx))))
    await until(lambda: waiting_edit(ctx, stale))
    assert restarts_of(ctx) == []  # It waits for the snapshot: nothing restarted.
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    shown = [update.effective_message.shown() for update in (question, correction, snapshot, stale, mention)]
    assert shown == [[], [], [], [], ["Answer"]]
    assert "obsolete" not in str(ctx.chat_message_history[0].content)  # The stale edit, not applied.
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("@testbot corrected", "also explain the details"))


async def test_an_edit_never_overtakes_an_earlier_turn_still_to_be_stored(boot, make_update, monkeypatch):
    """An edit waits for every turn sent before it to be stored, as a control does.

    A question and its clarification are sent while the topic is busy, then
    an edit of an older message. The clarification takes the question over,
    so it waits for the question to be stored; the edit's correction is
    recorded after both, not ahead of the clarification.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    earlier = make_update(text="something earlier", message_id=8, thread_id=7)
    first = make_update(text="@testbot first question", message_id=10, thread_id=7)
    second = make_update(text="@testbot clarification", message_id=11, thread_id=7)
    earlier.update_id, first.update_id, second.update_id = 108, 110, 111
    edit = edit_of(make_update, 8, 112, "something earlier, corrected")
    await bind_update(ctx, earlier)
    judge(monkeypatch, lambda message_id, history: False)
    await handle_message(earlier, handler(ctx))
    async with ctx.conversation_lock:  # A busy topic.
        tasks = []
        for update in (first, second):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            await until(lambda: queued(ctx, update))
        await until(lambda: turn_for(ctx, 11).engaged)  # It took the question over: it waits for it.
        tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
        await settle_loop()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    contents = [str(item.content) for item in ctx.chat_message_history]
    asked = next(index for index, content in enumerate(contents) if "clarification" in content)
    edited = next(index for index, content in enumerate(contents) if "message_edited" in content)
    assert asked < edited
    assert (first.message.shown(), second.message.shown()) == ([], ["Answer"])


@pytest.mark.parametrize("control", ["system", "stoppoll"])
async def test_a_control_sent_before_a_clear_runs_before_it_while_waiting_for_an_earlier_turn(
    boot, make_update, control
):
    """A reset runs in its place in line: after every control sent before it, even one still waiting.

    A question waits for a busy topic, and the control sent after it waits for
    the question. A /clear sent last cancels the question's answer at once
    (rule 1), then runs only after the control: the prompt /system set, the
    /clear resets; the poll /stoppoll closes is still tracked when it runs.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.admin_user_ids = [99]
    ctx.settings.agent_tools_enabled = False
    question = make_update(text="@testbot a question", message_id=10, thread_id=7)
    sent = make_update(text="/system NEW-PERSONA" if control == "system" else "/stoppoll", message_id=11, thread_id=7)
    question.update_id, sent.update_id = 110, 111
    clear, _ = reset_of(ctx, make_update, "clear", 12, 112)
    handle = system_prompt_cmd if control == "system" else stop_poll_cmd
    await bind_update(ctx, question)
    ctx.bot_data["tracked_polls"] = {"our-poll": poll_origin(thread_id=7)}
    async with ctx.conversation_lock:  # A busy topic: the question is not stored yet.
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(handle(sent, handler(ctx))))
        await until(lambda: queued(ctx, sent))
        tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert clear.message.shown() == [CLEARED]
    assert not question.message.shown()  # Its answer: cancelled by the /clear at its arrival.
    if control == "system":
        assert sent.message.shown() == ["Updated the system prompt."]
        assert "system_prompt" not in ctx.conversation_data  # Reset by the /clear, after it.
    else:
        assert ctx.bot.stop_poll.await_count == 1  # Its poll was still tracked: it ran first.
    assert message_ids(ctx.chat_message_history) == []


@pytest.mark.parametrize("event", ["membership", "reaction-to-a-control"])
async def test_an_event_sent_before_a_clear_is_recorded_before_it_and_forgotten(boot, make_update, make_photo, event):
    """Rule 1 for events: one sent before a /clear never reaches the conversation after it.

    An album is still collecting; then come a bot membership change (in the
    root topic), or a /system and a reaction to its message, then a /clear.
    Each waits for what was sent before it, and the /clear for them: they are
    recorded in their place, then forgotten with the conversation.
    """
    ctx = await boot("Answer")
    ctx.settings.album_wait = 0
    ctx.settings.admin_user_ids = [99]
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    topic = {} if event == "membership" else {"thread_id": 7}
    photo = make_update(text=None, photos=[make_photo(file_unique_id="p")], message_id=10, **topic)
    photo.message.media_group_id = "g"
    clear = make_update(text="/clear", message_id=13, **topic)
    photo.update_id, clear.update_id = 110, 113
    if event == "membership":
        change = membership_update(
            chat_member("member"), chat_member("administrator", can_delete_messages=True), update_id=111
        )
        sent, marker = [(handle_bot_membership, change)], "bot_membership_changed"
    else:
        command = make_update(text="/system New prompt", message_id=11, thread_id=7)
        command.update_id = 111
        react = reaction_update(update_id=112, message_id=11, new=[reaction_emoji("😀")])
        sent, marker = [(system_prompt_cmd, command), (handle_message_reaction, react)], "message_reaction"
    await bind_update(ctx, photo)
    await handle_photo(photo, handler(ctx))  # Still collecting: what follows waits for it.
    tasks = []
    for handle, update in sent:
        tasks.append(asyncio.create_task(handle(update, handler(ctx))))
        await until(lambda: queued(ctx, update))
    clearing = asyncio.create_task(clear_cmd(clear, handler(ctx)))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    await asyncio.wait_for(held.pop(), 5)  # The album flushes, storing nothing before the /clear's line.
    await asyncio.wait_for(asyncio.gather(clearing, *tasks), 5)

    assert clear.message.shown() == [CLEARED]
    restored = await boot()
    await bind_update(restored, clear)
    assert not [item for item in restored.chat_message_history if marker in str(item.content)]


async def test_a_chat_wide_event_sent_before_a_clear_in_another_topic_stays_out_of_it(boot, make_update):
    """A chat-wide event is judged in each topic by when it arrived, not when it was recorded (rule 1).

    The bot's membership changes while the root topic is busy, so recording
    the event waits there; a /clear sent after it in topic 7 runs at once.
    Arrival numbers are the chat's, so topic 7 knows the event came before its
    line and never shows it; topic 9, never cleared, does.
    """
    ctx = await boot()
    change = membership_update(
        chat_member("member"), chat_member("administrator", can_pin_messages=True), update_id=111
    )
    clear, _ = reset_of(ctx, make_update, "clear", 12, 112)
    await bind_update(ctx, change)  # The root topic.
    async with ctx.conversation_lock:  # Busy there.
        recording = asyncio.create_task(handle_bot_membership(change, handler(ctx)))
        await until(lambda: queued(ctx, change))
        await asyncio.wait_for(clear_cmd(clear, handler(ctx)), 5)  # Topic 7 is not busy.
    await asyncio.wait_for(recording, 5)
    await load_topic(ctx, 9)

    def shared(topic):
        view = handler(ctx)
        view.bind_topic(topic)
        return [str(item.content) for item in view.shared_chat_events()]

    assert clear.message.shown() == [CLEARED]
    assert shared(7) == []
    assert any("bot_membership_changed" in item for item in shared(9))


async def test_history_admits_nothing_produced_for_an_update_older_than_the_last_clear(boot, make_update):
    """Rule 1 in one place: an entry written for an update that arrived before the topic's last /clear is dropped.

    Whatever path writes it (an answer, an observed event, a correction), the
    transcript admits an entry only if the update it was produced for arrived
    after the topic's last reset that cleared (``arrival.HistoryList``). Here
    one is written late, for a message that arrived before a /clear that has
    run since, outside any place in line; the next message's is kept.
    """
    ctx = await boot()
    before = make_update(text="before", message_id=10, thread_id=7)
    after = make_update(text="after", message_id=13, thread_id=7)
    before.update_id, after.update_id = 110, 113
    clear, _ = reset_of(ctx, make_update, "clear", 12, 112)
    await bind_update(ctx, before)
    gate = asyncio.Event()

    async def write_for(update, text, wait=None):
        context = handler(ctx)
        await bind_update(context, update)
        context.take_place(update)  # Its arrival number, for what it writes (``arrival.ARRIVAL``).
        if wait is not None:
            await wait.wait()
        context.chat_message_history.append(observed_event({"event": "note", "text": text}, {"source": "test"}))
        return context.reset_ticket(update)

    late = asyncio.create_task(write_for(before, "late note", gate))
    await settle_loop()
    await clear_cmd(clear, handler(ctx))
    gate.set()
    stale = await asyncio.wait_for(late, 5)
    fresh = await write_for(after, "fresh note")

    contents = [str(item.content) for item in ctx.chat_message_history]
    assert stale < fresh
    assert not any("late note" in content for content in contents)
    assert any("fresh note" in content for content in contents)


@pytest.mark.parametrize("event", ["topic-renamed", "chat-title-changed"])
async def test_a_chat_event_forgotten_by_a_clear_still_applies_its_effect(boot, make_update, event):
    """A /clear forgets a chat event sent before it, not what the event did.

    The event waits for an earlier question in a busy topic, and a /clear is
    sent after it. The topic is renamed, or the chat's title changes, all the
    same (the title in its own order, as any chat label); only the event's
    entry in the conversation is forgotten, as for a Delete.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    topic = {"thread_id": 7} if event == "topic-renamed" else {}
    question = make_update(text="@testbot a question", message_id=10, **topic)
    question.update_id = 110
    clear = make_update(text="/clear", message_id=12, **topic)
    clear.update_id = 112
    if event == "topic-renamed":
        changed, marker = topic_renamed(111, 11), "topic_edited"
    else:
        changed = Update.de_json(
            {
                "update_id": 111,
                "message": {
                    "message_id": 11,
                    "from": USER,
                    "chat": CHAT,
                    "date": 1999999999,
                    "new_chat_title": "Renamed club",
                },
            },
            None,
        )
        marker = "chat_title_changed"
    await bind_update(ctx, question)
    async with ctx.conversation_lock:  # A busy topic: the question is not stored yet.
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: queued(ctx, question))
        tasks.append(asyncio.create_task(handle_chat_event(changed, handler(ctx))))
        await until(lambda: queued(ctx, changed))
        tasks.append(asyncio.create_task(clear_cmd(clear, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert clear.message.shown() == [CLEARED]
    assert not any(marker in str(item.content) for item in ctx.chat_message_history)
    if event == "topic-renamed":
        assert ctx.conversation_data.get("topic_metadata", {}).get("name") == "Renamed topic"
    else:
        assert ctx.chat_data["chat_metadata"]["title"] == "Renamed club"


async def test_messages_sent_after_a_settings_control_are_judged_under_it(boot, make_update):
    """Messages sent after a settings control are judged under the setting it applied (rule 4).

    An /autoreply toggle is sent while a /clear is queued, then two comments.
    Neither addresses the bot, so neither takes the other over, and nothing
    judges them before the toggle ran: under the lock, with autoreply off,
    neither is answered.
    """
    ctx = await boot('{"result":true}', "Unrequested answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    switch = make_update(text="/autoreply", message_id=10, thread_id=7)
    one = make_update(text="first comment", message_id=11, thread_id=7)
    two = make_update(text="second comment", message_id=12, thread_id=7)
    switch.update_id, one.update_id, two.update_id = 110, 111, 112
    clear, _ = reset_of(ctx, make_update, "clear", 9, 109)
    await bind_update(ctx, switch)
    assert ctx.chat_autoreply_mode
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(clear_cmd(clear, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for update, handle in ((switch, autoreply_cmd), (one, handle_message), (two, handle_message)):
            tasks.append(asyncio.create_task(handle(update, handler(ctx))))
            await until(lambda: queued(ctx, update))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert switch.message.shown() == ["Autoreply mode is now disabled."]
    assert one.message.shown() == [] and two.message.shown() == []


def shared_in(ctx, topic):
    """The chat-wide events a topic shows (``SectorContext.shared_chat_events``)."""
    view = handler(ctx)
    view.bind_topic(topic)
    return [str(item.content) for item in view.shared_chat_events()]


async def test_a_chat_wide_event_recorded_after_a_clear_it_preceded_stays_hidden_after_a_restart(boot, make_update):
    """Which topics show a chat-wide event is durable: one sent before a topic's /clear never shows there (rule 1).

    The bot's membership changes while the root topic is busy, so recording
    the event waits there; a /clear sent after it in topic 7 runs at once. The
    event is recorded after that /clear but arrived before it: topic 7 does
    not show it, in this process (by arrival numbers) nor after a restart
    (the event records that topic 7 hides it). Topic 9 shows it.
    """
    ctx = await boot()
    change = membership_update(
        chat_member("member"), chat_member("administrator", can_pin_messages=True), update_id=111
    )
    clear, _ = reset_of(ctx, make_update, "clear", 12, 112)
    await bind_update(ctx, change)  # The root topic.
    async with ctx.conversation_lock:  # Busy there.
        recording = asyncio.create_task(handle_bot_membership(change, handler(ctx)))
        await until(lambda: queued(ctx, change))
        await asyncio.wait_for(clear_cmd(clear, handler(ctx)), 5)  # Topic 7 is not busy.
    await asyncio.wait_for(recording, 5)
    await load_topic(ctx, 9)
    assert shared_in(ctx, 7) == []

    fresh = await boot()  # A restart: arrival numbers start again.
    await load_topic(fresh, 7)
    await load_topic(fresh, 9)
    assert shared_in(fresh, 7) == []
    assert any("bot_membership_changed" in item for item in shared_in(fresh, 9))


async def test_a_chat_wide_event_sent_after_a_queued_clear_reaches_that_topic_after_a_restart_too(boot, make_update):
    """A chat-wide event sent after a topic's queued /clear is new conversation there, though recorded before it ran (rule 1).

    A /clear in topic 7 waits for its busy topic; the bot's membership then
    changes, and the event is recorded at once in the root topic. When the
    /clear runs, the event is already recorded (its cutoff is past it), but it
    arrived after the /clear: topic 7 shows it, in this process and after a
    restart (the /clear records that topic 7 shows it).
    """
    ctx = await boot()
    clear, _ = reset_of(ctx, make_update, "clear", 12, 112)
    change = membership_update(
        chat_member("member"), chat_member("administrator", can_pin_messages=True), update_id=113
    )
    await bind_update(ctx, clear)  # Topic 7.
    async with ctx.conversation_lock:  # Busy there: the /clear waits.
        clearing = asyncio.create_task(clear_cmd(clear, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        await asyncio.wait_for(handle_bot_membership(change, handler(ctx)), 5)  # The root topic is free.
    await asyncio.wait_for(clearing, 5)
    assert clear.message.shown() == [CLEARED]
    assert any("bot_membership_changed" in item for item in shared_in(ctx, 7))

    fresh = await boot()  # A restart.
    await load_topic(fresh, 7)
    assert any("bot_membership_changed" in item for item in shared_in(fresh, 7))


@pytest.mark.parametrize("case", ["one-edit", "two-edits", "behind-another-waiting-message"])
async def test_a_message_edited_to_address_the_bot_while_it_waits_takes_the_earlier_question_over(
    boot, make_update, monkeypatch, case
):
    """A waiting message edited to mention the bot takes over the answer before it while that is unsent (rules 5, 7).

    A question is being answered (it holds the lock, nothing sent yet) when
    another member's message arrives: it does not address the bot, so it
    takes nothing over and waits for the lock. It is then edited to mention
    the bot (after a first edit that does not, or while it waits behind a
    third member's message). It would reach the lock only once the answer was
    sent: the edit makes it take the question, and anything waiting between,
    over at once, for one combined answer. Nothing asks the model meanwhile.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    clear, _ = reset_of(ctx, make_update, "clear", 9, 109)
    await clear_cmd(clear, handler(ctx))
    one = make_update(text="@testbot first", message_id=10, thread_id=7)
    middle = make_update(text="an aside", message_id=11, thread_id=7, username="third")
    middle.message.from_user.id = 444
    two = make_update(text="background", message_id=12, thread_id=7, username="other")
    plain = edit_of(make_update, 12, 113, "more background")
    edit = edit_of(make_update, 12, 114, "@testbot include this detail")
    edit.effective_message.edit_date = plain.effective_message.edit_date + timedelta(seconds=1)
    one.update_id, middle.update_id, two.update_id = 110, 111, 112
    for item in (two, plain, edit):
        item.effective_message.from_user.id = 333
    await bind_update(ctx, one)
    seen = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_message(one, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the question: nothing sent yet.
    question = turn_for(ctx, 10)
    for update in (middle, two) if case == "behind-another-waiting-message" else (two,):
        tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
        identifier = update.message.message_id
        await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
    await settle_loop()
    assert not question.superseded  # Waiting, having taken nothing over.
    for update in (plain, edit) if case == "two-edits" else (edit,):
        await asyncio.wait_for(handle_edited_message(update, handler(ctx)), 5)
    assert question.superseded  # At once, while the answer before it is unsent.
    assert seen == []
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (one.message.shown(), middle.message.shown(), edit.effective_message.shown()) == ([], [], ["Answer"])
    if case == "behind-another-waiting-message":
        assert "an aside" in str(ctx.bot_llm.received[-1])  # Answered with the rest.


async def test_another_senders_message_combines_only_by_addressing_the_bot(boot, make_update, monkeypatch):
    """Another member's message that does not address the bot is judged on its own, after the answer before it (rule 3's exception).

    A question to the bot is being answered when another member asks for help
    without mentioning the bot, then edits that to say it was unrelated.
    Nothing asks the model about it while it waits: the question is answered,
    then the message is judged once, under the lock, on its latest text.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    first = make_update(text="@testbot first", message_id=10, thread_id=7)
    second = make_update(text="please help with this too", message_id=11, thread_id=7, username="other")
    edit = edit_of(make_update, 11, 112, "never mind; unrelated background")
    second.message.from_user.id = edit.effective_message.from_user.id = 333
    first.update_id, second.update_id = 110, 111
    await bind_update(ctx, first)
    judged = []

    async def decide(update, context):
        judged.append(update.effective_message.text)
        return update.effective_message.text == "please help with this too"

    monkeypatch.setattr(agent_module, "should_respond", decide)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the question: nothing sent yet.
    tasks.append(asyncio.create_task(handle_message(second, handler(ctx))))
    await until(lambda: turn_for(ctx, 11) is not None)
    await settle_loop()
    await handle_edited_message(edit, handler(ctx))
    await settle_loop()
    assert judged == [] and not turn_for(ctx, 10).superseded
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (first.message.shown(), edit.effective_message.shown()) == (["Answer"], [])
    assert judged == ["never mind; unrelated background"]


@pytest.mark.parametrize("case", ["same-person", "different-people", "same-person-earlier-edited"])
async def test_a_same_person_burst_while_the_bot_is_busy_gets_one_combined_decision(
    boot, make_update, monkeypatch, case
):
    """One person's messages sent while the bot is busy get one decision, on all of them, and one answer (rule 3's exception).

    Another member's question is being answered when one person sends two
    messages, neither to the bot. The second combines with the first at once
    (the same person, though the first is not decided yet), and not with the
    question, which is answered. The pair is then decided once, under the
    lock, with both messages stored, and answered once. Two different
    people's messages are decided, and answered, one by one instead. If the
    first of the pair is edited while the combined answer prepares, the
    decision, which read the earlier version, is made again (rule 5).
    """
    ctx = await boot("Busy answer", "Second answer", "Third answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    busy = make_update(text="@testbot something else", message_id=9, thread_id=7, username="other")
    busy.message.from_user.id = 333
    first = make_update(text="what is the capital", message_id=10, thread_id=7)
    second = make_update(text="of France?", message_id=11, thread_id=7)
    if case == "different-people":
        second.message.from_user.id = 444
    busy.update_id, first.update_id, second.update_id = 109, 110, 111
    edit = edit_of(make_update, 10, 112, "never mind")
    await bind_update(ctx, busy)
    seen = []

    async def should_respond(update, context):
        seen.append((update.effective_message.message_id, message_ids(context.chat_message_history)))
        return not any("never mind" in str(item.content) for item in context.chat_message_history)

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    entered, release = hold_answers(monkeypatch, 2)
    tasks = [asyncio.create_task(handle_message(busy, handler(ctx)))]
    await asyncio.wait_for(entered[0].wait(), 5)  # The bot is busy answering the question.
    question = turn_for(ctx, 9)
    for update in (first, second):
        tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
        identifier = update.message.message_id
        await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
    await settle_loop()
    assert turn_for(ctx, 10).superseded is (case != "different-people")
    assert not question.superseded and seen == []  # Nothing judged outside the lock.
    release[0].set()
    if case == "same-person-earlier-edited":
        await asyncio.wait_for(entered[1].wait(), 5)  # The pair's answer, preparing on its decision.
        answer = turn_for(ctx, 11)
        tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
        await until(lambda: answer.superseded)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert busy.message.shown() == ["Busy answer"]
    if case == "different-people":
        assert (first.message.shown(), second.message.shown()) == (["Second answer"], ["Third answer"])
        assert seen == [(10, [9, 10]), (11, [9, 10, 11])]
    elif case == "same-person":
        assert (first.message.shown(), second.message.shown()) == ([], ["Second answer"])
        assert seen == [(11, [9, 10, 11])]  # Once, with both messages stored.
    else:
        # Decided again, on the pair as edited: no longer worth answering.
        assert first.message.shown() + second.message.shown() + edit.effective_message.shown() == []
        assert seen == [(11, [9, 10, 11]), (11, [9, 10, 11])]


@pytest.mark.parametrize("kind", ["clear", "characterize", "characterize-that-fails"])
async def test_a_same_person_message_never_combines_across_a_reset_line(boot, make_update, monkeypatch, kind):
    """A message sent after a reset never combines with the same person's message before it (rule 2).

    A question is being answered (nothing sent yet) when a reset is sent, then
    the same person's follow-up. The follow-up waits for the reset before it
    registers anything (the reset barrier). A /clear cancels the question's
    answer at its arrival; a /characterize lets it finish first. Either way the
    follow-up is judged on its own, on the conversation the reset left.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    question = make_update(text="what is the capital of France?", message_id=10, thread_id=7)
    reset, command = reset_of(ctx, make_update, kind, 11, 111)
    follow = make_update(text="and of Spain?", message_id=12, thread_id=7)
    question.update_id, follow.update_id = 110, 112
    await bind_update(ctx, question)
    seen = judge(monkeypatch, lambda message_id, history: True)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the question: nothing sent yet.
    tasks.append(asyncio.create_task(command(reset, handler(ctx))))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await settle_loop()
    assert not registered(ctx, 12)  # Waiting at the reset barrier.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() == ([] if kind == "clear" else ["Answer"])
    assert follow.message.shown() == ["Answer"]
    assert seen == [(10, [10]), (12, [10, 12] if kind == "characterize-that-fails" else [12])]


async def test_a_settings_control_before_both_messages_judges_each_under_it(boot, make_update, monkeypatch):
    """A settings control sent before two messages applies to both: each is judged under it (rule 4).

    /system is queued behind a busy topic, then two members write, neither to
    the bot. The second takes nothing over, so the first's decision is its
    own, made under the new system prompt, and so is the second's.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.admin_user_ids = [99]
    setting = make_update(text="/system Answer only Alpha.", message_id=9, thread_id=7)
    first = make_update(text="Alpha", message_id=10, thread_id=7)
    second = make_update(text="Beta", message_id=11, thread_id=7, username="other")
    second.message.from_user.id = 333
    setting.update_id, first.update_id, second.update_id = 109, 110, 111
    await bind_update(ctx, first)
    judged = []

    async def decide(update, context):
        text = update.effective_message.text
        new = context.chat_system_prompt == "Answer only Alpha."
        judged.append((text, new))
        return text == "Alpha" if new else text == "Beta"

    monkeypatch.setattr(agent_module, "should_respond", decide)
    async with ctx.conversation_lock:  # A busy topic: the control queues.
        tasks = [asyncio.create_task(system_prompt_cmd(setting, handler(ctx)))]
        await until(lambda: queued(ctx, setting))
        for update in (first, second):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await settle_loop()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert ctx.chat_system_prompt == "Answer only Alpha."
    assert (first.message.shown(), second.message.shown()) == (["Answer"], [])
    assert judged == [("Alpha", True), ("Beta", True)]


async def test_a_redelivered_settings_control_holds_no_message_back(boot, make_update, monkeypatch):
    """A redelivered /system applies nothing, so it is no pending settings control: a mention still combines across it.

    /system was applied; Telegram delivers it again while a question's answer
    is preparing, and the same member then asks again, mentioning the bot.
    The redelivery keeps its place in line, but the follow-up takes the
    question over as if it were not there: one answer, and the control is
    answered once.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.admin_user_ids = [99]
    setting = make_update(text="/system Be brief.", message_id=9, thread_id=7)
    first = make_update(text="@testbot first", message_id=10, thread_id=7)
    second = make_update(text="@testbot second", message_id=11, thread_id=7)
    setting.update_id, first.update_id, second.update_id = 109, 110, 111
    await system_prompt_cmd(setting, handler(ctx))
    await bind_update(ctx, first)
    assert ctx.is_processed(setting)
    entered, release = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the question: nothing sent yet.
    question = turn_for(ctx, 10)
    tasks.append(asyncio.create_task(system_prompt_cmd(setting, handler(ctx))))  # The redelivery.
    await until(lambda: queued(ctx, setting))
    tasks.append(asyncio.create_task(handle_message(second, handler(ctx))))
    await until(lambda: turn_for(ctx, 11) is not None)
    follow_up = turn_for(ctx, 11)
    await settle_loop()
    assert question.superseded and not follow_up.deferred
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert setting.message.shown() == ["Updated the system prompt."]
    assert (first.message.shown(), second.message.shown()) == ([], ["Answer"])


def post(make_update, message_id, text, sender=99, **kwargs):
    """A message in topic 7 from ``sender``, its update numbered after it."""
    update = make_update(text=text, message_id=message_id, thread_id=7, **kwargs)
    update.update_id = 100 + message_id
    update.effective_message.from_user.id = sender
    return update


async def test_a_clear_cancels_an_answer_whose_tool_is_still_generating(boot, make_update, monkeypatch):
    """A /clear arriving while a tool is still generating cancels the answer: nothing was sent yet (rule 1).

    /poll is generating its poll (the tool has started, nothing is posted)
    when a /clear arrives: the poll never goes out. Starting a tool is no
    visible effect; only the tool's first Telegram write commits the answer.
    """
    import sector_ai.capabilities as capabilities_module

    ctx = await boot('{"question":"Pre-clear poll","options":["A","B"]}')
    sent = post(make_update, 10, "/poll Pre-clear poll")
    clear = post(make_update, 11, "/clear")
    await bind_update(ctx, sent)
    generating, go = asyncio.Event(), asyncio.Event()
    generate = capabilities_module.generate_output

    async def slow(*args, **kwargs):
        generating.set()
        await go.wait()
        return await generate(*args, **kwargs)

    monkeypatch.setattr(capabilities_module, "generate_output", slow)
    task = asyncio.create_task(poll_cmd(sent, handler(ctx)))
    await asyncio.wait_for(generating.wait(), 5)
    reset = asyncio.create_task(clear_cmd(clear, handler(ctx)))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    go.set()
    await asyncio.wait_for(asyncio.gather(task, reset), 10)

    assert sent.message.calls_to("reply_poll") == []
    assert clear.message.shown() == [CLEARED]


@pytest.mark.parametrize("switch", ["turns-autoreply-off", "turns-autoreply-on"])
async def test_a_takeover_waits_for_a_settings_control_sent_before_both_messages(
    boot, make_update, recording_message, monkeypatch, switch
):
    """A takeover is judged under the settings in force at the newer message's place (rules 3 and 4).

    /autoreply is queued behind a busy topic, then two members write: the
    first plainly (or replying to the bot), the second mentioning the bot.
    The control is before both, so neither combines until it applied. If it
    turned autoreply off, the mention no longer counts: the reply to the bot
    is answered on its own, the mention not at all. If it turned autoreply
    on, the mention counts and combines with the message before it.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    control = post(make_update, 8, "/autoreply")
    await bind_update(ctx, control)
    if switch == "turns-autoreply-on":
        ctx.chat_autoreply_mode = False
        first = post(make_update, 10, "please help with this", sender=333)
    else:
        bot = recording_message(text="My previous reply", user_id=ctx.bot.id)
        bot.message_id = 5
        first = post(make_update, 10, "explain your answer", reply_to_message=bot)
    second = post(make_update, 11, "@testbot and this", sender=444 if switch == "turns-autoreply-off" else 99)
    async with ctx.conversation_lock:  # A busy topic: the control queues.
        tasks = [asyncio.create_task(autoreply_cmd(control, handler(ctx)))]
        await until(lambda: queued(ctx, control))
        for update in (first, second):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await settle_loop()
        assert not turn_for(ctx, 10).superseded  # Not judged under the old setting.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if switch == "turns-autoreply-off":
        assert not ctx.chat_autoreply_mode
        assert (first.message.shown(), second.message.shown()) == (["Answer"], [])
    else:
        assert ctx.chat_autoreply_mode
        # The mention is owed: one answer, covering both, with no decision.
        assert (first.message.shown(), second.message.shown()) == ([], ["Answer"])


async def test_a_delayed_message_never_drops_the_fresh_one_it_combined_with(boot, make_update, monkeypatch):
    """A batch is as fresh as its freshest message: a delayed one that combined with a fresh question never drops it (rule 7).

    A fresh question to the bot waits behind a busy topic when the same
    person's message, delivered 119 seconds late, arrives and combines with
    it. By the time they run it is past the two-minute cutoff, but the
    question is not: the batch is answered once.
    """

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.now_at

    Clock.now_at = Clock.fromtimestamp(datetime.now(UTC).timestamp(), UTC)
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    monkeypatch.setattr(debounce_module, "datetime", Clock)
    question = post(make_update, 21, "@testbot current question", date=Clock.now_at)
    late = post(make_update, 10, "delayed update", date=Clock.now_at - timedelta(seconds=119))
    await bind_update(ctx, question)
    async with ctx.conversation_lock:
        tasks = []
        for update in (question, late):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await settle_loop()
        assert turn_for(ctx, 21).superseded  # Combined: the same person.
        Clock.now_at += timedelta(seconds=3)  # The delayed one is now past the cutoff.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() + late.message.shown() == ["Answer"]


@pytest.mark.parametrize("case", ["edited-while-waiting", "edited-during-its-check"])
async def test_an_edit_withdrawing_a_mention_undoes_its_takeover_of_another_persons_message(
    boot, make_update, monkeypatch, case
):
    """An edit that withdraws the mention that combined another person's waiting message undoes the combining (rules 3 and 5).

    Another member's plain message waits, unanswered, when someone mentions
    the bot, which combines the two; the mention is then edited away while
    both still wait. Without it the two do not combine: the other member's
    message is decided on its own (answered: it is relevant), and so is the
    edited one (not answered). Whether the edit arrives while the mention
    waits for the lock, or while its combining check is still running (it
    then uses the edited text).
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    other = post(make_update, 10, "please help with this", sender=333)
    mention = post(make_update, 11, "@testbot and this")
    edit = edit_of(make_update, 11, 112, "unrelated chatter")
    await bind_update(ctx, other)
    seen = judge(monkeypatch, lambda message_id, history: message_id == 10)
    tasks = []
    checking, resume = asyncio.Event(), asyncio.Event()
    username = SectorContext.get_username

    async def slow_username(self):
        if case == "edited-during-its-check" and not checking.is_set():
            checking.set()
            await resume.wait()
        return await username(self)

    monkeypatch.setattr(SectorContext, "get_username", slow_username)
    async with ctx.conversation_lock:  # A busy topic: both wait.
        for update in (other, mention):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        waiting = turn_for(ctx, 10)
        if case == "edited-during-its-check":
            await asyncio.wait_for(checking.wait(), 5)  # The mention's check awaits the bot's name.
            await handle_edited_message(edit, handler(ctx))
            resume.set()
        else:
            await until(lambda: waiting.superseded)
            await handle_edited_message(edit, handler(ctx))
        await settle_loop()
        assert not waiting.superseded
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (other.message.shown(), mention.message.shown() + edit.effective_message.shown()) == (["Answer"], [])
    assert [entry for entry in seen if entry[0] == 11] == [(11, [10, 11])]  # Decided on its own, as edited.


async def test_undoing_a_takeover_takes_back_its_restart_charge(boot, make_update, monkeypatch):
    """A takeover undone by an edited-away mention no longer counts against the restart cap.

    With one restart allowed, a mention takes another member's waiting message
    over (one restart), then is edited away, which releases it. The same
    person's follow-up then combines with the edited message: the undone
    takeover charged nothing, so this is within the cap, and the two are
    decided, and answered, as one.
    """
    ctx = await boot("Combined", "Spare", "Spare")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1
    other = post(make_update, 10, "notice", sender=333)
    mention = post(make_update, 11, "@testbot B")
    follow = post(make_update, 12, "C")
    edit = edit_of(make_update, 11, 114, "B")
    await bind_update(ctx, other)
    seen = judge(monkeypatch, lambda message_id, history: message_id != 10)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: everything waits.
        for update in (other, mention):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await until(lambda: turn_for(ctx, 10).superseded)
        await handle_edited_message(edit, handler(ctx))
        assert not turn_for(ctx, 10).superseded and turn_for(ctx, 11).restarts == 0
        tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
        await until(lambda: turn_for(ctx, 12) is not None)
        await settle_loop()
        assert turn_for(ctx, 11).superseded  # Within the cap: combined with the edited message.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert other.message.shown() == []
    assert mention.message.shown() + edit.effective_message.shown() == []
    assert follow.message.shown() == ["Combined"]
    assert [message_id for message_id, _ in seen] == [10, 12]


@pytest.mark.parametrize("taker", ["its-senders-follow-up", "another-mention-withdrawn-too"])
async def test_a_withdrawn_mention_releases_what_it_combined_whatever_took_it_over(
    boot, make_update, monkeypatch, taker
):
    """An edited-away mention releases another person's waiting message even once the mention was itself taken over (rules 3 and 5).

    Another member's question waits; a mention combines it, and a third
    message takes the mention over: its sender's plain follow-up, or another
    person's mention. Then the first mention is edited away, while everything
    still waits. Nothing that still combines covers the question (the
    follow-up is not its sender's, nor does it address the bot), so it is
    released and answered on its own, and the follow-up stays combined with
    the mention, decided with it. When the third message is another mention,
    its mention still combines everything before it, until it too is edited
    away: then every level is released, and each message is decided on its own.
    """
    ctx = await boot("First", "Second", "Third")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    other = post(make_update, 10, "Independent question?", sender=333)
    mention = post(make_update, 11, "@testbot Another question?")
    if taker == "its-senders-follow-up":
        third = post(make_update, 12, "One more detail")
    else:
        third = post(make_update, 12, "@testbot Third question?", sender=444)
    withdrawn = edit_of(make_update, 11, 130, "Just chatting")
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 10)
    await bind_update(ctx, other)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: everything waits.
        for update in (other, mention, third):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        waiting, taken = turn_for(ctx, 10), turn_for(ctx, 11)
        await until(lambda: waiting.superseded and taken.superseded)
        await handle_edited_message(withdrawn, handler(ctx))
        await settle_loop()
        if taker == "its-senders-follow-up":
            assert not waiting.superseded  # Released, though its taker was taken over.
            assert taken.superseded  # The same person's messages stay combined.
        else:
            assert waiting.superseded  # The third message's mention still combines it.
            again = edit_of(make_update, 12, 131, "Ordinary message")
            again.effective_message.from_user = third.effective_message.from_user
            await handle_edited_message(again, handler(ctx))
            await settle_loop()
            assert not waiting.superseded and not taken.superseded  # Every level released.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    expected = [10, 12] if taker == "its-senders-follow-up" else [10, 11, 12]
    assert [message_id for message_id, _ in decisions] == expected
    assert other.message.shown() == ["First"]
    assert mention.message.shown() + third.message.shown() == []


async def test_a_released_message_combines_with_its_senders_later_message(boot, make_update, monkeypatch):
    """A message released by a withdrawn mention combines with its sender's later message that still waits (rule 3).

    Another member's question was combined by a mention; that member then
    adds a detail, which has nothing of its own to combine with. Once the
    mention is edited away the question is released, and the same person's
    burst gets one decision and one answer.
    """
    ctx = await boot("Both", "Spare", "Spare")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    question = post(make_update, 10, "Which treaty ended the war?", sender=333)
    mention = post(make_update, 11, "@testbot and this")
    detail = post(make_update, 12, "in 1648", sender=333)
    withdrawn = edit_of(make_update, 11, 130, "never mind")
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 12)
    await bind_update(ctx, question)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: everything waits.
        for update in (question, mention, detail):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await until(lambda: turn_for(ctx, 10).superseded)
        assert not turn_for(ctx, 12).replaced  # The question was not live: nothing to combine with.
        await handle_edited_message(withdrawn, handler(ctx))
        await settle_loop()
        assert turn_for(ctx, 12).replaced == [turn_for(ctx, 10)]  # Combined now.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert [message_id for message_id, _ in decisions] == [11, 12]
    assert question.message.shown() + mention.message.shown() == []
    assert detail.message.shown() == ["Both"]


@pytest.mark.parametrize("case", ["its-answer-already-cancelled", "after-the-takeover-stored"])
async def test_a_withdrawn_mention_leaves_the_combining_standing_once_it_cannot_be_undone(
    boot, make_update, monkeypatch, case
):
    """The documented limit: an edited-away mention releases another person's message only while it is still waiting.

    Someone's mention combines another member's message with theirs, then is
    edited away. The other member's message is not released, and the
    combining stands, one answer covering both: if the takeover already
    cancelled its answer (that answer is not run again), or once the combined
    turn stored its message (the edit then restarts the combined answer, as
    any edit of a batch does).
    """
    ctx = await boot("Answer", "Another answer", "Third answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    other = post(make_update, 10, "please help with this", sender=333)
    mention = post(make_update, 11, "@testbot and this")
    edit = edit_of(make_update, 11, 113, "unrelated chatter")
    await bind_update(ctx, other)
    judge(monkeypatch, lambda message_id, history: 10 in history)  # The other message is worth answering.
    tasks = []
    entered, release = hold_answers(monkeypatch, 2)
    tasks.append(asyncio.create_task(handle_message(other, handler(ctx))))
    await asyncio.wait_for(entered[0].wait(), 5)  # The other member's answer, preparing.
    answering = turn_for(ctx, 10)
    tasks.append(asyncio.create_task(handle_message(mention, handler(ctx))))
    await until(lambda: answering.superseded)  # Its answer cancelled, unsent.
    if case == "its-answer-already-cancelled":
        await handle_edited_message(edit, handler(ctx))
        release[0].set()
        release[1].set()
    else:
        release[0].set()
        await asyncio.wait_for(entered[1].wait(), 5)  # The mention stored; the combined answer preparing.
        combined = turn_for(ctx, 11)
        tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
        await until(lambda: combined.superseded)  # Restarted with the edit (rule 5).
        release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    await until(lambda: not ctx.conversation_data.get(debounce_module.TURNS))  # Nothing else runs.

    assert other.message.shown() == []  # Not answered on its own.
    assert mention.message.shown() + edit.effective_message.shown() == ["Answer"]  # One answer, covering both.


async def test_a_combined_batch_is_decided_as_one_message(boot, make_update):
    """The decision on a combined batch judges every message of it, not only the newest (rule 3).

    One person asks a question and adds a fragment while the topic is busy;
    the two combine. With no conversation history in the decision prompt at
    all, the decision still sees both, as the message it decides about.
    """
    ctx = await boot('{"result":false}')
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.autoreply_history_messages = 0
    question = post(make_update, 10, "Which treaty ended the war?")
    fragment = post(make_update, 11, "in 1648")
    await bind_update(ctx, question)
    async with ctx.conversation_lock:
        tasks = []
        for update in (question, fragment):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    (decision,) = ctx.bot_llm.received
    prompt = [str(item.content) for item in decision]
    assert any(
        text.startswith("Incoming message, part of the same batch") and "Which treaty" in text for text in prompt
    )
    assert "Latest incoming message of the batch" in prompt[-1] and "in 1648" in prompt[-1]


async def test_a_question_and_a_captionless_document_are_decided_together(boot, make_update, make_document):
    """A captionless document that combines with a question is decided with it, not skipped (rule 3).

    One person asks about a file, then sends the file without a caption. On
    its own, a captionless document is not something to decide about; as part
    of the batch, the question is: the model decides, and answers.
    """
    ctx = await boot('{"result":true}', "Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    question = post(make_update, 10, "Can you summarize this file?")
    document = post(make_update, 11, None, document=make_document())
    await bind_update(ctx, question)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
        await until(lambda: turn_for(ctx, 10) is not None)
        tasks.append(asyncio.create_task(handle_document(document, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    decision = ctx.bot_llm.received[0]
    assert any("Can you summarize this file?" in str(item.content) for item in decision)
    assert (question.message.shown(), document.message.shown()) == ([], ["Answer"])


async def test_posts_on_behalf_of_different_channels_are_different_senders(boot, make_update, monkeypatch):
    """Posts on behalf of two channels are two senders, though they share Telegram's placeholder user (rule 3).

    Each is decided, and answered, on its own: a plain message from one
    channel does not combine with the other's.
    """
    ctx = await boot("First", "Second")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    seen = judge(monkeypatch, lambda message_id, history: True)
    posts = []
    for number in (10, 11):
        update = post(make_update, number, f"Question {number}", sender=136817688)
        update.effective_message.sender_chat = SimpleNamespace(
            id=-1000000 - number, title=f"Channel {number}", type="channel"
        )
        posts.append(update)
    await bind_update(ctx, posts[0])
    async with ctx.conversation_lock:
        tasks = []
        for update in posts:
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert [item.message.shown() for item in posts] == [["First"], ["Second"]]
    assert [message_id for message_id, _ in seen] == [10, 11]


async def test_a_second_delivery_of_a_queued_settings_control_is_not_another_change(boot, make_update):
    """A settings control delivered twice while still queued is one pending change, not two.

    /system is queued behind a busy topic and delivered again before it ran.
    A question and the same person's follow-up wait for it; once it applied,
    the follow-up combines with the question: one answer. The second delivery
    keeps its place in line but holds nothing back.
    """
    ctx = await boot("Answer", "Spare")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.admin_user_ids = [99]
    setting = post(make_update, 8, "/system Be brief")
    one = post(make_update, 10, "@testbot question")
    two = post(make_update, 11, "@testbot following up")
    await bind_update(ctx, one)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(system_prompt_cmd(setting, handler(ctx)))]
        await until(lambda: queued(ctx, setting))
        tasks.append(asyncio.create_task(handle_message(one, handler(ctx))))
        await until(lambda: turn_for(ctx, 10) is not None)
        tasks.append(asyncio.create_task(system_prompt_cmd(setting, handler(ctx))))  # Delivered again.
        await until(lambda: sum(item.filed_update is setting for item in ctx.conversation_data["turns"]) == 2)
        tasks.append(asyncio.create_task(handle_message(two, handler(ctx))))
        await until(lambda: turn_for(ctx, 11) is not None)
        places = [item for item in ctx.conversation_data["turns"] if item.filed_update is setting]
        assert [item.changes_settings for item in places] == [True, False]
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert setting.message.shown() == ["Updated the system prompt."]
    assert (one.message.shown(), two.message.shown()) == ([], ["Answer"])


@pytest.mark.parametrize("case", ["documents", "audio-files", "documents-without-a-task-runner"])
async def test_files_sent_together_are_one_message_with_one_answer(boot, make_update, make_document, make_voice, case):
    """Documents, or audio files, sent together are one message with every caption, answered once (rule 6).

    They are collected as a photo album is, each file loaded as such, with no
    picture slots. Without an application to run the album's flush, the first
    file's handler waits for its album instead.
    """
    ctx = await boot("Answer", "Spare")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0.2 if case == "documents-without-a-task-runner" else 0
    held = []
    if case != "documents-without-a-task-runner":
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if case == "audio-files":
        handle, key = handle_audio, "audio"
        files = [
            {"audio": make_voice(kind="audio", file_unique_id=name, file_name=f"{name}.mp3", mime_type="audio/mpeg")}
            for name in ("one", "two")
        ]
    else:
        handle, key = handle_document, "documents"
        files = [{"document": make_document(file_unique_id=name, file_name=f"{name}.txt")} for name in ("one", "two")]
    first = post(make_update, 10, None, caption="@testbot compare the two", **files[0])
    second = post(make_update, 11, None, caption="the second file", **files[1])
    for update in (first, second):
        update.message.media_group_id = "files"
    await bind_update(ctx, first)
    if case == "documents-without-a-task-runner":
        await asyncio.wait_for(asyncio.gather(handle(first, handler(ctx)), handle(second, handler(ctx))), 10)
    else:
        await handle(first, handler(ctx))
        await handle(second, handler(ctx))
        await asyncio.wait_for(held.pop(), 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    assert entry.additional_kwargs["album_message_ids"] == [10, 11]
    assert entry.content.endswith("@testbot compare the two\nthe second file")
    assert len(entry.additional_kwargs[key]) == 2 and "images" not in entry.additional_kwargs
    assert first.message.shown() + second.message.shown() == ["Answer"]


async def test_an_external_tool_commits_its_turn_when_it_starts(boot, make_update, monkeypatch):
    """A tool that may change something outside the chat (an MCP tool) commits its turn as it starts.

    The answer calls an external tool, which is still running when the same
    person writes again. The follow-up cannot take the answer over: the tool
    is never cancelled mid-flight or run twice, its result is recorded, and
    the answer is given; the follow-up is decided after it.
    """
    from langchain_core.messages import AIMessage, ToolMessage

    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    model = ToolModel(
        responses=[tool_call("mcp_notes__write", identifier="call-a", text="buy eggs"), AIMessage(content="Saved.")]
    )
    model.received = []
    ctx = await boot(model=model)
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = True
    ctx.settings.mcp_config = "configured"
    judge(monkeypatch, lambda message_id, history: False)
    writes, running, finish = [], asyncio.Event(), asyncio.Event()

    async def invoke(arguments):
        writes.append(arguments)
        running.set()
        await finish.wait()  # The remote write's response, still in flight.
        return {"status": "success", "result": "note saved"}

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, invoke, 30)
    ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
    first = post(make_update, 10, "@testbot note: buy eggs")
    second = post(make_update, 11, "and milk")
    await bind_update(ctx, first)
    tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await asyncio.wait_for(running.wait(), 5)
    answering = turn_for(ctx, 10)
    tasks.append(asyncio.create_task(handle_message(second, handler(ctx))))
    await until(lambda: turn_for(ctx, 11) is not None)
    await settle_loop()
    assert answering.committed and not answering.superseded
    finish.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert writes == [{"text": "buy eggs"}]
    assert any(isinstance(item, ToolMessage) and item.tool_call_id == "call-a" for item in ctx.chat_message_history)
    assert first.message.shown() == ["Saved."]


@pytest.mark.parametrize("case", ["clear-before-the-reply", "clear-while-it-is-sent"])
async def test_an_error_reply_commits_its_turn_as_it_is_sent(boot, make_update, monkeypatch, case):
    """A turn's error reply is a reply like any other: a /clear before it stops it; once it is being sent, it finishes (rule 1).

    /poll's tool refuses the poll before sending anything (its close time is
    too soon), so it commits nothing: a /clear arriving before the error
    reply is sent cancels the answer, and nothing goes out. When the poll
    could not be generated and the error reply is already being sent, the
    answer is committed: a /clear arriving meanwhile lets it finish.
    """
    import sector_ai.capabilities as capabilities_module

    ctx = await boot("unused")
    command = post(make_update, 10, "/poll A question")
    clear = post(make_update, 11, "/clear")
    await bind_update(ctx, command)
    paused, resume = asyncio.Event(), asyncio.Event()
    if case == "clear-before-the-reply":
        refused = capabilities_module.GeneratedOutput(
            kind="poll",
            caption="",
            content={
                "question": "Question",
                "options": ["A", "B"],
                "close_date": (datetime.now(UTC) + timedelta(seconds=3)).isoformat(),
            },
        )
        monkeypatch.setattr(capabilities_module, "generate_output", AsyncMock(return_value=refused))
        persist_now = agent_module.persist

        async def paused_after_the_tool(context, **kwargs):
            result = await persist_now(context, **kwargs)
            history = context.chat_message_history
            if not paused.is_set() and history and history[-1].type == "tool":
                paused.set()  # The tool refused the poll; the error reply comes next.
                await resume.wait()
            return result

        monkeypatch.setattr(agent_module, "persist", paused_after_the_tool)
    else:
        failure = AsyncMock(side_effect=ValueError("could not generate"))
        monkeypatch.setattr(capabilities_module, "generate_output", failure)
        reply = command.message.reply_text

        async def slow_reply(*args, **kwargs):
            paused.set()  # The error reply is being sent.
            await resume.wait()
            return await reply(*args, **kwargs)

        command.message.reply_text = slow_reply
    task = asyncio.create_task(poll_cmd(command, handler(ctx)))
    await asyncio.wait_for(paused.wait(), 5)
    reset = asyncio.create_task(clear_cmd(clear, handler(ctx)))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    resume.set()
    await asyncio.wait_for(asyncio.gather(task, reset), 10)

    assert command.message.calls_to("reply_poll") == []
    assert bool(command.message.shown()) is (case == "clear-while-it-is-sent")
    assert clear.message.shown() == [CLEARED]


@pytest.mark.parametrize("position", [0, 1], ids=["caption-bearing-file", "other-file"])
async def test_an_edit_replacing_one_file_of_an_album_keeps_the_others(boot, make_update, make_document, position):
    """Replacing one file of a stored album updates that file's record in place; every other file keeps its own (rules 5, 6)."""
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    captions = ("@testbot compare", "second")
    files = []
    for index, name in enumerate(("one", "two")):
        update = post(
            make_update,
            10 + index,
            None,
            caption=captions[index],
            document=make_document(file_unique_id=name, file_name=f"{name}.txt"),
        )
        update.message.media_group_id = "files"
        files.append(update)
    await bind_update(ctx, files[0])
    for update in files:
        await handle_document(update, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    edit = post(
        make_update,
        10 + position,
        None,
        caption=captions[position],
        document=make_document(file_unique_id="new", file_name="new.txt"),
    )
    edit.update_id = 130
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.media_group_id = "files"
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await handle_edited_message(edit, handler(ctx))

    entry = ctx.chat_message_history[0]
    expected = ["one", "two"]
    expected[position] = "new"
    assert [record["id"] for record in entry.additional_kwargs["documents"]] == expected
    assert entry.content.endswith("@testbot compare\nsecond")


async def test_a_video_carrying_an_albums_only_caption_is_part_of_it(boot, make_update, make_photo):
    """A video in an album is one of its items: its caption, here the album's only mention, counts (rule 6)."""
    from sector_ai.images import handle_video

    ctx = await boot("Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    photo = post(make_update, 10, None, photos=[make_photo(file_unique_id="picture", data=b"p")])
    video = post(make_update, 11, None, caption="@testbot what happens in the video?")
    video.message.video = SimpleNamespace(file_id="clip", file_unique_id="clip", width=32, height=32, duration=4)
    for update in (photo, video):
        update.message.media_group_id = "clip"
    await bind_update(ctx, photo)
    await handle_photo(photo, handler(ctx))
    await handle_video(video, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    assert entry.additional_kwargs["album_message_ids"] == [10, 11]
    assert entry.content.endswith("@testbot what happens in the video?")
    assert photo.message.shown() + video.message.shown() == ["Answer"]


async def test_a_gif_sent_as_a_file_in_an_album_is_part_of_it(boot, make_update, make_document):
    """A GIF sent as a file among an album's files is one of its items, not a separate animation (rule 6)."""
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    gif = post(
        make_update,
        10,
        None,
        caption="@testbot compare",
        document=make_document(file_unique_id="moving", file_name="x.gif", mime_type="image/gif"),
    )
    text = post(
        make_update, 11, None, caption="this too", document=make_document(file_unique_id="notes", file_name="x.txt")
    )
    for update in (gif, text):
        update.message.media_group_id = "files"
    await bind_update(ctx, gif)
    for update in (gif, text):
        await handle_document(update, handler(ctx))
    await asyncio.wait_for(asyncio.gather(*held), 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    assert entry.additional_kwargs["album_message_ids"] == [10, 11]
    assert gif.message.shown() + text.message.shown() == ["Answer"]


async def test_a_combined_batch_is_decided_whole_whatever_history_keeps(boot, make_update):
    """The decision on a combined batch sees all of it even when the retained history no longer holds its earlier messages (rule 3).

    History keeps a single message; a question and its fragment combine. The
    decision still sees the question, taken from the batch's own turns.
    """
    ctx = await boot('{"result":false}')
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.compaction_max_messages = 1
    ctx.settings.autoreply_history_messages = 0
    question = post(make_update, 10, "Which treaty ended the war?")
    fragment = post(make_update, 11, "in 1648")
    await bind_update(ctx, question)
    async with ctx.conversation_lock:
        tasks = []
        for update in (question, fragment):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    prompt = [str(item.content) for item in ctx.bot_llm.received[0]]
    assert any("Which treaty ended the war?" in text for text in prompt)
    assert "in 1648" in prompt[-1]


@pytest.mark.parametrize("arrives", ["a-clear", "its-senders-follow-up"])
async def test_an_external_tool_never_starts_once_cancelled_while_its_call_is_recorded(
    boot, make_update, monkeypatch, arrives
):
    """An external tool's turn is checked, committed and the tool started in one step, once its call is recorded (rule 1).

    The answer calls an MCP tool. While the call's write-ahead record is being
    saved, a /clear arrives, or the same person writes again: nothing outside
    the chat has happened yet, so the tool never runs and nothing is sent; the
    follow-up is answered instead.
    """
    from langchain_core.messages import AIMessage

    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    model = ToolModel(
        responses=[tool_call("mcp_notes__write", identifier="call-a", text="buy eggs"), AIMessage(content="Noted.")]
    )
    model.received = []
    ctx = await boot(model=model)
    ctx.settings.agent_tools_enabled = True
    ctx.settings.mcp_config = "configured"
    ctx.settings.debounce_max_restarts = 3
    invoke = AsyncMock(return_value={"status": "success", "result": "note saved"})
    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, invoke, 30)
    ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
    recording, resume = asyncio.Event(), asyncio.Event()
    store = ctx.bot_data["chat_store"]
    fence = store._fence

    async def slow_fence(connection):
        await fence(connection)
        if ctx.conversation_data.get("active_tool_call_id") == "call-a" and not recording.is_set():
            recording.set()  # The call's record, being saved.
            await resume.wait()

    monkeypatch.setattr(store, "_fence", slow_fence)
    first = post(make_update, 10, "@testbot save this")
    later = post(make_update, 11, "/clear" if arrives == "a-clear" else "and this too")
    await bind_update(ctx, first)
    tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await asyncio.wait_for(recording.wait(), 5)
    if arrives == "a-clear":
        tasks.append(asyncio.create_task(clear_cmd(later, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    else:
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
        await until(lambda: turn_for(ctx, 10).superseded)
    resume.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert invoke.await_count == 0
    assert first.message.shown() == []
    assert later.message.shown() == ([CLEARED] if arrives == "a-clear" else ["Noted."])


@pytest.mark.parametrize(
    ("edited", "replacement", "images", "documents"),
    [
        (10, "gif", ["new"], ["two", "three"]),
        (10, "txt", [], ["new", "two", "three"]),
        (11, "txt", ["moving"], ["new", "three"]),
        (11, "gif", ["moving", "new"], ["three"]),
        ("legacy", "txt", ["moving"], ["two", "three", "new"]),
    ],
    ids=["gif-by-a-gif", "gif-by-a-file", "file-by-a-file", "file-by-a-gif", "entry-without-items-places"],
)
async def test_an_edit_replacing_one_item_of_an_album_holding_a_gif_file_replaces_only_that_item(
    boot, make_update, make_document, edited, replacement, images, documents
):
    """Replacing one item of an album of files that holds a GIF sent as a file replaces that item's record only (rules 5, 6).

    The GIF is loaded as a picture, the other files as files. Each item's
    record is found by its place among the album's items, whichever list
    holds it, and an edit that changes what the item is moves its record to
    the other list, at its place. Only an entry stored before items' places
    were kept falls back to keeping the new file beside the others.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    captions = {10: "@testbot compare", 11: "two", 12: None}

    def item(message_id, name, kind):
        gif = kind == "gif"
        document = make_document(
            file_unique_id=name,
            file_name=f"{name}.{'gif' if gif else 'txt'}",
            mime_type="image/gif" if gif else "text/plain",
        )
        update = post(make_update, message_id, None, caption=captions[message_id], document=document)
        update.message.media_group_id = "files"
        return update

    album = [item(10, "moving", "gif"), item(11, "two", "txt"), item(12, "three", "txt")]
    await bind_update(ctx, album[0])
    for update in album:
        await handle_document(update, handler(ctx))
    await asyncio.wait_for(asyncio.gather(*held), 10)
    if edited == "legacy":
        entry = next(entry for entry in ctx.chat_message_history if entry.additional_kwargs.get("album_message_ids"))
        entry.additional_kwargs.pop("album_media", None)
        edited = 11
    edit = item(edited, "new", replacement)
    edit.update_id = 130
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await handle_edited_message(edit, handler(ctx))

    entry = next(entry for entry in ctx.chat_message_history if entry.additional_kwargs.get("album_message_ids"))
    assert [record["id"] for record in entry.additional_kwargs.get("images") or []] == images
    assert [record["id"] for record in entry.additional_kwargs.get("documents") or []] == documents


@pytest.mark.parametrize("lost", ["history-capped", "entry-gone"])
async def test_a_restarted_decision_reads_the_batch_as_edited_whatever_history_keeps(
    boot, make_update, monkeypatch, lost
):
    """A decision on a combined batch reads each of its messages as last edited, whatever history still holds (rules 3, 5).

    A question and its fragment combine; while the answer prepares, the
    question is edited, which restarts it. History keeps a single message
    (its cap keeps a pending batch's entries), or the question's entry is
    gone before the restarted decision (rebuilt from the message its turn
    saved, as edited): either way the decision reads the edited question.
    """
    ctx = await boot('{"result":true}', '{"result":false}')
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.autoreply_history_messages = 0
    if lost == "history-capped":
        ctx.settings.compaction_max_messages = 1
    else:
        decide = agent_module.should_respond
        decisions = []

        async def without_the_question(update, context):
            decisions.append(update.effective_message.message_id)
            if len(decisions) == 2:  # The restarted decision: the question's entry is gone.
                context.chat_message_history = [
                    item
                    for item in context.chat_message_history
                    if item.type != "human"
                    or (item.additional_kwargs.get("telegram") or {}).get("kind") == "chat_event"
                    or item.additional_kwargs["telegram"].get("message_id") != 10
                ]
            return await decide(update, context)

        monkeypatch.setattr(agent_module, "should_respond", without_the_question)
    question = post(make_update, 10, "WHERE IS PARIS?")
    fragment = post(make_update, 11, "on the map")
    edit = edit_of(make_update, 10, 130, "WHERE IS BERLIN?")
    await bind_update(ctx, question)
    started, _ = hold_first_answer(monkeypatch)
    tasks = []
    async with ctx.conversation_lock:
        for update in (question, fragment):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
    await asyncio.wait_for(started.wait(), 5)  # Decided; the answer preparing.
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    prompts = ["\n".join(str(item.content) for item in prompt) for prompt in ctx.bot_llm.received]
    assert len(prompts) == 2
    assert "WHERE IS BERLIN?" in prompts[1] and "WHERE IS PARIS?" not in prompts[1]


@pytest.mark.parametrize("earlier", ["question", "document"])
async def test_a_combined_batch_is_answered_whole_whatever_history_keeps(boot, make_update, make_document, earlier):
    """The decision and the answer on a combined batch see all of it, extracted file text included, though history keeps one message (rule 3).

    The history cap, and compaction, keep the entries a turn not done yet
    holds: the batch is read as stored, never as a bare marker.
    """
    ctx = await boot('{"result":true}', "Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.compaction_max_messages = 1
    ctx.settings.autoreply_history_messages = 0
    if earlier == "question":
        first, handle, content = post(make_update, 10, "Which treaty ended the war?"), handle_message, "Which treaty"
        second = post(make_update, 11, "in 1648")
    else:
        document = make_document(file_name="notes.txt", data=b"PLATYPUS QUOTATION")
        first, handle, content = post(make_update, 10, None, document=document), handle_document, "PLATYPUS QUOTATION"
        second = post(make_update, 11, "Does this need action?")
    await bind_update(ctx, first)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: both wait, and combine.
        tasks.append(asyncio.create_task(handle(first, handler(ctx))))
        await until(lambda: turn_for(ctx, 10) is not None)
        tasks.append(asyncio.create_task(handle_message(second, handler(ctx))))
        await until(lambda: turn_for(ctx, 10).superseded)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    decision, answer = (
        "\n".join(str(item.content) for item in prompt)
        for prompt in (ctx.bot_llm.received[0], ctx.bot_llm.received[-1])
    )
    assert content in decision and content in answer
    assert second.message.shown() == ["Answer"]


@pytest.mark.parametrize("arrives", ["before-the-album-reads-its-items", "while-the-album-is-stored"])
async def test_a_late_album_item_carrying_its_only_mention_is_answered(
    boot, make_update, topic_photo, monkeypatch, arrives
):
    """A late item of an album not answered yet, carrying its only mention, is answered (rules 6, 7).

    After a /clear, an album's only photo says "FYI"; its flush has started
    and its turn waits. Another photo of it then arrives, mentioning the bot.
    Until the album's turn reads its items, the late photo is one of them: one
    message with both captions, answered once. Once the album is being stored,
    the late photo is judged as any message: its mention takes the album's
    unsent answer over, and it is answered, once.
    """
    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.album_wait = 0
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    reset = post(make_update, 9, "/clear")
    one = topic_photo(10, 110, "a", "FYI", album="album")
    two = topic_photo(11, 111, "b", "@testbot compare these", album="album")
    await bind_update(ctx, reset)
    await clear_cmd(reset, handler(ctx))
    loading, resume = asyncio.Event(), asyncio.Event()
    load = agent_module._load_turn_media

    async def slow_load(*args, **kwargs):
        if arrives == "while-the-album-is-stored" and not loading.is_set():
            loading.set()  # The album read its items; storing them.
            await resume.wait()
        return await load(*args, **kwargs)

    monkeypatch.setattr(agent_module, "_load_turn_media", slow_load)
    async with ctx.conversation_lock:  # A busy topic: the flushed album waits.
        await handle_photo(one, handler(ctx))
        flush = asyncio.create_task(held.pop())
        await until(lambda: not ctx.bot_data["pending_albums"])
        album = turn_for(ctx, 10)
        assert not album.stored and not album.committed
        if arrives == "before-the-album-reads-its-items":
            late = asyncio.create_task(handle_photo(two, handler(ctx)))
            await until(lambda: turn_for(ctx, 11) is album)  # One of its items.
    if arrives == "while-the-album-is-stored":
        await asyncio.wait_for(loading.wait(), 5)
        late = asyncio.create_task(handle_photo(two, handler(ctx)))
        await until(lambda: album.superseded)  # Its mention took the album over.
        resume.set()
    await asyncio.wait_for(asyncio.gather(flush, late), 10)

    entries = [
        item.additional_kwargs.get("album_message_ids") for item in ctx.chat_message_history if item.type == "human"
    ]
    if arrives == "before-the-album-reads-its-items":
        assert entries == [[10, 11]]
        assert one.message.shown() == ["Answer"]
    else:
        assert entries == [None, None]
        assert two.message.shown() == ["Answer"]
    assert len(one.message.shown() + two.message.shown()) == 1


@pytest.mark.parametrize("arrives", ["while-the-album-is-decided", "after-it-was-decided-against", "after-it-answered"])
async def test_a_late_album_item_mentioning_the_bot_is_context_only_once_the_album_answered(
    boot, make_update, topic_photo, monkeypatch, arrives
):
    """A late item mentioning the bot is answered unless an answer covering its album has started (rules 6, 7).

    The album's only photo says "FYI" and is stored; its decision runs. A
    late photo of it then mentions the bot: while the decision runs, nothing
    is sent yet, so the mention takes the album's unsent answer over; once the
    album was decided against, nothing answered it, so the mention is answered
    on its own. Only once the album's answer has started is the late photo
    context.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    deciding, release = asyncio.Event(), asyncio.Event()
    decisions = []

    async def decide(update, context):
        decisions.append(update.effective_message.message_id)
        deciding.set()
        await release.wait()
        return arrives == "after-it-answered"

    monkeypatch.setattr(agent_module, "should_respond", decide)
    reset = post(make_update, 9, "/clear")
    await bind_update(ctx, reset)
    await clear_cmd(reset, handler(ctx))
    one = topic_photo(10, 110, "a", "FYI", album="album")
    two = topic_photo(11, 111, "b", "@testbot compare these", album="album")
    await handle_photo(one, handler(ctx))
    flush = asyncio.create_task(held.pop())
    await asyncio.wait_for(deciding.wait(), 5)
    album = turn_for(ctx, 10)
    assert album.stored and not album.committed  # Stored; deciding; nothing sent.
    if arrives != "while-the-album-is-decided":
        release.set()
        await asyncio.wait_for(flush, 10)
        assert album.done and album.committed is (arrives == "after-it-answered")
    late = asyncio.create_task(handle_photo(two, handler(ctx)))
    await until(lambda: turn_for(ctx, 11) is not None or late.done())
    release.set()
    await asyncio.wait_for(asyncio.gather(flush, late), 10)

    assert decisions == [10]  # The album's decision only: the mention is owed an answer.
    if arrives == "after-it-answered":
        assert (one.message.shown(), two.message.shown()) == (["Answer"], [])
    else:
        assert (one.message.shown(), two.message.shown()) == ([], ["Answer"])


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-a-restart"])
@pytest.mark.parametrize("album", ["decided-against", "answered"])
async def test_one_answer_covers_an_album_and_its_late_items(
    boot, make_update, topic_photo, monkeypatch, album, restart
):
    """An album gets one answer, its own or a late item's: after it started, a late item is context, after a restart too (rules 6, 7).

    An album is answered, or decided against. Two late photos of it then
    mention the bot, maybe after a restart. Of an answered album, both are
    context. Of one decided against, nothing answered it, so the first late
    mention is answered; that answer is the album's, and the second is
    context. The straggler window persisted for the album says which.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 6
    reset = post(make_update, 9, "/clear")
    await bind_update(ctx, reset)
    await clear_cmd(reset, handler(ctx))
    decisions = judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    caption = "@testbot look at this" if album == "answered" else "FYI"
    one = topic_photo(10, 110, "one", caption, album="group")
    await handle_photo(one, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert one.message.shown() == (["Answer"] if album == "answered" else [])
    if restart:
        ctx = await boot(*(["Answer"] * 6))
        ctx.settings.agent_tools_enabled = False
        ctx.settings.album_wait = 0
        ctx.settings.debounce_max_restarts = 6
    two = topic_photo(11, 111, "two", "@testbot compare these", album="group")
    three = topic_photo(12, 112, "three", "@testbot another angle", album="group")
    await handle_photo(two, handler(ctx))
    await handle_photo(three, handler(ctx))

    assert two.message.shown() == ([] if album == "answered" else ["Answer"])
    assert three.message.shown() == []
    assert [message_id for message_id, _ in decisions] == ([] if album == "answered" else [10])


async def test_an_albums_answer_is_saved_before_its_first_visible_write(boot, topic_photo, monkeypatch):
    """An album's answered state is saved before its answer's first write: a restart right after it keeps one answer (rule 6).

    An album mentioning the bot is answered; the bot stops right after the
    answer's first message went out, before anything else was saved. After
    the restart the album's straggler window says it was answered, so a late
    photo of it mentioning the bot is context.
    """
    from sector_ai.streaming_handler import LazyReply

    ctx = await boot(*(["Original"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(10, 110, "a", "@testbot look", album="group")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    delivered = asyncio.Event()
    write = LazyReply._write_real

    async def stop_after_the_send(self, *args, **kwargs):
        result = await write(self, *args, **kwargs)
        delivered.set()
        await asyncio.Future()  # The bot stops here.
        return result

    with monkeypatch.context() as patched:
        patched.setattr(LazyReply, "_write_real", stop_after_the_send)
        running = asyncio.create_task(held.pop())
        await asyncio.wait_for(delivered.wait(), 5)
        assert original.message.shown()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    restarted = await boot(*(["Second"] * 6))
    late = topic_photo(11, 111, "b", "@testbot another", album="group")
    await bind_update(restarted, late)
    assert restarted.conversation_data["album_expiries"]["group"]["answered"] is True
    await handle_photo(late, handler(restarted))

    assert late.message.shown() == []


@pytest.mark.parametrize("waits", ["behind-each-other", "behind-a-settings-control"])
async def test_late_album_items_waiting_their_turn_get_one_answer_between_them(
    boot, make_update, topic_photo, monkeypatch, waits
):
    """Late items of an album decided against, each judged as a message, get one answer: the first; then they are context (rules 6, 7).

    Each was judged on arrival, while nothing had answered the album. They
    wait: behind each other (the restart cap keeps them from all combining),
    or behind a settings control sent before the second one. Under the lock,
    where each would answer, it checks again: once one answered the album,
    the others are context.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not original.message.shown()  # Decided against.
    if waits == "behind-each-other":
        late = [topic_photo(index, index + 100, str(index), "@testbot look", album="group") for index in range(11, 16)]
        tasks = []
        async with ctx.conversation_lock:  # A busy topic: all wait.
            for update in late:
                tasks.append(asyncio.create_task(handle_photo(update, handler(ctx))))
                identifier = update.effective_message.message_id
                await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
    else:
        ctx.settings.admin_user_ids = [99]
        late = [topic_photo(11, 111, "b", "@testbot explain", album="group")]
        late.append(topic_photo(13, 113, "c", "@testbot compare", album="group"))
        control = post(make_update, 12, "/system Be brief")
        entered, release = hold_first_answer(monkeypatch)
        tasks = [asyncio.create_task(handle_photo(late[0], handler(ctx)))]
        await asyncio.wait_for(entered.wait(), 5)  # The first late item's answer, preparing.
        tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
        await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
        tasks.append(asyncio.create_task(handle_photo(late[1], handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.deferred)  # Put off for the control.
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        assert control.message.shown() == ["Updated the system prompt."]

    answers = [update.message.shown() for update in late]
    assert [answer for answer in answers if answer] == [["Answer"]]


async def test_an_album_mentioning_the_bot_while_it_collects_takes_over_an_unsent_answer(
    boot, make_update, topic_photo, monkeypatch
):
    """A caption mentioning the bot reaching an album still collecting takes over an earlier answer not sent yet (rules 3, 6).

    A question to the bot is being answered, nothing sent yet, when a member
    sends an album; its second caption mentions the bot. The mention takes
    the question over as it arrives, not only at the album's flush, by which
    time the question's answer would have gone out: one answer covers both.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0.5
    ctx.settings.debounce_max_restarts = 3
    entered, release = hold_first_answer(monkeypatch)
    question = post(make_update, 9, "@testbot first question?", sender=123)
    first = topic_photo(10, 110, "a", "FYI", album="group")
    second = topic_photo(11, 111, "b", "@testbot follow-up", album="group")
    flushes = []
    ctx.application.create_task = lambda coro, **kwargs: flushes.append(asyncio.create_task(coro))
    await bind_update(ctx, question)
    running = asyncio.create_task(handle_message(question, handler(ctx)))
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, preparing.
    await handle_photo(first, handler(ctx))
    await handle_photo(second, handler(ctx))
    album = turn_for(ctx, 10)
    assert album.collecting and [sorted(item.message_ids) for item in album.replaced] == [[9]]
    release.set()
    await asyncio.wait_for(asyncio.gather(running, *flushes), 10)

    assert question.message.shown() == []
    assert first.message.shown() + second.message.shown() == ["Answer"]


async def test_an_answer_marks_answered_only_the_album_it_answers(boot, make_update, topic_photo, monkeypatch):
    """An answer marks answered only an album it holds, not a newer album sharing its group's ID across a /clear (rules 1, 6).

    An album collects; a /clear runs, retiring it; a member's mention takes
    the retired album over. Another photo of the same group starts the album
    sent after the /clear, decided against while the mention's answer is
    held. That answer then goes out: it answers nothing of the new album, so
    a late photo of it mentioning the bot is answered.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 6
    ctx.settings.album_wait = 0.05
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    one = topic_photo(10, 110, "one", "pre-clear", album="G")
    await bind_update(ctx, one)
    await handle_photo(one, handler(ctx))
    retired = turn_for(ctx, 10)
    assert retired.collecting
    reset = post(make_update, 11, "/clear", sender=555)
    await clear_cmd(reset, handler(ctx))
    assert retired.retired_ids
    entered, release = hold_first_answer(monkeypatch)
    mention = post(make_update, 12, "@testbot hello", sender=333)
    answering = asyncio.create_task(handle_message(mention, handler(ctx)))
    await until(lambda: turn_for(ctx, 12) is not None)
    two = topic_photo(13, 113, "two", "FYI", album="G")
    await handle_photo(two, handler(ctx))
    newer = turn_for(ctx, 13)
    assert newer is not retired
    flushes = [asyncio.create_task(coro) for coro in held]
    held.clear()
    await asyncio.wait_for(entered.wait(), 5)
    await until(lambda: ctx.bot_data.get("flushed_album_turns", {}).get((1, "G", 7)) is newer)  # It holds the group.
    release.set()
    await asyncio.wait_for(asyncio.gather(answering, *flushes), 10)
    assert mention.message.shown() == ["Answer"] and not newer.answered
    three = topic_photo(14, 114, "three", "@testbot what is this", album="G")
    await handle_photo(three, handler(ctx))
    await asyncio.wait_for(asyncio.gather(*held), 10)

    assert three.message.shown() == ["Answer"]


@pytest.mark.parametrize("arrives", ["a-clear", "its-senders-follow-up", "a-clear-before-its-error-reply"])
async def test_an_answer_saving_its_albums_answered_state_can_still_be_cancelled(
    boot, make_update, topic_photo, monkeypatch, arrives
):
    """An album's answered state is saved while its answer can still be cancelled; it commits only after (rule 1).

    An album mentioning the bot is answered; right before its first message
    goes out, its straggler window is being saved as answered. A /clear, or
    its sender's follow-up, arrives then: nothing was sent, so the answer is
    cancelled. The /clear drops the window; the follow-up answers the album
    with its own message, and that answer marks the window again. The same
    holds for the error reply of an answer that failed before showing
    anything: it is sent by the turn's handler, outside the cancelled answer,
    and a /clear arriving while the window is saved stops it all the same.
    """
    ctx = await boot(*(["Secret album answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if arrives == "a-clear-before-its-error-reply":

        def broken_typing(message):
            raise RuntimeError("typing failed")  # Before the answer has a reply of its own.

        monkeypatch.setattr(agent_module, "typing", broken_typing)
    picture = topic_photo(10, 110, "a", "@testbot explain secret", album="group")
    await bind_update(ctx, picture)
    await handle_photo(picture, handler(ctx))
    reached, release = asyncio.Event(), asyncio.Event()
    store = ctx.bot_data["chat_store"]
    fence = store._fence

    async def slow_fence(connection):
        await fence(connection)
        window = ctx.conversation_data.get("album_expiries", {}).get("group", {})
        if window.get("answered") and not reached.is_set():
            reached.set()  # The window, saved as answered; nothing sent yet.
            await release.wait()

    monkeypatch.setattr(store, "_fence", slow_fence)
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(reached.wait(), 5)
    album = turn_for(ctx, 10)
    assert not picture.message.shown() and not album.committed
    clears = arrives != "its-senders-follow-up"
    later = post(make_update, 11, "/clear" if clears else "and the second part")
    if clears:
        tasks.append(asyncio.create_task(clear_cmd(later, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    else:
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
        await until(lambda: album.superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert picture.message.shown() == []  # No answer, and no error reply.
    if clears:
        assert later.message.shown() == [CLEARED]
        assert "group" not in ctx.conversation_data.get("album_expiries", {})
    else:
        assert later.message.shown() == ["Secret album answer"]  # One answer, covering the album.
        assert ctx.conversation_data["album_expiries"]["group"]["answered"] is True


@pytest.mark.parametrize("signal", ["its-sender", "an-edit-adding-a-mention"])
async def test_an_album_still_collecting_takes_over_an_unsent_answer(
    boot, make_update, topic_photo, monkeypatch, signal
):
    """An album still collecting takes over an earlier unsent answer for any clear signal, not only a caption's mention (rules 3, 5, 6).

    A question to the bot is being answered, nothing sent yet, when an album
    arrives: from the question's sender (a burst always combines), or from
    someone else, its caption then edited to mention the bot while it still
    collects. The album takes the question over at once: one answer.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    judge(monkeypatch, lambda message_id, history: True)
    entered, release = hold_first_answer(monkeypatch)
    picture = topic_photo(10, 110, "a", "additional detail", album="group")
    sender = picture.message.from_user.id if signal == "its-sender" else 321
    question = post(make_update, 9, "@testbot first?", sender=sender)
    await bind_update(ctx, question)
    running = asyncio.create_task(handle_message(question, handler(ctx)))
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, preparing.
    await handle_photo(picture, handler(ctx))
    edited = None
    if signal == "an-edit-adding-a-mention":
        assert not turn_for(ctx, 10).replaced  # Nothing to combine it yet.
        edited = topic_photo(10, 111, "a", "@testbot additional detail", album="group", edited=True)
        await handle_edited_message(edited, handler(ctx))
    album = turn_for(ctx, 10)
    assert album.collecting and [sorted(item.message_ids) for item in album.replaced] == [[9]]
    release.set()
    await asyncio.wait_for(running, 5)
    await asyncio.wait_for(held.pop(), 5)

    answers = picture.message.shown() + (edited.effective_message.shown() if edited else [])
    assert (question.message.shown(), answers) == ([], ["Answer"])


async def test_a_withdrawn_mention_releases_an_unsaved_message_while_the_album_collects(
    boot, make_update, topic_photo, monkeypatch
):
    """An edit withdrawing an album's mention while it collects releases another person's unsaved message (rules 3, 5).

    Another member's question waits; an album mentioning the bot takes it
    over as it arrives; while it still collects, its caption is edited to drop
    the mention. The question, not saved yet, is released, and answered on
    its own; the album is decided on its own.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 9)
    picture = topic_photo(10, 110, "a", "@testbot my album", album="group")
    question = post(make_update, 9, "other person's question?", sender=321)
    await bind_update(ctx, question)
    async with ctx.conversation_lock:  # A busy topic: the question waits, unsaved.
        running = asyncio.create_task(handle_message(question, handler(ctx)))
        await until(lambda: turn_for(ctx, 9) is not None)
        await handle_photo(picture, handler(ctx))
        waiting = turn_for(ctx, 9)
        assert waiting.superseded and not waiting.stored  # Taken over as the album arrived.
        edit = topic_photo(10, 111, "a", "my album", album="group", edited=True)
        await handle_edited_message(edit, handler(ctx))
        assert not waiting.superseded and not turn_for(ctx, 10).replaced  # Released.
    await asyncio.wait_for(running, 5)
    await asyncio.wait_for(held.pop(), 5)

    assert [message_id for message_id, _ in decisions] == [9, 10]
    assert (question.message.shown(), picture.message.shown(), edit.effective_message.shown()) == (["Answer"], [], [])


async def test_a_mention_reaching_a_collecting_album_already_taken_over_brings_in_what_is_before_it(
    boot, make_update, topic_photo, monkeypatch
):
    """A mention in a later caption of an album its sender's follow-up took over still takes over what is before it (rules 3, 6).

    A question to the bot is being answered, nothing sent yet. A member sends
    an album, then a text that takes the album over (a burst). The album's
    next caption mentions the bot: the batch now holds a mention, which takes
    the question over. One answer, the follow-up's, covers everything.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch)
    question = post(make_update, 9, "@testbot first?", sender=321)
    first = topic_photo(10, 110, "a", "first image", album="group")
    follow = post(make_update, 11, "my followup", sender=first.message.from_user.id)
    second = topic_photo(12, 112, "b", "@testbot see both", album="group")
    await bind_update(ctx, question)
    running = asyncio.create_task(handle_message(question, handler(ctx)))
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, preparing.
    await handle_photo(first, handler(ctx))
    later = asyncio.create_task(handle_message(follow, handler(ctx)))
    album = turn_for(ctx, 10)
    await until(lambda: album.superseded)  # The follow-up took the album over.
    await handle_photo(second, handler(ctx))
    assert [sorted(item.message_ids) for item in album.replaced] == [[9]]
    release.set()
    await asyncio.wait_for(running, 5)
    await asyncio.wait_for(asyncio.gather(held.pop(), later), 10)

    assert (question.message.shown(), first.message.shown(), follow.message.shown()) == ([], [], ["Answer"])


@pytest.mark.parametrize("known", ["by-its-turn", "by-its-window-after-a-restart"])
async def test_an_edit_restart_of_a_late_album_item_keeps_one_answer_for_the_album(
    boot, make_update, topic_photo, monkeypatch, known
):
    """An edit restart of a late album item keeps the album's one answer, which reads the edit (rules 5, 6).

    An album was decided against. A late item mentioning the bot is
    answering, nothing sent yet; a settings control is queued; a second late
    item waits behind it. The first is then edited, before any reply, which
    restarts its answer, now placed after the second. The second, ahead in
    line, yields to the restart: one answer covers both, reading the first as
    edited. So too after a restart, the album known only by its saved window.
    """
    if known == "by-its-turn":
        ctx = await boot(*(["Answer"] * 10))
        ctx.settings.agent_tools_enabled = False
        ctx.settings.album_wait = 0
        judge(monkeypatch, lambda message_id, history: False)
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
        original = topic_photo(10, 110, "a", "FYI", album="group")
        await bind_update(ctx, original)
        await handle_photo(original, handler(ctx))
        await asyncio.wait_for(held.pop(), 10)
        assert not original.message.shown()  # Decided against.
    else:
        ctx, _ = await _declined_album_after_a_restart(boot, topic_photo, monkeypatch, ["Answer"] * 10)
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.admin_user_ids = [99]
    first = topic_photo(11, 111, "b", "@testbot explain", album="group")
    second = topic_photo(13, 113, "c", "@testbot compare", album="group")
    control = post(make_update, 12, "/system Be brief")
    await bind_update(ctx, first)
    if known == "by-its-window-after-a-restart":
        assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False  # As saved.
    entered, release = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_photo(first, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # The first late item's answer, preparing.
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    tasks.append(asyncio.create_task(handle_photo(second, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.deferred)
    edit = topic_photo(11, 140, "b", "@testbot explain please", album="group", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))  # Restarted.
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)
    assert control.message.shown() == ["Updated the system prompt."]

    answers = first.message.shown() + edit.effective_message.shown() + second.message.shown()
    assert answers == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all("explain please" in call for call in calls)  # Never the first as it was before the edit.
    assert "compare" in calls[-1]  # The answer covers the second too.


@pytest.mark.parametrize("at", ["the-tool-starts", "its-answer-is-shown", "the-tool-outlasts-the-deadline"])
async def test_an_albums_answer_by_an_external_tool_is_saved_before_the_tool_starts(boot, topic_photo, monkeypatch, at):
    """An answer that runs an external tool saves its album as answered before the tool starts (rules 1, 6).

    An album mentioning the bot is answered with an MCP tool. One save holds
    the call's record and the album's straggler window, marked answered,
    before the tool runs: a restart while it runs never lets a late item of the
    album run it again. So the window is saved when the tool starts, in every
    case: whether the answer is then shown, or the tool outlasts the agent's
    deadline and a failure notice goes out instead (both find it saved at
    their first write); after a restart a late mention is context.
    """
    import copy

    from langchain_core.messages import AIMessage

    from sector_ai.streaming_handler import LazyReply
    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    # Token-count probes for the image prompt must not use the scripted responses.
    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))
    monkeypatch.setattr(SectorContext, "maybe_compact", AsyncMock())
    runs, saved, seen = [], [], {}

    async def invoke(arguments):
        runs.append(arguments["text"])
        seen.setdefault("the-tool-starts", saved[-1] if saved else None)
        if at == "the-tool-outlasts-the-deadline":
            await asyncio.Future()  # Never returns: the agent's deadline ends the answer.
        return {"status": "success", "result": "note saved"}

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, invoke, 30)

    async def started(model_responses):
        model = ToolModel(responses=model_responses)
        model.received = []
        ctx = await boot(model=model)
        ctx.settings.agent_tools_enabled = True
        ctx.settings.mcp_config = "configured"
        ctx.settings.album_wait = 0
        ctx.settings.debounce_max_restarts = 3
        ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
        return ctx, held

    ctx, held = await started(
        [tool_call("mcp_notes__write", identifier="call-a", text="buy eggs"), AIMessage("Saved.")]
    )
    if at == "the-tool-outlasts-the-deadline":
        ctx.settings.agent_timeout = 1.0
    store = ctx.bot_data["chat_store"]
    save = store._save

    async def recorded(context, *args):
        window = copy.deepcopy(context.conversation_data.get("album_expiries", {}).get("group"))
        result = await save(context, *args)
        saved.append(window)  # Written: what a restart from here would read.
        return result

    monkeypatch.setattr(store, "_save", recorded)
    write = LazyReply._write_real

    async def shown(self, *args, **kwargs):
        seen.setdefault("its-first-write", saved[-1] if saved else None)
        return await write(self, *args, **kwargs)

    monkeypatch.setattr(LazyReply, "_write_real", shown)
    album = topic_photo(10, 110, "a", "@testbot note: buy eggs", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    # Saved as answered once the tool starts, in every case; and so at the
    # answer's (or the failure notice's) first write, which needs no save of its own.
    checkpoints = ["the-tool-starts"] if at == "the-tool-starts" else ["the-tool-starts", "its-first-write"]
    for checkpoint in checkpoints:
        window = seen[checkpoint]
        assert window is not None and window["answered"] is True, checkpoint
    if at == "the-tool-outlasts-the-deadline":
        assert len(album.message.shown()) == 1 and "timed out" in album.message.shown()[0]
    else:
        assert album.message.shown() == ["Saved."]
    restarted, _ = await started([tool_call("mcp_notes__write", identifier="call-b", text="buy eggs")])
    late = topic_photo(11, 111, "b", "@testbot note: buy eggs", album="group")
    await bind_update(restarted, late)
    await handle_photo(late, handler(restarted))

    assert (runs, late.message.shown()) == (["buy eggs"], [])  # Context: the tool never runs again.


@pytest.mark.parametrize(
    "stopped_by", ["the-bot-stopping", "an-edit-withdrawing-its-mention", "an-edit-during-its-failure-notice"]
)
async def test_an_albums_answer_stopped_while_saving_it_saves_that_nothing_answered_it(
    boot, make_update, topic_photo, monkeypatch, stopped_by
):
    """An answer stopped while it saves its album as answered sent nothing, and that is saved too (rules 5, 7).

    An album mentioning the bot is answered. While its straggler window is
    being saved as answered, nothing sent yet, the bot stops (the handler is
    cancelled), or an edit withdraws the mention: the answer is cancelled, or,
    when it had failed and only its failure notice was coming, stopped before
    that. Its mark is taken back and saved: after a restart the album is not
    answered, and a late item mentioning the bot is answered.
    """
    ctx = await boot(*(["old"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 5
    judge(monkeypatch, lambda message_id, history: False)  # The edited album, without its mention, is declined.
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(10, 110, "a", "@testbot first", album="group")
    await bind_update(ctx, first)
    await handle_photo(first, handler(ctx))
    store = ctx.bot_data["chat_store"]
    fence = store._fence
    saving, finish = asyncio.Event(), asyncio.Event()

    async def held_save(connection):
        await fence(connection)
        if ctx.conversation_data.get("album_expiries", {}).get("group", {}).get("answered") and not saving.is_set():
            saving.set()  # The window, being saved as answered; nothing sent.
            await finish.wait()

    def broken_typing(message):
        raise RuntimeError("typing failed")  # The answer fails before it shows anything.

    with monkeypatch.context() as patched:
        patched.setattr(store, "_fence", held_save)
        if stopped_by == "an-edit-during-its-failure-notice":
            patched.setattr(agent_module, "typing", broken_typing)
        answering = asyncio.create_task(held.pop())
        await asyncio.wait_for(saving.wait(), 5)
        album = turn_for(ctx, 10)
        assert not album.committed and not first.message.shown()
        if stopped_by == "the-bot-stopping":
            answering.cancel()
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(answering, 5)
        else:
            edit = topic_photo(10, 140, "a", "first", album="group", edited=True)
            edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
            editing = asyncio.create_task(handle_edited_message(edit, handler(ctx)))
            await until(lambda: album.superseded)
            finish.set()
            await asyncio.wait_for(asyncio.gather(answering, editing), 10)
            assert edit.effective_message.shown() == []
    assert first.message.shown() == []  # No answer, no failure notice.
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False
    restarted = await boot(*(["fresh"] * 6))
    restarted.settings.agent_tools_enabled = False
    late = topic_photo(11, 111, "b", "@testbot what about this one?", album="group")
    await bind_update(restarted, late)
    assert restarted.conversation_data["album_expiries"]["group"]["answered"] is False  # As saved.
    await handle_photo(late, handler(restarted))

    assert late.message.shown() == ["fresh"]


@pytest.mark.parametrize("then", ["the-bot-stops-again", "that-save-fails"])
async def test_a_taken_back_album_answer_is_saved_whatever_happens_to_that_save(
    boot, topic_photo, monkeypatch, caplog, then
):
    """Taking back a stopped answer's album mark never swallows the stop, and a failed save of it is only logged (rule 5).

    The bot stops while an album's answer saves the album as answered; its
    mark is taken back and saved. If the bot stops again during that save,
    the save still lands (it is shielded) and the stop goes on. If the save
    fails, that is logged, and the answer still stops, having sent nothing.
    """
    import sector_ai.debounce as debounce

    ctx = await boot(*(["old"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(10, 110, "a", "@testbot first", album="group")
    await bind_update(ctx, first)
    await handle_photo(first, handler(ctx))
    store = ctx.bot_data["chat_store"]
    fence, save = store._fence, store._save
    saving, finish = asyncio.Event(), asyncio.Event()
    taking_back, finish_taking_back, taken_back = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def held_save(connection):
        await fence(connection)
        answered = ctx.conversation_data.get("album_expiries", {}).get("group", {}).get("answered")
        if answered and not saving.is_set():
            saving.set()  # The window, being saved as answered; nothing sent.
            await finish.wait()
        elif answered is False and saving.is_set() and not taking_back.is_set():
            taking_back.set()  # The mark, being saved as taken back.
            await finish_taking_back.wait()

    async def recorded(context, *args):
        result = await save(context, *args)
        if taking_back.is_set():
            taken_back.set()
        return result

    monkeypatch.setattr(store, "_fence", held_save)
    monkeypatch.setattr(store, "_save", recorded)
    if then == "that-save-fails":
        persist = debounce._persist
        calls = []

        async def failing(context):
            calls.append(context)
            if len(calls) == 2:  # The save of the taken-back mark.
                raise RuntimeError("database unreachable")
            return await persist(context)

        monkeypatch.setattr(debounce, "_persist", failing)
    answering = asyncio.create_task(held.pop())
    await asyncio.wait_for(saving.wait(), 5)
    answering.cancel()  # The bot stops.
    finish.set()
    if then == "the-bot-stops-again":
        await asyncio.wait_for(taking_back.wait(), 5)
        answering.cancel()  # And again, during that save.
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(answering, 5)
    assert first.message.shown() == []
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False
    if then == "that-save-fails":
        assert "Could not save that an album was not answered after all" in caplog.text
        return
    finish_taking_back.set()
    await asyncio.wait_for(taken_back.wait(), 5)  # The shielded save landed anyway.
    restarted = await boot()
    late = topic_photo(11, 111, "b", "@testbot what about this one?", album="group")
    await bind_update(restarted, late)

    assert restarted.conversation_data["album_expiries"]["group"]["answered"] is False


async def _declined_album_after_a_restart(boot, topic_photo, monkeypatch, replies):
    """A topic whose album (group "group", message 10) was decided against, as a restarted bot sees it."""
    ctx = await boot(*(["old"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    restarted = await boot(*replies)
    restarted.settings.agent_tools_enabled = False
    restarted.settings.album_wait = 0
    restarted.settings.debounce_max_restarts = 5
    held = []
    restarted.application.create_task = lambda coro, **kwargs: held.append(coro)
    return restarted, held


@pytest.mark.parametrize("then", ["nothing", "an-edit-withdraws-the-first-mention"])
async def test_a_late_mention_arriving_while_another_saves_the_albums_answer_is_judged_as_usual(
    boot, make_update, topic_photo, monkeypatch, then
):
    """An album counts as answered only once an answer covering it has committed (rules 3, 6, 7).

    After a restart a declined album is known only by its saved window. A late
    item mentioning the bot is answered; while its answer saves the window as
    answered, before it commits or sends anything, a second late item
    mentioning the bot arrives. It is not context: its mention takes the
    unsent answer over, and one answer covers both, the second's. So when an
    edit then withdraws the first item's mention, the second's is still
    answered.
    """
    ctx, _ = await _declined_album_after_a_restart(boot, topic_photo, monkeypatch, ["Answer"] * 6)
    first = topic_photo(11, 111, "b", "@testbot first question", album="group")
    second = topic_photo(12, 112, "c", "@testbot answer this one too", album="group")
    await bind_update(ctx, first)
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False
    store = ctx.bot_data["chat_store"]
    fence = store._fence
    saving, finish = asyncio.Event(), asyncio.Event()

    async def held_save(connection):
        await fence(connection)
        if ctx.conversation_data["album_expiries"]["group"]["answered"] and not saving.is_set():
            saving.set()  # The first's answer, saving the window as answered; nothing sent.
            await finish.wait()

    monkeypatch.setattr(store, "_fence", held_save)
    tasks = [asyncio.create_task(handle_photo(first, handler(ctx)))]
    await asyncio.wait_for(saving.wait(), 5)
    answering = turn_for(ctx, 11)
    assert not answering.committed and not first.message.shown()
    tasks.append(asyncio.create_task(handle_photo(second, handler(ctx))))
    await until(lambda: answering.superseded)  # The second's mention took the unsent answer over.
    assert turn_for(ctx, 12).engaged is not False  # Not context.
    edit = None
    if then == "an-edit-withdraws-the-first-mention":
        edit = topic_photo(11, 140, "b", "first question", album="group", edited=True)
        edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
        await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))  # Restarted.
    finish.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert first.message.shown() + (edit.effective_message.shown() if edit else []) == []
    assert second.message.shown() == ["Answer"]


@pytest.mark.parametrize("admitted", ["two-late-mentions", "a-late-item-as-context"])
async def test_late_album_items_keep_the_window_they_were_admitted_with(
    boot, make_update, topic_photo, monkeypatch, admitted
):
    """A late album item decides by the straggler window it was admitted with, whatever a prune does later (rule 6).

    After a restart an album is known only by its saved window. Late items of
    it are admitted inside the window; before they answer, the window expires
    and an unrelated album's arrival prunes it. Of a declined album, two late
    mentions still get one answer: the first's answer is the album's, and the
    second is context. Of an answered album, an item admitted as context stays
    context.
    """
    from sector_ai import images

    if admitted == "two-late-mentions":
        ctx, held = await _declined_album_after_a_restart(boot, topic_photo, monkeypatch, ["Answer"] * 6)
    else:
        ctx = await boot(*(["Original"] * 6))
        ctx.settings.agent_tools_enabled = False
        ctx.settings.album_wait = 0
        judge(monkeypatch, lambda message_id, history: False)
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
        album = topic_photo(10, 110, "a", "@testbot original question", album="group")
        await bind_update(ctx, album)
        await handle_photo(album, handler(ctx))
        await asyncio.wait_for(held.pop(), 10)
        assert album.message.shown() == ["Original"]
        ctx = await boot(*(["Duplicate"] * 6))
        ctx.settings.agent_tools_enabled = False
        ctx.settings.album_wait = 0
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    ctx.settings.debounce_max_restarts = 0  # Each late item answers, or not, on its own.
    first = topic_photo(11, 111, "b", "@testbot compare", album="group")
    second = topic_photo(12, 112, "c", "@testbot explain", album="group")
    await bind_update(ctx, first)
    window = ctx.conversation_data["album_expiries"]["group"]
    assert window["answered"] is (admitted == "a-late-item-as-context")
    monkeypatch.setattr(images, "time", lambda: window["until"] - 0.01)  # Inside the window.
    unrelated = topic_photo(13, 113, "d", "FYI", album="unrelated")
    if admitted == "two-late-mentions":
        entered, finish = hold_first_answer(monkeypatch)
        tasks = [asyncio.create_task(handle_photo(first, handler(ctx)))]
        await asyncio.wait_for(entered.wait(), 5)  # The first's answer, preparing.
        tasks.append(asyncio.create_task(handle_photo(second, handler(ctx))))
        await until(lambda: turn_for(ctx, 12) is not None)
        assert turn_for(ctx, 11).late_album_item and turn_for(ctx, 12).late_album_item
        monkeypatch.setattr(images, "time", lambda: window["until"] + 0.01)  # The window expires...
        await handle_photo(unrelated, handler(ctx))  # ...and this arrival prunes it.
        assert "group" not in ctx.conversation_data["album_expiries"]
        finish.set()
    else:
        async with ctx.conversation_lock:  # A busy topic: the late item waits.
            tasks = [asyncio.create_task(handle_photo(first, handler(ctx)))]
            await until(lambda: turn_for(ctx, 11) is not None)
            assert turn_for(ctx, 11).engaged is False  # Context.
            monkeypatch.setattr(images, "time", lambda: window["until"] + 0.01)
            await handle_photo(unrelated, handler(ctx))
            assert "group" not in ctx.conversation_data["album_expiries"]
    tasks.append(asyncio.create_task(held.pop()))  # The unrelated album's flush.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if admitted == "two-late-mentions":
        assert (first.message.shown(), second.message.shown()) == (["Answer"], [])
    else:
        assert first.message.shown() == []


@pytest.mark.parametrize("the_album", ["mentions-the-bot", "is-being-judged"])
async def test_an_edit_restart_of_an_albums_answer_is_still_that_albums_one_answer(
    boot, make_update, topic_photo, monkeypatch, the_album
):
    """An edit restart of an album's own answer is still that album's answer: the album gets one, as edited (rules 5, 6).

    An album is being answered (its caption mentions the bot), or judged,
    when a settings control arrives, then a late item of the album mentioning
    the bot: judged as a message of its own, it waits behind the control.
    Then the album's caption is edited, before any reply, which restarts the
    album's unsent answer in the edit's place, behind the late item. The late
    item, ahead in line, yields to the restart: one answer covers the album
    and the late item, owed to the late item's mention however the album is
    judged, and it reads the caption as edited.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.admin_user_ids = [99]
    caption = "@testbot original" if the_album == "mentions-the-bot" else "original"
    if the_album == "mentions-the-bot":
        judge(monkeypatch, lambda message_id, history: False)
        entered, release = hold_first_answer(monkeypatch)
    else:
        entered, release = asyncio.Event(), asyncio.Event()

        async def should_respond(update, context):
            if update.effective_message.message_id == 10 and not entered.is_set():
                entered.set()
                await asyncio.Event().wait()  # Judging, until the edit cancels it.
            return False  # Declined: only a mention gets an answer.

        monkeypatch.setattr(agent_module, "should_respond", should_respond)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(10, 110, "a", caption, album="group")
    late = topic_photo(12, 112, "b", "@testbot another angle", album="group")
    control = post(make_update, 11, "/system Be brief")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # The album's answer, unsent.
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.deferred)  # Behind the control.
    edit = topic_photo(10, 114, "a", f"{caption}, corrected", album="group", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))  # Restarted.
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert original.message.shown() + late.message.shown() + edit.effective_message.shown() == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all("original, corrected" in call for call in calls)  # Never the caption before the edit.
    assert "another angle" in calls[-1]  # The answer covers the late item too.


@pytest.mark.parametrize("then", ["its-next-mention", "a-restart-and-its-next-mention"])
async def test_an_album_item_never_saved_leaves_its_album_unanswered(boot, make_update, topic_photo, monkeypatch, then):
    """An answer marks an album answered only through an item of it that was saved (rules 5, 7).

    An album is decided against. A late item of it, judged as a message of its
    own, is taken over by another member's unrelated mention while it is being
    stored, and then fails to store (not its attachment, which would be saved
    with a failure marker: saving it fails). The mention's answer covers
    nothing of the album: in memory and in its saved straggler window it is
    not answered, so its next mention is answered, after a restart too.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    loading, release = failing_save(monkeypatch, 11, hold=True)
    late = topic_photo(11, 111, "b", "FYI", album="group")
    unrelated = post(make_update, 12, "@testbot unrelated question", sender=321)
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(loading.wait(), 5)  # The late item, being stored.
    late_turn = turn_for(ctx, 11)
    tasks.append(asyncio.create_task(handle_message(unrelated, handler(ctx))))
    await until(lambda: late_turn.superseded)  # Taken over.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert 11 not in message_ids(ctx.chat_message_history) and late_turn.saved_epoch is None  # Never saved.
    assert unrelated.message.shown() == ["Answer"]
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False
    if then == "a-restart-and-its-next-mention":
        ctx = await boot(*(["Answer"] * 10))
        ctx.settings.agent_tools_enabled = False
    mention = topic_photo(13, 113, "c", "@testbot what is in the photo?", album="group")
    await bind_update(ctx, mention)
    await handle_photo(mention, handler(ctx))

    assert mention.message.shown() == ["Answer"]


async def test_a_context_only_album_item_is_never_taken_over_nor_costs_a_restart(
    boot, make_update, topic_photo, monkeypatch
):
    """A late item of an answered album, context only, is no takeover target and costs no restart (rules 3, 6).

    With one restart allowed, a late item of an answered album (context), a
    new question and its sender's follow-up arrive while the topic is busy.
    The question takes nothing over: the late item is owed no answer and is
    stored as context anyway. So the follow-up still combines with the
    question, and the two get one answer.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 1
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "@testbot original question", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert album.message.shown() == ["Answer"]
    late = topic_photo(11, 111, "b", "another angle", album="group")
    question = post(make_update, 12, "@testbot new question?", sender=555)
    follow_up = post(make_update, 13, "@testbot follow up", sender=555)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: they all wait.
        for handle, update in ((handle_photo, late), (handle_message, question), (handle_message, follow_up)):
            tasks.append(asyncio.create_task(handle(update, handler(ctx))))
            await until(lambda: turn_for(ctx, update.message.message_id) is not None)
        assert turn_for(ctx, 11).engaged is False  # Context.
        assert not turn_for(ctx, 11).superseded and turn_for(ctx, 12).superseded
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (late.message.shown(), question.message.shown(), follow_up.message.shown()) == ([], [], ["Answer"])
    assert message_ids(ctx.chat_message_history) == [10, 11, 12, 13]


@pytest.mark.parametrize("kind", ["video", "video-then-a-caption-edit", "document", "audio", "gif-file"])
async def test_a_late_album_item_is_stored_with_its_marker_whatever_its_kind(
    boot, make_update, make_document, make_voice, topic_photo, monkeypatch, kind
):
    """A captionless late item of an album is stored as it would be in its album: with its marker (rule 6).

    An album is decided against; a captionless late item of it arrives, judged
    as a message of its own: a video, a file, an audio file or a GIF sent as a
    file. Each is stored with what marks it, a video its non-image slot (the
    only thing it has), the others their records. A caption the video gets
    later keeps its slot.
    """
    from sector_ai.images import handle_video

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    def video_item(update):
        update.message.video = SimpleNamespace(file_id="clip", file_unique_id="clip", width=32, height=32, duration=4)
        return update

    if kind.startswith("video"):
        item, handle, expected = video_item(post(make_update, 11, None)), handle_video, ("images", [None])
    elif kind == "document":
        document = make_document(file_unique_id="notes", file_name="notes.txt")
        item, handle, expected = (
            post(make_update, 11, None, document=document),
            handle_document,
            ("documents", ["notes"]),
        )
    elif kind == "audio":
        song = make_voice(kind="audio", file_unique_id="song", mime_type="audio/mpeg", file_name="song.mp3")
        item, handle, expected = post(make_update, 11, None, audio=song), handle_audio, ("audio", ["song"])
    else:
        gif = make_document(file_unique_id="moving", file_name="x.gif", mime_type="image/gif")
        item, handle, expected = post(make_update, 11, None, document=gif), handle_document, ("images", ["moving"])
    item.message.media_group_id = "group"
    await handle(item, handler(ctx))
    if kind == "video-then-a-caption-edit":
        edit = video_item(post(make_update, 11, None, caption="what happens in it"))
        edit.update_id = 130
        edit.edited_message, edit.message = edit.message, None
        edit.edited_message.media_group_id = "group"
        edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        await handle_edited_message(edit, handler(ctx))

    assert message_ids(ctx.chat_message_history) == [10, 11]
    entry = next(
        entry
        for entry in ctx.chat_message_history
        if entry.name != "telegram_event" and entry.additional_kwargs.get("telegram", {}).get("message_id") == 11
    )
    key, ids = expected
    assert [record.get("id") for record in entry.additional_kwargs.get(key) or []] == ids
    if kind.startswith("video"):
        assert entry.additional_kwargs["images"] == [{"type": "non_image"}]
        # As a decision on it reads it: with its slot, not as an empty message.
        assert ctx.make_user_message(item.message).additional_kwargs["images"] == [{"type": "non_image"}]
    if kind == "video-then-a-caption-edit":
        assert entry.content.endswith("what happens in it")
        (event,) = [entry for entry in ctx.chat_message_history if entry.name == "telegram_event"]
        assert "photo_replaced" not in event.content  # A caption edit replaced nothing.
    assert item.message.shown() == []


@pytest.mark.parametrize("stopped_by", ["an-edit-withdrawing-its-mention", "a-clear", "the-bot-stopping"])
async def test_an_external_tools_answer_stopped_during_its_one_save_never_starts_it(
    boot, make_update, topic_photo, monkeypatch, stopped_by
):
    """An answer stopped while it saves an external tool's call record and its album never starts the tool (rules 1, 5, 7).

    An album mentioning the bot is answered with an MCP tool. During the one
    save that holds the call's record and the album's window marked answered,
    an edit withdraws the mention, a /clear arrives, or the bot stops. The
    tool never starts and nothing is sent. The album's mark is taken back and
    that is saved (a /clear drops the window instead), so after a restart a
    late mention of the album is judged as usual.
    """
    import copy

    from langchain_core.messages import AIMessage

    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))
    monkeypatch.setattr(SectorContext, "maybe_compact", AsyncMock())
    runs = []

    async def invoke(arguments):
        runs.append(arguments["text"])
        return {"status": "success", "result": "note saved"}

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, invoke, 30)

    async def started(responses):
        model = ToolModel(responses=responses)
        model.received = []
        ctx = await boot(model=model)
        ctx.settings.agent_tools_enabled = True
        ctx.settings.mcp_config = "configured"
        ctx.settings.album_wait = 0
        ctx.settings.debounce_max_restarts = 3
        ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
        return ctx, held

    ctx, held = await started(
        [tool_call("mcp_notes__write", identifier="call-a", text="buy eggs"), AIMessage("Saved.")] * 3
    )
    judge(monkeypatch, lambda message_id, history: False)
    album = topic_photo(10, 110, "a", "@testbot note: buy eggs", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    store = ctx.bot_data["chat_store"]
    fence = store._fence
    saving, finish = asyncio.Event(), asyncio.Event()

    async def held_save(connection):
        await fence(connection)
        window = copy.deepcopy(ctx.conversation_data.get("album_expiries", {}).get("group"))
        if (
            isinstance(window, dict)
            and window.get("answered")
            and ctx.conversation_data.get("active_tool_call_id") == "call-a"
            and not saving.is_set()
        ):
            saving.set()  # The one save: the call's record and the window marked answered.
            await finish.wait()

    monkeypatch.setattr(store, "_fence", held_save)
    answering = asyncio.create_task(held.pop())
    await asyncio.wait_for(saving.wait(), 5)
    turn = turn_for(ctx, 10)
    assert not turn.committed and runs == []
    if stopped_by == "an-edit-withdrawing-its-mention":
        edit = topic_photo(10, 140, "a", "note: buy eggs", album="group", edited=True)
        edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        editing = asyncio.create_task(handle_edited_message(edit, handler(ctx)))
        await until(lambda: turn.superseded)
        finish.set()
        await asyncio.wait_for(asyncio.gather(answering, editing), 10)
    elif stopped_by == "a-clear":
        clearing = asyncio.create_task(clear_cmd(post(make_update, 20, "/clear"), handler(ctx)))
        await until(lambda: turn.superseded)
        finish.set()
        await asyncio.wait_for(asyncio.gather(answering, clearing, return_exceptions=True), 10)
    else:
        answering.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(answering, 5)

    assert runs == []  # The tool never started.
    assert album.message.shown() == []
    if stopped_by != "a-clear":
        assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False
    restarted = await boot(*(["fresh"] * 3))
    restarted.settings.agent_tools_enabled = False
    restarted.settings.album_wait = 0
    flushes = []
    restarted.application.create_task = lambda coro, **kwargs: flushes.append(coro)
    late = topic_photo(11, 111, "b", "@testbot what about this one?", album="group")
    await bind_update(restarted, late)
    if stopped_by == "a-clear":
        assert "group" not in restarted.conversation_data.get("album_expiries", {})  # Forgotten: an album of its own.
    else:
        assert restarted.conversation_data["album_expiries"]["group"]["answered"] is False
    await handle_photo(late, handler(restarted))
    for flush in flushes:
        await asyncio.wait_for(flush, 10)

    assert late.message.shown() == ["fresh"]


def failing_ingestion(monkeypatch, message_id, *, hold=False):
    """Loading ``message_id``'s attachment raises; with ``hold``, only once ``release`` is set. Returns (loading, release).

    The message is saved all the same, with a failure marker in place of its
    attachment (``agent._failed_turn_media``).
    """
    load = agent_module._load_turn_media
    loading, release = asyncio.Event(), asyncio.Event()

    async def failing(settings, edits, media, **kwargs):
        if media and media[0].message_id == message_id:
            loading.set()
            if hold:
                await release.wait()
            raise RuntimeError("cannot ingest this attachment")
        return await load(settings, edits, media, **kwargs)

    monkeypatch.setattr(agent_module, "_load_turn_media", failing)
    return loading, release


def failing_save(monkeypatch, message_id, *, hold=False, also=()):
    """``message_id``'s turn fails before it saves its message, for a reason other than its attachment: saving it raises.

    Its attachment loads; with ``hold``, only once ``release`` is set.
    ``also``: more messages whose saving raises. Such a message never saves,
    and counts for nothing. Returns (loading, release).
    """
    load = agent_module._load_turn_media
    save = SectorContext.save_user_message
    loading, release = asyncio.Event(), asyncio.Event()

    async def held(settings, edits, media, **kwargs):
        if media and media[0].message_id == message_id:
            loading.set()
            if hold:
                await release.wait()
        return await load(settings, edits, media, **kwargs)

    def failing(self, message, **kwargs):
        if getattr(message, "message_id", None) in (message_id, *also):
            raise RuntimeError("cannot save this message")
        return save(self, message, **kwargs)

    monkeypatch.setattr(agent_module, "_load_turn_media", held)
    monkeypatch.setattr(SectorContext, "save_user_message", failing)
    return loading, release


#: How a failed attachment's marker names it (``media.load_failure``): the error is logged under the reference.
FAILED_TO_LOAD = "could not be loaded (unexpected error, reference "


@pytest.mark.parametrize("fails", ["its-attachment", "its-attachment-then-a-clear", "saving-it"])
async def test_a_message_whose_attachment_fails_is_saved_and_answers_what_it_took_over(
    boot, make_update, topic_photo, monkeypatch, caplog, fails
):
    """A message whose attachment fails to load is saved with a failure marker and answered like any message (rules 3, 5, 7).

    A question to the bot is being answered, and another member's question
    waits, when a photo mentioning the bot arrives: it takes both over, then
    its download fails. The photo is saved, its caption kept and a failure
    marker in place of the picture, logged under an error reference; its
    answer covers both questions and the failed photo, which the model sees:
    one reply, no error reply. A /clear arriving during the failing download
    forgets it all (rule 1): no reply but the /clear's. Any other failure
    before the message is saved (here, saving it) is unchanged: it is
    reported as an error, and what the message took over stays cancelled.
    """
    from sector_ai.__main__ import error_handler

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    judge(monkeypatch, lambda message_id, history: False)
    first = post(make_update, 10, "@testbot explain", sender=555)
    second = post(make_update, 11, "question two", sender=556)
    broken = topic_photo(12, 112, "bad", "@testbot look")
    order = []
    for message, name in ((first.message, "first"), (second.message, "second"), (broken.message, "photo")):
        observed(order, message, name)
    await bind_update(ctx, first)
    entered, finish = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, unsent.
    tasks.append(asyncio.create_task(handle_message(second, handler(ctx))))
    await until(lambda: turn_for(ctx, 11) is not None)  # Waiting behind it.
    if fails == "saving-it":
        loading, failing = failing_save(monkeypatch, 12, hold=True)
    else:
        loading, failing = failing_ingestion(monkeypatch, 12, hold=True)

    async def dispatched():  # As the application runs a handler: an error it raises is replied to.
        try:
            await handle_photo(broken, handler(ctx))
        except RuntimeError as error:
            context = handler(ctx)
            context.error = error
            await error_handler(broken, context)

    tasks.append(asyncio.create_task(dispatched()))
    await until(lambda: turn_for(ctx, 10).superseded and turn_for(ctx, 11).superseded)  # Both taken over.
    finish.set()
    await asyncio.wait_for(loading.wait(), 5)  # The photo, downloading.
    if fails == "its-attachment-then-a-clear":
        reset = post(make_update, 13, "/clear")
        observed(order, reset.message, "clear")
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: turn_for(ctx, 12).superseded)  # The /clear cancelled its answer.
    since = len(ctx.bot_llm.received)
    failing.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert ctx.conversation_data.get("turns", []) == []  # Nothing left waiting.
    if fails == "its-attachment-then-a-clear":
        assert order == ["clear"] and message_ids(ctx.chat_message_history) == []  # Forgotten, every one.
        return
    if fails == "saving-it":
        assert order == ["photo"] and broken.message.shown()[0].startswith("Something went wrong")  # The error.
        assert message_ids(ctx.chat_message_history) == [10, 11]  # The questions stay cancelled.
        return
    assert order == ["photo"] and broken.message.shown() == ["Answer"]  # One reply, no error.
    assert message_ids(ctx.chat_message_history) == [10, 11, 12]  # The photo saved, its caption kept.
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("explain", "question two", "look", FAILED_TO_LOAD))
    assert "Error reference" in caplog.text and "cannot ingest this attachment" in caplog.text


async def test_a_failed_photo_mentioning_the_bot_combines_by_its_mention(boot, make_update, topic_photo, monkeypatch):
    """A failed photo is a saved message: its mention combines what is before it, and its sender's next message combines with it (rule 3).

    A member's question is being answered when another member's photo
    mentioning the bot takes it over; the photo's sender then sends "FYI",
    which takes the photo over (the same person), and the photo's download
    fails. One answer covers the question, the photo (its caption, and its
    marker) and the FYI, owed to the photo's mention: nothing is judged.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    decisions = judge(monkeypatch, lambda message_id, history: False)
    question = post(make_update, 10, "@testbot a question", sender=555)
    await bind_update(ctx, question)
    entered, finish = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, unsent.
    broken = topic_photo(11, 111, "bad", "@testbot look")
    loading, failing = failing_ingestion(monkeypatch, 11, hold=True)
    tasks.append(asyncio.create_task(handle_photo(broken, handler(ctx))))
    await asyncio.wait_for(loading.wait(), 5)  # The photo, downloading.
    fyi = post(make_update, 12, "FYI", sender=broken.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(fyi, handler(ctx))))
    await until(lambda: turn_for(ctx, 11).superseded)  # The FYI took the photo over.
    finish.set()
    since = len(ctx.bot_llm.received)
    failing.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (question.message.shown(), broken.message.shown(), fyi.message.shown()) == ([], [], ["Answer"])
    assert decisions == []  # Owed to the photo's mention.
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("a question", "look", FAILED_TO_LOAD, "FYI"))


@pytest.mark.parametrize("download", ["fails", "loads"])
@pytest.mark.parametrize("then", ["a-correction-while-it-downloads", "an-edit-of-it-once-stored"])
async def test_a_failed_attachment_counts_like_a_loaded_one(
    boot, make_update, topic_photo, monkeypatch, download, then
):
    """A photo whose download failed is a saved message: the restart cap and an edit of it treat it as one that loaded (rules 3, 5).

    A question takes over another member's photo while it downloads; the
    download fails, or loads, with the same outcome. With one restart
    allowed, the questioner's correction, sent while the photo downloads,
    cannot take the question over (the photo's takeover spent the restart):
    two answers. With two allowed, an edit of the photo restarts the
    question's answer, which reads the edit, and the questioner's follow-up
    cannot take that over: two answers.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1 if then == "a-correction-while-it-downloads" else 2
    judge(monkeypatch, lambda message_id, history: False)
    photo = topic_photo(10, 110, "bad", "background photo")
    await bind_update(ctx, photo)
    if download == "fails":
        downloading, finish = failing_ingestion(monkeypatch, 10, hold=True)
    else:
        downloading, finish = _hold_the_nth_store(monkeypatch, 1)
    tasks = [asyncio.create_task(handle_photo(photo, handler(ctx)))]
    await asyncio.wait_for(downloading.wait(), 5)  # The photo, downloading.
    question = post(make_update, 11, "@testbot a question", sender=555)
    tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # The question took the photo over.
    later = post(make_update, 12, "@testbot one more detail", sender=555)
    if then == "a-correction-while-it-downloads":
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
        await until(lambda: turn_for(ctx, 12) is not None)
        assert not turn_for(ctx, 11).superseded  # Past the cap: not combined.
        finish.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)

        assert (photo.message.shown(), question.message.shown(), later.message.shown()) == ([], ["Answer"], ["Answer"])
        return
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    finish.set()
    await asyncio.wait_for(entered.wait(), 5)  # The question's answer, unsent; the photo saved.
    assert 10 in message_ids(ctx.chat_message_history)
    edit = topic_photo(10, 140, "bad", "background photo, corrected", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # The question's answer, restarted.
    tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
    await until(lambda: turn_for(ctx, 12) is not None)
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() + edit.effective_message.shown() == ["Answer"]
    assert later.message.shown() == ["Answer"]  # Past the cap: its own answer.
    calls = model_inputs(ctx, since)
    assert calls and "background photo, corrected" in calls[0]


async def test_an_edit_restart_answers_what_a_failing_photo_took_over(
    boot, make_update, topic_photo, monkeypatch, caplog
):
    """An edit restarting a failing photo's answer answers its batch, the failed photo as a marker, with no error reply (rules 5, 7).

    A question to the bot is being answered when a photo mentioning the bot
    takes it over; while the photo downloads, the question is edited, which
    restarts the photo's unsent answer. The download fails: the photo is
    saved with its failure marker, and the restart answers the question, as
    edited, and the photo, once.
    """
    from sector_ai.__main__ import error_handler

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    judge(monkeypatch, lambda message_id, history: False)
    question = post(make_update, 10, "@testbot explain", sender=555)
    await bind_update(ctx, question)
    entered, finish = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, unsent.
    broken = topic_photo(12, 112, "bad", "@testbot inspect this photo")
    loading, failing = failing_ingestion(monkeypatch, 12, hold=True)

    async def dispatched():  # As the application runs a handler: an error it raises is replied to.
        try:
            await handle_photo(broken, handler(ctx))
        except RuntimeError as error:
            context = handler(ctx)
            context.error = error
            await error_handler(broken, context)

    tasks.append(asyncio.create_task(dispatched()))
    await asyncio.wait_for(loading.wait(), 5)  # The photo, downloading; it took the question over.
    edit = edit_of(make_update, 10, 115, "@testbot explain in French")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # The photo's unsent answer, restarted.
    finish.set()
    since = len(ctx.bot_llm.received)
    failing.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    shown = (broken.message.shown(), question.message.shown(), edit.effective_message.shown())
    assert shown == (["Answer"], [], [])  # One answer; no error reply.
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("explain in French", "inspect this photo", FAILED_TO_LOAD))
    assert "Error reference" in caplog.text


@pytest.mark.parametrize("failed", ["an-item-of-the-album", "the-whole-album", "a-late-item"])
async def test_a_failed_album_item_is_a_marker_in_its_place(
    boot, make_update, make_document, make_photo, topic_photo, monkeypatch, failed
):
    """An album item whose attachment fails is a marker in the album's entry, in its slot; the album gets one answer (rule 6).

    An album of a photo and a file mentioning the bot: reading the file
    fails, so the entry keeps the photo, and the file as a failure marker in
    its place; one answer. Loading an album of a photo and a video fails
    whole: the photo is a marker in its slot, and the video keeps its own;
    one answer. Or an album was decided against and a late item of it
    mentioning the bot fails to download: it is saved as a marker and judged
    like any late item, answered once.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if failed == "the-whole-album":
        from sector_ai.images import handle_video

        failing_ingestion(monkeypatch, 10)
        photo = post(make_update, 10, None, photos=[make_photo(file_unique_id="picture", data=b"p")])
        video = post(make_update, 11, None, caption="@testbot what happens in the video?")
        video.message.video = SimpleNamespace(file_id="clip", file_unique_id="clip", width=32, height=32, duration=4)
        for update in (photo, video):
            update.message.media_group_id = "clip"
        await bind_update(ctx, photo)
        await handle_photo(photo, handler(ctx))
        await handle_video(video, handler(ctx))
        since = len(ctx.bot_llm.received)
        await asyncio.wait_for(held.pop(), 10)

        (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
        assert entry.additional_kwargs["album_message_ids"] == [10, 11]
        first, second = entry.additional_kwargs["images"]
        assert first["status"] == "failed" and second == {"type": "non_image"}  # Each in its slot.
        assert photo.message.shown() + video.message.shown() == ["Answer"]
        calls = model_inputs(ctx, since)
        assert calls and all(text in calls[-1] for text in ("what happens in the video?", FAILED_TO_LOAD))
        return
    if failed == "an-item-of-the-album":

        async def unreadable(messages, settings):
            raise RuntimeError("cannot read this file")

        monkeypatch.setattr(media_module, "load_documents", unreadable)
        photo = topic_photo(10, 110, "a", "@testbot compare", album="group")
        document = post(
            make_update,
            11,
            None,
            caption="these",
            document=make_document(file_unique_id="notes", file_name="notes.txt"),
        )
        document.message.media_group_id = "group"
        await bind_update(ctx, photo)
        await handle_photo(photo, handler(ctx))
        await handle_document(document, handler(ctx))
        since = len(ctx.bot_llm.received)
        await asyncio.wait_for(held.pop(), 10)

        (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
        assert entry.additional_kwargs["album_message_ids"] == [10, 11]
        assert entry.additional_kwargs["images"][0].get("data")  # The photo loaded.
        assert entry.additional_kwargs["documents"][0]["status"] == "failed"  # The file, a marker in its place.
        assert photo.message.shown() + document.message.shown() == ["Answer"]
        calls = model_inputs(ctx, since)
        assert calls and "[document: notes.txt: could not be read (unexpected error, reference " in calls[-1]
        return
    album = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    failing_ingestion(monkeypatch, 11)
    late = topic_photo(11, 111, "b", "@testbot what about this one?", album="group")
    since = len(ctx.bot_llm.received)
    await handle_photo(late, handler(ctx))

    assert message_ids(ctx.chat_message_history) == [10, 11]
    assert late.message.shown() == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("what about this one?", FAILED_TO_LOAD))
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is True  # Its answer is the album's.


@pytest.mark.parametrize("kind", ["photo", "gif", "document", "audio"])
async def test_each_kind_of_failed_attachment_has_its_own_marker(
    boot, make_update, make_animation, make_document, make_voice, topic_photo, monkeypatch, kind
):
    """Each kind of attachment that fails to load is named by its own marker, its caption kept, and answered (rule 5).

    A message mentioning the bot carries a photo, a GIF, a file or an audio
    file, and loading it raises. The model reads the kind's failure marker
    with the caption; no error reply.
    """
    from sector_ai.gifs import handle_animation

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    caption = "@testbot what is this?"
    if kind == "photo":
        update, handle, marker = topic_photo(10, 110, "a", caption), handle_photo, "[photo, "
    elif kind == "gif":
        update = post(make_update, 10, None, caption=caption, animation=make_animation())
        handle, marker = handle_animation, "[gif, "
    elif kind == "document":
        update = post(make_update, 10, None, caption=caption, document=make_document(file_name="notes.txt"))
        handle, marker = handle_document, "[document: notes.txt: could not be read (unexpected error, reference "
    else:
        song = make_voice(kind="audio", file_unique_id="song", mime_type="audio/mpeg", file_name="song.mp3")
        update = post(make_update, 10, None, caption=caption, audio=song)
        handle, marker = handle_audio, "transcription unavailable (unexpected error, reference "
    failing_ingestion(monkeypatch, 10)
    await bind_update(ctx, update)
    await handle(update, handler(ctx))

    assert update.message.shown() == ["Answer"]  # Answered; no error reply.
    calls = model_inputs(ctx)
    assert calls and all(text in calls[-1] for text in (marker, "what is this?"))
    if kind in ("photo", "gif"):
        assert FAILED_TO_LOAD in calls[-1]


@pytest.mark.parametrize(
    "failed", ["a-photo-download", "a-photo-loader", "a-gif-loader", "a-file-loader", "an-audio-loader"]
)
async def test_the_relevance_decision_sees_a_failed_attachment_as_failed(
    boot, make_update, make_animation, make_document, make_voice, topic_photo, monkeypatch, failed
):
    """The relevance decision reads a failed attachment by its failure marker, as stored, as the answer does (rules 5, 7).

    A message not addressed to the bot carries an attachment that failed to
    load: a photo whose download failed, or whose loader raised, or a GIF's.
    The decision prompt, with no recent history, describes it by the record
    ingestion saved: could not be loaded, and why. A file's or an audio
    file's failure was always read from what was stored (guards of the
    behaviour before).
    """
    from sector_ai.gifs import handle_animation

    ctx = await boot('{"result":false}')
    ctx.settings.agent_tools_enabled = False
    ctx.settings.autoreply_history_messages = 0
    caption = "can anyone identify this"

    async def broken(*args, **kwargs):
        raise OSError("cannot load this")

    if failed.startswith("a-photo"):
        update, handle, marker = topic_photo(10, 110, "a", caption), handle_photo, "could not be loaded ("
        if failed == "a-photo-download":
            monkeypatch.setattr(update.message.photo[0], "get_file", broken)
            marker += "download failed)"
        else:
            monkeypatch.setattr(media_module, "load_photos", broken)
            marker += "unexpected error, reference "
    elif failed == "a-gif-loader":
        update, handle = post(make_update, 10, None, caption=caption, animation=make_animation()), handle_animation
        monkeypatch.setattr(media_module, "load_animations", broken)
        marker = "could not be loaded (unexpected error, reference "
    elif failed == "a-file-loader":
        file = make_document(file_name="notes.txt")
        update, handle = post(make_update, 10, None, caption=caption, document=file), handle_document
        monkeypatch.setattr(media_module, "load_documents", broken)
        marker = "[document: notes.txt: could not be read (unexpected error, reference "
    else:
        song = make_voice(kind="audio", file_unique_id="song", mime_type="audio/mpeg", file_name="song.mp3")
        update, handle = post(make_update, 10, None, caption=caption, audio=song), handle_audio
        monkeypatch.setattr(media_module, "load_audios", broken)
        marker = "transcription unavailable (unexpected error, reference "
    await bind_update(ctx, update)
    await handle(update, handler(ctx))

    decisions = [call for call in model_inputs(ctx) if "Latest incoming message" in call]
    assert decisions and marker in decisions[-1] and caption in decisions[-1]
    assert update.message.shown() == []  # Decided against.


@pytest.mark.parametrize("kind", ["photo", "file", "store-stopped"])
async def test_an_edit_whose_new_attachment_fails_to_load_still_restarts_the_answer(
    boot, make_update, make_document, topic_photo, monkeypatch, kind
):
    """An edit whose new attachment fails to load is applied with a failure marker, and the answer it restarted goes on (rules 5, 7).

    A message mentioning the bot is being answered when an edit replaces its
    photo (or its file), and loading the new one raises. The edit is applied
    as a first save is: its caption kept, a failure marker in place of the
    attachment, the error logged under the marker's reference. The answer it
    restarted reads both: one answer, no error replied. A stopped store stops
    the edit as before (a guard): it is raised, and nothing is answered.
    """
    from sector_ai.errors import StoreStopped

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    judge(monkeypatch, lambda message_id, history: False)
    if kind == "file":
        old = make_document(file_name="old.txt", file_unique_id="old")
        question, handle = post(make_update, 10, None, caption="@testbot read this", document=old), handle_document
        edit = post(make_update, 10, None, caption="@testbot read this one instead")
        edit.message.document = make_document(file_name="new.txt", file_unique_id="new")
        edit.update_id = 140
        edit.edited_message, edit.message = edit.message, None
        edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        loader, marker = "load_documents", "[document: new.txt: could not be read (unexpected error, reference "
    else:
        question, handle = topic_photo(10, 110, "a", "@testbot what is this?"), handle_photo
        edit = topic_photo(10, 140, "b", "@testbot what is this one instead?", edited=True)
        edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        loader, marker = "load_photos", FAILED_TO_LOAD
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, unsent.
    error = StoreStopped("Chat database write failed") if kind == "store-stopped" else RuntimeError("cannot load it")

    async def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(media_module, loader, failing)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # Its answer, restarted by the edit.
    since = len(ctx.bot_llm.received)
    release.set()
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)

    shown = question.message.shown() + edit.effective_message.shown()
    if kind == "store-stopped":
        assert results[-1] is error and shown == []
        return
    assert results == [None, None] and shown == ["Answer"]  # One answer, no error reply.
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("instead", marker))


@pytest.mark.parametrize("raised_by", ["a-loader", "one-item-of-a-loader", "the-media-load"])
async def test_chat_persistence_stopping_while_an_attachment_loads_still_stops_the_turn(
    boot, make_update, make_document, topic_photo, monkeypatch, raised_by
):
    """Chat persistence stopping while an attachment loads is no failure marker: the turn stops, as it always did.

    ``StoreStopped`` is raised by the photo loader, by loading one file inside
    the file loader, or around the loaders (a guard of the behaviour before):
    nothing is saved, nothing is replied, and the error goes on to the
    application's error handler, which says nothing in the chat.
    """
    import sector_ai.documents as documents_module
    from sector_ai.errors import StoreStopped

    ctx = await boot("Answer")
    ctx.settings.agent_tools_enabled = False

    async def stopped(*args, **kwargs):
        raise StoreStopped("Chat database write failed; restart the bot.")

    if raised_by == "one-item-of-a-loader":
        monkeypatch.setattr(documents_module, "_load_one", stopped)
        file = make_document(file_name="notes.txt")
        update, handle = post(make_update, 10, None, caption="@testbot what is this?", document=file), handle_document
    else:
        module, name = (media_module, "load_photos") if raised_by == "a-loader" else (agent_module, "_load_turn_media")
        monkeypatch.setattr(module, name, stopped)
        update, handle = topic_photo(10, 110, "a", "@testbot what is this?"), handle_photo
    await bind_update(ctx, update)
    with pytest.raises(StoreStopped):
        await handle(update, handler(ctx))

    assert update.message.shown() == [] and message_ids(ctx.chat_message_history) == []


@pytest.mark.parametrize("kind", ["photo", "audio", "document", "gif"])
async def test_chat_persistence_stopping_inside_a_download_still_stops_the_turn(
    boot, make_update, make_voice, make_document, make_animation, topic_photo, kind
):
    """Chat persistence stopping inside a download is no failed download: the turn stops, as anywhere.

    Downloading a photo, an audio file, a file or a GIF's preview raises
    ``StoreStopped``: no "download failed" marker, nothing saved, nothing
    replied, and the error goes on to the application's error handler.
    """
    from sector_ai.errors import StoreStopped
    from sector_ai.gifs import handle_animation

    ctx = await boot("Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.transcription_base_url = "http://example.invalid/v1"
    ctx.settings.transcription_model = "test-asr"
    ctx.settings.gif_max_frames = 0  # A GIF is its preview: the thumbnail is what downloads.

    async def stopped(**kwargs):
        raise StoreStopped("Chat database write failed; restart the bot.")

    if kind == "photo":
        update, handle = topic_photo(10, 110, "a", "@testbot what is this?"), handle_photo
        media = update.message.photo[-1]
    elif kind == "audio":
        media = make_voice()
        update, handle = post(make_update, 10, None, caption="@testbot listen", voice=media), handle_audio
    elif kind == "document":
        media = make_document()
        update, handle = post(make_update, 10, None, caption="@testbot read", document=media), handle_document
    else:
        animation = make_animation()
        update, handle = post(make_update, 10, None, caption="@testbot look", animation=animation), handle_animation
        media = animation.thumbnail
    media.get_file = stopped
    await bind_update(ctx, update)
    with pytest.raises(StoreStopped):
        await handle(update, handler(ctx))

    assert update.message.shown() == [] and message_ids(ctx.chat_message_history) == []


@pytest.mark.parametrize("kind", ["document", "audio", "gif"])
async def test_an_album_item_whose_loading_raises_is_the_only_one_marked_failed(
    boot, make_update, make_document, make_voice, monkeypatch, kind
):
    """Loading one item of an album raises: only that item is a failure marker, the others keep what they loaded (rules 5, 6).

    An album of two files (two audio files, or two GIFs sent as files)
    mentions the bot, and loading the second item raises. The first keeps
    what it loaded, loaded once; the second is a failure marker in its place,
    its error logged under the reference the marker names. One answer.
    """
    import sector_ai.audio as audio_module
    import sector_ai.documents as documents_module
    import sector_ai.gifs as gifs_module

    ctx = await boot(*(["Answer"] * 4))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.gif_max_frames = 0  # Each GIF kept as a still: the step that raises for the second.
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    module, name, records = {
        "document": (documents_module, "_load_one", "documents"),
        "audio": (audio_module, "_transcribe_record", "audio"),
        "gif": (gifs_module, "_still", "images"),
    }[kind]
    load, loaded = getattr(module, name), []

    async def second_raises(first, second, third):
        # (record, message, settings), or a GIF's (animation, record, reason).
        identifier = int(first.file_unique_id) if kind == "gif" else second.message_id
        if identifier == 11:
            raise OSError("this item cannot be loaded")
        loaded.append(identifier)
        return await load(first, second, third)

    monkeypatch.setattr(module, name, second_raises)
    items = []
    for identifier, caption in ((10, "@testbot compare these"), (11, "the second")):
        if kind == "audio":
            song = make_voice(kind="audio", file_unique_id=str(identifier), mime_type="audio/mpeg", file_name="a.mp3")
            update = post(make_update, identifier, None, caption=caption, audio=song)
        else:
            gif = kind == "gif"
            file = make_document(
                file_name=f"{identifier}.{'gif' if gif else 'txt'}",
                file_unique_id=str(identifier),
                data=b"first file text",
                **({"mime_type": "image/gif"} if gif else {}),
            )
            update = post(make_update, identifier, None, caption=caption, document=file)
        update.message.media_group_id = "files"
        items.append(update)
    await bind_update(ctx, items[0])
    for update in items:
        await (handle_audio if kind == "audio" else handle_document)(update, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    first, second = entry.additional_kwargs[records]
    assert loaded == [10]  # The first item, loaded once.
    assert "unexpected error" not in str(first.get("error")) and second["status"] == "failed"
    assert second["error"].startswith("unexpected error, reference ")
    if kind == "document":
        assert (first["status"], first["text"]) == ("extracted", "first file text")
    assert [update.message.shown() for update in items] == [["Answer"], []]


@pytest.mark.parametrize("kind", ["audio", "document", "gif"])
async def test_an_unchanged_album_item_loads_once_when_an_edit_reloads_its_kind(
    boot, make_update, make_voice, make_document, make_animation, monkeypatch, kind
):
    """An edit that makes the album's load go again reloads only what it changed: each other item loads once (rule 6).

    An album of two audio files (two files, two GIFs sent as files) mentions
    the bot. While the first item's load is failing, an edit replaces it.
    The second item, unchanged, loaded meanwhile: it keeps that, and only the
    replacement loads, so the second is transcribed (downloaded) once, never
    twice. One answer.
    """
    import sector_ai.audio as audio_module
    import sector_ai.documents as documents_module
    import sector_ai.gifs as gifs_module
    from tests.test_audio import canned, json_response, use_transport

    ctx = await boot("Answer")
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.gif_max_frames = 0  # A GIF kept as its still: one thumbnail download.
    held, requests = [], []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if kind == "audio":
        ctx.settings.transcription_base_url = "http://example.invalid/v1"
        ctx.settings.transcription_model = "test-asr"
        use_transport(monkeypatch, canned([json_response("words") for _ in range(5)], requests))
    module, name, position = {
        "audio": (audio_module, "_transcribe_record", 0),
        "document": (documents_module, "_load_one", 0),
        "gif": (gifs_module, "_still", 1),
    }[kind]
    load = getattr(module, name)
    entered, release = asyncio.Event(), asyncio.Event()

    async def first_item_fails(*args):
        if args[position].get("id") == "old":  # Its record.
            entered.set()
            await release.wait()
            raise OSError("the first item failed to load")
        return await load(*args)

    monkeypatch.setattr(module, name, first_item_fails)

    def item(message_id, identifier, caption, *, edited=False):
        if kind == "audio":
            media = make_voice(
                kind="audio", mime_type="audio/mpeg", file_name=f"{identifier}.mp3", file_unique_id=identifier
            )
            update = post(make_update, message_id, None, caption=caption, audio=media)
        elif kind == "document":
            media = make_document(file_name=f"{identifier}.txt", file_unique_id=identifier)
            update = post(make_update, message_id, None, caption=caption, document=media)
        else:
            media = make_animation(file_unique_id=identifier, mime_type="image/gif")
            media.file_name, media.file_id = f"{identifier}.gif", f"file-{identifier}"
            update = post(make_update, message_id, None, caption=caption, document=media)
        update.message.media_group_id = "items"
        if edited:
            update.update_id = 120
            update.edited_message, update.message = update.message, None
            update.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
        return update, media

    (first, _), (second, sibling) = item(10, "old", "@testbot compare these"), item(11, "sibling", "another one")
    handle = handle_audio if kind == "audio" else handle_document
    await bind_update(ctx, first)
    await handle(first, handler(ctx))
    await handle(second, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The first item's load, failing.
    corrected, _ = item(10, "new", "@testbot compare these", edited=True)
    await handle_edited_message(corrected, handler(ctx))
    release.set()
    await asyncio.wait_for(task, 10)

    if kind == "audio":
        calls = [b'filename="sibling.mp3"' in request.content for request in requests].count(True)
    elif kind == "document":
        calls = len(sibling.downloads)
    else:
        calls = len(sibling.thumbnail.downloads)
    assert calls == 1  # The unchanged item, loaded once.
    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    records = entry.additional_kwargs["audio" if kind == "audio" else "documents" if kind == "document" else "images"]
    assert [record.get("id") for record in records] == ["new", "sibling"]  # The replacement, loaded.
    assert first.message.shown() + second.message.shown() + corrected.effective_message.shown() == ["Answer"]


def album_file(make_update, make, kind, message_id, identifier, caption, *, handle=None, edit=None, **media):
    """An item of album ``items``: an audio file, a file or a GIF sent as a file, ``identifier`` its ``file_unique_id``.

    ``handle`` is its ``file_id`` (``file-<identifier>`` by default); with
    ``edit``, it is an edit of the item, that its ``update_id``. ``media``
    goes to ``make``, the kind's fixture.
    """
    if kind == "audio":
        media = {"mime_type": "audio/mpeg", "file_name": f"{identifier}.mp3", **media}
        item = make(kind="audio", file_unique_id=identifier, **media)
        update = post(make_update, message_id, None, caption=caption, audio=item)
    elif kind == "document":
        item = make(file_name=f"{identifier}.txt", file_unique_id=identifier, **media)
        update = post(make_update, message_id, None, caption=caption, document=item)
    else:
        item = make(file_unique_id=identifier, mime_type="image/gif", **media)
        item.file_name = f"{identifier}.gif"
        update = post(make_update, message_id, None, caption=caption, document=item)
    item.file_id = handle or f"file-{identifier}"
    update.message.media_group_id = "items"
    if edit is not None:
        update.update_id = edit
        update.edited_message, update.message = update.message, None
        update.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    return update, item


@pytest.mark.parametrize("kind", ["audio", "document", "gif"])
async def test_a_caption_edit_that_refreshes_the_file_handle_loads_nothing_again(
    boot, make_update, make_voice, make_document, make_animation, monkeypatch, kind
):
    """An item is changed by what it holds, never by its handle: an edit that only refreshes it loads nothing again (rule 6).

    An album of two audio files (two files, two GIFs sent as files) mentions
    the bot. The first has loaded and the second is loading when the first's
    caption is edited, and Telegram hands its same file a new ``file_id``.
    The album's load goes again, but the first is transcribed (downloaded)
    once, and its record takes the new handle. One answer.
    """
    import sector_ai.audio as audio_module
    import sector_ai.documents as documents_module
    import sector_ai.gifs as gifs_module
    from tests.test_audio import canned, json_response, use_transport

    ctx = await boot("Answer")
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.gif_max_frames = 0  # A GIF kept as its still: one thumbnail download.
    held, requests = [], []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if kind == "audio":
        ctx.settings.transcription_base_url = "http://example.invalid/v1"
        ctx.settings.transcription_model = "test-asr"
        use_transport(monkeypatch, canned([json_response("words") for _ in range(5)], requests))
    module, name, position = {
        "audio": (audio_module, "_transcribe_record", 0),
        "document": (documents_module, "_load_one", 0),
        "gif": (gifs_module, "_still", 1),
    }[kind]
    load = getattr(module, name)
    entered, release = asyncio.Event(), asyncio.Event()

    async def second_item_waits(*args):
        if args[position].get("id") == "other":  # Its record.
            entered.set()
            await release.wait()
        return await load(*args)

    monkeypatch.setattr(module, name, second_item_waits)
    make = {"audio": make_voice, "document": make_document, "gif": make_animation}[kind]
    first, original = album_file(make_update, make, kind, 10, "first", "@testbot compare these")
    second, _ = album_file(make_update, make, kind, 11, "other", "another one")
    handle = handle_audio if kind == "audio" else handle_document
    await bind_update(ctx, first)
    await handle(first, handler(ctx))
    await handle(second, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The first, loaded; the second, loading.
    refreshed, same = album_file(
        make_update, make, kind, 10, "first", "@testbot compare these again", handle="file-first-refreshed", edit=120
    )
    await handle_edited_message(refreshed, handler(ctx))
    release.set()
    await asyncio.wait_for(task, 10)

    if kind == "audio":
        calls = [b'filename="first.mp3"' in request.content for request in requests].count(True)
    elif kind == "document":
        calls = len(original.downloads) + len(same.downloads)
    else:
        calls = len(original.thumbnail.downloads) + len(same.thumbnail.downloads)
    assert calls == 1  # The first item, loaded once.
    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    records = entry.additional_kwargs["audio" if kind == "audio" else "documents" if kind == "document" else "images"]
    assert [record.get("file_id") for record in records] == ["file-first-refreshed", "file-other"]  # Its new handle.
    assert first.message.shown() + second.message.shown() + refreshed.effective_message.shown() == ["Answer"]


async def test_a_gif_whose_preview_changed_loads_again(boot, make_update, make_animation, monkeypatch):
    """A GIF holds its preview too: an edit that changes only its thumbnail loads it again (rule 6).

    With frame sampling off, a GIF is shown as its thumbnail. An album of two
    GIFs mentions the bot; while the first loads, an edit gives the second
    the same animation with a new preview. The answer sees the new preview,
    never the old, and the first, unchanged, loads once.
    """
    import base64

    import sector_ai.gifs as gifs_module

    ctx = await boot("Answer")
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.gif_max_frames = 0
    ctx.settings.default_model_vision = True
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    still = gifs_module._still
    entered, release = asyncio.Event(), asyncio.Event()

    async def first_waits(animation, record, reason):
        if record.get("id") == "first":
            entered.set()
            await release.wait()
        return await still(animation, record, reason)

    monkeypatch.setattr(gifs_module, "_still", first_waits)

    def gif(message_id, identifier, preview, caption, *, edit=None):
        update, item = album_file(
            make_update, make_animation, "gif", message_id, identifier, caption, edit=edit, thumbnail_data=preview
        )
        item.thumbnail.file_unique_id = preview.decode()
        return update, item

    (first, original), (second, _) = (
        gif(10, "first", b"first-preview", "@testbot compare these"),
        gif(11, "second", b"old-preview", "another one"),
    )
    await bind_update(ctx, first)
    await handle_document(first, handler(ctx))
    await handle_document(second, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The first, loading.
    previewed, _ = gif(11, "second", b"new-preview", "another one", edit=120)
    await handle_edited_message(previewed, handler(ctx))
    release.set()
    await asyncio.wait_for(task, 10)

    pictures = [
        block.get("base64") or block.get("data")
        for call in ctx.bot_llm.received
        for message in call
        if isinstance(message.content, list)
        for block in message.content
        if block.get("type") == "image"
    ]
    assert base64.b64encode(b"new-preview").decode() in pictures
    assert base64.b64encode(b"old-preview").decode() not in pictures
    assert len(original.thumbnail.downloads) == 1  # The first, unchanged, loaded once.


async def test_a_file_its_album_ran_out_of_time_for_loads_when_the_album_loads_again(
    boot, make_update, make_document, monkeypatch
):
    """Only a file whose loading ended keeps its record: one the album's time bound cut short or never reached loads again (rule 6).

    An album of three files mentions the bot. The first is read; the second
    stalls until the album's time bound runs out, so the third is never
    tried. Meanwhile an edit replaces the second, and the album loads again:
    the first keeps what it read (downloaded once), and the replacement and
    the third are read.
    """
    import sector_ai.documents as documents_module

    ctx = await boot("Answer")
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.5)
    load = documents_module._load_one
    entered = asyncio.Event()

    async def second_stalls(record, message, settings):
        if record["id"] == "stalls":
            entered.set()
            await asyncio.Future()
        return await load(record, message, settings)

    monkeypatch.setattr(documents_module, "_load_one", second_stalls)
    items = [
        album_file(make_update, make_document, "document", 10, "read", "@testbot compare these", data=b"first text"),
        album_file(make_update, make_document, "document", 11, "stalls", "second"),
        album_file(make_update, make_document, "document", 12, "untried", "third", data=b"third text"),
    ]
    await bind_update(ctx, items[0][0])
    for update, _ in items:
        await handle_document(update, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The second, stalling.
    replaced, _ = album_file(
        make_update, make_document, "document", 11, "replacement", "second", edit=120, data=b"replacement text"
    )
    await handle_edited_message(replaced, handler(ctx))
    await asyncio.wait_for(task, 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    assert [
        (record["id"], record["status"], record.get("text")) for record in entry.additional_kwargs["documents"]
    ] == [
        ("read", "extracted", "first text"),
        ("replacement", "extracted", "replacement text"),
        ("untried", "extracted", "third text"),
    ]
    assert [len(item.downloads) for _, item in items] == [1, 0, 1]  # The first, once; the third, when tried.


@pytest.mark.parametrize("kind", ["audio", "document"])
async def test_an_edit_that_states_what_its_loader_assumed_loads_nothing_again(
    boot, make_update, make_voice, make_document, monkeypatch, kind
):
    """An item is changed by what its loader takes from it: stating its default MIME type changes nothing (rule 6).

    An album of two audio files (two files) mentions the bot. The first, sent
    without a MIME type, has loaded, as the default ``audio/ogg`` (as text,
    its ``.txt`` name deciding); the second is loading when the first's
    caption is edited and Telegram now states that MIME type. The album's load
    goes again, but the first is transcribed (downloaded) once, uploaded as
    before, and its record states the MIME type now. One answer.
    """
    import sector_ai.audio as audio_module
    import sector_ai.documents as documents_module
    from tests.test_audio import canned, json_response, use_transport

    ctx = await boot("Answer")
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    held, requests = [], []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if kind == "audio":
        ctx.settings.transcription_base_url = "http://example.invalid/v1"
        ctx.settings.transcription_model = "test-asr"
        use_transport(monkeypatch, canned([json_response("words") for _ in range(5)], requests))
    module, name, make, stated = {
        "audio": (audio_module, "_transcribe_record", make_voice, "audio/ogg"),
        "document": (documents_module, "_load_one", make_document, "text/plain"),
    }[kind]
    load = getattr(module, name)
    entered, release = asyncio.Event(), asyncio.Event()

    async def second_item_waits(record, message, settings):
        if record.get("id") == "other":
            entered.set()
            await release.wait()
        return await load(record, message, settings)

    monkeypatch.setattr(module, name, second_item_waits)
    named = {"file_name": "first.ogg"} if kind == "audio" else {}
    first, original = album_file(
        make_update, make, kind, 10, "first", "@testbot compare these", mime_type=None, data=b"first", **named
    )
    second, _ = album_file(make_update, make, kind, 11, "other", "another one")
    handle = handle_audio if kind == "audio" else handle_document
    await bind_update(ctx, first)
    await handle(first, handler(ctx))
    await handle(second, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The first, loaded; the second, loading.
    stating, same = album_file(
        make_update,
        make,
        kind,
        10,
        "first",
        "@testbot compare these again",
        edit=120,
        mime_type=stated,
        data=b"first",
        **named,
    )
    await handle_edited_message(stating, handler(ctx))
    release.set()
    await asyncio.wait_for(task, 10)

    if kind == "audio":
        uploads = [request.content for request in requests if b'filename="first.ogg"' in request.content]
        assert len(uploads) == 1 and b"Content-Type: audio/ogg\r\n\r\nfirst\r\n" in uploads[0]  # Once, as before.
    else:
        assert len(original.downloads) + len(same.downloads) == 1  # Once.
    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    (record, _) = entry.additional_kwargs["audio" if kind == "audio" else "documents"]
    assert record.get("mime_type") == stated  # As the item states it now.
    assert record["status"] == ("transcribed" if kind == "audio" else "extracted")
    assert first.message.shown() + second.message.shown() + stating.effective_message.shown() == ["Answer"]


async def test_a_photo_its_album_ran_out_of_time_for_loads_when_the_album_loads_again(boot, topic_photo, monkeypatch):
    """A photo the album's time bound cut short or never reached loads when the album loads again (rule 6).

    An album of three photos mentions the bot. The first loads; the second
    stalls until the album's time bound runs out, so the third is never
    tried. Meanwhile an edit replaces the second, and the album loads again:
    the first keeps its bytes (downloaded once), and the replacement and the
    third are downloaded. One answer.
    """
    import sector_ai.gifs as gifs_module

    ctx = await boot(*(["Answer"] * 5))  # Counting the pictures' tokens asks the model too.
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    monkeypatch.setattr(gifs_module, "MEDIA_LOAD_TIMEOUT", 0.5)
    items = [
        topic_photo(10, 110, "read", "@testbot compare these", album="items"),
        topic_photo(11, 111, "stalls", "second", album="items"),
        topic_photo(12, 112, "untried", "third", album="items"),
    ]
    entered = asyncio.Event()

    async def stall(read_timeout=None, connect_timeout=None):
        entered.set()
        await asyncio.Future()

    items[1].message.photo[-1].get_file = stall
    await bind_update(ctx, items[0])
    for update in items:
        await handle_photo(update, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The second, stalling.
    replaced = topic_photo(11, 120, "replacement", "second", album="items", edited=True)
    replaced.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await handle_edited_message(replaced, handler(ctx))
    await asyncio.wait_for(task, 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    images = entry.additional_kwargs["images"]
    assert [(image["id"], bool(image.get("data"))) for image in images] == [
        ("read", True),
        ("replacement", True),
        ("untried", True),
    ]
    assert [items[0].message.photo[-1].downloads, items[2].message.photo[-1].downloads] == [["read"], ["untried"]]
    assert [text for update in items for text in update.message.shown()] + replaced.effective_message.shown() == [
        "Answer"
    ]


async def test_a_kind_left_unfinished_loads_again_when_another_kind_does(
    boot, make_update, make_document, make_animation, monkeypatch
):
    """A kind whose items its time bound cut short loads them again with any kind that loads again (rule 6).

    An album of two files and a GIF sent as a file. The first file stalls
    until the files' time bound runs out, so the second is never tried; an
    edit meanwhile replaces the GIF. The album loads again: the new GIF loads,
    and so do both files, the files' own versions unchanged.
    """
    import sector_ai.documents as documents_module

    ctx = await boot()
    ctx.settings.gif_max_frames = 0
    ctx.settings.default_model_vision = True
    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.1)
    edits = {}
    stalls, untried = (
        make_document(file_name="first.txt", file_unique_id="first"),
        make_document(file_name="untried.txt", file_unique_id="untried"),
    )
    gifs = [make_animation(file_unique_id=identifier, mime_type="image/gif") for identifier in ("old", "new")]
    messages = [
        post(make_update, message_id, None, document=media).message
        for message_id, media in ((10, stalls), (11, untried), (12, gifs[0]))
    ]
    get_file = stalls.get_file

    async def stall_once(**kwargs):
        stalls.get_file = get_file
        edits[12] = post(make_update, 12, None, document=gifs[1]).message  # The GIF, replaced.
        edits[12].media_group_id = "files"
        await asyncio.Future()

    stalls.get_file = stall_once
    for message in messages:
        message.media_group_id = "files"
    images, _, records = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [image["id"] for image in images] == ["new"]
    assert [(record["id"], record["status"]) for record in records] == [
        ("first", "extracted"),
        ("untried", "extracted"),
    ]
    assert [stalls.downloads, untried.downloads] == [["first"], ["untried"]]  # Each read once.


async def test_a_lone_photo_whose_handle_is_refreshed_downloads_once(boot, topic_photo):
    """A message's only photo, its handle refreshed by an edit, keeps its bytes: one download (rule 6).

    A photo is loading when an edit of its caption arrives, and Telegram hands
    the same photo a new ``file_id``. The photo loads again with the edit, but
    keeps the bytes it downloaded, its record taking the new handle.
    """
    ctx = await boot()
    ctx.settings.default_model_vision = True
    edits = {}
    original = topic_photo(10, 110, "a", "first").message
    refreshed = topic_photo(10, 111, "a", "corrected", edited=True).edited_message
    original.photo[0].file_id, refreshed.photo[0].file_id = "old-handle", "new-handle"
    get_file = original.photo[0].get_file

    async def edited_meanwhile(**kwargs):
        edits[10] = refreshed
        return await get_file(**kwargs)

    original.photo[0].get_file = edited_meanwhile
    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, [original], album=True)

    assert images[0]["file_id"] == "new-handle"
    assert original.photo[0].downloads + refreshed.photo[0].downloads == ["a"]


@pytest.mark.parametrize("kind", ["gif", "document"])
async def test_an_edit_that_states_the_size_its_load_measured_loads_nothing_again(
    boot, make_update, make_animation, make_document, monkeypatch, kind
):
    """An item's size is the one its load measured until a version states one: stating that size changes nothing (rule 6).

    A GIF (a file) sent without a size is downloaded and measured over the
    limit, so it is shown as its preview (marked too large). Meanwhile an edit
    of its caption states that size. The item is loaded no further: the file
    is downloaded once, and the GIF keeps its preview (its thumbnail
    downloaded once, though downloading it again would fail).
    """
    import base64

    import sector_ai.gifs as gifs_module

    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.gif_max_bytes = ctx.settings.document_max_bytes = 5
    ctx.settings.gif_max_frames = 2
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")  # Never run: too large to sample.
    make = make_animation if kind == "gif" else make_document
    preview = {"thumbnail_data": b"preview"} if kind == "gif" else {}
    original, media = album_file(
        make_update, make, kind, 10, "same", "old", file_size=None, data=b"0123456789", **preview
    )
    stated, again = album_file(
        make_update,
        make,
        kind,
        10,
        "same",
        "corrected",
        edit=120,
        file_size=10,
        data=b"0123456789",
        **({**preview, "thumbnail_fail": True} if kind == "gif" else {}),
    )
    edits = {}
    source = media.thumbnail if kind == "gif" else media  # The edit arrives while it loads.
    get_file = source.get_file

    async def edited_meanwhile(**kwargs):
        edits[10] = stated.edited_message
        return await get_file(**kwargs)

    source.get_file = edited_meanwhile
    images, _, records = await agent_module._load_turn_media(ctx.settings, edits, [original.message], album=True)

    assert media.downloads + again.downloads == ["same"]  # Once.
    if kind == "gif":
        assert len(media.thumbnail.downloads) + len(again.thumbnail.downloads) == 1
        assert images[0]["frames"] == [base64.b64encode(b"preview").decode()]  # Its preview, kept.
    else:
        assert (records[0]["status"], records[0]["error"], records[0]["size"]) == ("failed", "too large", 10)


async def test_a_reused_record_keeps_the_size_its_load_measured(boot, make_update, make_document):
    """A kept record keeps the size its load measured, whatever the edit states: none, here (rule 6).

    A file declared and measured at four bytes is being read when an edit of
    its caption arrives, stating no size. The file is not read again, and
    its record keeps its text and the size it was read at.
    """
    ctx = await boot()
    first, media = album_file(make_update, make_document, "document", 10, "a", "first", file_size=4, data=b"data")
    unstated, _ = album_file(
        make_update, make_document, "document", 10, "a", "corrected", edit=120, file_size=None, data=b"data"
    )
    edits = {}
    get_file = media.get_file

    async def edited_while_reading(**kwargs):
        edits[10] = unstated.edited_message
        return await get_file(**kwargs)

    media.get_file = edited_while_reading
    _, _, records = await agent_module._load_turn_media(ctx.settings, edits, [first.message], album=True)

    assert (records[0]["text"], records[0].get("size")) == ("data", 4)
    assert media.downloads == ["a"]


@pytest.mark.parametrize("edit", ["states-it", "omits-it"])
@pytest.mark.parametrize("kind", ["gif", "document"])
async def test_the_size_its_load_measured_decides_whatever_an_edit_declares(
    boot, make_update, make_animation, make_document, monkeypatch, kind, edit
):
    """Once its bytes were downloaded, an item's size is theirs: no version's declaration changes its limits (rule 6).

    A GIF (a file) declared under the limit is downloaded and measured over
    it, so it is shown as its preview (marked too large). Meanwhile an edit
    of its caption states the size measured, or states none (Telegram
    refreshing its handle, so the item loads again). The item is loaded no
    further: the file is downloaded once, and the GIF keeps its preview (its
    thumbnail downloaded once, though downloading it again would fail), the
    file its marker; each takes the new handle.
    """
    import base64

    import sector_ai.gifs as gifs_module

    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.gif_max_bytes = ctx.settings.document_max_bytes = 5
    ctx.settings.gif_max_frames = 2
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")  # Never run: too large to sample.
    make = make_animation if kind == "gif" else make_document
    preview = {"thumbnail_data": b"preview"} if kind == "gif" else {}
    original, media = album_file(make_update, make, kind, 10, "same", "old", file_size=4, data=b"0123456789", **preview)
    edited, again = album_file(
        make_update,
        make,
        kind,
        10,
        "same",
        "corrected",
        edit=120,
        handle="refreshed",
        data=b"0123456789",
        file_size=10 if edit == "states-it" else None,
        fail=True,
        **({**preview, "thumbnail_fail": True} if kind == "gif" else {}),
    )
    edits = {}
    source = media.thumbnail if kind == "gif" else media  # The edit arrives while it loads.
    get_file = source.get_file

    async def edited_meanwhile(**kwargs):
        edits[10] = edited.edited_message
        return await get_file(**kwargs)

    source.get_file = edited_meanwhile
    images, _, records = await agent_module._load_turn_media(ctx.settings, edits, [original.message], album=True)

    assert media.downloads + again.downloads == ["same"]  # Once.
    if kind == "gif":
        assert len(media.thumbnail.downloads) + len(again.thumbnail.downloads) == 1
        assert (images[0]["frames"], images[0]["still_reason"], images[0]["file_id"]) == (
            [base64.b64encode(b"preview").decode()],
            "too large",
            "refreshed",
        )
    else:
        assert (records[0]["status"], records[0]["error"], records[0]["size"], records[0]["file_id"]) == (
            "failed",
            "too large",
            10,
            "refreshed",
        )


async def test_an_edit_that_withdraws_a_size_never_measured_reads_the_file(boot, make_update, make_document):
    """A declared size is only a declaration until the file is downloaded: an edit that withdraws it reads the file (rule 6).

    An album of two files mentions the bot. The first declares a size over
    the limit, so it is not downloaded; while the second loads, an edit of
    the first's caption declares no size. The album loads again: the first
    is downloaded and read, and the album gets one answer.
    """
    ctx = await boot("Answer")
    ctx.settings.document_max_bytes = 1024
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)

    def memo(message_id, name, caption, size, data, edit=None):
        return album_file(
            make_update, make_document, "document", message_id, name, caption, file_size=size, data=data, edit=edit
        )

    first, original = memo(10, "memo", "@testbot read this", 2048, b"readable memo")
    second, loading = memo(11, "other", "and this", 4, b"more")
    withdrawn, corrected = memo(10, "memo", "@testbot read my corrected memo", None, b"readable memo", edit=120)
    entered, resume = asyncio.Event(), asyncio.Event()
    get_file = loading.get_file

    async def second_waits(**kwargs):
        entered.set()
        await resume.wait()
        return await get_file(**kwargs)

    loading.get_file = second_waits
    await bind_update(ctx, first)
    await handle_document(first, handler(ctx))
    await handle_document(second, handler(ctx))
    task = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # The first, declared too large; the second, loading.
    await handle_edited_message(withdrawn, handler(ctx))
    resume.set()
    await asyncio.wait_for(task, 10)

    (entry,) = [item for item in ctx.chat_message_history if item.type == "human"]
    record = entry.additional_kwargs["documents"][0]
    assert (record["status"], record.get("text")) == ("extracted", "readable memo")
    assert (original.downloads, corrected.downloads) == ([], ["memo"])
    assert first.message.shown() + second.message.shown() + withdrawn.effective_message.shown() == ["Answer"]


async def test_taking_over_a_message_that_never_saved_charges_no_restart(boot, make_update, topic_photo, monkeypatch):
    """A message that never saved counts for nothing: taking it over charges no restart (rules 3, 5).

    With one restart allowed, a question to the bot takes over another
    member's photo while the photo is being stored, and the photo then fails
    to save (saving it fails: a failed download would be saved with a marker).
    The restart that takeover charged is given back: the questioner's
    correction, sent while the question's answer is unsent, still takes it
    over, and one answer covers both.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1
    judge(monkeypatch, lambda message_id, history: False)
    broken = topic_photo(10, 110, "bad", "FYI")
    await bind_update(ctx, broken)
    loading, failing = failing_save(monkeypatch, 10, hold=True)
    entered, finish = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_photo(broken, handler(ctx)))]
    await asyncio.wait_for(loading.wait(), 5)  # The photo, being stored.
    question = post(make_update, 11, "@testbot question", sender=555)
    tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # Taken over.
    failing.set()
    await asyncio.wait_for(entered.wait(), 5)  # The question's answer, unsent.
    assert message_ids(ctx.chat_message_history) == [11]  # The photo never saved.
    correction = post(make_update, 12, "@testbot correction", sender=555)
    tasks.append(asyncio.create_task(handle_message(correction, handler(ctx))))
    await until(lambda: turn_for(ctx, 12) is not None)
    assert turn_for(ctx, 11).superseded  # Taken over: within the allowance.
    finish.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (broken.message.shown(), question.message.shown(), correction.message.shown()) == ([], [], ["Answer"])


async def test_a_late_album_item_turned_context_only_passes_no_answer_on(boot, make_update, topic_photo, monkeypatch):
    """A late album item made context only, its album answered while it waited, owes nothing to what took it over (rule 6).

    An album mentioning the bot is being answered; a settings control is
    queued, then a late item of the album mentioning the bot and its sender's
    plain "FYI", both waiting behind it. The album's answer goes out; the FYI
    takes the late item over. Under the lock the late item finds its album
    answered: context only. The FYI inherits no answer from it: it is
    decided on its own, its batch holding nothing, and declined.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.admin_user_ids = [99]
    decided = []

    async def should_respond(update, context):
        batch = sorted(identifier for item in debounce_module.batch_members(context) for identifier in item.message_ids)
        decided.append((update.effective_message.message_id, batch))
        return False

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(10, 110, "a", "@testbot original", album="group")
    await bind_update(ctx, original)
    entered, release = hold_first_answer(monkeypatch)
    await handle_photo(original, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # The album's answer, unsent.
    control = post(make_update, 11, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    late = topic_photo(12, 112, "b", "@testbot another angle", album="group")
    tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.deferred)
    fyi = post(make_update, 13, "FYI", sender=late.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(fyi, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.deferred)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (original.message.shown(), late.message.shown(), fyi.message.shown()) == (["Answer"], [], [])
    assert decided == [(13, [])]  # Its own decision, on itself alone.


@pytest.mark.parametrize("then", ["its-next-item", "a-restart-and-its-next-item", "the-late-item-fails-too"])
async def test_an_album_answered_through_its_late_item_keeps_its_group(boot, topic_photo, monkeypatch, then):
    """An album whose first item failed to save keeps its group once a late item of it saved: one answer (rules 5, 6).

    An album's only item fails to save (saving it fails: a failed download
    would be saved with a marker); a late item of it mentioning the bot,
    admitted meanwhile, takes its unsent answer over and saves. Its answer is
    the album's: the album keeps its group and straggler window, so its next
    item is context, after a restart too. Only when the late item fails as
    well is nothing of the album saved: then the next item starts an album of
    its own, as before.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, first)
    also = (11,) if then == "the-late-item-fails-too" else ()
    loading, failing = failing_save(monkeypatch, 10, hold=True, also=also)
    await handle_photo(first, handler(ctx))
    flush = asyncio.create_task(held.pop())
    await asyncio.wait_for(loading.wait(), 5)  # The album's item, being stored.
    late = topic_photo(11, 111, "b", "@testbot question", album="group")
    answering = asyncio.create_task(handle_photo(late, handler(ctx)))
    await until(lambda: turn_for(ctx, 10).superseded)  # Its unsent answer, taken over.
    failing.set()
    await asyncio.wait_for(asyncio.gather(flush, answering, return_exceptions=True), 10)
    kept = [group for _, group, _ in ctx.bot_data.get("flushed_album_turns", {})]
    if then == "the-late-item-fails-too":
        assert message_ids(ctx.chat_message_history) == [] and late.message.shown() == []
        assert kept == []  # Nothing of it saved: forgotten.
    else:
        assert message_ids(ctx.chat_message_history) == [11] and late.message.shown() == ["Answer"]
        assert kept == ["group"] and ctx.conversation_data["album_expiries"]["group"]["answered"] is True
    if then == "a-restart-and-its-next-item":
        ctx = await boot(*(["Again"] * 10))
        ctx.settings.album_wait = 0
        ctx.settings.agent_tools_enabled = False
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    third = topic_photo(12, 112, "c", "@testbot another angle", album="group")
    fourth = topic_photo(13, 113, "d", "and this", album="group")
    await bind_update(ctx, third)
    for item in (third, fourth):
        await handle_photo(item, handler(ctx))
    for pending in held:
        await asyncio.wait_for(pending, 10)

    if then == "the-late-item-fails-too":
        # Nothing of the album saved: the next items are an album of their own, one message.
        assert third.message.shown() + fourth.message.shown() == ["Answer"]
        assert message_ids(ctx.chat_message_history)[-1:] == [12] and 13 not in message_ids(ctx.chat_message_history)
    else:
        assert third.message.shown() + fourth.message.shown() == []  # Context: the album was answered.


@pytest.mark.parametrize("kind", ["document", "audio", "gif-file"])
async def test_a_caption_edit_of_a_late_album_file_replaces_no_media(
    boot, make_update, make_document, make_voice, topic_photo, monkeypatch, kind
):
    """A caption-only edit of a late album item that is a file keeps its records and reports no replacement (rules 5, 6).

    An album is decided against; a late item of it arrives, stored on its
    own: a file, an audio file or a GIF sent as a file. Only a video holds a
    picture slot; a file does not get one when its caption is edited, so the
    edit records the new caption and replaces nothing.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "FYI", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    def item(caption):
        if kind == "document":
            media = {"document": make_document(file_unique_id="notes", file_name="notes.txt")}
        elif kind == "audio":
            media = {
                "audio": make_voice(kind="audio", file_unique_id="song", mime_type="audio/mpeg", file_name="s.mp3")
            }
        else:
            media = {"document": make_document(file_unique_id="moving", file_name="x.gif", mime_type="image/gif")}
        update = post(make_update, 11, None, caption=caption, **media)
        update.message.media_group_id = "group"
        return update

    handle = handle_audio if kind == "audio" else handle_document
    await handle(item("original"), handler(ctx))
    stored = next(
        entry for entry in ctx.chat_message_history if entry.additional_kwargs["telegram"]["message_id"] == 11
    )
    edit = item("corrected")
    edit.update_id = 130
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await handle_edited_message(edit, handler(ctx))

    entry = next(
        entry
        for entry in ctx.chat_message_history
        if entry.name != "telegram_event" and entry.additional_kwargs["telegram"]["message_id"] == 11
    )
    (event,) = [entry for entry in ctx.chat_message_history if entry.name == "telegram_event"]
    assert entry.content.endswith("corrected")
    for key in ("images", "documents", "audio"):
        assert entry.additional_kwargs.get(key) == stored.additional_kwargs.get(key), key
    assert "_replaced" not in event.content


@pytest.mark.parametrize("command", ["/help", "/start"])
async def test_an_onboarding_reply_waits_behind_a_clear_sent_before_it(boot, make_update, monkeypatch, command):
    """/help and /start answer in their place in line: after a /clear sent before them (rule 1, arrival order)."""
    from sector_ai.__main__ import help_cmd, start_cmd

    ctx = await boot("Answer")
    reset = post(make_update, 10, "/clear")
    report = post(make_update, 11, command)
    await bind_update(ctx, reset)
    order = []

    def record(message, label):
        reply = message.reply_text

        async def send(*args, **kwargs):
            order.append(label)
            return await reply(*args, **kwargs)

        message.reply_text = send

    record(reset.message, "clear")
    record(report.message, command)
    reporting = start_cmd if command == "/start" else help_cmd
    async with ctx.conversation_lock:  # The topic is busy: the /clear queues.
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        replying = asyncio.create_task(reporting(report, handler(ctx)))
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(clearing, replying), 10)

    assert order == ["clear", command]


def observed(order, message, name):
    """Record ``name`` in ``order`` as ``message`` gets each reply."""
    reply = message.reply_text

    async def send(*args, **kwargs):
        order.append(name)
        return await reply(*args, **kwargs)

    message.reply_text = send


async def test_a_late_album_item_beyond_the_restart_cap_answers_in_its_own_place(
    boot, make_update, topic_photo, monkeypatch
):
    """A late album item yields to its album's edit restart only within the restart cap (rules 3, 5, 6).

    With one restart allowed, an album mentioning the bot is being answered; a
    settings control is queued, then two late items of it mentioning the bot
    (once the control applied, the second takes the first over: its one
    restart), then /help. The album's caption is edited, which restarts its
    answer behind /help. Yielding to it would take the late items' chain
    over, past the cap: the late item answers in its own place, before /help,
    as any edit beyond the cap leaves the answer it would restart, and the
    restart, finding the album answered, is context.
    """
    from sector_ai.__main__ import help_cmd

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 1
    ctx.settings.admin_user_ids = [99]
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "@testbot old description", album="group")
    await bind_update(ctx, album)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # The album's answer, unsent.
    control = post(make_update, 11, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    first = topic_photo(12, 112, "b", "@testbot another angle", album="group")
    second = topic_photo(13, 113, "c", "@testbot explain both", album="group")
    for late in (first, second):
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, late.message.message_id)) is not None and turn.deferred)
    order = []
    report = post(make_update, 14, "/help")
    observed(order, report.message, "help")
    observed(order, second.message, "late item")
    tasks.append(asyncio.create_task(help_cmd(report, handler(ctx))))
    await until(lambda: any(turn.filed_update is report for turn in ctx.conversation_data["turns"]))
    edit = topic_photo(10, 115, "a", "corrected description", album="group", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    observed(order, edit.effective_message, "restart")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    (restart,) = restarts_of(ctx)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert order == ["late item", "help"]  # Its own place, before /help.
    assert restart.restarts == 1  # Within the cap.
    answers = album.message.shown() + first.message.shown() + second.message.shown() + edit.effective_message.shown()
    assert answers == ["Answer"]


@pytest.mark.parametrize(
    "edited",
    [
        "the-albums-caption",
        "the-albums-caption-after-a-restart",
        "another-late-items-caption",
        "an-album-before-a-clear",
    ],
)
async def test_an_edit_of_any_album_item_restarts_the_answer_a_late_item_of_it_holds(
    boot, make_update, topic_photo, monkeypatch, edited
):
    """An edit of any item of an album restarts the album's unsent answer, wherever it is held (rules 5, 6).

    An album was decided against: its own turn has finished. A late item of
    it mentioning the bot is being answered, its own message another item.
    An edit of the album's caption, or of another late item of it decided
    against too, sent before any reply, restarts that answer, which reads the
    edit; so too after a restart. Only an item of that album counts: an
    edit of an album sent before a /clear, which Telegram gave the same
    group, restarts nothing.
    """
    if edited == "the-albums-caption-after-a-restart":
        ctx, _ = await _declined_album_after_a_restart(boot, topic_photo, monkeypatch, ["Answer"] * 10)
    else:
        ctx = await boot(*(["Answer"] * 10))
        ctx.settings.agent_tools_enabled = False
        ctx.settings.album_wait = 0
        ctx.settings.debounce_max_restarts = 3
        judge(monkeypatch, lambda message_id, history: False)
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
        if edited == "an-album-before-a-clear":
            earlier = topic_photo(8, 108, "z", "old description", album="group")
            await bind_update(ctx, earlier)
            await handle_photo(earlier, handler(ctx))
            await asyncio.wait_for(held.pop(), 10)
            await clear_cmd(post(make_update, 9, "/clear"), handler(ctx))
        album = topic_photo(10, 110, "a", "old description", album="group")
        await bind_update(ctx, album)
        await handle_photo(album, handler(ctx))
        await asyncio.wait_for(held.pop(), 10)
        assert not album.message.shown()  # Decided against.
        if edited == "another-late-items-caption":
            other = topic_photo(11, 111, "b", "more context", album="group")
            await handle_photo(other, handler(ctx))
            assert not other.message.shown()  # Decided against too.
    late = topic_photo(12, 112, "c", "@testbot inspect", album="group")
    await bind_update(ctx, late)
    entered, release = hold_first_answer(monkeypatch)
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # The late item's answer, unsent.
    target, file = {"another-late-items-caption": (11, "b"), "an-album-before-a-clear": (8, "z")}.get(edited, (10, "a"))
    edit = topic_photo(target, 115, file, "corrected description", album="group", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(turn.filed_update is edit for turn in ctx.conversation_data["turns"]))  # Its place.
    restarted = bool(restarts_of(ctx))
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert late.message.shown() + edit.effective_message.shown() == ["Answer"]
    if edited == "an-album-before-a-clear":
        assert not restarted  # Not an item of this album: its answer goes on.
    else:
        calls = model_inputs(ctx, since)
        assert restarted and calls and all("corrected description" in call for call in calls)
        assert "inspect" in calls[-1]  # The late item's answer, restarted.


async def test_an_edit_restart_of_a_text_that_took_an_album_over_takes_a_late_item_of_it(
    boot, make_update, topic_photo, monkeypatch
):
    """A late album item yields to an edit restart holding its album anywhere in its batch (rules 5, 6).

    An album mentioning the bot is being answered when its sender's text
    takes it over; that answer is unsent. A settings control is queued, then
    a late item of the album mentioning the bot waits behind it. The album's
    caption is edited, which restarts the text's answer (its batch holds the
    album) behind the late item. The late item yields to that restart: one
    answer covers the text, the album as edited, and the late item.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.admin_user_ids = [99]
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "@testbot old description", album="group")
    await bind_update(ctx, album)
    entered, release = hold_answers(monkeypatch, 2)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered[0].wait(), 5)  # The album's answer, unsent.
    text = post(make_update, 11, "also explain", sender=album.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(text, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # Its sender's text took it over.
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 5)  # The text's answer, for both, unsent.
    control = post(make_update, 12, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    late = topic_photo(13, 113, "b", "@testbot another angle", album="group")
    tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.deferred)
    edit = topic_photo(10, 115, "a", "corrected description", album="group", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # The text's answer, restarted.
    since = len(ctx.bot_llm.received)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    answers = album.message.shown() + text.message.shown() + late.message.shown() + edit.effective_message.shown()
    assert answers == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all("corrected description" in call for call in calls)  # Never the album before the edit.
    assert "another angle" in calls[-1]  # The answer covers the late item too.


@pytest.mark.parametrize("restart_decided", ["for", "against"])
async def test_past_the_restart_cap_an_album_a_text_took_over_is_answered_twice(
    boot, make_update, topic_photo, monkeypatch, restart_decided
):
    """Past the restart cap a late item never yields to a text's edit restart holding its album (rule 3).

    With two restarts allowed, an album mentioning the bot is being answered
    when its sender's text takes it over; that answer is unsent. A settings
    control is queued, then three late items of the album mentioning the bot
    (once the control applied, each takes the one before it over: two
    restarts). The album's caption is edited, keeping its mention, which
    restarts the text's answer behind the late items. Yielding to that
    restart would take the late items' chain past the cap, so the last late
    item answers in its own place, from the album before the edit. The
    album's answer has then started: its caption's mention, as edited, is
    owed nothing (the late-item rule), so the text's restart is decided by
    the model, the album as edited shown as context only. Decided for, it
    answers, covering the album again, as edited: the album gets two answers,
    the cap working as designed (a guard of the behaviour before); decided
    against, the album keeps its one answer.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.admin_user_ids = [99]
    decisions = judge(monkeypatch, lambda message_id, history: restart_decided == "for")
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "@testbot old description", album="group")
    await bind_update(ctx, album)
    entered, release = hold_answers(monkeypatch, 2)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered[0].wait(), 5)  # The album's answer, unsent.
    text = post(make_update, 11, "also explain", sender=album.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(text, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # Its sender's text took it over.
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 5)  # The text's answer, for both, unsent.
    control = post(make_update, 12, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    lates = [topic_photo(id_, 100 + id_, f"f{id_}", f"@testbot angle {id_}", album="group") for id_ in (13, 14, 15)]
    for late in lates:
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, late.message.message_id)) is not None and turn.deferred)
    edit = album_edit(topic_photo, 10, 116, "a", "@testbot corrected description")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # The text's answer, restarted.
    since = len(ctx.bot_llm.received)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    late_answers = [late.message.shown() for late in lates]
    assert late_answers == [[], [], ["Answer"]]  # The last late item, in its own place.
    assert [message_id for message_id, _ in decisions] == [11]  # Only the text's restart is decided.
    restart_answers = album.message.shown() + text.message.shown() + edit.effective_message.shown()
    assert restart_answers == (["Answer"] if restart_decided == "for" else [])
    calls = model_inputs(ctx, since)
    assert any("angle 15" in call and "corrected description" not in call for call in calls)  # Before the edit.
    if restart_decided == "for":
        assert all(text in calls[-1] for text in ("corrected description", "also explain"))  # The text's restart.


def album_edit(topic_photo, message_id, update_id, file_id, caption):
    """An edit of an item of album "group", made just now."""
    edit = topic_photo(message_id, update_id, file_id, caption, album="group", edited=True)
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    return edit


async def test_an_edit_event_never_makes_an_album_before_a_clear_current(boot, make_update, topic_photo, monkeypatch):
    """An album a /clear forgot is not brought back by an event about it: its edit restarts nothing (rules 2, 3).

    An album is sent, then a /clear. Its item is edited (an edit event about it
    is recorded), and a new album of the same group mentioning the bot is
    being answered, with one restart allowed, when the old item is edited
    again. That edit is of an item before the line: it restarts nothing, and
    the new album's sender's follow-up takes its unsent answer over, one reply.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 1
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    old = topic_photo(8, 108, "a", "before", album="group")
    await bind_update(ctx, old)
    await handle_photo(old, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    await clear_cmd(post(make_update, 9, "/clear"), handler(ctx))
    await handle_edited_message(album_edit(topic_photo, 8, 120, "a", "edited after the clear"), handler(ctx))
    fresh = topic_photo(10, 121, "b", "@testbot inspect", album="group")
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    await handle_photo(fresh, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # The new album's answer, unsent.
    again = album_edit(topic_photo, 8, 122, "a", "edited again")
    tasks.append(asyncio.create_task(handle_edited_message(again, handler(ctx))))
    await until(lambda: any(turn.filed_update is again for turn in ctx.conversation_data["turns"]))
    assert restarts_of(ctx) == []  # Not an item of the new album.
    follow_up = post(make_update, 13, "@testbot look at this too", sender=fresh.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
    await until(lambda: turn_for(ctx, 13) is not None)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (fresh.message.shown(), again.edited_message.shown(), follow_up.message.shown()) == ([], [], ["Answer"])


@pytest.mark.parametrize("download", ["fails", "succeeds", "succeeds-but-saving-fails"])
async def test_an_edit_of_an_album_item_waits_for_a_late_item_still_downloading(
    boot, make_update, topic_photo, monkeypatch, download
):
    """An album edit never cancels a late item's download: it waits for it to store or fail (rule 5).

    An album was decided against; a late item of it mentioning the bot is
    downloading when the album's caption is edited. The edit does not
    restart the late item's answer meanwhile. Once the item is stored, its
    photo loaded or a failure marker in its place, the edit restarts its
    unsent answer, which reads the edit: one answer. If saving it fails, its
    error is reported, the one reply, and the edit restarts nothing.
    """
    from sector_ai.__main__ import error_handler

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "background", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    if download == "fails":
        downloading, finish = failing_ingestion(monkeypatch, 12, hold=True)
    elif download == "succeeds-but-saving-fails":
        downloading, finish = failing_save(monkeypatch, 12, hold=True)
    else:
        downloading, finish = _hold_the_nth_store(monkeypatch, 1)
    entered, release = hold_first_answer(monkeypatch)
    late = topic_photo(12, 112, "b", "@testbot inspect this download", album="group")

    async def dispatched():  # As the application runs a handler: an error it raises is replied to.
        try:
            await handle_photo(late, handler(ctx))
        except RuntimeError as error:
            context = handler(ctx)
            context.error = error
            await error_handler(late, context)

    tasks = [asyncio.create_task(dispatched())]
    await asyncio.wait_for(downloading.wait(), 5)  # The late item, downloading.
    edit = album_edit(topic_photo, 10, 115, "a", "background revised")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(turn.filed_update is edit for turn in ctx.conversation_data["turns"]))
    await settle_loop()
    assert restarts_of(ctx) == [] and not turn_for(ctx, 12).superseded  # Its download goes on.
    finish.set()
    if download != "succeeds-but-saving-fails":
        await until(lambda: restarts_of(ctx))  # Stored: its unsent answer, restarted.
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if download == "succeeds-but-saving-fails":
        assert late.message.shown()[0].startswith("Something went wrong")  # Its error, the one reply.
        assert edit.effective_message.shown() == [] and restarts_of(ctx) == []
        assert 12 not in message_ids(ctx.chat_message_history)
    else:
        assert late.message.shown() + edit.effective_message.shown() == ["Answer"]
        calls = model_inputs(ctx, since)
        assert calls and all("background revised" in call for call in calls)
        assert "inspect this download" in calls[-1]
        assert (FAILED_TO_LOAD in calls[-1]) is (download == "fails")


async def test_an_album_item_that_never_saved_connects_no_edit_to_what_took_it_over(
    boot, make_update, topic_photo, monkeypatch
):
    """A late album item that never saved counts for nothing: an album edit does not reach what took it over (rules 3, 5).

    An album was decided against. A late item of it is downloading when
    another member's question takes it over; it then fails to save (saving
    it fails: a failed download would be saved with a marker). With one
    restart allowed, an edit of the album's caption then restarts nothing, so
    the questioner's follow-up still takes the question's unsent answer
    over: one reply.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 1
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "background", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    downloading, fail = failing_save(monkeypatch, 12, hold=True)
    late = topic_photo(12, 112, "b", "soon to fail", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(downloading.wait(), 5)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    question = post(make_update, 13, "@testbot different question", sender=555)
    tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
    await until(lambda: turn_for(ctx, 12).superseded)  # The question took the late item over.
    fail.set()
    await asyncio.wait_for(entered.wait(), 5)  # The question's answer, unsent.
    assert 12 not in message_ids(ctx.chat_message_history)  # The late item never saved.
    edit = album_edit(topic_photo, 10, 115, "a", "corrected background")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(turn.filed_update is edit for turn in ctx.conversation_data["turns"]))
    assert restarts_of(ctx) == []  # Nothing of the album in the question's batch.
    follow_up = post(make_update, 16, "@testbot one more detail", sender=555)
    tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
    await until(lambda: turn_for(ctx, 16) is not None)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (question.message.shown(), follow_up.message.shown()) == ([], ["Answer"])


@pytest.mark.parametrize("then", ["a-question", "a-same-sender-follow-up", "another-late-item"])
async def test_an_album_edit_never_waits_on_a_turn_sent_after_it(boot, make_update, topic_photo, monkeypatch, then):
    """An album edit waiting for a late item's download never waits on, or restarts, a turn sent after it (rule 5).

    An album was decided against; a late item of it mentioning the bot is
    downloading when the album's caption is edited, and the edit waits for
    it. Meanwhile a turn sent after the edit takes the late item over: another
    member's question, the late item's sender's follow-up, or one more late
    item of the album. That turn waits behind the edit, which applies in its
    place without restarting it: nothing deadlocks, and its answer, the only
    one, reads the edit.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "background", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    downloading, finish = _hold_the_nth_store(monkeypatch, 1)
    late = topic_photo(12, 112, "b", "@testbot inspect this download", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(downloading.wait(), 5)  # The late item, downloading.
    edit = album_edit(topic_photo, 10, 115, "a", "background revised")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(turn.filed_update is edit for turn in ctx.conversation_data["turns"]))
    await settle_loop()  # The edit waits for the late item's download.
    if then == "a-question":
        later = post(make_update, 13, "@testbot different question", sender=555)
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
    elif then == "a-same-sender-follow-up":
        later = post(make_update, 13, "also check this", sender=late.message.from_user.id)
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
    else:
        later = topic_photo(13, 113, "c", "another angle", album="group")
        tasks.append(asyncio.create_task(handle_photo(later, handler(ctx))))
    await until(lambda: turn_for(ctx, 12).superseded)  # Sent after the edit, it took the late item over.
    since = len(ctx.bot_llm.received)
    finish.set()
    done, pending = await asyncio.wait(tasks, timeout=10)
    for task in pending:  # Deadlocked: fail, rather than hang.
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert not pending, [tasks.index(task) for task in pending]

    assert late.message.shown() + later.message.shown() + edit.effective_message.shown() == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all("background revised" in call for call in calls)  # Its answer reads the edit.
    assert "inspect this download" in calls[-1]


async def test_an_edit_never_restarts_an_answer_registered_after_its_place(boot, make_update, monkeypatch):
    """An edit restarts only an answer held ahead of its place: one registered after it reads the edit applied there (rule 5).

    A question to the bot is being answered when it is edited. The edit is
    slow to look for the answer to restart (held back here, as it would be
    waiting for a late album item to be stored): meanwhile another member's
    mention, sent after the edit, takes the question's unsent answer over.
    The edit then restarts nothing: it applies in its place, before the
    mention, whose answer reads it. One answer covers both, and no restart is
    spent.
    """
    import sector_ai.chat_events as chat_events_module

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    question = post(make_update, 10, "@testbot explain", sender=555)
    edit = edit_of(make_update, 10, 115, "@testbot explain in French")
    mention = post(make_update, 16, "@testbot also explain the details", sender=556)
    looks = asyncio.Event()
    find, restart = chat_events_module._turn_for_edit, chat_events_module.restart_of
    restarted = []

    async def looking(context, update, version, place):
        if update is edit:
            await looks.wait()
        return await find(context, update, version, place)

    def counted(update, context, turn, **kwargs):
        restarted.append(sorted(turn.message_ids))
        return restart(update, context, turn, **kwargs)

    monkeypatch.setattr(chat_events_module, "_turn_for_edit", looking)
    monkeypatch.setattr(chat_events_module, "restart_of", counted)
    await bind_update(ctx, question)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, unsent.
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(turn.filed_update is edit for turn in ctx.conversation_data["turns"]))  # Its place.
    tasks.append(asyncio.create_task(handle_message(mention, handler(ctx))))
    await until(lambda: turn_for(ctx, 10).superseded)  # Sent after the edit, the mention took the answer over.
    looks.set()
    await settle_loop()
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert restarted == []  # Nothing registered after the edit's place is restarted.
    shown = [update.effective_message.shown() for update in (question, edit, mention)]
    assert shown == [[], [], ["Answer"]]
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("explain in French", "also explain the details"))


async def test_an_album_edit_reaching_a_restart_registered_after_it_restarts_nothing(
    boot, make_update, topic_photo, monkeypatch
):
    """An album edit that finds a restart registered after its place restarts nothing: the restart reads it (rule 5).

    An album was decided against; a late item of it mentioning the bot is
    downloading when the album's caption is edited, and the edit waits for
    it. A second edit of that caption, sent after the first, finds the late
    item as it is stored, before the first edit looks again, and restarts its
    unsent answer in the second edit's place. The first edit restarts
    nothing: the restart, after it, reads both edits. One answer, restarted
    once (a guard of the behaviour before, where the first edit joined that
    restart as a correction).
    """
    import sector_ai.chat_events as chat_events_module

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "background", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    first = album_edit(topic_photo, 10, 115, "a", "background, first correction")
    second = album_edit(topic_photo, 10, 116, "a", "background, second correction")
    loaded, store, looks = asyncio.Event(), asyncio.Event(), asyncio.Event()
    load, save = agent_module._load_turn_media, SectorContext.save_user_message
    find, restart = chat_events_module._turn_for_edit, chat_events_module.restart_of
    restarted = []

    async def stored_once_released(settings, edits, media, **kwargs):
        loaded_media = await load(settings, edits, media, **kwargs)
        if media and media[0].message_id == 12:
            loaded.set()
            await store.wait()  # From here until it is stored, nothing awaits.
        return loaded_media

    def saving(self, message, **kwargs):
        if getattr(message, "message_id", None) == 12:
            looks.set()  # The second edit looks for its answer before the first looks again.
        return save(self, message, **kwargs)

    async def looking(context, update, version, place):
        if update is second:
            await looks.wait()
        return await find(context, update, version, place)

    def counted(update, context, turn, **kwargs):
        restarted.append((update, sorted(turn.message_ids), turn.ingests))
        return restart(update, context, turn, **kwargs)

    monkeypatch.setattr(agent_module, "_load_turn_media", stored_once_released)
    monkeypatch.setattr(SectorContext, "save_user_message", saving)
    monkeypatch.setattr(chat_events_module, "_turn_for_edit", looking)
    monkeypatch.setattr(chat_events_module, "restart_of", counted)
    late = topic_photo(12, 112, "b", "@testbot inspect this download", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(loaded.wait(), 5)  # The late item, downloaded, not stored yet.
    tasks.append(asyncio.create_task(handle_edited_message(first, handler(ctx))))
    await until(lambda: waiting_edit(ctx, first))  # For the late item to be stored.
    tasks.append(asyncio.create_task(handle_edited_message(second, handler(ctx))))
    await until(lambda: any(turn.filed_update is second for turn in ctx.conversation_data["turns"]))
    since = len(ctx.bot_llm.received)
    store.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert restarted == [(second, [12], True)]  # Only the second edit restarted: the late item's own answer.
    shown = late.message.shown() + first.effective_message.shown() + second.effective_message.shown()
    assert shown == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("first correction", "second correction"))


async def test_an_album_edit_waits_for_another_late_item_to_store_once_a_later_edit_took_the_first(
    boot, make_update, topic_photo, monkeypatch
):
    """An album edit reaching a late item still to be stored waits for it, though a restart sent after the edit holds the edited item (rule 5).

    An album was decided against; two late items of it, from two members,
    wait to be stored, and the album's caption is edited: the edit waits for
    the first late item. A second edit of the caption, sent after the first,
    restarts the first late item's answer as it is stored, before the first
    edit looks again; that restart holds the edited caption, but is after the
    first edit's place. The first edit then reaches the other late item
    through the album: it was reached through the album only (what holds the
    caption is after the edit), so the edit waits for it to be stored before
    restarting it, never restarting it mid-download.
    """
    import sector_ai.chat_events as chat_events_module

    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = False
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "background", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    first = album_edit(topic_photo, 10, 115, "a", "background, first correction")
    second = album_edit(topic_photo, 10, 116, "a", "background, second correction")
    loaded, store, looks = asyncio.Event(), asyncio.Event(), asyncio.Event()
    load, save = agent_module._load_turn_media, SectorContext.save_user_message
    find, restart = chat_events_module._turn_for_edit, chat_events_module.restart_of
    restarted = []

    async def stored_once_released(settings, edits, media, **kwargs):
        loaded_media = await load(settings, edits, media, **kwargs)
        if media and media[0].message_id == 12:
            loaded.set()
            await store.wait()  # From here until it is stored, nothing awaits.
        return loaded_media

    def saving(self, message, **kwargs):
        if getattr(message, "message_id", None) == 12:
            looks.set()  # The second edit looks for its answer before the first looks again.
        return save(self, message, **kwargs)

    async def looking(context, update, version, place):
        if update is second:
            await looks.wait()
        return await find(context, update, version, place)

    def counted(update, context, turn, **kwargs):
        restarted.append((update, sorted(turn.message_ids), turn.stored))
        return restart(update, context, turn, **kwargs)

    monkeypatch.setattr(agent_module, "_load_turn_media", stored_once_released)
    monkeypatch.setattr(SectorContext, "save_user_message", saving)
    monkeypatch.setattr(chat_events_module, "_turn_for_edit", looking)
    monkeypatch.setattr(chat_events_module, "restart_of", counted)
    one = topic_photo(12, 112, "b", "@testbot inspect this download", album="group")
    other = topic_photo(13, 113, "c", "another angle", album="group")
    other.message.from_user.id = 556  # Another member: it takes nothing over.
    tasks = [asyncio.create_task(handle_photo(one, handler(ctx)))]
    await asyncio.wait_for(loaded.wait(), 5)  # The first late item, downloaded, not stored yet.
    tasks.append(asyncio.create_task(handle_photo(other, handler(ctx))))
    await until(lambda: turn_for(ctx, 13) is not None)  # The other, waiting to be stored after it.
    tasks.append(asyncio.create_task(handle_edited_message(first, handler(ctx))))
    await until(lambda: waiting_edit(ctx, first))  # For the first late item to be stored.
    tasks.append(asyncio.create_task(handle_edited_message(second, handler(ctx))))
    await until(lambda: any(turn.filed_update is second for turn in ctx.conversation_data["turns"]))
    store.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    # Each restarted once stored: the first late item by the second edit, the
    # other by the first edit, once it had stored its own message.
    assert restarted == [(second, [12], True), (first, [13], True)]


@pytest.mark.parametrize("dropped_by", ["the-history-cap", "compaction"])
async def test_an_edit_of_an_album_caption_history_dropped_restarts_a_late_items_answer(
    boot, topic_photo, monkeypatch, dropped_by
):
    """An album edit reaches a late item's unsent answer though history no longer holds the edited item (rules 5, 6).

    An album is decided against; a late item of it mentioning the bot is
    being answered when the album's entry is dropped from history, by the
    history cap or by compaction (it is no message the answer holds). The
    album's caption is then edited: the item is still one the conversation
    ingested after the last reset, so the edit restarts the late item's
    unsent answer, which reads the edit (its correction carries the new
    caption): one answer.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = False
    if dropped_by == "the-history-cap":
        ctx.settings.compaction_max_messages = 1
    else:
        ctx.settings.compaction_keep_messages = 1
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "old description", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    late = topic_photo(12, 112, "b", "@testbot explain this", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Its answer, unsent.
    if dropped_by == "compaction":
        assert (await ctx.compact())["compacted"]
    assert message_ids(ctx.chat_message_history) == [12]  # The album's entry, dropped.
    edit = album_edit(topic_photo, 10, 115, "a", "corrected description")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(turn.filed_update is edit for turn in ctx.conversation_data["turns"]))  # Its place.
    await settle_loop()  # It looked for the answer to restart.
    restarted = restarts_of(ctx)
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert restarted  # The late item's answer, restarted.
    assert late.message.shown() + edit.effective_message.shown() == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("corrected description", "explain this"))


@pytest.mark.parametrize("autoreply", ["off-throughout", "turned-off-before-the-restart-decides"])
async def test_a_late_album_items_restarted_answer_respects_autoreply_off(
    boot, make_update, topic_photo, monkeypatch, autoreply
):
    """A late album item's restarted answer counts a mention only as an ordinary message does: not while autoreply is off (rules 6, 7).

    An album is decided against, and a late item of it is downloading when
    the album's caption is edited, which restarts the late item's answer
    once it is stored. With autoreply off throughout, the edit adds a
    mention: it does not count, and the model is not asked (a guard). Or the
    late item mentions the bot itself, stored while autoreply was on, and
    /autoreply turns it off before the restarted answer decides: decided now,
    that mention no longer counts either. Neither is answered.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    asked = []

    async def decision(*args, **kwargs):
        asked.append(kwargs.get("update"))
        return False

    monkeypatch.setattr(autoreply_module, "make_decision", decision)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "original caption", album="group")
    await bind_update(ctx, album)
    if autoreply == "off-throughout":
        ctx.chat_autoreply_mode = False
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    downloading, finish = _hold_the_nth_store(monkeypatch, 1)
    if autoreply == "off-throughout":
        late = topic_photo(12, 112, "b", "second view", album="group")
        revised = album_edit(topic_photo, 10, 116, "a", "@testbot compare these two views")
    else:
        late = topic_photo(12, 112, "b", "@testbot second view", album="group")
        revised = album_edit(topic_photo, 10, 116, "a", "compare these two views")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(downloading.wait(), 5)  # The late item, downloading.
    if autoreply != "off-throughout":
        switch = post(make_update, 14, "/autoreply")
        tasks.append(asyncio.create_task(autoreply_cmd(switch, handler(ctx))))
        await until(lambda: queued(ctx, switch))
    tasks.append(asyncio.create_task(handle_edited_message(revised, handler(ctx))))
    await until(lambda: waiting_edit(ctx, revised))  # For the late item to be stored.
    finish.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not ctx.chat_autoreply_mode
    assert album.message.shown() + late.message.shown() + revised.effective_message.shown() == []
    assert len(asked) == (0 if autoreply == "off-throughout" else 1)  # Only the album's, while autoreply was on.
    if autoreply != "off-throughout":
        assert switch.message.shown() == ["Autoreply mode is now disabled."]


@pytest.mark.parametrize("edit", ["adds-a-mention", "adds-no-mention"])
async def test_a_mention_edited_into_an_albums_caption_addresses_the_bot_for_its_late_item(
    boot, make_update, topic_photo, monkeypatch, edit
):
    """A mention edited into an album's caption addresses the bot for a late item of it whose answer the edit restarts (rules 6, 7).

    After a /clear, an album is decided against. While a late item of it is
    downloading, an edit adds a mention of the bot to the album's caption.
    Once the late item is stored, the edit restarts its unsent answer, which
    answers without asking the model: an album is one message, any caption
    of it addresses the bot, and its batch holds that caption, as edited. An
    edit adding no mention restarts it too, and the model decides, against (a
    guard of the behaviour before).
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    decisions = judge(monkeypatch, lambda message_id, history: False)
    reset = post(make_update, 8, "/clear")
    await bind_update(ctx, reset)
    await clear_cmd(reset, handler(ctx))
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "original caption", album="group")
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    downloading, finish = _hold_the_nth_store(monkeypatch, 1)
    late = topic_photo(12, 112, "b", "second view", album="group")
    caption = "compare these two views" if edit == "adds-no-mention" else "@testbot compare these two views"
    revised = album_edit(topic_photo, 10, 115, "a", caption)
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(downloading.wait(), 5)  # The late item, downloading.
    tasks.append(asyncio.create_task(handle_edited_message(revised, handler(ctx))))
    await until(lambda: waiting_edit(ctx, revised))  # For the late item to be stored.
    since = len(ctx.bot_llm.received)
    finish.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    shown = album.message.shown() + late.message.shown() + revised.effective_message.shown()
    judged = [message_id for message_id, _ in decisions]
    if edit == "adds-no-mention":
        assert shown == [] and judged == [10, 12]
        return
    assert shown == ["Answer"] and judged == [10]  # Owed to the mention: not judged.
    calls = model_inputs(ctx, since)
    assert calls and all(text in calls[-1] for text in ("@testbot compare these two views", "second view"))


async def declined_after_a_clear(ctx, make_update, topic_photo):
    """After a /clear, an album of one photo (message 10, group ``group``), decided against."""
    reset = post(make_update, 8, "/clear")
    await bind_update(ctx, reset)
    await clear_cmd(reset, handler(ctx))
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "original caption", album="group")
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    return album


@pytest.mark.parametrize("autoreply", ["on", "off"])
async def test_a_mention_edited_into_a_declined_albums_caption_addresses_the_bot_for_a_later_late_item(
    boot, make_update, topic_photo, monkeypatch, autoreply
):
    """A late album item is addressed by a mention its album's caption carries in history, edited in before it came (rules 6, 7).

    After a /clear, an album is decided against, and its caption is then
    edited to mention the bot. A late photo of it, mentioning nothing, is
    answered without asking the model: an album is one message, and any
    caption of it, as history holds it, addresses the bot. Judged under the
    autoreply mode in force: with autoreply turned off before it, the mention
    does not count, and the late photo is decided as any message (a guard).
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    decisions = judge(monkeypatch, lambda message_id, history: False)
    album = await declined_after_a_clear(ctx, make_update, topic_photo)
    revised = album_edit(topic_photo, 10, 111, "a", "@testbot compare both views")
    await handle_edited_message(revised, handler(ctx))
    if autoreply == "off":
        ctx.chat_autoreply_mode = False
    late = topic_photo(12, 112, "c", "second angle", album="group")
    await handle_photo(late, handler(ctx))

    shown = album.message.shown() + revised.effective_message.shown() + late.message.shown()
    judged = [message_id for message_id, _ in decisions]
    if autoreply == "off":
        assert shown == [] and judged == [10, 12]
    else:
        assert shown == ["Answer"] and judged == [10]  # Owed to the album's mention: not judged.


async def test_an_album_mention_carries_to_the_follow_up_that_took_its_late_item_over(
    boot, make_update, topic_photo, monkeypatch
):
    """A batch holding a late album item is addressed by a mention in that album, whoever's message leads it (rules 3, 6, 7).

    After a /clear, an album is decided against. While a late item of it is
    being stored, an edit adds a mention of the bot to the album's caption,
    and the late item's sender sends a text, which takes the late item over
    before the edit applies. The text's batch holds the late item, whose
    album now mentions the bot: one answer, the model not asked.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    decisions = judge(monkeypatch, lambda message_id, history: False)
    album = await declined_after_a_clear(ctx, make_update, topic_photo)
    storing, resume = _hold_the_nth_store(monkeypatch, 1)
    late = topic_photo(12, 112, "b", "another view", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(storing.wait(), 5)  # The late item, being stored.
    revised = album_edit(topic_photo, 10, 115, "a", "@testbot compare")
    tasks.append(asyncio.create_task(handle_edited_message(revised, handler(ctx))))
    await until(lambda: waiting_edit(ctx, revised))
    follow_up = post(make_update, 16, "side by side", sender=late.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
    await until(lambda: turn_for(ctx, 12).superseded)  # The text took the late item over.
    resume.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    shown = [text for update in (album, late, revised, follow_up) for text in update.effective_message.shown()]
    assert shown == ["Answer"]
    assert [message_id for message_id, _ in decisions] == [10]  # The text's batch, owed to the album's mention.


async def test_an_answered_albums_mention_never_addresses_the_bot_for_a_later_batch(
    boot, make_update, topic_photo, monkeypatch
):
    """An album whose answer started has spent its mention: a later batch holding a late item of it is decided as usual (rules 6, 7).

    An album mentioning the bot is being answered when a settings control is
    queued behind it. Its sender sends a text, then a late item of the album:
    both wait for the control. The album's answer goes out, and the late item
    takes the text over. Its batch holds more than the album, so it is no
    context: it is decided by the model, which declines. The album's mention,
    answered once, answers nothing again.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.admin_user_ids = [99]
    decisions = judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "@testbot look at this", album="group")
    await bind_update(ctx, album)
    entered, release = hold_first_answer(monkeypatch)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # The album's answer, preparing: nothing sent.
    control = post(make_update, 11, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    follow_up = post(make_update, 12, "also, unrelated: lunch at noon")
    tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.deferred)
    late = topic_photo(13, 113, "b", "another view", album="group")
    tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
    await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.deferred)
    assert turn_for(ctx, 13).late_album_item  # Admitted while the album was unanswered.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Answer"]  # The album's mention, answered.
    assert follow_up.message.shown() + late.message.shown() == []
    assert [message_id for message_id, _ in decisions] == [13]  # The later batch, decided by the model.


@pytest.mark.parametrize("album", ["answered", "decided-against"])
async def test_a_decision_shows_an_answered_albums_items_as_context_only(
    boot, make_update, topic_photo, monkeypatch, album
):
    """In a decision, an album whose answer started is context only, never part of what is decided (rule 6).

    An album mentioning the bot is answered while its sender's text and a late
    item of it wait behind a settings control; the late item then takes the
    text over and is decided by the model. The prompt shows the album's
    caption under a context-only label, never as the same album as the
    latest. A late item of an album decided against still reads it as the
    same album as the latest (a guard).
    """
    from sector_ai.engagement import ALBUM_PREFIX

    ctx = await boot()
    decide_against(ctx)
    album_settings(ctx)
    ctx.settings.admin_user_ids = [99]
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    late = topic_photo(13, 113, "b", "another view", album="group")
    if album == "decided-against":
        await declined_album(ctx, topic_photo, held, 10, "original-caption", "group")
        await handle_photo(late, handler(ctx))
    else:
        first = topic_photo(10, 110, "a", "@testbot original-caption", album="group")
        await bind_update(ctx, first)
        entered, release = hold_first_answer(monkeypatch)
        await handle_photo(first, handler(ctx))
        tasks = [asyncio.create_task(held.pop())]
        await asyncio.wait_for(entered.wait(), 5)  # The album's answer, preparing: nothing sent.
        control = post(make_update, 11, "/system Be brief")
        tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
        await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
        follow_up = post(make_update, 12, "also, unrelated: lunch at noon")
        tasks.append(asyncio.create_task(handle_message(follow_up, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, 12)) is not None and turn.deferred)
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, 13)) is not None and turn.deferred)
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 15)
        assert first.message.shown() == ["Answer"]  # The album's answer, started and sent.

    (caption,) = [content for content in decision_prompts(ctx)[-1] if "original-caption" in content]
    if album == "answered":
        assert caption.startswith("Items of an album already answered (album 1; context only, not part of this")
        assert not caption.startswith(ALBUM_PREFIX)
    else:
        assert caption.startswith(ALBUM_PREFIX)
    assert late.message.shown() == []


async def wait_behind_an_albums_answer(ctx, make_update, topic_photo, monkeypatch, caption, *others):
    """An album (message 10, group ``group``) being answered, a settings control queued behind it, then ``others`` in order, each waiting for the control.

    ``others``: (message, handler) pairs.
    Returns the album and the tasks to gather once ``release`` is set.
    """
    ctx.settings.admin_user_ids = [99]
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", caption, album="group")
    await bind_update(ctx, album)
    entered, release = hold_first_answer(monkeypatch)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered.wait(), 5)  # The album's answer, preparing: nothing sent.
    control = post(make_update, 11, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    for update, handle in others:
        tasks.append(asyncio.create_task(handle(update, handler(ctx))))
        message_id = update.effective_message.message_id
        await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.deferred)
    return album, release, tasks


async def test_a_late_items_own_mention_owes_nothing_once_its_album_was_answered(
    boot, make_update, topic_photo, monkeypatch
):
    """A late item's own mention is a caption of its album: once the album's answer started, it owes nothing (rule 6).

    An album is decided for, and its answer writes a note with an external
    tool, while its sender's unrelated text and a late photo of the album
    mentioning the bot wait behind a settings control. The late photo then
    takes the text over: its mention, which the album's answer covered,
    forces nothing, and the batch is decided by the model, against. The note
    is written once.
    """
    from unittest.mock import AsyncMock

    from langchain_core.messages import AIMessage

    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    writes = []

    async def write(arguments):
        writes.append(arguments["text"])
        return {"status": "success", "result": "saved"}

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, write, 30)
    model = ToolModel(
        responses=[
            tool_call("mcp_notes__write", identifier="first", text="buy eggs"),
            AIMessage("Saved."),
            tool_call("mcp_notes__write", identifier="second", text="buy eggs"),
            AIMessage("Saved."),
        ]
    )
    model.received = []
    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))
    monkeypatch.setattr(SectorContext, "maybe_compact", AsyncMock())
    ctx = await boot(model=model)
    album_settings(ctx)
    ctx.settings.agent_tools_enabled = True
    ctx.settings.mcp_config = "configured"
    ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 10)  # Only the album, for.
    text = post(make_update, 12, "lunch at noon")
    late = topic_photo(13, 113, "b", "@testbot another view of the same note", album="group")
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "save a note: buy eggs",
        (text, handle_message),
        (late, handle_photo),
    )
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Saved."] and writes == ["buy eggs"]  # Written once.
    assert text.message.shown() + late.message.shown() == []
    assert [message_id for message_id, _ in decisions] == [10, 13]  # The batch, decided by the model.


async def test_an_answered_album_makes_no_batch_holding_a_late_item_of_it_decidable(
    boot, make_update, make_document, topic_photo, monkeypatch
):
    """An answered album's captions make nothing decidable: a batch holding a late item of it is judged on its other messages (rule 6).

    An album mentioning the bot is answered while its sender's captionless
    document and a captionless late video of the album wait behind a settings
    control. The late video then takes the document over: neither has
    anything to judge, and the album, answered, is context only, so the
    model is never asked (``autoreply.should_respond``, not stubbed), and
    nothing more is sent.
    """
    from sector_ai.images import handle_video

    ctx = await boot()
    album_settings(ctx)
    answer_if_decision_reads(ctx, "look at this")  # Were it asked, it would answer.
    document = post(make_update, 12, None, document=make_document())
    video = post(make_update, 13, None)
    video.message.media_group_id = "group"
    video.message.video = SimpleNamespace(file_unique_id="v", file_id="v", width=64, height=64, duration=5)
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot look at this",
        (document, handle_document),
        (video, handle_video),
    )
    assert turn_for(ctx, 13).late_album_item
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Answer"]
    assert decision_prompts(ctx) == []  # The album was addressed; the batch, never decidable.
    assert document.message.shown() + video.message.shown() == []


async def test_a_late_item_that_never_saved_brings_no_album_into_its_batch(boot, make_update, topic_photo, monkeypatch):
    """Only a late item that saved brings its album in: one whose saving failed passes no mention on (rules 5, 6).

    An album is decided against, and its caption then edited to mention the
    bot. A late item of it fails to save, and its sender's text took it over
    meanwhile: the text's batch holds nothing of the album, so it is decided
    by the model, against.
    """
    ctx = await boot(*(["Answer"] * 10))
    album_settings(ctx)
    decisions = judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original", "group")
    await handle_edited_message(album_edit(topic_photo, 10, 111, "f10", "@testbot a question"), handler(ctx))
    loading, release = failing_save(monkeypatch, 12, hold=True)
    late = topic_photo(12, 112, "b", "another view", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(loading.wait(), 5)  # The late item, loading: its saving will fail.
    text = post(make_update, 13, "lunch at noon", sender=late.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(text, handler(ctx))))
    await until(lambda: turn_for(ctx, 12).superseded)  # The text took it over.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert 12 not in message_ids(ctx.chat_message_history)  # Never saved.
    assert text.message.shown() == []
    assert [message_id for message_id, _ in decisions] == [10, 13]  # The text, decided by the model.


async def test_a_corrected_caption_reading_as_the_no_text_marker_is_a_caption(boot, make_update, topic_photo):
    """A correction's text is the user's, whatever it reads: one that reads as the no-text marker is a caption (rule 6).

    An album is decided against, and its caption corrected to read exactly
    "[non-text message edited]"; the history cap then drops its entry. A
    captionless late video of it is decided with that caption, not ruled
    out as having none to judge, and answered.
    """
    from sector_ai.chat_events import NO_EDITED_TEXT
    from sector_ai.images import handle_video

    ctx = await boot()
    album_settings(ctx)
    ctx.settings.compaction_max_messages = 2
    decide_against(ctx)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original", "group")
    await handle_edited_message(album_edit(topic_photo, 10, 111, "f10", NO_EDITED_TEXT), handler(ctx))
    late = post(make_update, 12, None)
    late.message.video = SimpleNamespace(file_unique_id="clip", file_id="clip", width=32, height=32, duration=4)
    late.message.media_group_id = "group"
    answer_if_decision_reads(ctx, NO_EDITED_TEXT)
    decided = len(decision_prompts(ctx))
    await handle_video(late, handler(ctx))

    assert 10 not in message_ids(ctx.chat_message_history)  # The album's entry, dropped by the cap.
    assert len(decision_prompts(ctx)) - decided == 1  # Decided, with the album's caption.
    assert late.message.shown() == ["Answer"]


async def test_a_late_item_of_an_answered_album_is_context_only_for_every_purpose(
    boot, make_update, make_document, topic_photo, monkeypatch
):
    """Once its album's answer started, a late item counts only as context, for every purpose (rule 6).

    One late photo of an album, mentioning the bot, walked through each path.
    Another member's question, the album sender's captionless document and
    the late photo wait behind a settings control while the album is
    answered; then, tried again:

    - takeover: the photo's mention takes the question nothing over; only
      its sender's document combines with it (a burst);
    - settlement: its mention, saved, owes the batch nothing (``_owed``);
    - addressing: it does not address the bot (``agent.decide``);
    - eligibility: its caption makes the batch nothing to decide, the
      document having nothing to judge (``autoreply.should_respond``, not
      stubbed), so the model is never asked about it.

    The question keeps its own decision, for, and is answered.
    """
    ctx = await boot()
    album_settings(ctx)
    answer_if_decision_reads(ctx, "Could someone explain this?")
    question = post(make_update, 12, "Could someone explain this?", sender=555)
    document = post(make_update, 13, None, document=make_document())
    late = topic_photo(14, 114, "b", "@testbot another view", album="group")
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot look at this",
        (question, handle_message),
        (document, handle_document),
        (late, handle_photo),
    )
    item = turn_for(ctx, 14)
    assert item.late_album_item and item.sender_id == turn_for(ctx, 13).sender_id != 555
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Answer"]
    assert [turn.message_ids for turn in item.replaced] == [{13}]  # Its sender's document only.
    assert item.addressed_ids == {14}  # Its mention, saved: owed nothing.
    assert len(decision_prompts(ctx)) == 1  # The question's own; never the photo's batch.
    assert question.message.shown() == ["Answer"]
    assert document.message.shown() + late.message.shown() == []


async def test_a_late_items_own_caption_makes_no_batch_decidable_once_its_album_was_answered(
    boot, make_update, make_document, topic_photo, monkeypatch
):
    """A late item of an answered album is context only: its own caption makes no batch decidable (rule 6).

    An album asking, with a mention, to save a note is answered, writing it
    with an external tool, while its sender's captionless document and a late
    video of the album captioned with the same request wait behind a settings
    control. The video then takes the document over: its caption is one of
    the album, which that answer covered, and the document has nothing to
    judge, so the model is never asked (``autoreply.should_respond``, not
    stubbed): the note is written once.
    """
    from unittest.mock import AsyncMock

    from langchain_core.messages import AIMessage

    from sector_ai.images import handle_video
    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    writes = []

    async def write(arguments):
        writes.append(arguments["text"])
        return {"status": "success", "result": "saved"}

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, write, 30)
    model = ToolModel(
        responses=[
            tool_call("mcp_notes__write", identifier="first", text="buy eggs"),
            AIMessage("Saved."),
            AIMessage('{"result":true}'),  # Were the batch decided: for.
            tool_call("mcp_notes__write", identifier="second", text="buy eggs"),
            AIMessage("Saved."),
        ]
    )
    model.received = []
    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))
    monkeypatch.setattr(SectorContext, "maybe_compact", AsyncMock())
    ctx = await boot(model=model)
    album_settings(ctx)
    ctx.settings.agent_tools_enabled = True
    ctx.settings.mcp_config = "configured"
    ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
    document = post(make_update, 12, None, document=make_document())
    video = post(make_update, 13, None)
    video.message.media_group_id = "group"
    video.message.caption = "save my note: buy eggs"
    video.message.video = SimpleNamespace(file_unique_id="v", file_id="v", width=64, height=64, duration=5)
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot save my note: buy eggs",
        (document, handle_document),
        (video, handle_video),
    )
    assert turn_for(ctx, 13).late_album_item
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Saved."] and writes == ["buy eggs"]  # Written once.
    assert decision_prompts(ctx) == []  # The batch: nothing to decide.
    assert document.message.shown() + video.message.shown() == []


async def test_a_late_items_spent_mention_takes_no_other_members_message_over(
    boot, make_update, topic_photo, monkeypatch
):
    """A late item of an answered album is context only: its mention is no reason to combine (rule 6).

    An album mentioning the bot is being answered while another member's
    question and a late photo of the album mentioning the bot wait behind a
    settings control. Tried again once the control applied, after the
    album's answer started, the photo's mention takes nothing over: the
    question keeps its own decision, for, and is answered.
    """
    ctx = await boot(*(["Answer"] * 5))
    album_settings(ctx)
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 12)
    question = post(make_update, 12, "Could someone explain this?", sender=555)
    late = topic_photo(13, 113, "b", "@testbot another view", album="group")
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot look at this",
        (question, handle_message),
        (late, handle_photo),
    )
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Answer"]
    assert [message_id for message_id, _ in decisions] == [12]  # Its own decision.
    assert question.message.shown() == ["Answer"] and late.message.shown() == []


@pytest.mark.parametrize("text", ["lunch at noon", "@testbot lunch at noon"])
async def test_an_edit_restart_owes_nothing_for_a_late_items_spent_mention(
    boot, make_update, topic_photo, monkeypatch, text
):
    """However an edit of it reads, a late item of an answered album owes an edit restart nothing (rule 6).

    An album mentioning the bot is answered while its sender's text and a
    late photo of the album mentioning the bot wait behind a settings
    control; the photo takes the text over. Its batch is decided for (or,
    the text mentioning the bot, answered on that mention). While that
    answer is unsent, the photo's caption is corrected, still mentioning the
    bot (and the text's mention is withdrawn). The restart is owed nothing:
    the model decides the batch again, against, and nothing more is sent.
    """
    ctx = await boot(*(["Answer"] * 10))
    album_settings(ctx)
    ctx.settings.admin_user_ids = [99]
    verdicts = {13: [True, False]} if text == "lunch at noon" else {13: [False]}
    decisions = judge(monkeypatch, lambda message_id, history: verdicts[message_id].pop(0))
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    entered, release = hold_answers(monkeypatch, 2)
    album = topic_photo(10, 110, "a", "@testbot look", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered[0].wait(), 5)  # The album's answer, preparing.
    control = post(make_update, 11, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    message = post(make_update, 12, text)
    late = topic_photo(13, 113, "b", "@testbot another view", album="group")
    for update, handle in ((message, handle_message), (late, handle_photo)):
        tasks.append(asyncio.create_task(handle(update, handler(ctx))))
        message_id = update.effective_message.message_id
        await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.deferred)
    release[0].set()  # The album's answer is sent.
    await asyncio.wait_for(entered[1].wait(), 10)  # The batch's answer, preparing: nothing sent.
    assert album.message.shown() == ["Answer"]
    edits = [album_edit(topic_photo, 13, 120, "b", "@testbot another view, corrected")]
    if text != "lunch at noon":
        edits.insert(0, edit_of(make_update, 12, 119, "lunch at noon"))
    for edit in edits:
        tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
        await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    # Decided again by the model on the restart: never answered on the spent mention.
    assert [message_id for message_id, _ in decisions] == [13] * (2 if text == "lunch at noon" else 1)
    assert message.message.shown() + late.message.shown() == []
    assert [shown for edit in edits for shown in edit.effective_message.shown()] == []


async def test_a_late_item_of_an_answered_album_in_a_batch_is_labelled_context_only(
    boot, make_update, topic_photo, monkeypatch
):
    """A late item of an answered album in a batch is context only: the decision is never asked about it (rule 6).

    An album asking, with a mention, to save a note is answered, writing it
    with an external tool, while its sender's text, a late photo of the album
    captioned with the same request, and the sender's follow-up wait behind a
    settings control. The follow-up then leads the batch: the photo is shown
    as its album's items are, context only, never as part of what is decided
    about; only the text is. A model answering what it is asked about decides
    against, and the note is written once.
    """
    from langchain_core.messages import AIMessage

    from sector_ai.engagement import ANSWERED_ALBUM_PREFIX, BATCH_PREFIX
    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    writes = []

    async def write(arguments):
        writes.append(arguments["text"])
        return {"status": "success", "result": "saved"}

    class Model(ToolModel):
        """Decides for only if the request is among what it is asked to decide about."""

        def _generate(self, messages, *args, **kwargs):
            texts = [message.content for message in messages if isinstance(message.content, str)]
            if any("Latest incoming message" in text for text in texts):
                asked = any(text.startswith(BATCH_PREFIX) and "save the note" in text for text in texts)
                self.responses.insert(0, AIMessage('{"result":true}' if asked else '{"result":false}'))
            return super()._generate(messages, *args, **kwargs)

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, write, 30)
    model = Model(
        responses=[
            tool_call(tool.name, identifier="first", text="buy eggs"),
            AIMessage("Saved."),
            tool_call(tool.name, identifier="second", text="buy eggs"),
            AIMessage("Saved."),
        ]
    )
    model.received = []
    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))
    ctx = await boot(model=model)
    album_settings(ctx)
    ctx.settings.agent_tools_enabled = True
    ctx.settings.mcp_config = "configured"
    ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
    text = post(make_update, 12, "lunch tomorrow")
    late = topic_photo(13, 113, "b", "save the note, another view", album="group")
    follow = post(make_update, 14, "noon")
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot save the note: buy eggs",
        (text, handle_message),
        (late, handle_photo),
        (follow, handle_message),
    )
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Saved."] and writes == ["buy eggs"]  # Written once.
    assert follow.message.shown() + text.message.shown() + late.message.shown() == []
    prompt = decision_prompts(ctx)[-1]
    (item,) = [content.splitlines()[0] for content in prompt if "another view" in content]
    (caption,) = [content.splitlines()[0] for content in prompt if "save the note: buy eggs" in content]
    assert item == caption == ANSWERED_ALBUM_PREFIX.format(number=1).rstrip("\n")  # As its album's items.
    (asked,) = [content for content in prompt if "lunch tomorrow" in content]
    assert asked.startswith(BATCH_PREFIX)  # The text is still decided about.


async def late_item_batch_decided_for(ctx, make_update, topic_photo, monkeypatch, leader):
    """A batch holding a late item of an answered album, decided for by the model, its answer held unsent.

    An album mentioning the bot is answered while its sender's question, a
    late photo of the album (no mention) and, with ``leader`` 14, the
    sender's follow-up wait behind a settings control. The batch, led by
    ``leader`` (13: the late photo), is decided for, once; every later
    decision is against. Returns the decisions, the tasks, the batch's
    answer's release, and the batch's messages.
    """
    ctx.settings.admin_user_ids = [99]
    approved = []

    def verdict(message_id, history):
        if message_id != leader or approved:
            return False
        approved.append(message_id)
        return True

    decisions = judge(monkeypatch, verdict)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    entered, release = hold_answers(monkeypatch, 2)
    album = topic_photo(10, 110, "a", "@testbot look at this", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(entered[0].wait(), 5)  # The album's answer, preparing.
    control = post(make_update, 11, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    batch = [
        (post(make_update, 12, "Could someone explain the bus timetable?"), handle_message),
        (topic_photo(13, 113, "b", "extra album view", album="group"), handle_photo),
    ]
    if leader == 14:
        batch.append((post(make_update, 14, "for Monday"), handle_message))
    for update, handle in batch:
        tasks.append(asyncio.create_task(handle(update, handler(ctx))))
        message_id = update.effective_message.message_id
        await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.deferred)
    release[0].set()  # The album's answer is sent.
    await asyncio.wait_for(entered[1].wait(), 10)  # The batch's answer, preparing: nothing sent.
    assert album.message.shown() == ["Answer"] and approved == [leader]
    assert [message_id for message_id, _ in decisions] == [leader]
    assert turn_for(ctx, leader).decided_ids >= {12, 13}
    return decisions, tasks, release[1], [update for update, _ in batch]


async def test_a_decision_on_a_batch_led_by_a_late_item_of_an_answered_album_still_counts(
    boot, make_update, topic_photo, monkeypatch
):
    """The late-item rule voids a late item's own mention, never a decision on its batch (rules 3, 6).

    A late photo of an answered album leads a batch holding its sender's
    question, which the model decides to answer. The sender's follow-up then
    takes the batch over, unedited: that decision still counts, so the batch
    is answered without deciding again.
    """
    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    decisions, tasks, release, batch = await late_item_batch_decided_for(ctx, make_update, topic_photo, monkeypatch, 13)
    follow = post(make_update, 14, "for Monday")
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await until(lambda: turn_for(ctx, 13).superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert [message_id for message_id, _ in decisions] == [13]  # Not decided again.
    assert follow.message.shown() == ["Answer"]
    assert [shown for update in batch for shown in update.message.shown()] == []


async def test_a_mention_edited_into_a_late_item_of_an_answered_album_is_owed_nothing_by_any_holder(
    boot, make_update, topic_photo, monkeypatch
):
    """A late item of an answered album owes nothing for its own mention, whichever turn holds it (rule 6).

    A text leads a batch holding its sender's question and a late photo of an
    answered album, decided for by the model, its answer unsent. The photo's
    caption is then edited to mention the bot, which restarts the batch (the
    restart, led by the text, holds the photo), and the question is edited to
    need no reply. The restart owes nothing for the photo's mention: its
    decision being stale, it decides again, against, and nothing is sent.
    """
    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    decisions, tasks, release, batch = await late_item_batch_decided_for(ctx, make_update, topic_photo, monkeypatch, 14)
    edit = album_edit(topic_photo, 13, 118, "b", "@testbot extra album view")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))
    restart = next(turn for turn in ctx.conversation_data["turns"] if not turn.ingests)
    withdrawn = edit_of(make_update, 12, 119, "I found the timetable; no reply needed.")
    tasks.append(asyncio.create_task(handle_edited_message(withdrawn, handler(ctx))))
    await until(lambda: any(withdrawn in turn.edit_updates for turn in ctx.conversation_data["turns"]))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert 13 in restart.addressed_ids and not restart.late_album_item  # The photo's mention, held by the text's.
    assert [message_id for message_id, _ in decisions] == [14, 14]  # Decided again, against.
    assert [shown for update in (*batch, edit, withdrawn) for shown in update.effective_message.shown()] == []


async def test_a_texts_own_mention_is_owed_in_a_batch_led_by_a_late_item_of_an_answered_album(
    boot, make_update, topic_photo, monkeypatch
):
    """The late-item rule voids a late item's own mention only: a text of its batch keeps its own (rules 5, 6).

    A late photo of an answered album leads a batch holding its sender's
    question, decided for by the model, its answer unsent. The question is
    then edited to mention the bot, which restarts the batch (the restart, a
    late item's, holds the question too). The question's mention is its own:
    owed, the batch is answered without deciding again.
    """
    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    decisions, tasks, release, batch = await late_item_batch_decided_for(ctx, make_update, topic_photo, monkeypatch, 13)
    edit = edit_of(make_update, 12, 119, "@testbot Could someone explain the bus timetable?")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))
    restart = next(turn for turn in ctx.conversation_data["turns"] if not turn.ingests)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert restart.late_album_item and restart.message_ids == {12, 13}
    assert [message_id for message_id, _ in decisions] == [13]  # Owed: not decided again.
    assert [shown for update in (*batch, edit) for shown in update.effective_message.shown()] == ["Answer"]


async def test_a_window_known_late_items_spent_mention_owes_its_senders_burst_nothing(
    boot, make_update, topic_photo, monkeypatch
):
    """The late-item rule holds for an album known only by its window, after a restart (rule 6).

    After a restart a declined album is known only by its straggler window.
    A first late item mentioning the bot is answered (the album's answer);
    while it prepares, a settings control is queued, then the sender's
    unrelated text and a second late item mentioning the bot wait behind it.
    Retried after the album's answer committed, the second item takes the
    text over (a burst). Settlement, reading the window's saved mark, owes
    nothing for its spent mention: the model decides the batch, against, and
    nothing more is sent.
    """
    ctx, _ = await _declined_album_after_a_restart(boot, topic_photo, monkeypatch, ["Answer"] * 6)
    ctx.settings.admin_user_ids = [99]
    ctx.settings.autoreply_history_messages = 0
    decisions = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch)
    first = topic_photo(11, 111, "b", "@testbot first question", album="group")
    await bind_update(ctx, first)
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is False
    tasks = [asyncio.create_task(handle_photo(first, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # The first late item's answer, preparing: nothing sent.
    control = post(make_update, 12, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    text = post(make_update, 13, "ok then")
    late = topic_photo(14, 114, "c", "@testbot another view", album="group")
    for update, handle in ((text, handle_message), (late, handle_photo)):
        tasks.append(asyncio.create_task(handle(update, handler(ctx))))
        message_id = update.effective_message.message_id
        await until(lambda: (turn := turn_for(ctx, message_id)) is not None and turn.deferred)
    item = turn_for(ctx, 14)
    assert item.late_album_item and item.album_turn is None and item.album_window is not None
    assert item.sender_id == turn_for(ctx, 13).sender_id
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert first.message.shown() == ["Answer"]
    assert ctx.conversation_data["album_expiries"]["group"]["answered"] is True
    assert [turn.message_ids for turn in item.replaced] == [{13}]  # Its sender's text: a burst.
    assert [message_id for message_id, _ in decisions] == [14]  # Decided by the model, not owed.
    assert text.message.shown() + late.message.shown() == []


async def test_a_decision_made_before_its_album_was_answered_no_longer_counts(
    boot, make_update, topic_photo, monkeypatch
):
    """A decision that judged an album's item before another answer covered the album is stale (rules 5, 6).

    An album is declined. One sender's late photo of it is decided for while
    the album is still unanswered; its answer prepares, nothing sent. Another
    sender's late photo of the album arrives, then the first sender's
    follow-up, which takes the first photo over (a burst), cancelling its
    unsent answer. The second photo then answers the album. The follow-up's
    batch holds the first photo, now an item of an answered album: the
    decision on it judged it as part of what to answer, so it no longer
    counts, and the follow-up is decided on its own (against). The album
    keeps its one answer.
    """
    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    decisions = judge(monkeypatch, lambda message_id, history: message_id in (12, 13))
    await declined_album(ctx, topic_photo, held, 10, "original caption", "group")
    entered, release = hold_answers(monkeypatch, 1)
    first = topic_photo(12, 112, "b", "another view", album="group")
    first.message.from_user.id = 51
    tasks = [asyncio.create_task(handle_photo(first, handler(ctx)))]
    await asyncio.wait_for(entered[0].wait(), 5)  # Decided for, preparing: nothing sent.
    assert turn_for(ctx, 12).decided_on == 12
    second = topic_photo(13, 113, "c", "a third view", album="group")
    second.message.from_user.id = 52
    tasks.append(asyncio.create_task(handle_photo(second, handler(ctx))))
    await until(lambda: turn_for(ctx, 13) is not None)
    follow = post(make_update, 14, "for Monday", sender=51)
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await until(lambda: turn_for(ctx, 12).superseded)
    assert not turn_for(ctx, 13).superseded
    release[0].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert second.message.shown() == ["Answer"]  # The album's one answer.
    assert first.message.shown() + follow.message.shown() == []
    assert [message_id for message_id, _ in decisions] == [10, 12, 13, 14]  # The follow-up, decided on its own.


@pytest.mark.parametrize("leader", [13, 14])
async def test_a_mention_edited_into_an_answered_albums_own_caption_is_owed_nothing_by_any_holder(
    boot, make_update, topic_photo, monkeypatch, leader
):
    """The late-item rule covers every item of an answered album, its own caption too (rule 6).

    A batch holding a late photo of an answered album and its sender's
    question, led by the photo (13) or by the sender's follow-up (14), is
    decided for by the model, its answer unsent. The album's own caption,
    already answered, is then edited to mention the bot, which restarts the
    batch (the restart holds the caption), and the question is edited to
    need no reply. The caption's mention is owed nothing: the restart, its
    decision stale, decides again, against, and nothing is sent.
    """
    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    decisions, tasks, release, batch = await late_item_batch_decided_for(
        ctx, make_update, topic_photo, monkeypatch, leader
    )
    edit = album_edit(topic_photo, 10, 118, "a", "@testbot look at this corrected view")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))
    restart = next(turn for turn in ctx.conversation_data["turns"] if not turn.ingests)
    withdrawn = edit_of(make_update, 12, 119, "I found the timetable; no reply needed.")
    tasks.append(asyncio.create_task(handle_edited_message(withdrawn, handler(ctx))))
    await until(lambda: any(withdrawn in turn.edit_updates for turn in ctx.conversation_data["turns"]))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert 10 in restart.message_ids and 10 in restart.addressed_ids  # The caption's mention, held by the restart.
    assert [message_id for message_id, _ in decisions] == [leader, leader]  # Decided again, against.
    assert [shown for update in (*batch, edit, withdrawn) for shown in update.effective_message.shown()] == []


async def test_an_answered_albums_own_caption_in_a_batch_is_labelled_context_only(
    boot, make_update, topic_photo, monkeypatch
):
    """Every item of an answered album in a batch is context only: its own caption too is never asked about (rule 6).

    A batch led by a late photo of an answered album, holding its sender's
    question, is decided for, its answer unsent. The album's own caption is
    corrected, which restarts the batch (the restart holds the caption), and
    the sender's follow-up takes the restart over. The decision on the
    follow-up shows the corrected caption, and the late photo, as the
    answered album's items, context only, never as part of the batch to
    decide about.
    """
    from sector_ai.engagement import ANSWERED_ALBUM_PREFIX, BATCH_PREFIX

    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    _, tasks, release, _ = await late_item_batch_decided_for(ctx, make_update, topic_photo, monkeypatch, 13)
    monkeypatch.setattr(agent_module, "should_respond", autoreply_module.should_respond)
    decide_against(ctx)
    edit = album_edit(topic_photo, 10, 118, "a", "corrected already answered request")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: any(not turn.ingests for turn in ctx.conversation_data["turns"]))
    restart = next(turn for turn in ctx.conversation_data["turns"] if not turn.ingests)
    follow = post(make_update, 19, "lunch at noon")
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await until(lambda: restart.superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    prompt = decision_prompts(ctx)[-1]
    context_only = ANSWERED_ALBUM_PREFIX.format(number=1).rstrip("\n")
    captions = ("corrected already answered request", "extra album view")
    labels = {text: [part.splitlines()[0] for part in prompt if text in part] for text in captions}
    assert labels == dict.fromkeys(captions, [context_only])  # One album, context only.
    (asked,) = [part for part in prompt if "bus timetable" in part]
    assert asked.startswith(BATCH_PREFIX)  # The question is still decided about.
    assert follow.message.shown() == []


async def test_a_batch_member_that_never_saved_is_never_asked_about(boot, make_update, topic_photo, monkeypatch):
    """A message whose saving failed is in no input: the decision on a batch holding it never shows it (rules 5, 6).

    An album asking, with a mention, to save a note is answered, writing it
    with an external tool, while a late photo of the album, captioned with
    the same request, and its sender's follow-up wait behind a settings
    control. The photo fails to save; the follow-up takes it over. The
    decision on the follow-up never shows the photo, under any label: a model
    answering what it is asked about decides against, and the note is
    written once.
    """
    from langchain_core.messages import AIMessage

    from sector_ai.engagement import BATCH_PREFIX
    from sector_ai.tools import AgentTool
    from tests.test_agent import ToolModel, tool_call

    phrase = "same note: buy eggs"
    writes = []

    async def write(arguments):
        writes.append(arguments["text"])
        return {"status": "success", "result": "saved"}

    class Model(ToolModel):
        """Decides for only if the request is among what it is asked to decide about."""

        def _generate(self, messages, *args, **kwargs):
            texts = [message.content for message in messages if isinstance(message.content, str)]
            if any("Latest incoming message" in text for text in texts):
                asked = any(text.startswith(BATCH_PREFIX) and phrase in text for text in texts)
                self.responses.insert(0, AIMessage('{"result":true}' if asked else '{"result":false}'))
            return super()._generate(messages, *args, **kwargs)

    tool = AgentTool("mcp_notes__write", "Write a note", {"type": "object"}, write, 30)
    responses = []
    for identifier in ("first", "second"):
        responses += [tool_call(tool.name, identifier=identifier, text="buy eggs"), AIMessage("Answer")]
    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))
    ctx = await boot(model=Model(responses=responses))
    album_settings(ctx)
    ctx.settings.agent_tools_enabled = True
    ctx.settings.mcp_config = "configured"
    ctx.bot_data["mcp_registry"] = SimpleNamespace(tools_for_chat=AsyncMock(return_value=[tool]))
    failing_save(monkeypatch, 13)
    late = topic_photo(13, 113, "b", phrase, album="group")
    follow = post(make_update, 14, "lunch at noon")
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot save note: buy eggs",
        (late, handle_photo),
        (follow, handle_message),
    )
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Answer"] and writes == ["buy eggs"]  # Written once.
    assert 13 not in message_ids(ctx.chat_message_history)  # Never saved.
    (prompt,) = decision_prompts(ctx)  # The follow-up's.
    assert [part for part in prompt if phrase in part] == []  # Never shown.
    assert follow.message.shown() + late.message.shown() == []


async def test_an_edit_of_an_album_item_that_never_saved_is_no_caption_of_its_album(boot, topic_photo, monkeypatch):
    """An album's captions are its saved items': an edit of an item whose saving failed addresses nothing (rule 6).

    An album's first item fails to save; a late item of it, which took it
    over, saves and is decided against. The never-saved item is then edited
    to mention the bot. A later late item of the album is decided by the
    model, against: no caption of the album history holds mentions the bot.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 4
    decisions = judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(10, 110, "a", "first caption", album="group")
    await bind_update(ctx, first)
    loading, failing = failing_save(monkeypatch, 10, hold=True)
    await handle_photo(first, handler(ctx))
    flush = asyncio.create_task(held.pop())
    await asyncio.wait_for(loading.wait(), 5)
    late = topic_photo(11, 111, "b", "another caption", album="group")
    handling = asyncio.create_task(handle_photo(late, handler(ctx)))
    await until(lambda: turn_for(ctx, 10).superseded)  # The late item took the album over.
    failing.set()
    await asyncio.wait_for(asyncio.gather(flush, handling), 10)
    assert message_ids(ctx.chat_message_history) == [11] and not late.message.shown()  # Only the late item saved.
    await handle_edited_message(album_edit(topic_photo, 10, 114, "a", "@testbot not saved"), handler(ctx))
    final = topic_photo(12, 115, "c", "ordinary caption", album="group")
    await handle_photo(final, handler(ctx))

    assert final.message.shown() == []
    assert [message_id for message_id, _ in decisions][-1] == 12  # Decided by the model, not addressed.


async def test_a_correction_read_as_an_album_caption_is_its_whole_text(boot, topic_photo):
    """A correction stands for its album item's caption only whole: never its excerpt, which may end mid-word (rule 6).

    An album is decided against, and its caption corrected to 591 characters
    then "@testbotanyone": the correction's excerpt ends at "@testbot". The
    history cap then drops the album's entry. A late item's decision reads
    the correction whole, as the same album: it mentions no one, so the
    model decides, against.
    """
    from sector_ai.engagement import ALBUM_PREFIX

    ctx = await boot()
    decide_against(ctx)
    album_settings(ctx)
    ctx.settings.compaction_max_messages = 2
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "first caption", "group")
    caption = "x" * 591 + " @testbotanyone"
    assert caption[:600].endswith("@testbot")
    await handle_edited_message(album_edit(topic_photo, 10, 111, "f10", caption), handler(ctx))
    late = topic_photo(12, 112, "b", "late caption", album="group")
    decided = len(decision_prompts(ctx))
    await handle_photo(late, handler(ctx))

    assert 10 not in message_ids(ctx.chat_message_history)  # The album's entry, dropped by the cap.
    (prompt,) = decision_prompts(ctx)[decided:]  # The late item's decision.
    (correction,) = [content for content in prompt if "@testbotanyone" in content]
    assert correction.startswith(ALBUM_PREFIX)
    assert late.message.shown() == []


async def test_an_external_reply_is_no_reply_to_the_bot_for_an_albums_late_item(
    boot, make_update, topic_photo, monkeypatch
):
    """Only a direct reply to the bot addresses it for an album's late item: an external reply's origin does not (rules 6, 7).

    An album quotes a message of the bot from another chat (an external
    reply, its origin the bot). It is decided by the model, against, and so
    is a late item of it, never answered without asking. A direct reply to
    the bot is recorded as one on the entry built for it.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    decisions = judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    bot = SimpleNamespace(id=ctx.bot.id, is_bot=True, username="testbot")
    album = topic_photo(10, 110, "a", "what do you think of this", album="group")
    album.message.external_reply = SimpleNamespace(
        message_id=77,
        chat=SimpleNamespace(id=-1002, type="supergroup", title="Elsewhere"),
        origin=SimpleNamespace(type="user", date=None, sender_user=bot),
    )
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    late = topic_photo(12, 112, "b", "second view", album="group")
    await handle_photo(late, handler(ctx))

    assert album.message.shown() + late.message.shown() == []
    assert [message_id for message_id, _ in decisions] == [10, 12]  # Both decided by the model.
    answer = make_update(text="an earlier answer", message_id=5, thread_id=7).message
    answer.from_user = bot
    direct = post(make_update, 14, "and this one?", reply_to_message=answer)
    assert ctx.make_user_message(direct.message).additional_kwargs.get("replies_to_bot")


def decision_prompts(ctx) -> list[list[str]]:
    """Each relevance decision's prompt, as the contents of its messages."""
    return [
        [message.content for message in call if isinstance(message.content, str)]
        for call in ctx.bot_llm.received
        if any("Latest incoming message" in str(message.content) for message in call)
    ]


def decide_against(ctx):
    """Every relevance decision is against; any other call is answered."""
    from langchain_core.messages import AIMessage

    def responses():
        while True:
            last = str([message.content for message in ctx.bot_llm.received[-1]])
            yield AIMessage(content='{"result":false}' if "Latest incoming message" in last else "Answer")

    ctx.bot_llm.messages = responses()


async def declined_album(ctx, topic_photo, held, message_id, caption, group):
    """An album of one photo, decided against."""
    album = topic_photo(message_id, message_id + 100, f"f{message_id}", caption, album=group)
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()


def hold_the_decision_on(monkeypatch, message_id) -> asyncio.Event:
    """The relevance decision on ``message_id`` waits until its turn is cancelled (taken over)."""
    decide = agent_module.should_respond
    entered = asyncio.Event()

    async def held(update, context):
        if update.effective_message.message_id == message_id:
            entered.set()
            await asyncio.Future()
        return await decide(update, context)

    monkeypatch.setattr(agent_module, "should_respond", held)
    return entered


@pytest.mark.parametrize("batch", ["a-text-took-the-late-item-over", "late-items-of-two-albums"])
async def test_only_the_latests_own_album_is_labelled_the_same_album_as_the_latest(
    boot, make_update, topic_photo, monkeypatch, batch
):
    """In a decision, only the latest message's own album is "the same album as the latest"; another has a label of its own (rule 6).

    With recent history left out, a late item of album A is being decided
    when its sender's next message takes it over: a text, or a late item of
    album B. The decision reads album A's caption labelled as an album a
    message of the batch belongs to, never as the latest's own; album B's
    caption, when the latest is an item of it, is labelled as the same album
    as the latest. Each album is kept apart under its own label.
    """
    from sector_ai.engagement import ALBUM_PREFIX, BATCH_ALBUM_PREFIX

    ctx = await boot()
    decide_against(ctx)
    ctx.settings.album_wait = 0
    ctx.settings.autoreply_history_messages = 0
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original-A", "A")
    if batch == "late-items-of-two-albums":
        await declined_album(ctx, topic_photo, held, 11, "original-B", "B")
    entered = hold_the_decision_on(monkeypatch, 12)
    late = topic_photo(12, 112, "aa", "late-A", album="A")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Being decided.
    if batch == "a-text-took-the-late-item-over":
        latest = post(make_update, 13, "and the weather tomorrow?", sender=late.message.from_user.id)
        tasks.append(asyncio.create_task(handle_message(latest, handler(ctx))))
    else:
        latest = topic_photo(13, 113, "bb", "late-B", album="B")
        tasks.append(asyncio.create_task(handle_photo(latest, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    prompt = decision_prompts(ctx)[-1]
    (album_a,) = [content for content in prompt if "original-A" in content]
    assert album_a.startswith(BATCH_ALBUM_PREFIX.format(number=1))
    if batch == "a-text-took-the-late-item-over":
        assert not any(content.startswith(ALBUM_PREFIX) for content in prompt)
    else:
        (album_b,) = [content for content in prompt if "original-B" in content]
        assert album_b.startswith(ALBUM_PREFIX) and "original-A" not in album_b


async def test_the_album_item_whose_edit_restarted_a_decision_keeps_its_own_albums_label(
    boot, topic_photo, monkeypatch
):
    """The album item whose edit restarts a decision is labelled with its own album, never as the latest's (rule 6).

    With recent history left out, a late item of album A is being decided
    when its sender's late item of album B takes it over. While that is
    decided, album A's caption is corrected, which restarts it. The new
    decision reads the corrected caption under album A's own label; only
    album B's caption is the same album as the latest.
    """
    from sector_ai.engagement import ALBUM_PREFIX, BATCH_ALBUM_PREFIX

    ctx = await boot()
    decide_against(ctx)
    ctx.settings.album_wait = 0
    ctx.settings.autoreply_history_messages = 0
    ctx.settings.debounce_max_restarts = 6
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original-A", "A")
    await declined_album(ctx, topic_photo, held, 11, "original-B", "B")
    entered = {12: asyncio.Event(), 13: asyncio.Event()}
    decide = agent_module.should_respond

    async def first_decision_held(update, context):
        event = entered.get(update.effective_message.message_id)
        if event is not None and not event.is_set():
            event.set()
            await asyncio.Future()  # Until taken over or restarted.
        return await decide(update, context)

    monkeypatch.setattr(agent_module, "should_respond", first_decision_held)
    tasks = []
    for message_id, group in ((12, "A"), (13, "B")):
        late = topic_photo(message_id, 100 + message_id, f"{group}{message_id}", f"late-{group}", album=group)
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await asyncio.wait_for(entered[message_id].wait(), 5)  # Being decided.
    corrected = topic_photo(10, 120, "f10", "corrected-A", album="A", edited=True)
    tasks.append(asyncio.create_task(handle_edited_message(corrected, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    prompt = decision_prompts(ctx)[-1]
    assert any("late-B" in content and "Latest incoming" in content for content in prompt)
    (album_b,) = [content for content in prompt if "original-B" in content]
    assert album_b.startswith(ALBUM_PREFIX)
    (album_a,) = [content for content in prompt if "corrected-A" in content]
    assert album_a.startswith(BATCH_ALBUM_PREFIX.format(number=1)), album_a


def album_settings(ctx):
    """Albums flush at once, decisions read no recent history, and no tools."""
    ctx.settings.album_wait = 0
    ctx.settings.autoreply_history_messages = 0
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.agent_tools_enabled = False


def answer_if_decision_reads(ctx, text):
    """A relevance decision is for answering only if its prompt reads ``text``; any other call is answered."""
    from langchain_core.messages import AIMessage

    def responses():
        while True:
            prompt = model_inputs(ctx)[-1]
            if "Latest incoming message" not in prompt:
                yield AIMessage(content="Answer")
            else:
                yield AIMessage(content='{"result":true}' if text in prompt else '{"result":false}')

    ctx.bot_llm.messages = responses()


@pytest.mark.parametrize("late", ["after-an-earlier-late-item", "after-a-restart", "a-captionless-video"])
async def test_a_late_album_items_decision_reads_every_item_of_its_album(boot, make_update, topic_photo, late):
    """A late album item is decided about with every item of its album that history holds (rule 6).

    With recent history left out of the decision, an album is decided
    against. Then a late item of it is decided against too, and a second late
    item's decision reads both their captions; or the bot restarts within the
    album's straggler window, and a late item's decision reads the album's
    caption, its items known from the window saved with it; or a late video
    with no caption arrives, and is decided about with the album's caption,
    not ruled out without one. Each reads the caption, marked as the same
    album as the latest, and is answered.
    """
    from sector_ai.engagement import ALBUM_PREFIX
    from sector_ai.images import handle_album_item

    ctx = await boot()
    decide_against(ctx)
    album_settings(ctx)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original-caption", "group")
    wanted = "original-caption"
    if late == "after-an-earlier-late-item":
        wanted = "earlier-late-caption"
        earlier = topic_photo(11, 111, "b", wanted, album="group")
        await handle_photo(earlier, handler(ctx))
        assert not earlier.message.shown()  # Decided against, as a message of its own.
    elif late == "after-a-restart":
        ctx = await boot()
        album_settings(ctx)
    item = topic_photo(12, 112, "c", "late-caption", album="group")
    if late == "a-captionless-video":
        item = post(make_update, 12, None)
        item.message.video = SimpleNamespace(file_id="clip", file_unique_id="clip", width=32, height=32, duration=4)
        item.message.media_group_id = "group"
    await bind_update(ctx, item)
    answer_if_decision_reads(ctx, wanted)
    decided = len(decision_prompts(ctx))
    await handle_album_item(item, handler(ctx))

    (prompt,) = decision_prompts(ctx)[decided:]  # The late item's decision.
    (caption,) = [content for content in prompt if wanted in content]
    assert caption.startswith(ALBUM_PREFIX)
    assert item.message.shown() == ["Answer"]
    if late == "after-a-restart":
        assert ctx.conversation_data["album_expiries"]["group"]["message_ids"] == [10, 12]  # Saved with its window.


async def test_a_late_album_items_redecision_reads_a_correction_whose_item_left_history(boot, topic_photo, monkeypatch):
    """A late album item's decision reads an item history no longer holds as its latest correction (rules 5, 6).

    With history capped at one message and recent history left out of the
    decision, an album is decided against, and a late item of it is decided
    for and being answered, the album's entry already dropped by the cap.
    The album's caption is corrected: history holds the correction as an edit
    event. It restarts the late item's answer, and the new decision reads the
    correction, as the same album as the latest. One answer.
    """
    from sector_ai.engagement import ALBUM_PREFIX

    ctx = await boot('{"result":false}', '{"result":true}')  # The album's decision, then the late item's.
    album_settings(ctx)
    ctx.settings.compaction_max_messages = 1
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original-caption", "group")
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    late = topic_photo(12, 112, "c", "second angle", album="group")
    task = asyncio.create_task(handle_photo(late, handler(ctx)))
    await asyncio.wait_for(entered.wait(), 5)  # Being answered: nothing sent yet.
    assert not any("original-caption" in str(item.content) for item in ctx.chat_message_history)  # Dropped.
    corrected = album_edit(topic_photo, 10, 115, "a", "corrected-caption")
    editing = asyncio.create_task(handle_edited_message(corrected, handler(ctx)))
    await until(lambda: restarts_of(ctx))
    answer_if_decision_reads(ctx, "corrected-caption")
    release.set()
    await asyncio.wait_for(asyncio.gather(task, editing), 10)

    (correction,) = [content for content in decision_prompts(ctx)[-1] if "corrected-caption" in content]
    assert correction.startswith(ALBUM_PREFIX) and '"message_edited"' in correction
    assert late.message.shown() + corrected.effective_message.shown() == ["Answer"]


@pytest.mark.parametrize("entry", ["an-album-entry", "a-batch-entry", "a-recent-history-entry"])
async def test_no_picture_in_a_decision_is_marked_attached(boot, make_update, topic_photo, monkeypatch, entry):
    """The relevance decision is text only: no picture in it is marked as attached, whatever entry shows it (rules 3, 6).

    With pictures attached natively, a stored photo is shown in a decision as
    a late item's album (recent history off), as an earlier message of the
    batch (a photo its sender's next message took over while it was being
    decided), or in recent history (a photo decided against, then another
    member's text). Its marker never says "attached": no image goes with a
    decision.
    """
    ctx = await boot()
    decide_against(ctx)
    ctx.settings.album_wait = 0
    ctx.settings.default_model_vision = True
    ctx.settings.autoreply_history_messages = 8 if entry == "a-recent-history-entry" else 0
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if entry == "an-album-entry":
        await declined_album(ctx, topic_photo, held, 10, "original caption", "group")
        await handle_photo(topic_photo(12, 112, "b", "second view", album="group"), handler(ctx))
    elif entry == "a-batch-entry":
        entered = hold_the_decision_on(monkeypatch, 10)
        photo = topic_photo(10, 110, "a", "look at this")
        await bind_update(ctx, photo)
        tasks = [asyncio.create_task(handle_photo(photo, handler(ctx)))]
        await asyncio.wait_for(entered.wait(), 5)  # Being decided.
        later = post(make_update, 11, "what do you all think", sender=photo.message.from_user.id)
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
    else:
        photo = topic_photo(10, 110, "a", "look at this")
        await bind_update(ctx, photo)
        await handle_photo(photo, handler(ctx))
        await handle_message(post(make_update, 11, "what do you all think", sender=556), handler(ctx))

    stored = [item for item in ctx.chat_message_history if item.additional_kwargs.get("images")]
    assert stored and stored[0].additional_kwargs["images"][0].get("data")  # Attached to the answer, if any.
    prompt = decision_prompts(ctx)[-1]
    assert any("[photo" in content for content in prompt)
    assert not any(": attached" in content for content in prompt), [c for c in prompt if ": attached" in c]


@pytest.mark.parametrize("decision", ["its-own", "again-after-an-album-caption-edit"])
async def test_a_late_album_items_decision_reads_its_album_whatever_recent_history_holds(
    boot, topic_photo, monkeypatch, decision
):
    """A relevance decision on a late album item reads its album's captions as history holds them, with no recent history (rule 6).

    With recent history left out of the decision prompt, an album is decided
    against, and a late item of it is judged as a message of its own: its
    decision reads the album's caption too, marked as the same album. Found
    worth answering, its answer is unsent when the album's caption is edited:
    the bot decides again, and that decision reads the corrected caption,
    which is what makes it answer.
    """
    from langchain_core.messages import AIMessage

    from sector_ai.engagement import ALBUM_PREFIX

    ctx = await boot()
    prompts = []

    def responses():
        while True:
            prompt = str([message.content for message in ctx.bot_llm.received[-1]])
            if "Latest incoming message" not in prompt:
                yield AIMessage(content="Answer")
                continue
            prompts.append(prompt)
            if len(prompts) == 1:  # The album.
                verdict = False
            elif decision == "its-own":
                verdict = "original caption" in prompt
            else:
                verdict = len(prompts) == 2 or "CORRECTED VIEW" in prompt
            yield AIMessage(content='{"result":true}' if verdict else '{"result":false}')

    ctx.bot_llm.messages = responses()
    ctx.settings.album_wait = 0
    ctx.settings.autoreply_history_messages = 0
    ctx.settings.debounce_max_restarts = 4
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "original caption", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    late = topic_photo(12, 112, "b", "second view", album="group")
    if decision == "its-own":
        await handle_photo(late, handler(ctx))

        assert ALBUM_PREFIX.strip() in prompts[1] and "original caption" in prompts[1]
        assert late.message.shown() == ["Answer"]
        return
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Found worth answering: its answer, unsent.
    edit = album_edit(topic_photo, 10, 115, "a", "CORRECTED VIEW")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # Its answer, restarted.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert len(prompts) == 3 and "CORRECTED VIEW" in prompts[2]  # Decided again, on the album as edited.
    assert late.message.shown() + edit.effective_message.shown() == ["Answer"]


@pytest.mark.parametrize("judged", ["worth-answering-then-not", "worth-answering-again", "not-worth-answering"])
async def test_an_album_caption_edit_makes_a_decision_on_a_late_item_of_it_stale(
    boot, make_update, topic_photo, monkeypatch, judged
):
    """A decision on a late album item judged its album: an edit of the album's caption before the reply makes the bot decide again (rules 5, 6).

    An album is decided against. A late item of it, judged as a message of
    its own, is found worth answering, and its answer is being prepared when
    the album's caption is edited. The edit restarts the answer, and the bot
    decides again, on the album as edited: it answers once, reading the
    edit, or not at all. A late item found not worth answering has no answer
    left to restart: the edit changes nothing (a guard of the behaviour
    before).
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 4
    decisions = []

    async def should_respond(update, context):
        message_id = update.effective_message.message_id
        edited = any("never mind" in str(item.content) for item in context.chat_message_history)
        decisions.append((message_id, edited))
        if message_id == 10:
            return False  # The album.
        if edited:
            return judged == "worth-answering-again"
        return judged != "not-worth-answering"

    monkeypatch.setattr(agent_module, "should_respond", should_respond)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    album = topic_photo(10, 110, "a", "original caption", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    assert not album.message.shown()  # Decided against.
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    late = topic_photo(12, 112, "b", "second view", album="group")
    revised = album_edit(topic_photo, 10, 115, "a", "original caption, never mind")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    if judged == "not-worth-answering":
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        await handle_edited_message(revised, handler(ctx))

        assert decisions == [(10, False), (12, False)]
        assert album.message.shown() + late.message.shown() + revised.effective_message.shown() == []
        return
    await asyncio.wait_for(entered.wait(), 5)  # Found worth answering: its answer, unsent.
    tasks.append(asyncio.create_task(handle_edited_message(revised, handler(ctx))))
    await until(lambda: restarts_of(ctx))  # The late item's answer, restarted.
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert decisions == [(10, False), (12, False), (12, True)]  # Decided again, on the album as edited.
    shown = album.message.shown() + late.message.shown() + revised.effective_message.shown()
    if judged == "worth-answering-then-not":
        assert shown == []
        return
    assert shown == ["Answer"]
    calls = model_inputs(ctx, since)
    assert calls and "never mind" in calls[-1]


@pytest.mark.parametrize("command", ["/chat", "/html"])
@pytest.mark.parametrize("delivery", ["after-it-was-sent", "after-a-clear-and-a-restart"])
async def test_a_usage_reply_is_not_sent_again_on_redelivery(boot, make_update, command, delivery):
    """A command's usage reply takes its update's receipt: a redelivery, after a restart too, is not answered again (rule 1).

    Once sent, a second delivery of the same update is not answered twice; once
    a /clear cancelled it (retiring its update), a delivery after a restart
    does not bring it back.
    """
    ctx = await boot()
    bare = post(make_update, 10, command)
    reset = post(make_update, 11, "/clear")
    handle = chat_cmd if command == "/chat" else html_cmd
    usage = "Please enter your message to me." if command == "/chat" else "No prompt provided."
    await bind_update(ctx, bare)
    if delivery == "after-it-was-sent":
        await handle(bare, handler(ctx))
        assert bare.message.shown() == [usage]
        await handle(bare, handler(ctx))
        assert bare.message.shown() == [usage]
        return
    async with ctx.conversation_lock:  # A busy topic: the command waits.
        task = asyncio.create_task(handle(bare, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("turns"))
        cleared = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    await asyncio.wait_for(asyncio.gather(task, cleared), 10)
    assert bare.message.shown() == []
    restored = await boot()
    await bind_update(restored, bare)
    await handle(bare, handler(restored))

    assert bare.message.shown() == []


async def test_an_edit_moving_an_albums_caption_keeps_its_files_in_the_decision(
    boot, make_update, make_document, monkeypatch
):
    """An album's files stay in the decision when an edit moves its caption-bearing item (rules 5, 6).

    An album of two files, each captioned, is decided and its answer
    prepares; then the first file's caption is removed, so the second item
    carries the album's first caption. The restarted decision reads the
    album's entry, stored under its first item, with both files' text.
    """
    ctx = await boot('{"result":true}', '{"result":false}', "Spare", "Spare")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    ctx.settings.autoreply_history_messages = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)

    def item(message_id, caption, word):
        document = make_document(file_unique_id=f"id{message_id}", file_name=f"doc{message_id}.txt", data=word)
        update = post(make_update, message_id, None, caption=caption, document=document)
        update.message.media_group_id = "docs"
        return update

    first, second = item(10, "Question one", b"OTTER SECRET"), item(11, "Question two", b"PANDA SECRET")
    await bind_update(ctx, first)
    entered, _ = hold_first_answer(monkeypatch)
    for update in (first, second):
        await handle_document(update, handler(ctx))
    flush = asyncio.create_task(held.pop())
    await asyncio.wait_for(entered.wait(), 5)  # Decided; the answer preparing.
    edit = item(10, None, b"OTTER SECRET")
    edit.update_id = 130
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    await asyncio.wait_for(handle_edited_message(edit, handler(ctx)), 10)
    await asyncio.wait_for(flush, 10)

    decisions = ["\n".join(str(entry.content) for entry in prompt) for prompt in ctx.bot_llm.received[:2]]
    assert all("OTTER SECRET" in prompt and "PANDA SECRET" in prompt for prompt in decisions)
    assert "Question two" in decisions[1] and "Question one" not in decisions[1]


@pytest.mark.parametrize("between", [False, True], ids=["nothing-between", "another-persons-message-after-it"])
async def test_an_edit_adding_a_mention_to_a_message_already_taken_over_combines_what_is_before_it(
    boot, make_update, monkeypatch, between
):
    """A mention an edit adds to a message its sender's follow-up took over combines what is unanswered before it (rule 3, 5).

    Another member's question waits; a person writes twice, the second
    message taking the first over. The first is then edited to mention the
    bot, while all still wait: the batch now holds a mention, which takes the
    question over, and one answer covers all three. A message from someone
    else sent after the mention is not before it: it is decided on its own.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    question = post(make_update, 10, "First question?", sender=333)
    first = post(make_update, 11, "Second question?")
    other = post(make_update, 12, "Unrelated remark", sender=555)
    follow = post(make_update, 13, "More details")
    edit = edit_of(make_update, 11, 114, "@testbot second question?")
    decisions = judge(monkeypatch, lambda message_id, history: True)
    await bind_update(ctx, question)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: everything waits.
        for update in (question, first, other, follow) if between else (question, first, follow):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await until(lambda: turn_for(ctx, 11).superseded)
        await handle_edited_message(edit, handler(ctx))
        await settle_loop()
        assert turn_for(ctx, 10).superseded  # Combined into the batch now.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() + first.message.shown() == []
    assert follow.message.shown() == ["Answer"]
    assert [message_id for message_id, _ in decisions] == ([12] if between else [])
    assert other.message.shown() == (["Answer"] if between else [])


def _hold_the_nth_store(monkeypatch, nth):
    """The ``nth`` message stored waits, mid-storing, until ``resume`` is set (``storing`` is set as it waits)."""
    storing, resume = asyncio.Event(), asyncio.Event()
    load = agent_module._load_turn_media
    loads = []

    async def slow_load(*args, **kwargs):
        loads.append(args)
        if len(loads) == nth:
            storing.set()
            await resume.wait()
        return await load(*args, **kwargs)

    monkeypatch.setattr(agent_module, "_load_turn_media", slow_load)
    return storing, resume


@pytest.mark.parametrize(
    "case", ["combined-decides-yes", "combined-decides-no", "its-own-mention-is-owed", "then-a-clear"]
)
async def test_a_withdrawn_mention_leaves_a_message_already_saved_combined(boot, make_update, monkeypatch, case):
    """The documented limit: once a taken-over message was saved into the combined batch, the combining stands (rule 3).

    Another member's question waits; a mention combines it. The topic frees
    up: the question is saved, as taken over, and its turn is done; the
    mention is still being saved. The mention is then edited away. The
    question is not released: one combined answer covers it, decided once on
    the combined batch, or owed without a decision if the question itself
    mentions the bot. A /clear arriving before anything was sent cancels that
    answer (rule 1).
    """
    ctx = await boot("Combined", "Second", "Third")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    text = "@testbot Independent question?" if case == "its-own-mention-is-owed" else "Independent question?"
    question = post(make_update, 10, text, sender=333)
    mention = post(make_update, 11, "@testbot Another question?")
    withdrawn = edit_of(make_update, 11, 130, "Just chatting")
    decisions = judge(monkeypatch, lambda message_id, history: case == "combined-decides-yes")
    storing, resume = _hold_the_nth_store(monkeypatch, 2)  # The mention's own.
    await bind_update(ctx, question)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: both wait, and combine.
        for update in (question, mention):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        taken, combined = turn_for(ctx, 10), turn_for(ctx, 11)
        await until(lambda: taken.superseded)
    await asyncio.wait_for(storing.wait(), 5)
    await until(lambda: taken.done)
    assert taken.stored and not combined.stored  # Saved into the batch; the batch not saved yet.
    await handle_edited_message(withdrawn, handler(ctx))
    assert combined.replaced == [taken] and taken.superseded  # Not released.
    if case == "then-a-clear":
        reset = post(make_update, 12, "/clear")
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    resume.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() == []  # Never on its own.
    answer = mention.message.shown() + withdrawn.effective_message.shown()
    if case == "then-a-clear":
        assert (decisions, answer) == ([], [])
        assert not ctx.conversation_data.get(debounce_module.TURNS)  # Nothing left waiting.
    elif case == "its-own-mention-is-owed":
        assert (decisions, answer) == ([], ["Combined"])  # Owed: no decision.
    else:
        assert decisions == [(11, [10, 11])]  # Once, on the combined batch.
        assert answer == (["Combined"] if case == "combined-decides-yes" else [])


async def test_a_withdrawn_mention_releases_only_the_messages_not_saved_yet(boot, make_update, monkeypatch):
    """The documented limit, both sides: what was saved into the batch stays combined; what was not is released (rules 3, 5).

    Two other members' messages wait; a mention combines both. The first is
    saved, the second is still being saved, when the mention is edited away.
    The second is released and decided on its own (answered: it is worth it);
    the first stays combined with the edited message, decided once with it.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 6
    first = post(make_update, 10, "First question?", sender=333)
    middle = post(make_update, 11, "Middle question?", sender=444)
    mention = post(make_update, 12, "@testbot Last question?")
    withdrawn = edit_of(make_update, 12, 130, "Just chatting")
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 11)
    storing, resume = _hold_the_nth_store(monkeypatch, 2)  # The middle message's own.
    await bind_update(ctx, first)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: everything waits.
        for update in (first, middle, mention):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
            identifier = update.message.message_id
            await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        saved, saving, combined = turn_for(ctx, 10), turn_for(ctx, 11), turn_for(ctx, 12)
        await until(lambda: saved.superseded and saving.superseded)
    await asyncio.wait_for(storing.wait(), 5)
    assert saved.stored and not saving.stored
    await handle_edited_message(withdrawn, handler(ctx))
    assert combined.replaced == [saved] and not saving.superseded
    resume.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert [message_id for message_id, _ in decisions] == [11, 12]
    assert (first.message.shown(), middle.message.shown()) == ([], ["Answer"])
    assert mention.message.shown() + withdrawn.effective_message.shown() == []


@pytest.mark.parametrize("first", ["video", "photo"])
async def test_a_captionless_album_is_decided_on_every_item(boot, make_update, make_photo, first):
    """A captionless album can be decided if any item can: a photo after a video counts as one before it (rules 3, 6)."""
    from sector_ai.images import handle_video

    ctx = await boot('{"result":true}', "Answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    video = post(make_update, 10 if first == "video" else 11, None)
    video.message.video = SimpleNamespace(file_id="v", file_unique_id="v", width=32, height=32, duration=4)
    photo = post(make_update, 11 if first == "video" else 10, None, photos=[make_photo(file_unique_id="p", data=b"p")])
    items = [(video, handle_video), (photo, handle_photo)]
    if first == "photo":
        items.reverse()
    await bind_update(ctx, items[0][0])
    for update, handle in items:
        update.message.media_group_id = "clip"
        await handle(update, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    assert video.message.shown() + photo.message.shown() == ["Answer"]


@pytest.mark.parametrize("then", ["another-clear", "nothing"])
@pytest.mark.parametrize("command", ["/chat", "/html"])
async def test_a_usage_reply_keeps_its_place_in_line(boot, make_update, command, then):
    """A command's usage reply waits in its place like any answer (rule 1).

    A bare /chat or /html sent while a /clear is queued replies only once
    that /clear ran; a second /clear sent after it, arriving before the reply
    is sent, cancels it.
    """
    ctx = await boot()
    reset = post(make_update, 10, "/clear")
    bare = post(make_update, 11, command)
    next_reset = post(make_update, 12, "/clear")
    handle = chat_cmd if command == "/chat" else html_cmd
    await bind_update(ctx, reset)
    tasks = []
    async with ctx.conversation_lock:  # A busy topic: the /clear queues.
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle(bare, handler(ctx))))
        await settle_loop()
        assert bare.message.shown() == []  # Behind the /clear.
        if then == "another-clear":
            tasks.append(asyncio.create_task(clear_cmd(next_reset, handler(ctx))))
            await until(lambda: len(ctx.conversation_data.get("pending_history_resets", [])) == 2)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    usage = "Please enter your message to me." if command == "/chat" else "No prompt provided."
    assert bare.message.shown() == ([] if then == "another-clear" else [usage])
    assert reset.message.shown() == [CLEARED]


async def test_a_turn_cancelled_while_storing_its_message_reports_no_failure(boot, make_update, monkeypatch):
    """A turn a /clear cancelled while it stored its message sends nothing, even when storing then fails (rule 1)."""
    from telegram.error import TimedOut

    from sector_ai.__main__ import error_handler

    ctx = await boot()
    first = post(make_update, 10, "@testbot question")
    reset = post(make_update, 11, "/clear")
    paused, release = asyncio.Event(), asyncio.Event()

    async def failing_name(self):
        paused.set()
        await release.wait()
        raise TimedOut()

    monkeypatch.setattr(SectorContext, "get_username", failing_name)
    await bind_update(ctx, first)

    async def dispatch():
        try:
            await handle_message(first, handler(ctx))
        except Exception as error:  # As the application reports a handler's error.
            await error_handler(first, SimpleNamespace(error=error))

    task = asyncio.create_task(dispatch())
    await asyncio.wait_for(paused.wait(), 5)
    clear = asyncio.create_task(clear_cmd(reset, handler(ctx)))
    await until(lambda: turn_for(ctx, 10).superseded)
    release.set()
    await asyncio.wait_for(asyncio.gather(task, clear), 10)

    assert first.message.shown() == []
    assert reset.message.shown() == [CLEARED]


async def test_a_stale_message_never_takes_over_a_fresh_one(boot, make_update, monkeypatch):
    """A message already past the staleness cutoff takes nothing over (rule 7).

    A fresh question to the bot is being answered when a delivery of a mention
    sent three minutes earlier arrives. It will not be answered itself, so
    taking the fresh question over would leave both unanswered: it takes
    nothing over, and the fresh question is answered.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    fresh = make_update(text="@testbot first", message_id=20, thread_id=7)
    late = make_update(text="@testbot delayed update", message_id=10, thread_id=7)
    late.message.date = datetime.now(UTC) - timedelta(minutes=3)
    fresh.update_id, late.update_id = 120, 110
    await bind_update(ctx, fresh)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(fresh, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the fresh question: nothing sent yet.
    tasks.append(asyncio.create_task(handle_message(late, handler(ctx))))
    await until(lambda: turn_for(ctx, 10) is not None)
    await settle_loop()
    taken_over = turn_for(ctx, 20).superseded
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not taken_over
    assert (fresh.message.shown(), late.message.shown()) == (["Answer"], [])


async def test_a_message_never_takes_over_across_a_settings_control_that_has_not_applied(
    boot, make_update, monkeypatch
):
    """A message sent after a settings control takes nothing sent before it over until it applied (rule 4, arrival order).

    A question to the bot is being answered (nothing sent yet) when /autoreply
    turns autoreply off, and another member then mentions the bot. Judged
    before the control applied, the mention would take the question over and
    be answered under the old setting. It waits in its place instead: the
    question is answered, and the mention, judged once autoreply is off, is not.
    """
    ctx = await boot("Answer", "Another answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    one = make_update(text="@testbot first", message_id=10, thread_id=7)
    switch = make_update(text="/autoreply", message_id=11, thread_id=7)
    two = make_update(text="@testbot after the switch", message_id=12, thread_id=7, username="other")
    two.message.from_user.id = 333
    one.update_id, switch.update_id, two.update_id = 110, 111, 112
    await bind_update(ctx, one)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(one, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the question: nothing sent yet.
    tasks.append(asyncio.create_task(autoreply_cmd(switch, handler(ctx))))
    await until(lambda: queued(ctx, switch))
    tasks.append(asyncio.create_task(handle_message(two, handler(ctx))))
    await until(lambda: turn_for(ctx, 12) is not None)
    await settle_loop()
    assert not turn_for(ctx, 10).superseded and turn_for(ctx, 12).deferred
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert switch.message.shown() == ["Autoreply mode is now disabled."]
    assert (one.message.shown(), two.message.shown()) == (["Answer"], [])


async def test_a_takeover_put_off_for_a_settings_control_is_decided_once_it_applied(boot, make_update, monkeypatch):
    """A takeover put off for a settings control before it is decided once that control applied (rules 4 and 5).

    A question is being answered when /system changes the system prompt, and
    two mentions follow it. Neither takes the question over across the
    control. Once it applied, the question answered, the last mention takes
    over the one before it, which has sent nothing yet: one combined answer.
    """
    ctx = await boot("First answer", "Combined answer", "Spare answer")
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.admin_user_ids = [99]
    one = make_update(text="@testbot first", message_id=10, thread_id=7)
    control = make_update(text="/system Be brief.", message_id=11, thread_id=7)
    three = make_update(text="@testbot second", message_id=12, thread_id=7, username="other")
    two = make_update(text="@testbot third", message_id=13, thread_id=7, username="third")
    three.message.from_user.id, two.message.from_user.id = 333, 444
    one.update_id, control.update_id, three.update_id, two.update_id = 110, 111, 112, 113
    await bind_update(ctx, one)
    # The answers to the question and to the first mention wait, before their
    # first visible effect, until released (a cancelled one keeps the lock).
    entered, release = asyncio.Event(), {10: asyncio.Event(), 12: asyncio.Event()}
    compact = SectorContext.maybe_compact

    async def held(self, *args, **kwargs):
        answering = getattr(getattr(self, "_turn", None), "message_ids", set())
        for identifier, gate in release.items():
            if identifier in answering:
                entered.set()
                try:
                    await gate.wait()
                except asyncio.CancelledError:
                    await gate.wait()
                    raise
        return await compact(self, *args, **kwargs)

    monkeypatch.setattr(SectorContext, "maybe_compact", held)
    tasks = [asyncio.create_task(handle_message(one, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # Answering the question: nothing sent yet.
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: queued(ctx, control))
    for later in (three, two):
        tasks.append(asyncio.create_task(handle_message(later, handler(ctx))))
        identifier = later.message.message_id
        await until(lambda identifier=identifier: turn_for(ctx, identifier) is not None)
        await settle_loop()
    first_mention = turn_for(ctx, 12)
    assert not turn_for(ctx, 10).superseded  # Neither mention took the question over.
    release[10].set()
    # The question answered and the control applied: the last mention takes
    # over the first, which has not sent anything (held, if it got that far).
    await until(lambda: first_mention.superseded)
    release[12].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert ctx.chat_system_prompt == "Be brief."
    assert (one.message.shown(), three.message.shown(), two.message.shown()) == (
        ["First answer"],
        [],
        ["Combined answer"],
    )


@pytest.mark.parametrize("edited", ["another item", "the caption-bearing item first"])
async def test_an_album_stored_before_every_caption_was_kept_keeps_an_edited_caption_in_full(boot, topic_photo, edited):
    """An album entry stored before each caption was kept is upgraded when an edit touches it (rule 6).

    Stored by the code before this (``album_message_ids`` without
    ``album_captions``), the entry holds its caption-bearing photo's caption
    only. A caption added to another photo by an edit after the upgrade is
    saved in full, beside the caption it had, not only as the edit's excerpt;
    so is one added after the caption-bearing photo's own caption was edited.
    """
    ctx = await boot()
    ctx.settings.album_wait = 0
    ctx.settings.agent_tools_enabled = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(10, 110, "a", "first photo", album="g")
    second = topic_photo(11, 111, "b", album="g")
    await bind_update(ctx, first)
    ctx.chat_autoreply_mode = False
    await handle_photo(first, handler(ctx))
    await handle_photo(second, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    entry = ctx.chat_message_history[0]
    assert entry.additional_kwargs["album_message_ids"] == [10, 11]
    del entry.additional_kwargs["album_captions"]  # As stored before every caption was kept.
    await persist(ctx)

    upgraded = await boot()  # The new code, loading the old entry.
    caption = "detail " * 100 + "END-OF-CAPTION"
    kept = "first photo"
    if edited != "another item":
        kept = "first photo, corrected"
        await handle_edited_message(topic_photo(10, 112, "a", kept, album="g", edited=True), handler(upgraded))
    await handle_edited_message(topic_photo(11, 113, "b", caption, album="g", edited=True), handler(upgraded))
    restored = await boot()
    await bind_update(restored, first)

    entry = restored.chat_message_history[0]
    assert entry.content.endswith(": " + kept + "\n" + caption)
    assert entry.additional_kwargs["album_captions"] == [kept, caption]


async def test_a_photo_after_a_reset_starts_its_album_at_its_own_place(boot, make_update, topic_photo, monkeypatch):
    """A photo of an album still collecting when a /clear arrived starts a new album, in its place after the /clear.

    The album's first photo came before the /clear, which forgets it. A
    question and then another photo of that album are sent while the /clear
    is queued. The photo does not join the old album, which would put it
    before the question: it starts the album sent after the /clear, behind
    the question, which its mention takes over as it arrives, before the
    question's answer starts (rules 1, 3, 6 and 7).
    """
    ctx = await boot(*(["Answer"] * 5))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    old = topic_photo(8, 108, "old", "cleared", album="g")
    clear, _ = reset_of(ctx, make_update, "clear", 9, 109)
    first = make_update(text="@testbot first question", message_id=10, thread_id=7)
    first.update_id = 110
    late = topic_photo(11, 111, "late", "@testbot this is my clarification", album="g")
    await bind_update(ctx, old)
    entered, release = hold_first_answer(monkeypatch)
    async with ctx.conversation_lock:  # A busy topic: the /clear queues.
        await handle_photo(old, handler(ctx))
        tasks = [asyncio.create_task(clear_cmd(clear, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(handle_message(first, handler(ctx))))
        await until(lambda: queued(ctx, first))
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: queued(ctx, late))
    # The new album's mention took the question over as it arrived.
    await until(lambda: (album := turn_for(ctx, 11)) is not None and album.replaced and len(held) == 2)
    album = turn_for(ctx, 11)
    (question,) = album.replaced
    assert question.message_ids == {10} and question.superseded and album.sequence > question.sequence
    assert album is not turn_for(ctx, 8) and not entered.is_set()  # The question's answer never started.
    tasks.append(asyncio.create_task(held.pop()))  # The new album answers both.
    release.set()
    tasks.append(asyncio.create_task(held.pop()))  # The old album saves nothing.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert message_ids(ctx.chat_message_history) == [10, 11]
    assert (first.message.shown(), late.message.shown(), old.message.shown()) == ([], ["Answer"], [])


async def test_a_reset_cancelled_while_queued_lets_waiting_input_through(boot, make_update, monkeypatch):
    """A reset that never runs (its handler cancelled, as when the bot stops) still lifts the barrier."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    before = make_update(text="something earlier", message_id=8, thread_id=7)
    question = make_update(text="@testbot a question", message_id=11, thread_id=7)
    before.update_id, question.update_id = 108, 111
    reset, _ = reset_of(ctx, make_update, "clear", 10, 110)
    await bind_update(ctx, before)
    judge(monkeypatch, lambda message_id, history: False)
    await handle_message(before, handler(ctx))
    async with ctx.conversation_lock:
        clearing = asyncio.create_task(clear_cmd(reset, handler(ctx)))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        asking = asyncio.create_task(handle_message(question, handler(ctx)))
        await settle_loop()
        assert not registered(ctx, 11)
        clearing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await clearing
        await until(lambda: registered(ctx, 11))
    await asyncio.wait_for(asyncio.gather(asking), 10)

    assert not reset.message.shown()
    assert question.message.shown() == ["Answer"]
    assert message_ids(ctx.chat_message_history) == [8, 11]


@pytest.mark.parametrize("kind", ["clear", "characterize"])
@pytest.mark.parametrize("taken_over", [False, True], ids=["album-alone", "album-taken-over-before-the-reset"])
async def test_photos_sent_while_a_reset_is_queued_form_one_album_after_it(
    boot, make_update, topic_photo, monkeypatch, kind, taken_over
):
    """Photos of a collecting album sent while a reset is queued form a new album after it, answered once.

    The album's first photo came before the reset (and, in one case, a question
    to the bot took the collecting album over). A /clear forgets it, with all
    of that album: the old one leaves, saving nothing. A /characterize cancels
    nothing, since it may not clear: the album, and the question that took it
    over, are handled before it, in their place, and then forgotten. The later
    photos wait for the reset, then form an album of their own, in their place
    after it (rules 1, 2, 6 and 7).
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    old = topic_photo(8, 108, "old", "old caption", album="g")
    middle = make_update(text="@testbot an old question", message_id=9, thread_id=7)
    middle.update_id = 109
    reset, command = reset_of(ctx, make_update, kind, 10, 110)
    kept = [
        topic_photo(11, 111, "kept", "@testbot answer this", album="g"),
        topic_photo(12, 112, "late", "more", album="g"),
    ]
    await bind_update(ctx, old)
    seen = judge(monkeypatch, lambda message_id, history: False)
    taker = []  # The question's task, waiting for the album it took over.
    async with ctx.conversation_lock:  # A busy topic: the reset queues.
        await handle_photo(old, handler(ctx))
        if taken_over:
            await send_engaged(ctx, taker, handle_message, middle)
        tasks = [asyncio.create_task(command(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for photo in kept:
            tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
        await settle_loop()
        assert not registered(ctx, 11) and not registered(ctx, 12)
    first = kind == "characterize"  # What came before it is handled first.
    if first:
        await asyncio.wait_for(asyncio.gather(held.pop(0), *taker), 10)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    album = turn_for(ctx, 11)
    assert album.message_ids == {11, 12} and album.collecting  # A new album, still collecting.
    assert turn_for(ctx, 8) is None  # The old one left: nothing waits for it.
    assert len(held) == (1 if first else 2)
    await asyncio.wait_for(asyncio.gather(*held, *([] if first else taker)), 10)

    assert not old.message.shown()
    assert middle.message.shown() == (["Answer"] if first and taken_over else [])
    assert [photo.message.shown() for photo in kept] == [["Answer"], []]
    assert seen == ([(8, [8])] if first and not taken_over else [])
    assert message_ids(ctx.chat_message_history) == [11]
    assert ctx.chat_message_history[0].additional_kwargs["album_message_ids"] == [11, 12]


async def test_photos_sent_while_a_clear_is_queued_form_their_own_album_after_the_old_one_saved_nothing(
    boot, make_update, topic_photo
):
    """Photos sent while a /clear is queued, after their album's first photo was collected, form one album after it.

    The album's first photo arrived before the /clear, and its album was
    collected and waits for the lock behind the /clear. Two more photos of it
    wait for the /clear, which forgets the first photo, so the old album saves
    nothing. They form the album sent after the /clear, answered once, with
    combining disabled too (rules 1 and 6).
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 0
    old = topic_photo(8, 108, "old", "old", album="g")
    kept = topic_photo(10, 110, "kept", "@testbot first", album="g")
    late = topic_photo(11, 111, "late", "@testbot late", album="g")
    reset, _ = reset_of(ctx, make_update, "clear", 9, 109)
    await bind_update(ctx, old)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    async with ctx.conversation_lock:  # A busy topic: the reset queues.
        await handle_photo(old, handler(ctx))
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for photo in (kept, late):
            tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
        tasks.append(asyncio.create_task(held.pop()))  # The old album, collected: it waits for the lock.
        await until(lambda: (1, "g", 7) in ctx.bot_data.get("flushed_albums", {}))
        await settle_loop()
        assert not registered(ctx, 10) and not registered(ctx, 11)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert len(held) == 1  # The album sent after the /clear, collecting.
    await asyncio.wait_for(held.pop(), 10)

    assert [photo.message.shown() for photo in (old, kept, late)] == [[], ["Answer"], []]
    assert message_ids(ctx.chat_message_history) == [10]
    assert ctx.chat_message_history[0].additional_kwargs["album_message_ids"] == [10, 11]


async def test_a_question_and_its_clarification_sent_while_a_clear_is_queued_combine_after_it(
    boot, make_update, topic_photo
):
    """Messages sent while a /clear is queued combine after it, within the restart cap, as if sent just after it.

    An album photo sent before the /clear is still collecting; the /clear
    forgets it. A question and its clarification wait for the /clear, then the
    clarification takes the question over with the one restart allowed: what
    the question took over, the forgotten album, costs nothing (rule 2).
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 1
    old = topic_photo(8, 108, "old", "old", album="g")
    reset, _ = reset_of(ctx, make_update, "clear", 9, 109)
    question = make_update(text="@testbot question", message_id=10, thread_id=7)
    follow = make_update(text="@testbot clarification", message_id=11, thread_id=7)
    question.update_id, follow.update_id = 110, 111
    await bind_update(ctx, old)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    async with ctx.conversation_lock:
        await handle_photo(old, handler(ctx))
        tasks = [asyncio.create_task(clear_cmd(reset, handler(ctx)))]
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        for update in (question, follow):
            tasks.append(asyncio.create_task(handle_message(update, handler(ctx))))
        await settle_loop()
        assert not registered(ctx, 10) and not registered(ctx, 11)
    await until(lambda: turn_for(ctx, 10) is not None and turn_for(ctx, 10).superseded)
    tasks.append(asyncio.create_task(held.pop()))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert message_ids(ctx.chat_message_history) == [10, 11]
    assert (question.message.shown(), follow.message.shown()) == ([], ["Answer"])


@pytest.mark.parametrize("edit_text", ["context corrected", "@testbot context corrected"])
async def test_an_edit_sent_while_characterize_is_queued_cannot_restart_a_batch_before_it(
    boot, make_update, topic_photo, monkeypatch, edit_text
):
    """An edit sent while /characterize is queued waits for it, and cannot restart or answer a batch before it.

    A question about a photo takes over earlier context; its answer is
    preparing when /characterize is queued (which cancels no answer: it may
    not clear). The answer finishes before the reset, as any answer already
    queued ahead of it. The edit of the context waits for the reset, which
    forgets the whole batch: the edit is only noted, nothing more is answered,
    and the photo the question replied to reaches no model input after the
    reset (rules 1, 2 and 5).
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    target = topic_photo(5, 105, "forgotten-photo", "private photo")
    context_message = make_update(text="some context", message_id=8, thread_id=7)
    question = make_update(text="@testbot describe it", message_id=9, thread_id=7, reply_to_message=target.message)
    context_message.update_id, question.update_id = 108, 109
    reset, _ = reset_of(ctx, make_update, "characterize", 10, 110)
    edit = edit_of(make_update, 8, 111, edit_text)
    await bind_update(ctx, context_message)
    seen = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(context_message, handler(ctx)))]
        await until(lambda: turn_for(ctx, 8) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
    await asyncio.wait_for(entered.wait(), 5)
    tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await settle_loop()
    assert not restarts_of(ctx) and not ctx.is_processed(edit)
    calls = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert question.message.shown() == ["Answer"]  # Before the reset: /characterize cancels nothing.
    assert characterized(reset)
    assert not edit.effective_message.shown() and not context_message.message.shown()
    assert seen == []
    assert message_ids(ctx.chat_message_history) == []
    assert any('"original_in_recent_history": false' in str(item.content) for item in ctx.chat_message_history)
    received = ctx.bot_llm.received[calls:]
    assert "forgotten-photo" in image_ids(received[0])  # The answer that was preparing, before the reset.
    reset_call = next(
        index
        for index, messages in enumerate(received)
        if any("Create a system prompt" in str(item.content) for item in messages)
    )
    assert not any("forgotten-photo" in image_ids(messages) for messages in received[reset_call:])
    assert len(received) == reset_call + 1  # No model call after the reset's own: nothing was restarted.


async def test_a_second_edit_sent_while_characterize_is_queued_brings_back_nothing_it_forgot(
    boot, make_update, topic_photo, monkeypatch
):
    """An edit sent while /characterize is queued cannot restart an answer before it, or bring back its photo.

    A question replying to a photo is edited while it is being answered,
    which restarts its answer. While the restarted answer is preparing,
    /characterize is queued behind it (it cancels nothing: it may not clear),
    then the question is edited again. The second edit waits for the reset:
    the restarted answer, before the reset, finishes; the reset clears; the
    second edit is only noted and restarts nothing, and the photo reaches no
    model input after the reset (rules 1, 2 and 5).
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 5
    target = topic_photo(5, 105, "forgotten-photo", "private photo")
    question = make_update(text="@testbot describe it", message_id=9, thread_id=7, reply_to_message=target.message)
    question.update_id = 109
    first_edit = edit_of(make_update, 9, 111, "@testbot describe its colour")
    reset, _ = reset_of(ctx, make_update, "characterize", 10, 112)
    second_edit = edit_of(make_update, 9, 113, "@testbot corrected again")
    await bind_update(ctx, question)
    seen = judge(monkeypatch, lambda message_id, history: True)
    entered, release = hold_answers(monkeypatch, 2)
    tasks = [asyncio.create_task(handle_message(question, handler(ctx)))]
    await asyncio.wait_for(entered[0].wait(), 5)
    tasks.append(asyncio.create_task(handle_edited_message(first_edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    restart = restarts_of(ctx)[0]
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 5)  # The restarted answer is preparing.
    tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    tasks.append(asyncio.create_task(handle_edited_message(second_edit, handler(ctx))))
    await settle_loop()
    assert not ctx.is_processed(second_edit) and restarts_of(ctx) == [restart] and not restart.superseded
    calls = len(ctx.bot_llm.received)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert characterized(reset)
    # The restarted answer, before the reset, replies to the question as edited.
    assert first_edit.effective_message.shown() == ["Answer"]
    assert not question.message.shown() and not second_edit.effective_message.shown() and seen == []
    assert message_ids(ctx.chat_message_history) == []
    assert any('"original_in_recent_history": false' in str(item.content) for item in ctx.chat_message_history)
    received = ctx.bot_llm.received[calls:]
    assert "forgotten-photo" in image_ids(received[0])  # The restarted answer, before the reset.
    reset_call = next(
        index
        for index, messages in enumerate(received)
        if any("Create a system prompt" in str(item.content) for item in messages)
    )
    assert len(received) == reset_call + 1  # No model call after the reset's own: nothing was restarted.
    restored = await boot()
    await bind_update(restored, second_edit)
    assert message_ids(restored.chat_message_history) == []


@pytest.mark.usefixtures("without_reset_barrier")
async def test_edit_restart_answers_the_input_a_reset_kept(boot, make_update, monkeypatch):
    """An edit restart that crossed a reset still answers what came after it (rules 2, 5 and 7).

    A question's answer is preparing when /characterize is queued; a mention
    sent after it takes the question over (/characterize cancels nothing at its
    arrival). The question is then edited, restarting the combined answer.
    /characterize succeeds and retires the question, but the mention after it
    is kept: the restart answers it.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    old = make_update(text="@testbot old", message_id=8, thread_id=7)
    ask = make_update(text="@testbot new question", message_id=11, thread_id=7)
    old.update_id, ask.update_id = 108, 111
    reset = characterize(ctx, make_update, 10, 110)
    edit = edit_of(make_update, 8, 112, "old correction")
    await bind_update(ctx, old)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    tasks = [asyncio.create_task(handle_message(old, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)
    tasks.append(asyncio.create_task(characterize_cmd(reset, handler(ctx))))
    await until(lambda: ctx.conversation_data.get("pending_history_resets"))
    await send_engaged(ctx, tasks, handle_message, ask)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert characterized(reset)
    assert ctx.conversation_data["clear_epoch"] == 1
    assert message_ids(ctx.chat_message_history) == [11]
    assert not old.message.shown() and not edit.effective_message.shown()
    assert ask.message.shown() == ["Answer"]


@pytest.mark.parametrize("arrives", ["while-clear-queued", "after-clear"])
@pytest.mark.parametrize("before", ["nothing", "a-question"])
async def test_late_photos_of_a_forgotten_album_are_one_post_clear_album(
    boot, request, make_update, topic_photo, monkeypatch, arrives, before
):
    """Late photos of an album answered before a /clear form one new album, combined like any post-clear message.

    Whether the /clear has run or is still queued (it always clears), they are
    new conversation (rule 1): they collect into one album (rule 6), which
    takes over a question sent after the /clear (rule 7). One answer either way.
    """
    if arrives == "while-clear-queued":
        request.getfixturevalue("without_reset_barrier")  # Reaches the safety net (see conftest).
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    original = topic_photo(5, 105, "original", "@testbot photo", album="answered")
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    await held.pop()
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    question = make_update(text="@testbot look at the next photos", message_id=11, thread_id=7)
    reset.update_id, question.update_id = 110, 111
    late = [
        topic_photo(12, 112, "late1", "@testbot this one", album="answered"),
        topic_photo(13, 113, "late2", "and this one", album="answered"),
    ]
    seen = judge(monkeypatch, lambda message_id, history: False)
    tasks = []
    if arrives == "after-clear":
        await clear_cmd(reset, handler(ctx))
    async with ctx.conversation_lock:  # A busy topic.
        if arrives == "while-clear-queued":
            tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
            await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        if before == "a-question":
            tasks.append(asyncio.create_task(handle_message(question, handler(ctx))))
            await until(lambda: turn_for(ctx, 11) is not None)
        for photo in late:
            tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
            await until(lambda: turn_for(ctx, photo.message.message_id) is not None)
        assert len(held) == 1  # One album, still collecting.
        tasks.append(asyncio.create_task(held.pop()))  # Its flush: one album, judged as one message.
        if before == "a-question":
            await until(lambda: turn_for(ctx, 11).superseded)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert reset.message.shown() == [CLEARED]
    shown = [update.effective_message.shown() for update in (question, *late)]
    assert shown == [[], ["Answer"], []]
    assert seen == []
    assert message_ids(ctx.chat_message_history) == ([11, 12] if before == "a-question" else [12])
    album = next(item for item in ctx.chat_message_history if item.additional_kwargs.get("album_message_ids"))
    assert album.additional_kwargs["album_message_ids"] == [12, 13]
    assert album.content.endswith("@testbot this one\nand this one")


async def test_edit_restart_keeps_the_sender_it_answers(boot, make_update, monkeypatch):
    """An edit restart answers the restarted turn's sender, whoever edited which message (rules 3 and 5).

    Alice gives context, Bob asks the bot; Alice edits her context while Bob's
    answer is preparing. The restart still answers Bob, so Bob's own
    clarification takes it over as a same-sender follow-up.
    """
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    context_message = make_update(text="some context", message_id=8, thread_id=7)
    question = make_update(text="@testbot a question", message_id=9, thread_id=7)
    follow = make_update(text="one more detail", message_id=10, thread_id=7)
    question.message.from_user.id = follow.message.from_user.id = 200  # Bob; Alice is 99.
    context_message.update_id, question.update_id, follow.update_id = 108, 109, 110
    edit = edit_of(make_update, 8, 111, "corrected context")
    await bind_update(ctx, context_message)
    seen = judge(monkeypatch, lambda message_id, history: False)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(context_message, handler(ctx)))]
        await until(lambda: turn_for(ctx, 8) is not None)
        await send_engaged(ctx, tasks, handle_message, question)
    await asyncio.wait_for(entered.wait(), 5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    assert restarts_of(ctx)[0].sender_id == 200
    await send_engaged(ctx, tasks, handle_message, follow)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert (question.message.shown(), follow.message.shown()) == ([], ["Answer"])
    assert seen == []
    assert ctx.chat_message_history[0].content.endswith("corrected context")


@pytest.mark.parametrize(
    ("first_age", "second_age", "answered"),
    [
        pytest.param(121, 119, True, id="newest-photo-in-time"),
        pytest.param(125, 121, False, id="every-photo-too-old"),
    ],
)
async def test_album_staleness_counts_from_its_newest_photo(
    boot, make_update, topic_photo, first_age, second_age, answered
):
    """An album, judged as one message, has waited since its newest photo (rules 6 and 7)."""
    ctx = await boot(*(["Answer"] * 6))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(11, 111, "a", "one", album="g")
    second = topic_photo(12, 112, "b", "@testbot two", album="g")
    reset = make_update(text="/clear", message_id=9, thread_id=7)
    reset.update_id = 109
    await bind_update(ctx, reset)
    await clear_cmd(reset, handler(ctx))
    now = datetime.now(UTC)
    first.message.date = now - timedelta(seconds=first_age)
    second.message.date = now - timedelta(seconds=second_age)
    await handle_photo(first, handler(ctx))
    await handle_photo(second, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)

    assert first.message.shown() + second.message.shown() == (["Answer"] if answered else [])
    assert message_ids(ctx.chat_message_history) == [11]


async def test_editing_an_album_caption_keeps_the_album_reply(boot, make_update, topic_photo):
    """An album's reply, from any of its photos, survives an edit of its caption-bearing photo (rules 5 and 6)."""
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = topic_photo(10, 110, "a", "@testbot question", album="g")
    second = topic_photo(11, 111, "b", "see reply", album="g")
    second.message.reply_to_message = make_update(text="the reference", message_id=7, thread_id=7).message
    await bind_update(ctx, first)
    await handle_photo(first, handler(ctx))
    await handle_photo(second, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    stored = ctx.chat_message_history[0].additional_kwargs["telegram"]["reply_to"]
    assert stored["message_id"] == 7
    edit = topic_photo(10, 112, "a", "@testbot corrected question", album="g", edited=True)
    await handle_edited_message(edit, handler(ctx))

    entry = ctx.chat_message_history[0]
    assert entry.content.endswith("@testbot corrected question\nsee reply")
    assert entry.additional_kwargs["telegram"].get("reply_to") == stored
    restored = await boot()
    await bind_update(restored, first)
    assert restored.chat_message_history[0].additional_kwargs["telegram"].get("reply_to") == stored


async def test_an_edit_restart_keeps_the_decision_it_makes_after_its_batch_saved(boot, make_update, monkeypatch):
    """An edit restart registered before the newest message of its batch was saved keeps its own fresh decision.

    A mention is answering when a same-sender follow-up takes it over; the
    mention is then edited away before the follow-up has saved its message,
    restarting the follow-up's answer. Once the follow-up is saved, the
    restart decides for itself (nothing is owed any more) and judges it
    relevant. A later same-sender message takes the restart over and answers
    on that decision (rules 4 and 5).
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.debounce_max_restarts = 5
    old = make_update(text="@testbot what is this?", message_id=8, thread_id=7)
    middle = make_update(text="B", message_id=9, thread_id=7)
    follow = make_update(text="C", message_id=10, thread_id=7)
    old.update_id, middle.update_id, follow.update_id = 108, 109, 110
    edit = edit_of(make_update, 8, 111, "withdrawn")
    seen = judge(monkeypatch, lambda message_id, history: message_id == 9)
    await bind_update(ctx, old)
    entered, release = hold_answers(monkeypatch, 2)
    tasks = [asyncio.create_task(handle_message(old, handler(ctx)))]
    await asyncio.wait_for(entered[0].wait(), 5)
    await send_engaged(ctx, tasks, handle_message, middle)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    restart = restarts_of(ctx)[0]
    assert restart.saved_epoch is None  # The follow-up has not saved its message yet.
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 5)  # The restart decided, and is preparing.
    assert restart.saved_epoch == 0 and restart.decided_epoch == 0
    await send_engaged(ctx, tasks, handle_message, follow)
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert message_ids(ctx.chat_message_history) == [8, 9, 10]
    assert seen == [(9, [8, 9])]
    assert follow.message.shown() == ["Answer"]
    assert not old.message.shown() and not middle.message.shown()


async def test_an_old_album_flush_leaves_a_newer_album_of_its_group_alone(boot, make_update, topic_photo, monkeypatch):
    """An album that saved nothing forgets only its own record of its group (rules 1 and 6).

    An album's photos arrive just before a /clear, and its flush is held back
    behind an earlier message still being judged. The /clear retires the
    album. Photos of the same group sent after the /clear form a new album,
    which is answered once. When the old album finally finishes, saving
    nothing, the new one stays the group's answered album: a later photo of it
    is context.
    """
    ctx = await boot(*(["Answer"] * 8))
    ctx.settings.agent_tools_enabled = False
    ctx.settings.default_model_vision = True
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.album_wait = 0
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    first = make_update(text="first", message_id=3, thread_id=7)
    judged = make_update(text="second", message_id=4, thread_id=7)
    first.update_id, judged.update_id = 103, 104
    old = [topic_photo(5, 105, "p1", "@testbot old album", album="g"), topic_photo(6, 106, "p2", "more", album="g")]
    reset = make_update(text="/clear", message_id=10, thread_id=7)
    reset.update_id = 110
    late = [
        topic_photo(12, 112, "late1", "@testbot after the clear", album="g"),
        topic_photo(13, 113, "late2", "and this", album="g"),
    ]
    later = topic_photo(14, 114, "late3", "@testbot one more", album="g")
    await bind_update(ctx, first)
    gate = asyncio.Event()

    async def decide(update, context):
        if update.effective_message.message_id == 4:
            await gate.wait()  # The second message is still being judged.
        return False

    monkeypatch.setattr(autoreply_module, "should_respond", decide)
    monkeypatch.setattr(agent_module, "should_respond", decide)
    key = (1, "g", 7)
    album_turns = ctx.bot_data.setdefault("flushed_album_turns", {})
    async with ctx.conversation_lock:
        tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
        await until(lambda: turn_for(ctx, 3) is not None)
        tasks.append(asyncio.create_task(handle_message(judged, handler(ctx))))
        await until(lambda: turn_for(ctx, 4) is not None)
        for photo in old:
            await handle_photo(photo, handler(ctx))
        tasks.append(asyncio.create_task(clear_cmd(reset, handler(ctx))))
        await until(lambda: ctx.conversation_data.get("pending_history_resets"))
        tasks.append(asyncio.create_task(held.pop()))  # The old album's flush: it waits for the second message.
        await until(lambda: album_turns.get(key) is not None)
    old_album = album_turns[key]
    await until(lambda: ctx.conversation_data.get("clear_epoch") == 1)
    for photo in late:
        tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
        await until(lambda: turn_for(ctx, photo.message.message_id) is not None)
    assert len(held) == 1  # A new album of the group, still collecting.
    tasks.append(asyncio.create_task(held.pop()))
    await until(lambda: album_turns.get(key) not in (None, old_album))
    new_album = album_turns[key]
    gate.set()  # The second message is judged; the old album finishes, saving nothing.
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    assert old_album.saved_epoch is None
    assert album_turns.get(key) is new_album
    await handle_photo(later, handler(ctx))

    assert not held  # Context of the new album, not an album of its own.
    assert not any(photo.message.shown() for photo in old)
    assert [photo.message.shown() for photo in (*late, later)] == [["Answer"], [], []]
    assert message_ids(ctx.chat_message_history)[0] == 12
    assert 14 in message_ids(ctx.chat_message_history)


@pytest.mark.parametrize(
    ("filed_caption", "other_caption", "edited", "edited_caption", "answered"),
    [
        pytest.param("@testbot a question", "another one", 12, "second photo", True, id="other-item-edited-plain"),
        pytest.param(
            "travel photos", "another one", 12, "@testbot second photo", True, id="other-item-edited-to-mention"
        ),
        pytest.param(
            "travel photos", "another one", 11, "@testbot travel photos", True, id="filed-item-edited-to-mention"
        ),
        pytest.param("@testbot a question", "another one", 11, "a question", False, id="filed-item-edited-plain"),
        pytest.param("first caption", "@testbot the question", 11, "reworded", True, id="filed-edited-other-mentions"),
    ],
)
@pytest.mark.parametrize("clear", [False, True], ids=["no-clear", "after-clear"])
async def test_album_edit_restart_judges_the_album_by_all_its_captions(
    boot, make_update, topic_photo, monkeypatch, clear, filed_caption, other_caption, edited, edited_caption, answered
):
    """An album's edit restart judges the album by all its captions, as edited, whichever item was edited.

    The album has stored its photos but not yet decided whether to answer when
    one of them is edited. It answers without a decision if any caption, as
    edited, mentions the bot; otherwise it decides, on its caption-bearing item.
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
    other = topic_photo(12, 112, "b", other_caption, album="pair")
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
    for leftover in held:  # The album the /clear forgot: it saves nothing.
        await asyncio.wait_for(leftover, 10)

    if clear:
        assert reset.message.shown() == [CLEARED]
    assert ctx.is_processed(edit)
    assert not other.message.shown()
    assert filed.message.shown() + edit.effective_message.shown() == (["Answer"] if answered else [])
    assert seen == ([] if answered else [(11, [11])])
    assert message_ids(ctx.chat_message_history) == [11]
    # The stored entry keeps both captions, the edited one as edited.
    captions = {11: filed_caption, 12: other_caption, edited: edited_caption}
    assert ctx.chat_message_history[0].content.endswith(f"{captions[11]}\n{captions[12]}")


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


@pytest.mark.usefixtures("without_reset_barrier")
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
