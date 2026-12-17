"""Album edge cases left after the late-item rule: routes to a second answer, snapshots, corrections, topics (#52)."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

import sector_ai.agent as agent_module
import sector_ai.autoreply as autoreply_module
from sector_ai.__main__ import handle_message
from sector_ai.admin import system_prompt_cmd
from sector_ai.chat_events import EVENT_PREFIX, handle_edited_message, observed_event
from sector_ai.documents import handle_document
from sector_ai.engagement import ALBUM_PREFIX, ANSWERED_ALBUM_PREFIX, ANSWERED_LATEST_PREFIX, whole_corrections
from sector_ai.images import handle_photo
from sector_ai.sector_context import SectorContext
from sector_ai.storage.hooks import bind_update
from tests.test_persistence import boot, database_url, topic_photo
from tests.test_restart_ordering import (
    _declined_album_after_a_restart,
    album_edit,
    album_settings,
    answer_if_decision_reads,
    decide_against,
    decision_prompts,
    declined_after_a_clear,
    declined_album,
    edit_of,
    handler,
    hold_answers,
    hold_first_answer,
    hold_the_decision_on,
    judge,
    late_item_batch_decided_for,
    model_inputs,
    post,
    restarts_of,
    turn_for,
    until,
    wait_behind_an_albums_answer,
)

# Shared fixtures, injected by name: both backends through ``database_url``.
FIXTURES = (boot, database_url, topic_photo)


@pytest.fixture(autouse=True)
def no_token_probes(monkeypatch):
    """Every recorded model call is a decision or an answer, never a token count."""
    monkeypatch.setattr(SectorContext, "_probe_token_count", AsyncMock(return_value=500))


def shown(*updates) -> list[str]:
    return [text for update in updates for text in update.effective_message.shown()]


def answer_prompts(ctx, since=0) -> list[str]:
    """What each answer (no relevance decision) from the ``since``-th model call on read."""
    return [call for call in model_inputs(ctx, since) if "Latest incoming message" not in call]


async def late_items_past_the_cap(ctx, make_update, topic_photo, tasks, *, sender=99):
    """Behind a queued settings control, three late items of album "group" whose chain is at a cap of two restarts.

    The last one answers the album in its own place: yielding to an edit
    restart behind it would take its chain past the cap.
    """
    control = post(make_update, 12, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    lates = [topic_photo(id_, 100 + id_, f"f{id_}", f"@testbot angle {id_}", album="group") for id_ in (13, 14, 15)]
    for late in lates:
        late.message.from_user.id = sender
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, late.message.message_id)) is not None and turn.deferred)
    return lates


@pytest.mark.parametrize("restart_decided", ["for", "against"])
async def test_an_album_led_edit_restart_owes_nothing_for_a_mention_already_answered(
    boot, make_update, topic_photo, monkeypatch, restart_decided
):
    """An edit restart of an album's own turn leaves the album's answered mention answered, its batch holding more (rule 6).

    An album mentioning the bot takes another member's undecided text over;
    its answer is unsent. Three late items wait behind a settings control,
    their chain at the restart cap. The album's caption is edited, keeping its
    mention, which restarts its answer behind them. The last late item
    answers the album in its own place. The restart still holds the text, so
    it is no context: the model decides it, the mention already answered.
    Decided for, its answer is told the album was answered, and to reply to
    the text only.
    """
    ctx = await boot(*(["Answer"] * 10))
    album_settings(ctx)
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.admin_user_ids = [99]
    decisions = judge(monkeypatch, lambda message_id, history: restart_decided == "for")
    deciding = hold_the_decision_on(monkeypatch, 9)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    text = post(make_update, 9, "lunch at noon", sender=555)
    await bind_update(ctx, text)
    tasks = [asyncio.create_task(handle_message(text, handler(ctx)))]
    await asyncio.wait_for(deciding.wait(), 5)
    album = topic_photo(10, 110, "a", "@testbot save the note", album="group")
    await handle_photo(album, handler(ctx))
    tasks.append(asyncio.create_task(held.pop()))
    await asyncio.wait_for(entered.wait(), 5)  # The album's answer, covering the text: unsent.
    lates = await late_items_past_the_cap(ctx, make_update, topic_photo, tasks)
    edit = album_edit(topic_photo, 10, 116, "a", "@testbot save the note, corrected")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    (restart,) = restarts_of(ctx)
    since = len(ctx.bot_llm.received)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert not restart.late_album_item and restart.album_turn is not None
    assert [late.message.shown() for late in lates] == [[], [], ["Answer"]]  # The album's answer.
    assert [message_id for message_id, _ in decisions] == [10]  # The restart, decided: not owed to the mention.
    assert shown(text, album, edit) == (["Answer"] if restart_decided == "for" else [])
    prompts = answer_prompts(ctx, since)
    assert "Already answered" not in prompts[0]  # The album's own answer.
    if restart_decided == "for":
        assert "Already answered: the messages with IDs 10, 13, 14, 15 are items of an album" in prompts[-1]
        assert "Reply only to the messages with IDs 9." in prompts[-1]
    assert "turn_system_suffix" not in ctx.conversation_data


async def test_an_album_led_edit_restart_is_decided_on_its_other_messages(boot, make_update, topic_photo, monkeypatch):
    """The decision on a batch an answered album leads shows every item of the album as context only (rule 6).

    As above, with the real decision prompt: the album, the batch's latest
    message, is labelled as already answered, as are its late items; only the
    text is asked about.
    """
    ctx = await boot()
    decide_against(ctx)
    album_settings(ctx)
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.admin_user_ids = [99]
    deciding = hold_the_decision_on(monkeypatch, 9)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    text = post(make_update, 9, "lunch at noon", sender=555)
    await bind_update(ctx, text)
    tasks = [asyncio.create_task(handle_message(text, handler(ctx)))]
    await asyncio.wait_for(deciding.wait(), 5)
    await handle_photo(topic_photo(10, 110, "a", "@testbot save the note", album="group"), handler(ctx))
    tasks.append(asyncio.create_task(held.pop()))
    await asyncio.wait_for(entered.wait(), 5)
    await late_items_past_the_cap(ctx, make_update, topic_photo, tasks)
    edit = album_edit(topic_photo, 10, 116, "a", "@testbot save the note, corrected")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    (prompt,) = decision_prompts(ctx)
    assert ANSWERED_LATEST_PREFIX + "@testbot save the note, corrected" in prompt[-1]
    angles = [part for part in prompt if "angle" in part]
    assert len(angles) == 3
    assert all(part.startswith(ANSWERED_ALBUM_PREFIX.format(number=1)) for part in angles)
    (asked,) = [part for part in prompt if "lunch at noon" in part]
    assert asked.startswith("Incoming message, part of the same batch")


async def test_an_answered_album_makes_no_captionless_document_decidable(
    boot, make_update, make_document, topic_photo, monkeypatch
):
    """An answered album's own photo makes no batch decidable, held as an earlier message of it (rule 6).

    A document mentioning the bot takes an undecided album over; its answer
    is unsent. Late items of the album wait behind a settings control, their
    chain at the restart cap. An edit then removes the document's caption,
    which restarts its answer behind them. The last late item answers the
    album. What is left of the restart's batch is a captionless document,
    which nothing can decide about: the model is not asked.
    """
    ctx = await boot(*(["Answer"] * 10))
    album_settings(ctx)
    ctx.settings.debounce_max_restarts = 2
    ctx.settings.admin_user_ids = [99]
    asked = []

    async def decision(*args, **kwargs):
        asked.append(kwargs["update"].effective_message.message_id)
        return True

    monkeypatch.setattr(autoreply_module, "make_decision", decision)
    deciding = hold_the_decision_on(monkeypatch, 10)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    album = topic_photo(10, 110, "a", "our trip", album="group")
    await bind_update(ctx, album)
    await handle_photo(album, handler(ctx))
    tasks = [asyncio.create_task(held.pop())]
    await asyncio.wait_for(deciding.wait(), 5)

    def document(update_id, caption):
        item = make_document(file_name="plan.txt", file_unique_id="plan")
        update = post(make_update, 11, None, caption=caption, document=item, sender=555)
        update.update_id = update_id
        return update

    sent = document(111, "@testbot read this")
    tasks.append(asyncio.create_task(handle_document(sent, handler(ctx))))
    await asyncio.wait_for(entered.wait(), 5)  # The document's answer, covering the album: unsent.
    lates = await late_items_past_the_cap(ctx, make_update, topic_photo, tasks)
    edit = document(116, None)
    edit.edited_message, edit.message = edit.message, None
    edit.edited_message.edit_date = datetime.now(UTC) + timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert [late.message.shown() for late in lates] == [[], [], ["Answer"]]  # The album's answer.
    assert asked == [] and shown(album, sent, edit) == []


async def test_a_mention_edited_into_a_photo_sent_after_its_albums_answer_is_owed_nothing(
    boot, make_update, topic_photo, monkeypatch
):
    """A photo stored as context, its album answered before it came, is an item of that album all the same (rule 6).

    A batch led by a late item of an answered album is decided for, its
    answer unsent, when one more photo of the album arrives: context. The
    late item's sender's follow-up takes the batch over. Once the photo is
    stored, an edit adds a mention of the bot to it, which restarts the
    follow-up's answer. The mention is the answered album's: owed nothing, so
    the model decides again, against.
    """
    ctx = await boot(*(["Answer"] * 12))
    album_settings(ctx)
    decisions, tasks, release, batch = await late_item_batch_decided_for(ctx, make_update, topic_photo, monkeypatch, 13)
    entered, finish = hold_answers(monkeypatch, 1)
    photo = topic_photo(15, 115, "p", "one more", album="group")
    tasks.append(asyncio.create_task(handle_photo(photo, handler(ctx))))
    await until(lambda: turn_for(ctx, 15) is not None)
    assert turn_for(ctx, 15).engaged is False  # Context: its album was answered.
    follow = post(make_update, 16, "for Monday")
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await until(lambda: turn_for(ctx, 13).superseded)
    release.set()
    await asyncio.wait_for(entered[0].wait(), 10)  # The follow-up's answer, unsent; the photo is stored.
    assert ctx.conversation_data["album_expiries"]["group"]["message_ids"] == [10, 13, 15]
    edit = album_edit(topic_photo, 15, 118, "p", "@testbot one more")
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    (restart,) = restarts_of(ctx)
    finish[0].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert 15 in restart.addressed_ids  # Held by the restart, yet owed nothing.
    assert [message_id for message_id, _ in decisions] == [13, 16]
    assert shown(*batch, photo, follow, edit) == []


@pytest.mark.parametrize("known", ["in-memory", "after-a-restart"])
async def test_an_unchanged_snapshot_of_a_declined_album_spends_no_restart(
    boot, make_update, topic_photo, monkeypatch, known
):
    """A first snapshot repeating a declined album's item is no edit of it: a late item's answer goes on (rules 3, 5).

    An album is decided against: its own turn has finished. A late item of it
    mentioning the bot is being answered, with one restart allowed. Telegram
    repeats the album's caption unchanged: nothing restarts, so the sender's
    follow-up still combines with that answer. One answer, not two. So too
    after a restart, the album known by its saved window.
    """
    if known == "after-a-restart":
        ctx, _ = await _declined_album_after_a_restart(boot, topic_photo, monkeypatch, ["Answer"] * 6)
        caption = "FYI"
    else:
        ctx = await boot(*(["Answer"] * 6))
        album_settings(ctx)
        judge(monkeypatch, lambda message_id, history: False)
        held = []
        ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
        caption = "original caption"
        await declined_album(ctx, topic_photo, held, 10, caption, "group")
    ctx.settings.debounce_max_restarts = 1
    entered, release = hold_first_answer(monkeypatch)
    late = topic_photo(12, 112, "c", "@testbot inspect", album="group")
    await bind_update(ctx, late)
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)  # The late item's answer, unsent.
    snapshot = album_edit(topic_photo, 10, 115, "a" if known == "after-a-restart" else "f10", caption)
    tasks.append(asyncio.create_task(handle_edited_message(snapshot, handler(ctx))))
    await until(lambda: any(turn.filed_update is snapshot for turn in ctx.conversation_data["turns"]))
    assert not restarts_of(ctx) and not turn_for(ctx, 12).superseded
    follow = post(make_update, 16, "and the other one", sender=late.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await until(lambda: turn_for(ctx, 12).superseded)  # Its one restart, still there to spend.
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert shown(late, snapshot, follow) == ["Answer"]
    assert not any(str(item.content).startswith(EVENT_PREFIX) for item in ctx.chat_message_history)


async def test_an_album_items_saved_version_follows_its_edits(boot, topic_photo, monkeypatch):
    """The version kept of an album item is its latest: once its receipt is gone, going back is still an edit (rule 5).

    A declined album's caption is edited, and the edit's receipt is evicted.
    A snapshot repeating the edited caption changes nothing; an edit back to
    the original caption is a change, and history holds it.
    """
    ctx = await boot()
    album_settings(ctx)
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original caption", "group")
    events = []
    for update_id, caption in ((111, "edited caption"), (112, "edited caption"), (113, "original caption")):
        await handle_edited_message(album_edit(topic_photo, 10, update_id, "f10", caption), handler(ctx))
        ctx.conversation_data["message_edits"].clear()
        events.append(sum(str(item.content).startswith(EVENT_PREFIX) for item in ctx.chat_message_history))

    assert events == [1, 1, 2]
    assert "original caption" in ctx.chat_message_history[0].content


@pytest.mark.parametrize("second", ["adds-a-mention", "adds-no-mention"])
async def test_a_second_edit_of_an_albums_caption_still_addresses_the_bot_for_its_late_item(
    boot, make_update, topic_photo, monkeypatch, second
):
    """However many edits restarted a late item's answer, its album's caption is the album's (rules 5, 6, 7).

    After a /clear, an album is decided against. While a late item of it is
    being decided, the album's caption is edited twice, and the second edit
    adds a mention of the bot. The first edit's restart already holds the
    caption; the second's is answered on the mention all the same, the model
    not asked. An edit adding none is decided by the model, which reads the
    caption as the same album as the latest.
    """
    ctx = await boot()
    answer_if_decision_reads(ctx, "nothing it reads")
    album_settings(ctx)
    decide, restarted = agent_module.should_respond, []
    album = await declined_after_a_clear(ctx, make_update, topic_photo)
    decided = len(decision_prompts(ctx))

    async def interrupted(update, context):
        restarted.append(update.effective_message.message_id)
        if len(restarted) < 3:
            await asyncio.Future()  # Until an edit restarts it.
        return await decide(update, context)

    monkeypatch.setattr(agent_module, "should_respond", interrupted)
    late = topic_photo(12, 112, "b", "second view", album="group")
    tasks = [asyncio.create_task(handle_photo(late, handler(ctx)))]
    await until(lambda: restarted == [12])
    first = album_edit(topic_photo, 10, 115, "a", "compare these")
    tasks.append(asyncio.create_task(handle_edited_message(first, handler(ctx))))
    await until(lambda: restarted == [12, 12])
    caption = "@testbot compare these two" if second == "adds-a-mention" else "compare these two"
    revised = album_edit(topic_photo, 10, 116, "a", caption)
    revised.edited_message.edit_date += timedelta(seconds=5)
    tasks.append(asyncio.create_task(handle_edited_message(revised, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if second == "adds-a-mention":
        assert len(restarted) == 2  # Owed to the mention: not judged.
        assert shown(album, late, first, revised) == ["Answer"]
        return
    (prompt,) = decision_prompts(ctx)[decided:]
    (read,) = [part for part in prompt if "compare these two" in part]
    assert read.startswith(ALBUM_PREFIX)
    assert shown(album, late, first, revised) == []


async def test_an_answer_reads_a_correction_whole_once_its_message_left_history(boot, topic_photo, monkeypatch):
    """The answering model reads a long corrected caption to its end, history no longer holding the message (rules 5, 6).

    A declined album's caption is corrected to 900 characters. While history
    holds the album, the edit event beside it keeps its excerpt. The history
    cap then drops the album's entry, and a late item mentioning the bot is
    answered: the answer's prompt holds the correction to its last word.
    """
    ctx = await boot(*(["Answer"] * 4))
    album_settings(ctx)
    ctx.settings.compaction_enabled = False  # The cap drops the album; nothing summarizes it.
    ctx.settings.compaction_max_messages = 2
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    await declined_album(ctx, topic_photo, held, 10, "original caption", "group")
    caption = "x" * 880 + " THE-LAST-WORD"
    await handle_edited_message(album_edit(topic_photo, 10, 111, "f10", caption), handler(ctx))
    projected = [str(message.content) for message in ctx._prompt_projection(ctx.chat_message_history)]
    assert ["THE-LAST-WORD" in content for content in projected] == [True, False]  # The entry, whole; its event, cut.
    late = topic_photo(12, 112, "c", "@testbot inspect", album="group")
    await handle_photo(late, handler(ctx))

    assert late.message.shown() == ["Answer"]
    assert not any("original" in str(item.content)[:40] for item in ctx.chat_message_history)
    assert "THE-LAST-WORD" in answer_prompts(ctx)[-1]


def correction(message_id, text, **event):
    """An edit event of a message history held when it was edited, as ``chat_events._apply_edit`` writes it."""
    event = {"event": "message_edited", "message_id": message_id, "new_excerpt": text[:600], **event}
    return observed_event(event, {"message_id": message_id}, {"edited_text": text})


def test_only_the_latest_cut_correction_of_a_message_gone_is_whole():
    """Every other entry stays as stored, so a prompt changes only where something would be missing from it."""
    long = "y" * 700
    older, newest, short = correction(1, long + "older"), correction(1, long + "newest"), correction(2, "brief")
    other = observed_event({"event": "message_reaction"}, {"message_id": 3})

    result = whole_corrections([older, short, other, newest])

    assert [item is entry for item, entry in zip(result, (older, short, other, newest), strict=True)] == [
        True,
        True,
        True,
        False,
    ]
    event = json.loads(result[-1].content.removeprefix(EVENT_PREFIX))
    assert event["new_content"] == long + "newest" and "new_excerpt" not in event
    plain = [other]
    assert whole_corrections(plain) is plain


async def test_compaction_folds_a_correction_in_whole_once_its_message_left(make_context):
    """The summary gets all of an edited text whose message was folded in, or dropped, before its correction (rule 5)."""
    ctx = make_context("summary")
    ctx.settings.compaction_keep_messages = 1
    ctx.chat_message_history = [
        correction(1, "z" * 900 + " THE-LAST-WORD"),
        observed_event({"event": "message_reaction"}, {"message_id": 3}),
    ]
    await ctx.compact()

    assert "THE-LAST-WORD" in model_inputs(ctx)[0]


async def test_albums_of_one_group_in_two_topics_stay_apart(boot, topic_photo, monkeypatch):
    """Each topic is a conversation of its own: a group ID seen in two of them is two albums, each answered (rule 6)."""
    ctx = await boot(*(["Answer"] * 4))
    album_settings(ctx)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    photos = [topic_photo(10, 110, "a", "@testbot one", album="group")]
    photos.append(topic_photo(11, 111, "b", "@testbot two", album="group"))
    photos[1].message.message_thread_id = 8
    for photo in photos:
        photo.message.is_topic_message = True
        await handle_photo(photo, handler(ctx))
    assert len(held) == 2  # Each collects on its own.
    for flush in held:
        await asyncio.wait_for(flush, 10)

    assert [photo.message.shown() for photo in photos] == [["Answer"], ["Answer"]]


async def test_an_answer_told_of_an_answered_album_repeats_no_action(boot, make_update, topic_photo, monkeypatch):
    """A batch's answer after its album's never acts on the album's request again (rule 6).

    An album asks, with a mention, to save a note, and is answered, while its
    sender's question mentioning the bot and a late photo of the album wait
    behind a settings control; the photo takes the question over. The
    question is answered, by a prompt that names the album's items as
    answered and the question as what to reply to.
    """
    ctx = await boot(*(["Answer"] * 6))
    album_settings(ctx)
    question = post(make_update, 12, "@testbot when is lunch?")
    late = topic_photo(13, 113, "b", "another view", album="group")
    album, release, tasks = await wait_behind_an_albums_answer(
        ctx,
        make_update,
        topic_photo,
        monkeypatch,
        "@testbot save the note",
        (question, handle_message),
        (late, handle_photo),
    )
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 15)

    assert album.message.shown() == ["Answer"] and shown(question, late) == ["Answer"]
    first, *_, second = answer_prompts(ctx)
    assert "Already answered" not in first
    assert "Already answered: the messages with IDs 10, 13 are items of an album" in second
    assert "Reply only to the messages with IDs 12." in second
    follow = edit_of(make_update, 12, 120, "@testbot when is dinner?")
    await handle_edited_message(follow, handler(ctx))
    assert "turn_system_suffix" not in ctx.conversation_data


@pytest.mark.parametrize("edited", ["a-text", "an-albums-caption", "a-text-once-autoreply-is-off"])
async def test_a_mention_edited_into_an_earlier_message_of_an_undecided_batch_is_answered(
    boot, make_update, topic_photo, monkeypatch, edited
):
    """A mention an edit adds to any message of a batch addresses the bot, the batch being decided (rules 3, 5, 7).

    A message mentioning no one is being decided when its sender's next one
    takes it over: the batch is decided as one. Meanwhile the first message,
    a text or an album, is edited to mention the bot. The restarted answer
    is owed to that mention: the model is not asked again. Judged under the
    autoreply mode in force: once it is off the mention does not count, and
    the batch is decided as before (a guard).
    """
    ctx = await boot(*(["Answer"] * 4))
    album_settings(ctx)
    decided = []

    async def decide(update, context):
        decided.append(update.effective_message.message_id)
        if len(decided) < 3:
            await asyncio.Future()  # Until a newer message, or an edit, takes it over.
        return False

    monkeypatch.setattr(agent_module, "should_respond", decide)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    if edited == "an-albums-caption":
        first = topic_photo(10, 110, "a", "our trip", album="group")
        edit = album_edit(topic_photo, 10, 115, "a", "@testbot our trip")
        await bind_update(ctx, first)
        await handle_photo(first, handler(ctx))
        tasks = [asyncio.create_task(held.pop())]
    else:
        first = post(make_update, 10, "our trip")
        edit = edit_of(make_update, 10, 115, "@testbot our trip")
        await bind_update(ctx, first)
        tasks = [asyncio.create_task(handle_message(first, handler(ctx)))]
    await until(lambda: decided == [10])
    follow = post(make_update, 11, "anyone around", sender=first.message.from_user.id)
    tasks.append(asyncio.create_task(handle_message(follow, handler(ctx))))
    await until(lambda: decided == [10, 11])
    if edited == "a-text-once-autoreply-is-off":
        ctx.chat_autoreply_mode = False
    tasks.append(asyncio.create_task(handle_edited_message(edit, handler(ctx))))
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    if edited == "a-text-once-autoreply-is-off":
        assert decided == [10, 11, 11] and shown(first, follow, edit) == []
    else:
        assert decided == [10, 11] and shown(first, follow, edit) == ["Answer"]


async def test_compaction_never_folds_a_replaced_correction_in_whole(make_context):
    """A correction a later one replaced stays an excerpt, the later one still in history (rule 5)."""
    ctx = make_context("summary")
    ctx.settings.compaction_keep_messages = 1
    ctx.chat_message_history = [correction(1, "z" * 900 + " WITHDRAWN"), correction(1, "short now")]
    await ctx.compact()

    assert "WITHDRAWN" not in model_inputs(ctx)[0]


async def test_an_edit_of_a_late_item_makes_a_decision_on_its_albums_own_restart_stale(
    boot, make_update, topic_photo, monkeypatch
):
    """A decision on an album read its late items too, so an edit of one makes it stale (rules 5, 6).

    An album decided for is answering when its caption is edited, behind late
    items of it whose chain is at the restart cap: they are decided on their
    own, against, then the album's restart is decided for. Before its answer
    is sent, a late item is edited: the bot decides again, now against.
    """
    ctx = await boot(*(["Answer"] * 6))
    album_settings(ctx)
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.admin_user_ids = [99]
    decisions = judge(monkeypatch, lambda message_id, history: message_id == 10 and len(decisions) < 4)
    deciding = hold_the_decision_on(monkeypatch, 9)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    entered, release = hold_answers(monkeypatch, 2)
    text = post(make_update, 9, "lunch at noon")
    await bind_update(ctx, text)
    tasks = [asyncio.create_task(handle_message(text, handler(ctx)))]
    await asyncio.wait_for(deciding.wait(), 5)
    album = topic_photo(10, 110, "a", "our trip", album="group")
    album.message.from_user.id = 99
    await handle_photo(album, handler(ctx))
    tasks.append(asyncio.create_task(held.pop()))
    await asyncio.wait_for(entered[0].wait(), 5)  # Decided for: its answer, unsent.
    control = post(make_update, 12, "/system Be brief")
    tasks.append(asyncio.create_task(system_prompt_cmd(control, handler(ctx))))
    await until(lambda: any(turn.changes_settings for turn in ctx.conversation_data["turns"]))
    for id_ in (13, 14, 15, 16):
        late = topic_photo(id_, 100 + id_, f"f{id_}", f"angle {id_}", album="group")
        late.message.from_user.id = 99
        tasks.append(asyncio.create_task(handle_photo(late, handler(ctx))))
        await until(lambda: (turn := turn_for(ctx, id_)) is not None and turn.deferred)
    corrected = album_edit(topic_photo, 10, 120, "a", "our trip, corrected")
    tasks.append(asyncio.create_task(handle_edited_message(corrected, handler(ctx))))
    await until(lambda: restarts_of(ctx))
    release[0].set()
    await asyncio.wait_for(entered[1].wait(), 10)  # The restart's answer, unsent.
    assert [message_id for message_id, _ in decisions] == [10, 16, 10]
    withdrawn = album_edit(topic_photo, 13, 121, "f13", "never mind")
    tasks.append(asyncio.create_task(handle_edited_message(withdrawn, handler(ctx))))
    await until(lambda: any(13 in turn.message_ids for turn in restarts_of(ctx)))
    release[1].set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert [message_id for message_id, _ in decisions] == [10, 16, 10, 10]  # Decided again.
    assert shown(text, album, corrected, withdrawn) == []
