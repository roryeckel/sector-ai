"""GIFs as sampled frames: ingestion, markers, fallbacks, tokens and edits."""

import asyncio
import base64
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage

from sector_ai import gifs as gifs_module
from sector_ai import images as images_module
from sector_ai.agent import run_agent
from sector_ai.autoreply import should_respond
from sector_ai.chat_events import handle_message_edit
from sector_ai.chat_metadata import message_metadata, render_metadata
from sector_ai.gifs import (
    animation_record,
    extract_frames,
    find_ffmpeg,
    frame_size,
    gif_marker,
    handle_animation,
    load_animations,
)
from sector_ai.history import history_text
from sector_ai.images import attach_images, attached_count, detach_images


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def last_user_prompt(model):
    return [message for message in model.received[-1] if isinstance(message, HumanMessage)][-1]


def image_parts(message):
    return [part for part in message.content if isinstance(part, dict) and part.get("type") == "image"]


def prompt_text(message):
    """The rendered text, whether or not image blocks follow it."""
    return message.content if isinstance(message.content, str) else message.content[0]["text"]


@pytest.fixture
def gif_context(make_context, make_settings, fake_model):
    def _make(*answers, **settings):
        model = fake_model(*answers)
        context = make_context(
            model=model,
            settings=make_settings(
                **{
                    "context_length": 16384,
                    "streaming_interval_sec": 999,
                    "streaming_chunk_size": 999999,
                    **settings,
                }
            ),
        )
        return context, model

    return _make


def sample_animation(record: dict) -> HumanMessage:
    return HumanMessage(content="testuser: look", additional_kwargs={"images": [record]})


async def test_gif_frames_are_stored_and_attached_in_order(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A cat batting at a laptop.")
    animation = make_animation(data=b"mp4")
    update = make_update(text=None, caption="look", animation=animation)
    seen = {}

    def extract(data, duration, *, max_frames, side, timeout, ffmpeg):
        seen.update(data=data, duration=duration, max_frames=max_frames, side=side, timeout=timeout, ffmpeg=ffmpeg)
        return [encoded(b"one"), encoded(b"two")]

    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr("sector_ai.gifs.extract_frames", extract)

    await run_agent(update, context, animations=[update.message], force=True)

    assert seen == {
        "data": b"mp4",
        "duration": 2.0,
        "max_frames": 8,
        "side": 480,
        "timeout": 20.0,
        "ffmpeg": "ffmpeg",
    }
    prompt = last_user_prompt(model)
    assert (
        "[gif, 480x270, 2s, 2 sampled frames, evenly spaced ~0.25s apart: attached; motion between frames not seen]"
    ) in prompt.content[0]["text"]
    assert [part["base64"] for part in image_parts(prompt)] == [encoded(b"one"), encoded(b"two")]
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert stored["frames"] == [encoded(b"one"), encoded(b"two")]
    assert stored["frame_width"] == 480
    assert stored["frame_height"] == 270
    assert stored["sampled_frames"] == 2
    assert stored["sample_interval"] == pytest.approx(0.25)
    assert animation.downloads == ["anim-1"]


async def test_missing_ffmpeg_keeps_the_still_thumbnail(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A still cat.")
    animation = make_animation()
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: None)

    await run_agent(update, context, animations=[update.message], force=True)

    prompt = last_user_prompt(model)
    assert "[gif, 480x270, 2s: still preview only; ffmpeg not available]" in prompt.content[0]["text"]
    assert [part["base64"] for part in image_parts(prompt)] == [encoded(b"thumb-bytes")]
    assert animation.downloads == []
    assert animation.thumbnail.downloads == ["thumb-1"]
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert stored["still"] is True
    assert stored["frames"] == [encoded(b"thumb-bytes")]


async def test_an_oversized_gif_uses_the_thumbnail_without_downloading(
    gif_context, make_update, make_animation, monkeypatch
):
    context, model = gif_context("A still cat.")
    animation = make_animation(file_size=16 * 1024 * 1024)
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")

    await run_agent(update, context, animations=[update.message], force=True)

    assert "still preview only; larger than 15 MB" in last_user_prompt(model).content[0]["text"]
    assert animation.downloads == []
    assert animation.thumbnail.downloads == ["thumb-1"]


async def test_a_decode_failure_uses_the_thumbnail(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A still cat.")
    animation = make_animation()
    update = make_update(text=None, caption="look", animation=animation)

    def extract(*args, **kwargs):
        raise RuntimeError("bad codec")

    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr("sector_ai.gifs.extract_frames", extract)

    await run_agent(update, context, animations=[update.message], force=True)

    assert "still preview only; could not decode motion" in last_user_prompt(model).content[0]["text"]
    assert animation.downloads == ["anim-1"]
    assert animation.thumbnail.downloads == ["thumb-1"]


async def test_a_gif_without_a_thumbnail_is_marked_failed(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("The GIF did not load.")
    animation = make_animation(thumbnail=False)
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: None)

    await run_agent(update, context, animations=[update.message], force=True)

    assert "could not be loaded (ffmpeg not available)" in prompt_text(last_user_prompt(model))
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert stored["status"] == "failed"


async def test_without_an_image_model_a_gif_is_only_a_placeholder(gif_context, make_update, make_animation):
    context, model = gif_context("I cannot see GIFs.", default_model_vision=False)
    animation = make_animation()
    update = make_update(text=None, caption="look", animation=animation)

    await run_agent(update, context, animations=[update.message], force=True)

    prompt = last_user_prompt(model)
    assert "image input is unavailable for this model" in prompt_text(prompt)
    assert image_parts(prompt) == []
    assert animation.downloads == []


async def test_disabled_sampling_keeps_the_still(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A still cat.", gif_max_frames=0)
    animation = make_animation()
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")

    await run_agent(update, context, animations=[update.message], force=True)

    assert "still preview only; frame sampling is disabled" in prompt_text(last_user_prompt(model))


def test_an_uncaptioned_gif_is_recorded_and_rendered(make_context, make_update, make_animation):
    context = make_context()
    update = make_update(text=None, animation=make_animation())

    message = context.make_user_message(update.message)

    assert message.content == "testuser:"
    assert message.additional_kwargs["images"] == [
        {"type": "gif", "id": "anim-1", "width": 480, "height": 270, "duration": 2.0}
    ]
    assert render_metadata(message).content.endswith("[gif, 480x270, 2s]\ntestuser:")


async def test_engagement_considers_uncaptioned_gifs(make_context, make_update, make_animation, monkeypatch):
    context = make_context()
    seen = {}

    async def decide(prompt, context, partial_variables=None, *, update=None):
        seen.update(partial_variables)
        return True

    monkeypatch.setattr("sector_ai.autoreply.make_decision", decide)
    update = make_update(text=None, animation=make_animation())

    assert await should_respond(update, context) is True
    # The autoreply prompt has no {input} placeholder; the marker reaches the
    # model as the latest message. Nothing is invented for the template here.
    assert seen["input"] == ""


async def test_the_gif_document_form_is_recognised(make_context, make_update, make_animation):
    context = make_context()
    update = make_update(text=None, document=make_animation(mime_type="image/gif"))

    message = context.make_user_message(update.message)

    assert message.additional_kwargs["images"][0]["type"] == "gif"


async def test_a_caption_edit_keeps_the_sampled_frames(make_context, make_update, make_animation):
    context = make_context()
    update = make_update(text=None, caption="first", animation=make_animation(), message_id=5)
    record = {
        "type": "gif",
        "id": "anim-1",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD", "REVG"],
        "frame_width": 480,
        "frame_height": 270,
    }
    context.save_user_message(update.message, images=[record])

    edited = make_update(text=None, caption="second", animation=make_animation(), message_id=5)
    edited.edited_message = edited.message
    edited.message.edit_date = edited.message.date
    await handle_message_edit(edited, context)

    stored = context.chat_message_history[0]
    assert stored.content == "testuser: second"
    assert stored.additional_kwargs["images"] == [record]


def test_a_replied_gif_is_marked_as_a_gif(make_animation):
    reply = SimpleNamespace(
        message_id=7,
        text="look at this",
        from_user=SimpleNamespace(id=5, username="bob"),
        animation=make_animation(),
        photo=None,
    )
    message = SimpleNamespace(
        message_id=8,
        from_user=SimpleNamespace(id=7, username="alice"),
        reply_to_message=reply,
        text="funny",
    )

    target = message_metadata(message)["reply_to"]

    assert target["gif"] is True
    assert "excerpt" in target


async def test_replying_to_a_detached_gif_restores_its_frames(
    make_context, make_settings, make_update, make_animation, monkeypatch
):
    context = make_context(settings=make_settings())
    stored = sample_animation(
        {"type": "gif", "id": "g", "width": 480, "height": 270, "duration": 2.0, "status": "detached"}
    )
    stored.additional_kwargs["telegram"] = {"message_id": 7}
    stored.additional_kwargs["media_pending"] = False
    context.chat_message_history = [stored]
    restored = {
        "type": "gif",
        "id": "g",
        "file_id": "file-7",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(b"one"), encoded(b"two")],
        "frame_width": 480,
        "frame_height": 270,
    }
    loader = AsyncMock(return_value=[restored])
    monkeypatch.setattr("sector_ai.gifs.load_animations", loader)
    stale = make_update(text=None, animation=make_animation(file_unique_id="old-gif"), message_id=7).message
    assert not await context.refresh_replied_media(stale)
    loader.assert_not_awaited()
    reply = make_update(text=None, animation=make_animation(file_unique_id="g"), message_id=7).message

    assert await context.refresh_replied_media(reply) is True
    updated = context.chat_message_history[0].additional_kwargs["images"][0]
    assert updated["frames"] == [encoded(b"one"), encoded(b"two")]
    assert updated["file_id"] == "file-7"
    assert context.chat_message_history[0].additional_kwargs["media_pending"] is True
    loader.assert_awaited_once()


async def test_a_restored_gif_is_trimmed_to_the_request_cap(
    make_context, make_settings, make_update, make_animation, monkeypatch
):
    context = make_context(settings=make_settings(image_max_attached=4))
    stored = sample_animation(
        {"type": "gif", "id": "g", "width": 480, "height": 270, "duration": 2.0, "status": "detached"}
    )
    stored.additional_kwargs["telegram"] = {"message_id": 7}
    context.chat_message_history = [stored]
    restored = {
        "type": "gif",
        "id": "g",
        "file_id": "file-7",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(f"frame-{index}".encode()) for index in range(8)],
        "frame_width": 480,
        "frame_height": 270,
    }
    monkeypatch.setattr("sector_ai.gifs.load_animations", AsyncMock(return_value=[restored]))
    reply = make_update(text=None, animation=make_animation(file_unique_id="g"), message_id=7).message

    assert await context.refresh_replied_media(reply) is True
    assert attached_count(context.chat_message_history) <= 4


async def test_compaction_cannot_remove_the_reply_target_from_the_prompt(
    make_context, make_settings, make_update, make_animation, fake_model, monkeypatch
):
    context = make_context(
        model=fake_model("summary"),
        settings=make_settings(compaction_keep_messages=1),
    )
    gif = sample_animation(
        {
            "type": "gif",
            "id": "g",
            "width": 480,
            "height": 270,
            "duration": 2.0,
            "frames": [encoded(b"old")],
            "frame_width": 480,
            "frame_height": 270,
        }
    )
    gif.additional_kwargs["telegram"] = {"message_id": 7}
    gif.additional_kwargs["media_pending"] = True
    current = HumanMessage(content="testuser: what was that gif?")
    current.additional_kwargs["telegram"] = {"message_id": 9}
    context.chat_message_history = [gif, HumanMessage(content="testuser: background"), current]
    reply = make_update(text=None, animation=make_animation(file_unique_id="g"), message_id=7).message
    context.conversation_data["reply_target"] = reply
    restored = {
        "type": "gif",
        "id": "g",
        "file_id": "file-7",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(b"one"), encoded(b"two")],
        "frame_width": 480,
        "frame_height": 270,
    }
    monkeypatch.setattr("sector_ai.gifs.load_animations", AsyncMock(return_value=[restored]))

    assert (await context.compact())["compacted"] is True
    assert all(
        (message.additional_kwargs.get("telegram") or {}).get("message_id") != 7
        for message in context.chat_message_history
    )

    assert await context.ensure_reply_target() is True
    assert context.chat_message_history[-1] is current
    assert any(
        image.get("file_id") == "file-7"
        for message in context.chat_message_history
        for image in message.additional_kwargs.get("images", [])
    )


async def test_reply_recovery_skips_an_edit_event_with_the_same_message_id(
    make_context, make_settings, make_update, make_animation, monkeypatch
):
    context = make_context(settings=make_settings())
    event = HumanMessage(
        content="Telegram event (observed data): edited",
        additional_kwargs={"telegram": {"kind": "chat_event", "message_id": 7}},
    )
    target = sample_animation(
        {"type": "gif", "id": "g", "width": 480, "height": 270, "duration": 2.0, "status": "detached"}
    )
    target.additional_kwargs["telegram"] = {"message_id": 7}
    current = HumanMessage(content="testuser: what was it?")
    current.additional_kwargs["telegram"] = {"message_id": 9}
    context.chat_message_history = [event, target, current]
    reply = make_update(text=None, animation=make_animation(file_unique_id="g"), message_id=7).message
    context.conversation_data["reply_target"] = reply
    restored = {
        "type": "gif",
        "id": "g",
        "file_id": "file-7",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(b"one")],
        "frame_width": 480,
        "frame_height": 270,
    }
    monkeypatch.setattr("sector_ai.gifs.load_animations", AsyncMock(return_value=[restored]))

    assert await context.ensure_reply_target() is True
    assert any(
        image.get("file_id") == "file-7"
        for message in context.chat_message_history
        for image in message.additional_kwargs.get("images", [])
    )


async def test_a_reply_restores_the_detached_gif_for_the_answering_turn(
    gif_context, make_update, make_animation, monkeypatch
):
    context, model = gif_context("It is a cat.")
    stored = sample_animation(
        {"type": "gif", "id": "g", "width": 480, "height": 270, "duration": 2.0, "status": "detached"}
    )
    stored.additional_kwargs["telegram"] = {"message_id": 7}
    stored.additional_kwargs["media_pending"] = False
    context.chat_message_history = [stored]
    restored = {
        "type": "gif",
        "id": "g",
        "file_id": "file-7",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(b"one"), encoded(b"two")],
        "frame_width": 480,
        "frame_height": 270,
    }
    monkeypatch.setattr("sector_ai.gifs.load_animations", AsyncMock(return_value=[restored]))
    reply = make_update(text=None, animation=make_animation(file_unique_id="g"), message_id=7).message
    update = make_update(text="what was that gif?", reply_to_message=reply, message_id=8)

    await run_agent(update, context, force=True)

    attached = [
        part["base64"]
        for message in model.received[-1]
        if isinstance(message, HumanMessage) and isinstance(message.content, list)
        for part in image_parts(message)
    ]
    assert encoded(b"one") in attached
    assert context.chat_message_history[0].additional_kwargs["media_pending"] is False


def test_gif_frames_count_toward_tokens_and_are_detached_as_a_unit(make_context):
    context = make_context()
    record = {
        "type": "gif",
        "id": "g",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD", "REVG"],
        "frame_width": 480,
        "frame_height": 270,
    }
    message = sample_animation(record)
    projected = attach_images(render_metadata(message))

    assert len(image_parts(projected)) == 2
    expected = 2 * (math.ceil(480 / 28) * math.ceil(270 / 28) + 4)
    assert context._estimate_token_count([projected]) - context._estimate_token_count([message]) == expected
    assert "QUJD" not in history_text(message)

    older = sample_animation({**record, "id": "old"})
    newest = sample_animation({**record, "id": "new"})
    kept, detached = detach_images([older, newest], 1)

    assert detached == 1
    assert attached_count(kept) == 2
    assert kept[0].additional_kwargs["images"][0]["status"] == "detached"
    assert "frames are no longer attached" in render_metadata(kept[0]).content
    assert kept[1] is newest


async def test_describe_mode_describes_all_frames_in_one_call(
    make_context, make_settings, make_animation, fake_model, monkeypatch
):
    context = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    record = {
        "type": "gif",
        "id": "g",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD", "REVG"],
        "frame_width": 480,
        "frame_height": 270,
    }
    context.chat_message_history = [sample_animation(record)]
    describer = fake_model("A cat batting at a laptop.")
    monkeypatch.setattr(context, "create_model", lambda name: describer)

    assert await images_module.describe_pending_images(context) == 1

    sent = describer.received[0][-1]
    assert [part["type"] for part in sent.content] == ["text", "image", "image"]
    assert [part["base64"] for part in sent.content if part["type"] == "image"] == ["QUJD", "REVG"]
    assert "2 evenly spaced frames sampled from the animation, in order." in sent.content[0]["text"]
    assert "You did not see what happens between them." in sent.content[0]["text"]
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert "frames" not in stored
    assert stored["description"] == "A cat batting at a laptop."
    assert stored["sampled_frames"] == 2
    assert stored["described_frames"] == 2
    assert "sample_interval" not in stored
    assert ("described from 2 sampled frames by eyes; you did not see it directly") in history_text(
        context.chat_message_history[0]
    )


async def test_describe_mode_does_not_call_a_thumbnail_a_sampled_frame(
    make_context, make_settings, fake_model, monkeypatch
):
    context = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    record = {
        "type": "gif",
        "id": "g",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD"],
        "still": True,
        "still_reason": "ffmpeg not available",
        "frame_width": 320,
        "frame_height": 180,
    }
    context.chat_message_history = [sample_animation(record)]
    describer = fake_model("A still cat.")
    monkeypatch.setattr(context, "create_model", lambda name: describer)

    assert await images_module.describe_pending_images(context) == 1

    sent = describer.received[0][-1]
    assert "still thumbnail, not a sampled animation frame" in sent.content[0]["text"]
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert stored["still"] is True
    assert stored["still_reason"] == "ffmpeg not available"
    assert "sampled_frames" not in stored
    rendered = history_text(context.chat_message_history[0])
    assert "still preview only; ffmpeg not available; described by eyes" in rendered
    assert "sampled frames" not in rendered


async def test_describe_mode_keeps_a_trimmed_sample_as_sampled(make_context, make_settings, fake_model, monkeypatch):
    context = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    record = {
        "type": "gif",
        "id": "g",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD"],
        "still": True,
        "still_reason": "newest media trimmed to the request cap",
        "trimmed_from": 8,
        "sampled_frames": 8,
        "sample_interval": 0.25,
        "frame_width": 480,
        "frame_height": 270,
    }
    context.chat_message_history = [sample_animation(record)]
    describer = fake_model("A cat mid-jump.")
    monkeypatch.setattr(context, "create_model", lambda name: describer)

    assert await images_module.describe_pending_images(context) == 1

    sent = describer.received[0][-1]
    assert "This is one frame sampled from the animation" in sent.content[0]["text"]
    assert "still thumbnail" not in sent.content[0]["text"]
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert "still" not in stored
    assert stored["described_frames"] == 1
    assert stored["sampled_frames"] == 8
    assert stored["trimmed_from"] == 8
    assert ("described from 1 of 8 sampled frames by eyes; you did not see it directly") in history_text(
        context.chat_message_history[0]
    )


async def test_describe_mode_recognises_a_legacy_reduced_gif_as_sampled(
    make_context, make_settings, fake_model, monkeypatch
):
    context = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    record = {
        "type": "gif",
        "id": "g",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD"],
        "still": True,
        "still_reason": "older pending media reduced to a still",
        "frame_width": 480,
        "frame_height": 270,
    }
    context.chat_message_history = [sample_animation(record)]
    describer = fake_model("A cat mid-jump.")
    monkeypatch.setattr(context, "create_model", lambda name: describer)

    assert await images_module.describe_pending_images(context) == 1

    sent = describer.received[0][-1]
    assert "This is one frame sampled from the animation" in sent.content[0]["text"]
    assert "still thumbnail" not in sent.content[0]["text"]
    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert "still" not in stored
    assert stored["sampled_frames"] == 1
    assert ("described from 1 sampled frame by eyes; you did not see it directly") in history_text(
        context.chat_message_history[0]
    )


def test_extract_frames_asks_for_evenly_spaced_frames(monkeypatch):
    calls = {}

    def run(command, capture_output=True, timeout=None, check=False):
        calls.update(command=command, timeout=timeout)
        for number in range(1, 4):
            Path(command[-1].replace("%03d", f"{number:03d}")).write_bytes(
                b"\xff\xd8frame" + bytes([number]) + b"\xff\xd9"
            )
        return SimpleNamespace(stderr=b"")

    monkeypatch.setattr("sector_ai.gifs.subprocess.run", run)

    frames = extract_frames(b"video", 1.0, max_frames=3, side=320, timeout=7, ffmpeg="ffmpeg")

    assert len(frames) == 3
    assert [base64.b64decode(frame) for frame in frames] == [
        b"\xff\xd8frame\x01\xff\xd9",
        b"\xff\xd8frame\x02\xff\xd9",
        b"\xff\xd8frame\x03\xff\xd9",
    ]
    command = calls["command"]
    assert command[command.index("-frames:v") + 1] == "3"
    assert "fps=3" in command[command.index("-vf") + 1]
    assert "-an" in command
    assert calls["timeout"] == 7


def test_extract_frames_reports_when_ffmpeg_writes_nothing(monkeypatch):
    monkeypatch.setattr(
        "sector_ai.gifs.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stderr=b"no stream"),
    )

    with pytest.raises(RuntimeError, match="no stream"):
        extract_frames(b"video", 1.0, max_frames=3, side=320, timeout=7, ffmpeg="ffmpeg")


def test_find_ffmpeg_accepts_a_path_when_path_lookup_misses(tmp_path, make_settings, monkeypatch):
    target = tmp_path / "ffmpeg-custom"
    target.write_bytes(b"")
    settings = make_settings(ffmpeg_path=str(target))
    monkeypatch.setattr("sector_ai.gifs.shutil.which", lambda value: None)

    assert find_ffmpeg(settings) == str(target)
    assert find_ffmpeg(make_settings(ffmpeg_path=str(tmp_path / "missing"))) is None


def test_animation_metadata_falls_back_to_thumbnail_dimensions(make_animation):
    record = animation_record(SimpleNamespace(animation=make_animation(width=0, height=0), document=None))

    assert record["width"] == 320
    assert record["height"] == 180
    assert frame_size({}, 480) == (480, 480)
    assert "not described" in gif_marker({"type": "gif", "id": "g", "status": "skipped"}, 1, 1)


def test_the_marker_names_the_sampled_subset_and_its_spacing():
    record = {
        "type": "gif",
        "id": "g",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": ["QUJD"] * 4,
        "sampled_frames": 8,
        "sample_interval": 0.25,
        "trimmed_from": 8,
    }

    marker = gif_marker(record, 1, 1)

    assert (
        "[gif, 480x270, 2s, first 4 of 8 sampled frames, evenly spaced ~0.25s apart: "
        "attached (trimmed to fit the request); motion between frames not seen]"
    ) == marker


async def test_load_animations_ignores_messages_without_a_gif(make_settings):
    records = await load_animations([SimpleNamespace(animation=None, document=None)], make_settings(), "native")

    assert records == []


async def test_a_thumbnail_download_failure_is_reported(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("It did not load.")
    animation = make_animation(thumbnail_fail=True)
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: None)

    await run_agent(update, context, animations=[update.message], force=True)

    assert "could not be loaded (download failed)" in prompt_text(last_user_prompt(model))


async def test_an_oversized_thumbnail_is_not_stored(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("It did not load.")
    animation = make_animation(thumbnail_data=b"x" * (gifs_module.MAX_STILL_BYTES + 1))
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: None)

    await run_agent(update, context, animations=[update.message], force=True)

    assert "could not be loaded (preview too large)" in prompt_text(last_user_prompt(model))


async def test_a_failed_gif_download_still_uses_the_thumbnail(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A still cat.")
    animation = make_animation(fail=True)
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")

    await run_agent(update, context, animations=[update.message], force=True)

    assert "still preview only; download failed" in prompt_text(last_user_prompt(model))


async def test_a_downloaded_file_over_the_limit_uses_the_thumbnail(
    gif_context, make_update, make_animation, monkeypatch
):
    context, model = gif_context("A still cat.", gif_max_bytes=1024)
    animation = make_animation(file_size=900, data=b"x" * 2048)
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")

    await run_agent(update, context, animations=[update.message], force=True)

    assert "still preview only; too large" in prompt_text(last_user_prompt(model))


async def test_an_empty_gif_download_still_uses_the_thumbnail(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A still cat.")
    animation = make_animation(data=b"")
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")

    await run_agent(update, context, animations=[update.message], force=True)

    # An empty payload is its own failure reason, not "too large".
    assert "still preview only; empty download" in prompt_text(last_user_prompt(model))


async def test_gif_loading_is_bounded_overall(make_settings, monkeypatch):
    from types import SimpleNamespace

    from sector_ai import gifs as gifs_module
    from sector_ai.gifs import load_animations

    settings = make_settings()
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda current: "ffmpeg")
    monkeypatch.setattr(gifs_module, "MEDIA_LOAD_TIMEOUT", 0.05)

    async def get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            await asyncio.sleep(5)
            return bytearray(b"x")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    animation = SimpleNamespace(
        file_size=100, width=480, height=270, duration=2, file_unique_id="a1", mime_type="video/mp4", get_file=get_file
    )
    message = SimpleNamespace(animation=animation, document=None)

    [record] = await load_animations([message], settings, "native")

    assert record["status"] == "failed"
    assert record["error"] == "media load timed out"


async def test_a_bound_hit_keeps_one_record_per_gif(make_settings, monkeypatch):
    from types import SimpleNamespace

    from sector_ai import gifs as gifs_module

    settings = make_settings()
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda current: "ffmpeg")
    monkeypatch.setattr(gifs_module, "MEDIA_LOAD_TIMEOUT", 0.15)

    async def quick_get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            return bytearray(b"mp4")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    async def stalled_get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            await asyncio.sleep(5)
            return bytearray(b"x")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    def gif(identifier, get_file):
        return SimpleNamespace(
            file_size=100,
            width=480,
            height=270,
            duration=2,
            file_unique_id=identifier,
            mime_type="video/mp4",
            get_file=get_file,
        )

    messages = [
        SimpleNamespace(animation=gif("a1", stalled_get_file), document=None),
        SimpleNamespace(animation=gif("a2", quick_get_file), document=None),
    ]

    records = await load_animations(messages, settings, "native")

    assert len(records) == 2
    assert records[0]["status"] == "failed"
    assert records[0]["error"] == "media load timed out"
    assert records[1]["status"] == "failed"
    assert records[1]["error"] == "media load timed out"


async def test_an_empty_thumbnail_is_not_called_too_large(make_settings, monkeypatch):
    from types import SimpleNamespace

    from sector_ai import gifs as gifs_module

    settings = make_settings()
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda current: "ffmpeg")
    animation = SimpleNamespace(
        file_size=100,
        width=480,
        height=270,
        duration=2,
        file_unique_id="a1",
        mime_type="video/mp4",
        get_file=None,
        thumbnail=SimpleNamespace(width=480, height=270, get_file=_empty_download),
    )

    [record] = await load_animations([SimpleNamespace(animation=animation, document=None)], settings, "native")

    assert record["status"] == "failed"
    assert record["error"] == "empty download"


async def _empty_download(read_timeout=None, connect_timeout=None):
    async def download_as_bytearray():
        return bytearray()

    return SimpleNamespace(download_as_bytearray=download_as_bytearray)


async def test_a_still_falls_back_to_the_animation_dimensions(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A still cat.")
    animation = make_animation()
    animation.thumbnail.width = 0
    animation.thumbnail.height = 0
    update = make_update(text=None, caption="look", animation=animation)
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: None)

    await run_agent(update, context, animations=[update.message], force=True)

    stored = context.chat_message_history[0].additional_kwargs["images"][0]
    assert stored["frame_width"] == 480
    assert stored["frame_height"] == 270


async def test_the_animation_handler_runs_the_agent(gif_context, make_update, make_animation, monkeypatch):
    context, model = gif_context("A cat.")
    update = make_update(text=None, caption="look", animation=make_animation())
    monkeypatch.setattr("sector_ai.gifs.find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr("sector_ai.gifs.extract_frames", lambda *args, **kwargs: ["QUJD"])

    async def respond(*args, **kwargs):
        return True

    monkeypatch.setattr("sector_ai.agent.should_respond", respond)

    await handle_animation(update, context)

    assert model.received
    assert "[gif, 480x270, 2s, 1 sampled frame: attached; motion beyond this frame not seen]" in prompt_text(
        last_user_prompt(model)
    )
