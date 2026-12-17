"""Photos in the shared transcript: native, describe and placeholder modes."""

import asyncio
import base64
import math
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from sector_ai.agent import run_agent
from sector_ai.autoreply import should_respond
from sector_ai.chat_events import handle_message_edit
from sector_ai.chat_metadata import render_metadata
from sector_ai.history import history_text
from sector_ai.images import (
    _first_frame,
    attach_images,
    attached_count,
    detach_images,
    handle_photo,
    has_image_blocks,
    select_photo_size,
)


class ReplyModel(BaseChatModel):
    """Answers in order and records every prompt, tool bindings included."""

    responses: list[AIMessage]
    received: list = []
    received_kwargs: list = []

    @property
    def _llm_type(self):
        return "test-images"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(messages)
        self.received_kwargs.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected extra model invocation")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@pytest.fixture
def photo_context(make_context, make_settings):
    def make(*answers, **settings):
        model = ReplyModel(responses=[AIMessage(content=answer) for answer in answers], received=[], received_kwargs=[])
        context = make_context(
            model=model,
            settings=make_settings(
                **{"context_length": 16384, "streaming_interval_sec": 999, "streaming_chunk_size": 999999, **settings}
            ),
        )
        return context, model

    return make


def last_user_prompt(model):
    return [message for message in model.received[-1] if isinstance(message, HumanMessage)][-1]


def image_parts(message):
    return [part for part in message.content if isinstance(part, dict) and part.get("type") == "image"]


def sizes(make_photo, data=b"big", file_unique_id="photo-1"):
    return [
        make_photo(width=90, height=67, data=b"tiny", file_unique_id=file_unique_id),
        make_photo(width=800, height=600, data=b"medium", file_unique_id=file_unique_id),
        make_photo(width=1280, height=960, data=data, file_unique_id=file_unique_id),
        make_photo(width=2560, height=1920, data=b"huge", file_unique_id=file_unique_id),
    ]


def test_largest_rendition_within_the_limit_is_chosen(make_photo):
    renditions = sizes(make_photo)

    assert select_photo_size(renditions, 1280).width == 1280
    assert select_photo_size(renditions, 800).width == 800
    # Nothing fits: the smallest rendition is still better than none.
    assert select_photo_size(renditions, 60).width == 90
    assert select_photo_size([], 1280) is None


async def test_photo_is_sent_inline_with_its_caption(photo_context, make_update, make_photo):
    context, model = photo_context("A red bicycle.")
    update = make_update(text=None, caption="@testbot what is this?", photos=sizes(make_photo, data=b"jpeg"))

    await handle_photo(update, context)

    prompt = last_user_prompt(model)
    text = prompt.content[0]["text"]
    assert "[photo, 1280x960: attached]" in text
    assert "testuser: @testbot what is this?" in text
    assert image_parts(prompt) == [
        {
            "type": "image",
            "base64": encoded(b"jpeg"),
            "mime_type": "image/jpeg",
            "extras": {"id": "photo-1", "width": 1280, "height": 960},
        }
    ]
    stored = context.chat_message_history[0]
    assert stored.content == "testuser: @testbot what is this?"
    assert stored.additional_kwargs["images"][0]["data"] == encoded(b"jpeg")
    assert context.chat_message_history[-1].content == "A red bicycle."
    # Only the chosen rendition is downloaded.
    assert [photo.downloads for photo in update.message.photo] == [[], [], ["photo-1"], []]


async def test_a_delivered_photo_turn_releases_its_pending_media(photo_context, make_update, make_photo):
    context, model = photo_context("A red bicycle.")
    update = make_update(text=None, caption="@testbot what is this?", photos=sizes(make_photo), message_id=5)

    await handle_photo(update, context)

    assert context.chat_message_history[0].additional_kwargs["media_pending"] is False


async def test_photo_without_caption_is_recorded_and_can_trigger_tools(photo_context, make_update, make_photo):
    context, model = photo_context("Nice photo.")
    update = make_update(text=None, photos=sizes(make_photo))

    await run_agent(update, context, force=True, photos=[update.message])

    prompt = last_user_prompt(model)
    assert prompt.content[0]["text"].endswith("[photo, 1280x960: attached]\ntestuser:")
    assert image_parts(prompt)
    # Photo turns run through the same agent, so tools are offered.
    tools = {tool["function"]["name"] for tool in model.received_kwargs[-1]["tools"]}
    assert {"react_to_message", "generate_svg"} <= tools


async def test_later_turns_resend_the_same_bytes(photo_context, make_update, make_photo):
    context, model = photo_context("First.", "Second.")
    photo_update = make_update(text=None, caption="look", photos=sizes(make_photo, data=b"same"))
    await run_agent(photo_update, context, force=True, photos=[photo_update.message])

    await run_agent(make_update(text="what colour was it?"), context, force=True)

    first, second = model.received
    first_image = image_parts([m for m in first if isinstance(m, HumanMessage)][-1])
    second_photo = [m for m in second if isinstance(m, HumanMessage) and isinstance(m.content, list)]
    assert len(second_photo) == 1
    assert image_parts(second_photo[0]) == first_image


async def test_album_becomes_one_turn(photo_context, make_update, make_photo, monkeypatch):
    context, model = photo_context("Two photos.", album_wait=0, context_length=17000)
    tasks = []
    context.application.create_task = lambda coroutine, update=None: tasks.append(coroutine)
    first = make_update(
        text=None,
        caption="@testbot compare these",
        photos=sizes(make_photo, data=b"one", file_unique_id="a"),
        message_id=10,
    )
    second = make_update(text=None, photos=sizes(make_photo, data=b"two", file_unique_id="b"), message_id=11)
    for update in (first, second):
        update.message.media_group_id = "album-1"

    await handle_photo(first, context)
    await handle_photo(second, context)
    assert len(tasks) == 1
    await tasks[0]

    assert len(model.received) == 1
    prompt = last_user_prompt(model)
    assert [part["base64"] for part in image_parts(prompt)] == [encoded(b"one"), encoded(b"two")]
    assert "[photo 1 of 2, 1280x960: attached]" in prompt.content[0]["text"]
    assert "[photo 2 of 2, 1280x960: attached]" in prompt.content[0]["text"]
    users = [message for message in context.chat_message_history if isinstance(message, HumanMessage)]
    assert len(users) == 1
    assert context.conversation_data["ingested_messages"] == [10, 11]
    assert context.bot_data["pending_albums"] == {}


async def test_describe_mode_substitutes_a_labelled_description(
    photo_context, make_update, make_photo, fake_model, monkeypatch
):
    context, model = photo_context("It is a bicycle.", default_model_vision=False, vision_model="eyes")
    describer = fake_model("A red bicycle against a brick wall.")
    created = []

    def create_model(name):
        created.append(name)
        return describer

    monkeypatch.setattr(context, "create_model", create_model)
    update = make_update(text=None, caption="@testbot what is it?", photos=sizes(make_photo, data=b"jpeg"))

    await handle_photo(update, context)

    assert created == ["eyes"]
    sent = describer.received[0][-1]
    assert [part["type"] for part in sent.content] == ["text", "image"]
    prompt = last_user_prompt(model)
    assert isinstance(prompt.content, str)
    assert "described by eyes; you did not see it directly: A red bicycle against a brick wall." in prompt.content
    image = context.chat_message_history[0].additional_kwargs["images"][0]
    assert "data" not in image
    assert image["description"] == "A red bicycle against a brick wall."
    # The description is ordinary text for compaction and later turns.
    assert "A red bicycle" in history_text(context.chat_message_history[0])


async def test_failed_description_is_recorded(photo_context, make_update, make_photo, monkeypatch):
    context, model = photo_context("I could not see it.", default_model_vision=False, vision_model="eyes")

    def create_model(name):
        raise RuntimeError("vision down")

    monkeypatch.setattr(context, "create_model", create_model)
    update = make_update(text=None, caption="@testbot what is it?", photos=sizes(make_photo))

    await handle_photo(update, context)

    assert "could not be loaded (description failed)" in last_user_prompt(model).content
    assert context.chat_message_history[-1].content == "I could not see it."


async def test_without_any_image_model_only_a_placeholder_is_recorded(photo_context, make_update, make_photo):
    context, model = photo_context("Sorry, I cannot see photos.", default_model_vision=False)
    update = make_update(text=None, caption="@testbot look", photos=sizes(make_photo))

    await handle_photo(update, context)

    assert all(photo.downloads == [] for photo in update.message.photo)
    assert "image input is unavailable for this model" in last_user_prompt(model).content


async def test_download_failure_is_honest_and_the_turn_continues(photo_context, make_update, make_photo):
    context, model = photo_context("The photo did not load.")
    photos = [make_photo(width=1280, height=960, fail=True)]
    update = make_update(text=None, caption="@testbot look", photos=photos)

    await handle_photo(update, context)

    prompt = last_user_prompt(model)
    assert isinstance(prompt.content, str)
    assert "could not be loaded (download failed)" in prompt.content
    assert context.chat_message_history[-1].content == "The photo did not load."


async def test_oversized_photo_is_not_downloaded(photo_context, make_update, make_photo):
    context, model = photo_context("Too big.")
    photos = [make_photo(width=1280, height=960, file_size=11 * 1024 * 1024)]
    update = make_update(text=None, caption="@testbot look", photos=photos)

    await handle_photo(update, context)

    assert photos[0].downloads == []
    assert "could not be loaded (larger than 10 MB)" in last_user_prompt(model).content


async def test_an_empty_photo_download_is_recorded_as_failed(photo_context, make_update, make_photo):
    context, model = photo_context("The photo did not load.")
    photos = [make_photo(width=1280, height=960, data=b"")]
    update = make_update(text=None, caption="@testbot look", photos=photos)

    await handle_photo(update, context)

    prompt = last_user_prompt(model)
    assert isinstance(prompt.content, str)
    # An empty payload is a failure, not a silently attached image.
    assert "could not be loaded (empty download)" in prompt.content
    assert context.chat_message_history[-1].content == "The photo did not load."


async def test_photo_loading_is_bounded_overall(make_settings, monkeypatch):
    from types import SimpleNamespace

    from sector_ai import gifs as gifs_module
    from sector_ai import images as images_module

    settings = make_settings()
    # The bound is looked up live from gifs, so the patch targets gifs.
    monkeypatch.setattr(gifs_module, "MEDIA_LOAD_TIMEOUT", 0.05)

    async def get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            await asyncio.sleep(5)
            return bytearray(b"x")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    size = SimpleNamespace(file_size=100, width=100, height=100, file_unique_id="p1", file_id="f1", get_file=get_file)
    message = SimpleNamespace(photo=[size])

    [record] = await images_module.load_photos([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "media load timed out"


async def test_a_bound_hit_keeps_one_record_per_photo(make_settings, monkeypatch):
    """The album must keep its shape: every message keeps a record, failed or not."""
    from types import SimpleNamespace

    from sector_ai import gifs as gifs_module
    from sector_ai import images as images_module

    settings = make_settings()
    monkeypatch.setattr(gifs_module, "MEDIA_LOAD_TIMEOUT", 0.15)

    async def quick_get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            return bytearray(b"abc")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    async def stalled_get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            await asyncio.sleep(5)
            return bytearray(b"x")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    def photo(identifier, get_file):
        return SimpleNamespace(
            file_size=100,
            width=100,
            height=100,
            file_unique_id=identifier,
            file_id=f"f-{identifier}",
            get_file=get_file,
        )

    messages = [
        SimpleNamespace(photo=[photo("p1", quick_get_file)]),
        SimpleNamespace(photo=[photo("p2", stalled_get_file)]),
        SimpleNamespace(photo=[photo("p3", quick_get_file)]),
    ]

    records = await images_module.load_photos(messages, settings)

    assert len(records) == 3
    assert records[0].get("data")
    assert records[1]["status"] == "failed"
    assert records[1]["error"] == "media load timed out"
    # The stalled second download cut the batch short; the third still has its
    # own (failed) record, so the album does not silently shrink.
    assert records[2]["status"] == "failed"
    assert records[2]["error"] == "media load timed out"


def photo_message(identifier, count=1):
    images = [{"id": f"{identifier}-{n}", "width": 100, "height": 100, "data": "QUJD"} for n in range(count)]
    return HumanMessage(content=f"user: {identifier}", additional_kwargs={"images": images})


def test_detaching_keeps_the_newest_photo_message_whole():
    history = [photo_message("a"), photo_message("b"), AIMessage(content="ok"), photo_message("c", count=3)]

    kept, detached = detach_images(history, 1)

    assert detached == 1
    assert attached_count(kept) == 4
    assert kept[0].additional_kwargs["images"][0] == {"id": "a-0", "width": 100, "height": 100, "status": "detached"}
    assert "no longer attached" in render_metadata(kept[0]).content
    assert kept[1] is history[1]
    assert kept[3] is history[3]


def test_cap_detaches_in_one_step(make_context, make_settings, make_update, make_photo):
    context = make_context(settings=make_settings(image_max_attached=3, image_history_limit=1))
    for index in range(4):
        update = make_update(text=None, caption=f"photo {index}", photos=[make_photo()], message_id=index + 1)
        context.save_user_message(
            update.message,
            album=[update.message],
            images=[{"id": str(index), "width": 10, "height": 10, "data": "QUJD"}],
        )

    # Four exceed the cap of three. Pending photos are protected ahead of the
    # ordinary history budget, so only the oldest one is detached.
    assert attached_count(context.chat_message_history) == 3
    statuses = [m.additional_kwargs["images"][0].get("status") for m in context.chat_message_history]
    assert statuses == ["detached", None, None, None]


def _save_gif(context, make_update, make_animation, index, message_id):
    update = make_update(
        text=None,
        animation=make_animation(file_unique_id=f"gif-{index}"),
        message_id=message_id,
    )
    record = {
        "type": "gif",
        "id": f"gif-{index}",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(f"gif-{index}-{frame}".encode()) for frame in range(8)],
        "frame_width": 480,
        "frame_height": 270,
        "sampled": True,
        "sampled_frames": 8,
        "sample_interval": 0.25,
    }
    context.save_user_message(update.message, images=[record])


def test_a_gif_burst_keeps_pending_gifs_whole(make_context, make_settings, make_update, make_animation):
    context = make_context(settings=make_settings(image_max_attached=48, image_history_limit=4))
    for index in range(5):
        _save_gif(context, make_update, make_animation, index, index + 1)

    # Five 8-frame GIFs fit in the raised cap; none may be detached before its
    # own turn has answered it.
    assert attached_count(context.chat_message_history) == 40
    assert all(
        image.get("status") != "detached"
        for message in context.chat_message_history
        for image in message.additional_kwargs["images"]
    )


def test_a_pending_gif_is_reduced_to_a_still_before_it_is_detached(
    make_context, make_settings, make_update, make_animation
):
    context = make_context(settings=make_settings(image_max_attached=32, image_history_limit=4))
    for index in range(5):
        _save_gif(context, make_update, make_animation, index, index + 1)

    # The hard cap cannot keep five full GIFs. Every pending GIF still keeps one
    # frame; the oldest two are stills, never bare detached markers.
    assert attached_count(context.chat_message_history) <= 32
    assert all(message.additional_kwargs["images"] for message in context.chat_message_history)
    assert all(
        image.get("status") != "detached"
        for message in context.chat_message_history
        for image in message.additional_kwargs["images"]
    )
    assert context.chat_message_history[-1].additional_kwargs["images"][0].get("still") is not True
    assert any(
        image.get("still") is True
        for message in context.chat_message_history[:-1]
        for image in message.additional_kwargs["images"]
    )


def test_reducing_an_older_pending_gif_keeps_its_sample_provenance():
    record = {
        "type": "gif",
        "id": "old",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(f"frame-{index}".encode()) for index in range(8)],
        "frame_width": 480,
        "frame_height": 270,
    }

    reduced = _first_frame([record], "older pending media reduced to a still")[0]

    assert reduced["still"] is True
    assert reduced["sampled"] is True
    assert reduced["sampled_frames"] == 8
    assert reduced["trimmed_from"] == 8
    assert reduced["frames"] == record["frames"][:1]


def test_the_newest_gif_is_trimmed_to_the_hard_request_cap():
    record = {
        "type": "gif",
        "id": "newest",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(f"frame-{index}".encode()) for index in range(8)],
        "frame_width": 480,
        "frame_height": 270,
        "sampled_frames": 8,
        "sample_interval": 0.25,
    }
    message = HumanMessage(
        content="user: look",
        additional_kwargs={"images": [record], "media_pending": True},
    )

    kept, detached = detach_images([message], 4, preserve_pending=True, max_attached=4, keep_still_pending=True)

    assert detached == 0
    assert attached_count(kept) == 4
    assert len(kept[0].additional_kwargs["images"][0]["frames"]) == 4


def test_a_gif_trimmed_to_one_still_keeps_its_sample_count():
    record = {
        "type": "gif",
        "id": "newest",
        "width": 480,
        "height": 270,
        "duration": 2.0,
        "frames": [encoded(f"frame-{index}".encode()) for index in range(8)],
        "frame_width": 480,
        "frame_height": 270,
        "sampled_frames": 8,
        "sample_interval": 0.25,
    }
    message = HumanMessage(
        content="user: look",
        additional_kwargs={"images": [record], "media_pending": True},
    )

    kept, detached = detach_images([message], 4, preserve_pending=True, max_attached=1, keep_still_pending=True)

    assert detached == 0
    assert attached_count(kept) == 1
    image = kept[0].additional_kwargs["images"][0]
    assert image["still"] is True
    assert (
        "still preview only (1 of 8 sampled frames); newest media trimmed to the request cap"
        in render_metadata(kept[0]).content
    )


def test_a_replied_to_gif_gets_cap_priority_over_a_newer_gif():
    def gif(identifier, frames):
        return HumanMessage(
            content=f"user: {identifier}",
            additional_kwargs={
                "images": [
                    {
                        "type": "gif",
                        "id": identifier,
                        "width": 480,
                        "height": 270,
                        "duration": 2.0,
                        "frames": [encoded(f"{identifier}-{index}".encode()) for index in range(frames)],
                    }
                ],
                "telegram": {"message_id": int(identifier)},
                "media_pending": True,
            },
        )

    target = gif("1", 8)
    newer = gif("2", 4)

    kept, detached = detach_images(
        [target, newer],
        4,
        preserve_pending=True,
        max_attached=4,
        keep_still_pending=True,
        priority_ids={1},
    )

    assert attached_count(kept) == 4
    assert len(kept[0].additional_kwargs["images"][0]["frames"]) == 4
    assert kept[1].additional_kwargs["images"][0].get("status") == "detached"
    assert detached == 1


def test_a_replied_to_album_member_keeps_the_exact_member_at_a_tight_cap():
    album = HumanMessage(
        content="user: album",
        additional_kwargs={
            "images": [
                {"id": "first", "width": 10, "height": 10, "data": "QUJD"},
                {"id": "second", "width": 10, "height": 10, "data": "REVG"},
            ],
            "telegram": {"message_id": 1},
            "album_message_ids": [1, 2],
            "media_pending": True,
        },
    )
    newer = HumanMessage(
        content="user: newer",
        additional_kwargs={
            "images": [
                {
                    "type": "gif",
                    "id": "newer",
                    "width": 480,
                    "height": 270,
                    "frames": [encoded(b"a"), encoded(b"b")],
                }
            ],
            "telegram": {"message_id": 3},
            "media_pending": True,
        },
    )

    kept, detached = detach_images(
        [album, newer],
        1,
        preserve_pending=True,
        max_attached=1,
        keep_still_pending=True,
        priority_ids={2},
    )

    assert attached_count(kept) == 1
    first, second = kept[0].additional_kwargs["images"]
    assert first.get("status") == "detached"
    assert second["data"] == "REVG"
    assert kept[1].additional_kwargs["images"][0].get("status") == "detached"
    assert detached == 2


def test_the_newest_album_keeps_the_exact_replied_to_member_at_cap_one(make_context):
    context = make_context()
    album = HumanMessage(
        content="user: album",
        additional_kwargs={
            "images": [
                {"id": "first", "width": 10, "height": 10, "data": "QUJD"},
                {"id": "second", "width": 10, "height": 10, "data": "REVG"},
            ],
            "telegram": {"message_id": 1},
            "album_message_ids": [1, 2],
            "media_pending": True,
        },
    )

    kept, detached = detach_images(
        [album],
        1,
        preserve_pending=True,
        max_attached=1,
        keep_still_pending=True,
        priority_ids={2},
    )

    assert attached_count(kept) == 1
    first, second = kept[0].additional_kwargs["images"]
    assert first.get("status") == "detached"
    assert second["data"] == "REVG"
    assert detached == 1

    context.chat_message_history = kept
    assert context.media_available(2) is True
    assert context.media_available(1) is False


def test_marking_media_answered_releases_the_pending_flag(make_context, make_settings, make_update, make_photo):
    context = make_context(settings=make_settings())
    update = make_update(text=None, caption="look", photos=[make_photo()], message_id=7)
    context.save_user_message(update.message, images=[{"id": "p", "width": 10, "height": 10, "data": "QUJD"}])

    assert context.chat_message_history[0].additional_kwargs["media_pending"] is True
    context.mark_media_answered({7})
    assert context.chat_message_history[0].additional_kwargs["media_pending"] is False


@pytest.mark.parametrize("identity", [{"id": "second-small"}, {"file_id": "file-small"}, {}])
async def test_reply_restores_one_album_member_without_dropping_siblings(
    make_context, make_update, make_photo, identity
):
    context = make_context()
    album = HumanMessage(
        content="testuser: two photos",
        additional_kwargs={
            "images": [
                {"id": "first", "width": 10, "height": 10, "data": "QUJD"},
                {**identity, "width": 320, "height": 240, "status": "detached"},
            ],
            "telegram": {"message_id": 10},
            "album_message_ids": [10, 11],
            "media_pending": False,
        },
    )
    context.chat_message_history = [album]
    small = make_photo(file_unique_id="second-small", width=320, height=240)
    small.file_id = "file-small"
    large = make_photo(file_unique_id="second-large", data=b"DEF")
    reply = make_update(text=None, photos=[small, large], message_id=11).message

    assert await context.refresh_replied_media(reply) is True

    images = context.chat_message_history[0].additional_kwargs["images"]
    assert [image["id"] for image in images] == ["first", "second-large"]
    assert images[1]["data"] == "REVG"
    assert not small.downloads and large.downloads == ["second-large"]
    assert context.chat_message_history[0].additional_kwargs["album_message_ids"] == [10, 11]


async def test_an_older_album_missing_member_slots_does_not_offer_sibling_pixels(make_context, make_update, make_photo):
    context = make_context()
    context.chat_message_history = [
        HumanMessage(
            content="testuser:",
            additional_kwargs={
                "telegram": {"message_id": 25},
                "album_message_ids": [25, 26],
                "images": [{"id": "B", "data": encoded(b"B")}],
            },
        )
    ]
    for identifier in (25, 26):
        reply = make_update(text=None, photos=[make_photo()], message_id=identifier).message
        assert not context.media_available(identifier)
        assert not await context.refresh_replied_media(reply)
        assert not reply.photo[0].downloads


async def test_a_described_reply_target_is_not_replaced_with_raw_pixels(
    make_context, make_settings, make_update, make_photo, monkeypatch
):
    context = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    target = HumanMessage(
        content="testuser: look",
        additional_kwargs={
            "images": [
                {
                    "id": "photo-1",
                    "width": 1280,
                    "height": 960,
                    "description": "A blue boat.",
                    "described_by": "eyes",
                }
            ],
            "telegram": {"message_id": 7},
            "media_pending": False,
        },
    )
    context.chat_message_history = [target]
    loader = AsyncMock(side_effect=AssertionError("a description is already usable"))
    monkeypatch.setattr("sector_ai.images.load_photos", loader)
    reply = make_update(text=None, photos=[make_photo()], message_id=7).message

    assert await context.refresh_replied_media(reply) is True
    assert loader.await_count == 0
    assert context.chat_message_history[0].additional_kwargs["images"][0]["description"] == "A blue boat."


async def test_a_described_album_member_is_not_refreshed_for_a_broken_sibling(
    make_context, make_settings, make_update, make_photo, monkeypatch
):
    context = make_context(settings=make_settings())
    album = HumanMessage(
        content="testuser: album",
        additional_kwargs={
            "images": [
                {
                    "id": "first",
                    "width": 10,
                    "height": 10,
                    "description": "A blue boat.",
                    "described_by": "eyes",
                },
                {"id": "second", "width": 10, "height": 10, "status": "detached"},
            ],
            "telegram": {"message_id": 10},
            "album_message_ids": [10, 11],
            "media_pending": False,
        },
    )
    context.chat_message_history = [album]
    loader = AsyncMock(side_effect=AssertionError("the replied-to member is already described"))
    monkeypatch.setattr("sector_ai.images.load_photos", loader)
    reply = make_update(text=None, photos=[make_photo(file_unique_id="first")], message_id=10).message

    assert await context.refresh_replied_media(reply) is True
    assert loader.await_count == 0
    assert context.chat_message_history[0].additional_kwargs["images"][0]["description"] == "A blue boat."


def stored_media(identifier, frames=1, *, album=None):
    """A pending stored message: one GIF, or one single-pixel photo per album member."""
    if album:
        images = [{"id": str(member), "width": 10, "height": 10, "data": "QUJD"} for member in album]
    else:
        images = [{"type": "gif", "id": str(identifier), "frames": ["QUJD"] * frames}]
    extra = {"images": images, "telegram": {"message_id": identifier}, "media_pending": True}
    if album:
        extra["album_message_ids"] = list(album)
    return HumanMessage(content=f"user: {identifier}", additional_kwargs=extra)


@pytest.mark.parametrize(("cap", "expected"), [(12, [8, 4, 0]), (8, [8, 0, 0])])
def test_several_priority_targets_share_the_request_cap(cap, expected):
    history = [stored_media(1, 8), stored_media(2, 8), stored_media(3, 8)]

    kept, _ = detach_images(history, 4, preserve_pending=True, max_attached=cap, priority_ids={1, 2})

    # The newer target is served first, then the older one, then the newest message.
    assert [attached_count([message]) for message in (kept[1], kept[0], kept[2])] == expected


@pytest.mark.parametrize("priority", [{1, 10}, {10}])
def test_an_album_shares_the_cap_around_the_replied_to_member(priority):
    target = stored_media(1, 1)
    album = stored_media(10, album=[10, 11, 12])
    history = [target, album] if 1 in priority else [album]

    kept, detached = detach_images(history, 4, preserve_pending=True, max_attached=3, priority_ids=priority)

    assert attached_count(kept) == 3
    assert detached == (1 if 1 in priority else 0)


def test_an_older_replied_to_album_keeps_the_exact_member():
    history = [stored_media(10, album=[10, 11]), stored_media(20, 4)]

    kept, detached = detach_images(history, 4, preserve_pending=True, max_attached=1, priority_ids={11})

    first, second = kept[0].additional_kwargs["images"]
    assert first["status"] == "detached"
    assert second["data"] == "QUJD"
    assert attached_count(kept) == 1
    assert detached == 2


def test_pending_media_stay_whole_without_a_hard_cap():
    history = [stored_media(1, 8), stored_media(2, 1)]

    kept, detached = detach_images(history, 0, preserve_pending=True, keep_still_pending=True)

    assert attached_count(kept) == 9
    assert detached == 0


def test_pending_media_over_the_cap_are_detached_when_stills_are_not_requested():
    history = [stored_media(1, 8), stored_media(2, 1)]

    kept, detached = detach_images(history, 0, preserve_pending=True, max_attached=2)

    assert attached_count([kept[0]]) == 0
    assert detached == 1


async def test_a_replied_photo_missing_from_history_is_reinserted(make_context, make_settings, make_update, make_photo):
    context = make_context(settings=make_settings())
    current = HumanMessage(content="testuser: what was that?")
    context.chat_message_history = [current]
    reply = make_update(text=None, photos=[make_photo(data=b"jpeg")], message_id=7).message
    context.conversation_data["reply_target"] = reply

    assert await context.ensure_reply_target() is True

    restored, last = context.chat_message_history
    assert restored.additional_kwargs["images"][0]["data"] == encoded(b"jpeg")
    assert restored.additional_kwargs["media_pending"] is True
    assert last is current


@pytest.mark.parametrize("eviction", ["history_cap", "compaction"])
async def test_evicted_reply_target_must_match_its_last_edit(
    eviction, make_context, make_settings, make_update, make_photo
):
    context = make_context(
        "summary",
        settings=make_settings(
            compaction_max_messages=2 if eviction == "history_cap" else 0,
            compaction_keep_messages=1,
            context_length=8192,
        ),
    )

    def photo_update(identifier):
        photo = make_photo(file_unique_id=identifier, data=identifier.encode())
        return make_update(text=None, caption="same caption", photos=[photo], message_id=7)

    original = photo_update("old").message
    context.save_user_message(original)
    queued_reply = make_update(text="what is this?", message_id=8, reply_to_message=original).message
    edit = photo_update("new")
    edit.edited_message = edit.message
    assert await handle_message_edit(edit, context)
    context.save_user_message(queued_reply)
    if eviction == "compaction":
        assert (await context.compact())["compacted"]
    retained = list(context.chat_message_history)
    assert not any(entry.additional_kwargs.get("images") for entry in retained)

    context.conversation_data["reply_target"] = queued_reply.reply_to_message
    assert not await context.ensure_reply_target()
    assert not original.photo[0].downloads
    assert context.chat_message_history == retained

    current = photo_update("new").message
    context.conversation_data["reply_target"] = current
    assert await context.ensure_reply_target()
    restored = context.chat_message_history[-2].additional_kwargs["images"][0]
    assert restored["id"] == "new" and restored["data"] == encoded(b"new")
    assert current.photo[0].downloads == ["new"]


async def test_a_reply_target_that_cannot_be_downloaded_is_not_inserted(
    make_context, make_settings, make_update, make_photo
):
    context = make_context(settings=make_settings())
    assert await context.ensure_reply_target() is False

    context.conversation_data["reply_target"] = make_update(
        text=None, photos=[make_photo(fail=True)], message_id=7
    ).message

    assert await context.ensure_reply_target() is False
    assert context.chat_message_history == []


async def test_a_failed_refresh_leaves_the_stored_entry_alone(make_context, make_settings, make_update, make_photo):
    context = make_context(settings=make_settings())
    stored = HumanMessage(
        content="testuser: look",
        additional_kwargs={
            "images": [{"id": "p", "status": "detached"}],
            "telegram": {"message_id": 7},
        },
    )
    context.chat_message_history = [stored]
    reply = make_update(text=None, photos=[make_photo(file_unique_id="p", fail=True)], message_id=7).message
    context.conversation_data["reply_target"] = reply

    assert await context.ensure_reply_target() is False
    assert context.chat_message_history == [stored]
    assert reply.photo[0].downloads == ["p"]


async def test_compaction_detaches_older_photos(make_context, make_settings, fake_model):
    model = fake_model("summary of earlier talk")
    context = make_context(
        model=model, settings=make_settings(compaction_keep_messages=3, image_history_limit=1, context_length=8192)
    )
    context.chat_message_history = [
        HumanMessage(content="user: old"),
        photo_message("a"),
        photo_message("b"),
        photo_message("c"),
    ]

    result = await context.compact()

    assert result["compacted"]
    statuses = [m.additional_kwargs["images"][0].get("status") for m in context.chat_message_history]
    assert statuses == ["detached", None, None]


async def test_image_tokens_are_estimated_and_skip_the_text_only_counter(make_context):
    context = make_context()
    message = HumanMessage(
        content="user: look",
        additional_kwargs={"images": [{"id": "x", "width": 1280, "height": 960, "data": "QUJD"}]},
    )
    projected = attach_images(render_metadata(message))

    expected = math.ceil(1280 / 28) * math.ceil(960 / 28) + 4
    assert context._estimate_token_count([projected]) - context._estimate_token_count([message]) == expected
    assert has_image_blocks([projected])
    assert not has_image_blocks([message])
    assert await context._count_with_openai_endpoint([projected]) is None


async def test_token_fingerprint_changes_with_the_photo(make_context):
    context = make_context()

    def projected(identifier):
        return attach_images(
            HumanMessage(
                content="user: look",
                additional_kwargs={"images": [{"id": identifier, "width": 10, "height": 10, "data": "QUJD"}]},
            )
        )

    assert context._token_count_fingerprint([projected("a")]) != context._token_count_fingerprint([projected("b")])


async def test_engagement_considers_uncaptioned_photos(make_context, make_update, make_photo, monkeypatch):
    context = make_context()
    seen = {}

    async def decide(prompt, context, partial_variables=None, *, update=None):
        seen.update(partial_variables)
        return True

    monkeypatch.setattr("sector_ai.autoreply.make_decision", decide)
    update = make_update(text=None, photos=[make_photo()])

    assert await should_respond(update, context) is True
    # The autoreply prompt has no {input} placeholder; the marker reaches the
    # model as the latest message. Nothing is invented for the template here.
    assert seen["input"] == ""


async def test_caption_edit_keeps_the_stored_photo(make_context, make_update, make_photo):
    context = make_context()
    update = make_update(text=None, caption="first", photos=[make_photo()], message_id=5)
    image = {"id": "photo-1", "width": 1280, "height": 960, "data": "QUJD"}
    context.save_user_message(update.message, album=[update.message], images=[image])

    edited = make_update(text=None, caption="second", photos=[make_photo()], message_id=5)
    edited.edited_message = edited.message
    edited.message.edit_date = edited.message.date
    await handle_message_edit(edited, context)

    stored = context.chat_message_history[0]
    assert stored.content == "testuser: second"
    assert stored.additional_kwargs["images"] == [image]


def test_photo_without_caption_renders_its_marker(make_context, make_update, make_photo):
    context = make_context()
    update = make_update(text=None, photos=sizes(make_photo))

    message = context.make_user_message(update.message)

    assert message.content == "testuser:"
    assert message.additional_kwargs["images"] == [{"id": "photo-1", "width": 1280, "height": 960}]
    assert render_metadata(message).content.endswith("[photo, 1280x960]\ntestuser:")


def test_models_menu_marks_the_image_reader(make_context, make_settings):
    native = make_context(settings=make_settings())
    describe = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    off = make_context(settings=make_settings(default_model_vision=False))
    models = [{"model": "fake-model"}, {"model": "eyes"}]

    assert [m["is_vision_active"] for m in native._label_models([dict(m) for m in models])] == [True, False]
    assert [m["is_vision_active"] for m in describe._label_models([dict(m) for m in models])] == [False, True]
    assert [m["is_vision_active"] for m in off._label_models([dict(m) for m in models])] == [False, False]


def test_markers_are_pure_text_outside_the_main_prompt():
    message = photo_message("a")

    rendered = render_metadata(message)

    assert isinstance(rendered.content, str)
    assert "QUJD" not in rendered.content
    assert "QUJD" not in history_text(message)


def album_item(make_update, make_photo, message_id, data, caption=None):
    update = make_update(
        text=None,
        caption=caption,
        photos=sizes(make_photo, data=data, file_unique_id=f"p{message_id}"),
        message_id=message_id,
    )
    update.message.media_group_id = "album-1"
    return update


def capture_tasks(context):
    tasks = []
    context.application.create_task = lambda coroutine, update=None: tasks.append(asyncio.ensure_future(coroutine))
    return tasks


async def test_a_slow_album_photo_restarts_the_wait_instead_of_splitting_the_album(
    photo_context, make_update, make_photo
):
    # A large window keeps three photos below the exact token-count threshold.
    context, model = photo_context("Three photos.", album_wait=0.5, context_length=131072)
    tasks = capture_tasks(context)
    first = album_item(make_update, make_photo, 10, b"one", caption="@testbot compare")

    await handle_photo(first, context)
    await asyncio.sleep(0.3)
    await handle_photo(album_item(make_update, make_photo, 11, b"two"), context)
    # Later than album_wait after the first photo, but not after the last one.
    await asyncio.sleep(0.3)
    await handle_photo(album_item(make_update, make_photo, 12, b"three"), context)
    await asyncio.gather(*tasks)

    assert len(tasks) == 1
    assert len(model.received) == 1
    assert first.message.texts("reply_text") == ["Three photos."]
    assert len(image_parts(last_user_prompt(model))) == 3
    users = [message for message in context.chat_message_history if isinstance(message, HumanMessage)]
    assert len(users) == 1


async def test_a_photo_after_its_album_was_answered_is_stored_as_context(photo_context, make_update, make_photo):
    context, model = photo_context("Two photos.", album_wait=0, context_length=17000)
    tasks = capture_tasks(context)
    await handle_photo(album_item(make_update, make_photo, 10, b"one", caption="@testbot compare"), context)
    await handle_photo(album_item(make_update, make_photo, 11, b"two"), context)
    await asyncio.gather(*tasks)

    await handle_photo(album_item(make_update, make_photo, 12, b"late"), context)

    assert len(model.received) == 1
    users = [message for message in context.chat_message_history if isinstance(message, HumanMessage)]
    assert len(users) == 2
    assert context.conversation_data["ingested_messages"] == [10, 11, 12]


async def test_text_sent_right_after_an_album_comes_after_it_and_answers_both(photo_context, make_update, make_photo):
    from types import SimpleNamespace

    from sector_ai.sector_context import SectorContext

    context, model = photo_context("Both.", album_wait=0.3)
    tasks = capture_tasks(context)
    await handle_photo(album_item(make_update, make_photo, 10, b"one"), context)
    bot_message = SimpleNamespace(message_id=5, text="earlier", from_user=SimpleNamespace(id=42))
    text = make_update(text="what is in them?", message_id=11, reply_to_message=bot_message)

    await run_agent(text, SectorContext(context.application, chat_id=1, user_id=2), debounce=True)
    await asyncio.gather(*tasks)

    assert len(model.received) == 1
    assert text.message.texts("reply_text") == ["Both."]
    users = [message for message in context.chat_message_history if isinstance(message, HumanMessage)]
    assert users[0].additional_kwargs["telegram"]["message_id"] == 10
    assert users[-1].additional_kwargs["telegram"]["message_id"] == 11
    assert len(image_parts(last_user_prompt(model))) == 0
    assert any(image_parts(message) for message in model.received[0] if isinstance(message, HumanMessage))


async def test_describe_mode_describes_only_the_newest_photos(make_context, make_settings, monkeypatch):
    from sector_ai import images as images_module

    context = make_context(settings=make_settings(default_model_vision=False, vision_model="eyes"))
    for number in range(6):
        context.chat_message_history.append(
            HumanMessage(
                content=f"photo {number}",
                additional_kwargs={"images": [{"id": f"p{number}", "width": 10, "height": 10, "data": "QUJD"}]},
            )
        )

    async def describe(context, image, caption):
        return {**{key: value for key, value in image.items() if key != "data"}, "description": caption}

    monkeypatch.setattr(images_module, "_describe", describe)

    assert await images_module.describe_pending_images(context) == images_module.DESCRIBE_MAX_PER_TURN
    stored = [message.additional_kwargs["images"][0] for message in context.chat_message_history]
    assert [image.get("status") for image in stored[:2]] == ["skipped", "skipped"]
    assert all("description" in image for image in stored[2:])
    assert not any("data" in image for image in stored)
    assert "not described" in history_text(context.chat_message_history[0])


async def test_editing_a_later_album_photo_matches_the_album(make_context, make_update, make_photo):
    context = make_context()
    first = make_update(text=None, caption="album caption", photos=[make_photo(file_unique_id="a")], message_id=10)
    second = make_update(text=None, photos=[make_photo(file_unique_id="b")], message_id=11)
    album = [first.message, second.message]
    images = [{"id": "a", "width": 1280, "height": 960}, {"id": "b", "width": 1280, "height": 960}]
    context.save_user_message(first.message, album=album, images=images)

    edited = make_update(
        text=None, caption="caption on photo two", photos=[make_photo(file_unique_id="b")], message_id=11
    )
    edited.edited_message = edited.message
    edited.message.edit_date = edited.message.date
    assert await handle_message_edit(edited, context) is True

    # An album is one message with all its captions: the entry keeps every one.
    entry = context.chat_message_history[0]
    assert entry.content == "testuser: album caption\ncaption on photo two"
    assert entry.additional_kwargs["images"] == images
    event = context.chat_message_history[-1].content
    assert '"original_in_recent_history": true' in event
    assert '"album_message_id": 10' in event
    assert "caption on photo two" in event

    first_edited = make_update(
        text=None, caption="new album caption", photos=[make_photo(file_unique_id="a")], message_id=10
    )
    first_edited.edited_message = first_edited.message
    first_edited.message.edit_date = first_edited.message.date
    assert await handle_message_edit(first_edited, context) is True
    entry = context.chat_message_history[0]
    assert entry.content == "testuser: new album caption\ncaption on photo two"
    assert entry.additional_kwargs["album_message_ids"] == [10, 11]


async def test_a_replaced_photo_is_reloaded(make_context, make_update, make_photo):
    context = make_context()
    update = make_update(text=None, caption="look", photos=[make_photo(file_unique_id="old")], message_id=5)
    context.save_user_message(update.message, images=[{"id": "old", "width": 1280, "height": 960, "data": "QUJD"}])

    edited = make_update(
        text=None, caption="look", photos=[make_photo(file_unique_id="new", data=b"new")], message_id=5
    )
    edited.edited_message = edited.message
    edited.message.edit_date = edited.message.date
    await handle_message_edit(edited, context)

    image = context.chat_message_history[0].additional_kwargs["images"][0]
    assert image["id"] == "new"
    assert image["data"] == encoded(b"new")
    assert '"photo_replaced": true' in context.chat_message_history[-1].content


def test_album_ids_are_not_shown_to_the_model(make_context, make_update, make_photo):
    context = make_context()
    first = make_update(text=None, caption="both", photos=[make_photo(file_unique_id="a")], message_id=10)
    second = make_update(text=None, photos=[make_photo(file_unique_id="b")], message_id=11)
    context.save_user_message(first.message, album=[first.message, second.message], images=[])

    entry = context.chat_message_history[0]
    assert entry.additional_kwargs["album_message_ids"] == [10, 11]
    assert "album_message_ids" not in render_metadata(entry).content


async def test_a_straggler_photo_keeps_its_place_in_arrival_order(make_context, make_update, make_photo, monkeypatch):
    calls = []

    async def fake_run_agent(update, context, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr("sector_ai.agent.run_agent", fake_run_agent)
    context = make_context()
    context.bot_data["flushed_albums"] = {(1, "album-1", 0): asyncio.get_running_loop().time()}
    update = album_item(make_update, make_photo, 12, b"late")

    await handle_photo(update, context)

    assert len(calls) == 1
    assert calls[0]["engage"] is False
    # It registers a turn, so it waits for earlier turns to store first.
    assert calls[0]["debounce"] is True


async def test_a_redelivered_album_item_is_stored_once(photo_context, make_update, make_photo):
    context, model = photo_context("One.", album_wait=0.05)
    tasks = capture_tasks(context)
    item = album_item(make_update, make_photo, 10, b"one", caption="@testbot look")

    await handle_photo(item, context)
    await handle_photo(item, context)
    await asyncio.gather(*tasks)

    users = [message for message in context.chat_message_history if isinstance(message, HumanMessage)]
    assert len(users) == 1
    assert len(image_parts(last_user_prompt(model))) == 1
