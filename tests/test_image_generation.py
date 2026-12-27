"""Exercise image generation through the HTTP and Telegram boundaries, without a GPU."""

import asyncio
import base64
import json
import re
import threading
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from PIL import Image, PngImagePlugin
from pydantic import ValidationError
from telegram import Update
from telegram.error import BadRequest, NetworkError, TelegramError

from sector_ai import image_generation as generation
from sector_ai.__main__ import ImageCommandHandler, polling_stopped
from sector_ai.admin import clear_cmd
from sector_ai.agent import run_agent
from sector_ai.capabilities import builtin_tools, edit_image_tool, generate_image_tool
from sector_ai.chat_events import handle_bot_membership, handle_edited_message, handle_message_edit
from sector_ai.chat_metadata import IMAGE_REFERENCE
from sector_ai.coding import edit_image_cmd, image_cmd, svg_cmd
from sector_ai.debounce import AlbumMessage
from sector_ai.documents import document_record
from sector_ai.errors import StoreStopped
from sector_ai.image_editing import ImageSource, resolve_image
from sector_ai.image_generation import ImageGenerationError, ImageGenerator, image_generator
from sector_ai.images import handle_photo, handle_video
from sector_ai.logging_utils import settings_secrets
from sector_ai.storage.codec import decode_message, decode_topic, encode_message, encode_topic
from sector_ai.storage.hooks import load_topic, persist
from sector_ai.storage.migrate import upgrade
from sector_ai.storage.skills import SkillStore
from sector_ai.storage.store import ChatStore
from tests.test_additional_events import member, membership_update
from tests.test_agent import SVG, ToolModel, tool_call
from tests.test_debounce import GatedModel, finish, until
from tests.test_images import capture_tasks

OPENAI = {
    "image_generation_provider": "openai",
    "image_generation_base_url": "https://images.example/v1/",
    "image_generation_model": "local-painter",
}


@pytest.fixture
def comfy(tmp_path):
    path = tmp_path / "example.json"
    path.write_text(
        json.dumps(
            {
                "node:42": {
                    "class_type": "AnyCustomEncoder",
                    "inputs": {"text": "Art: %prompt%", "checkpoint": "my-network.safetensors", "steps": 13},
                    "_meta": {"title": "%prompt%"},
                },
                "other": {
                    "class_type": "CustomSampler",
                    "inputs": {
                        "link": ["node:42", 0],
                        "config": [{"seed": "%seed%", "size": ["%width%", "%height%"]}],
                        "seed": "%seed%",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "image_generation_provider": " ComfyUI ",
        "image_generation_base_url": "http://desktop:8188/local/",
        "image_generation_workflow": str(path),
    }


def png(size=(32, 24)):
    data = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("prompt", "secret graph")
    metadata.add_text("workflow", "private path")
    Image.new("RGBA", size, (1, 2, 3, 200)).save(data, "PNG", pnginfo=metadata)
    return data.getvalue()


def openai_response(data=None):
    encoded = base64.b64encode(png() if data is None else data).decode()
    return httpx.Response(200, json={"data": [{"b64_json": encoded, "revised_prompt": "private prompt"}]})


async def render(job):
    """Finish a provider-only test without a Telegram upload."""
    async with job as image:
        return image


@pytest.fixture
def simulate(monkeypatch):
    """Run the real httpx client against a sequence of responses or async handlers."""
    monkeypatch.setattr(generation, "POLL_INTERVAL", 0)

    def install(*responses):
        requests = []
        replies = iter(responses)

        async def handle(self, request):
            requests.append(request)
            response = next(replies)
            if isinstance(response, Exception):
                raise response
            if callable(response):
                return await response(request)
            if isinstance(response, dict):
                return httpx.Response(200, json=response)
            return response

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
        return requests

    return install


@pytest.mark.parametrize(
    "override",
    [
        {"image_generation_provider": "comfyui,openai"},
        {"image_generation_provider": "comfyui", "image_generation_workflow": "workflow.json"},
        {"image_generation_provider": "comfyui", "image_generation_model": ""},
        {"image_generation_model": "  "},
        {"image_generation_workflow": "workflow.json"},
        {"image_generation_response_format": "url"},
        {"image_generation_base_url": ""},
        {"image_generation_base_url": "https://key@images.example/v1"},
        {"image_generation_base_url": "https://images.example/v1?token=key"},
        {"image_generation_base_url": "file:///foo"},
        {"image_generation_base_url": "http://example:99999"},
        {"image_generation_size": "512x0"},
        {"image_generation_size": "4096x4097"},
        {"image_generation_timeout": 0},
        {"image_generation_max_concurrent": 0},
    ],
)
def test_invalid_or_mixed_settings(make_settings, override):
    with pytest.raises(ValidationError):
        make_settings(**{**OPENAI, **override})


@pytest.mark.parametrize(
    "contents",
    [
        None,
        "broken",
        '{"nodes": [], "links": []}',
        '{"a": {"class_type":"X","inputs":{},"_meta":{"title":"%prompt%"}}}',
        *(
            '{"a":{"class_type":"X","inputs":{"text":"%prompt%","v":' + literal + "}}}"
            for literal in ("NaN", "Infinity", "1e1000", r'"\ud800"')
        ),
    ],
)
def test_bad_workflow_refused_at_startup(tmp_path, make_settings, comfy, contents):
    path = tmp_path / "example.json"
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="SECTOR_AI_IMAGE_GENERATION_WORKFLOW"):
        ImageGenerator(make_settings(**comfy))


async def test_comfyui_end_to_end(make_settings, comfy, simulate, tmp_path):
    settings = make_settings(**comfy, image_generation_size="832X1216", image_generation_api_key="  image-secret\n")
    assert {"image-secret", "  image-secret\n"} <= settings_secrets(settings)
    generator = ImageGenerator(settings)
    (tmp_path / "example.json").unlink()  # Startup took a snapshot of the operator's template.
    final = {"type": "output", "filename": "result 2.png", "subfolder": "nested/folder"}
    record = {
        "status": {"completed": True, "status_str": "success"},
        "outputs": {
            "preview": {"images": [{"type": "temp", "filename": "preview.png"}]},
            "arbitrary": {"images": [final, {"type": "output", "filename": "ignored.png"}]},
        },
    }
    requests = simulate(
        {"prompt_id": "job-2"},
        {"unrelated": record},
        {"job-2": {"status": {"completed": False}}},
        {"job-2": record},
        httpx.Response(200, content=png()),
    )
    prompt = 'a "moon"\n%seed% %width% %prompt% 🌙'
    image = await render(generator.generate(prompt))
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", "/local/prompt"),
        ("GET", "/local/history/job-2"),
        ("GET", "/local/history/job-2"),
        ("GET", "/local/history/job-2"),
        ("GET", "/local/view"),
    ]
    assert all(r.url.host == "desktop" and r.headers["Authorization"] == "Bearer image-secret" for r in requests)
    assert dict(requests[-1].url.params) == final
    graph = json.loads(requests[0].content)["prompt"]
    assert graph["node:42"] == {
        "class_type": "AnyCustomEncoder",
        "inputs": {"text": "Art: " + prompt, "checkpoint": "my-network.safetensors", "steps": 13},
        "_meta": {"title": "%prompt%"},
    }
    inputs = graph["other"]["inputs"]
    assert inputs["link"] == ["node:42", 0]
    assert type(inputs["seed"]) is int
    assert inputs["config"] == [{"seed": inputs["seed"], "size": [832, 1216]}]
    assert image.png.tell() == 0
    assert b"secret graph" not in image.png.getvalue()
    with Image.open(image.png) as clean:
        assert clean.info == {}
        assert clean.getpixel((0, 0)) == (1, 2, 3, 200)
    second = simulate(httpx.Response(400))
    with pytest.raises(ImageGenerationError, match="HTTP 400"):
        await render(generator.generate("other text"))
    assert json.loads(second[0].content)["prompt"]["node:42"]["inputs"]["text"] == "Art: other text"


@pytest.mark.parametrize(
    "record,reason",
    [
        ({"status": {"status_str": "error", "completed": False, "messages": ["private"]}}, "could not run"),
        ({"outputs": {"1": {"images": [{"type": "temp", "filename": "p.png"}]}}}, "no saved image"),
        ({"outputs": {"2": {"images": [{"type": "output", "filename": "../a.png"}]}}}, "no saved image"),
    ],
)
async def test_failed_comfy_job_never_fetches_a_preview(make_settings, comfy, simulate, record, reason):
    requests = simulate({"prompt_id": "job"}, {"job": record})
    with pytest.raises(ImageGenerationError, match=reason) as error:
        await render(ImageGenerator(make_settings(**comfy)).generate("hello"))
    assert "private" not in str(error.value)
    assert [r.method for r in requests] == ["POST", "GET"]


@pytest.mark.parametrize(
    "responses",
    [
        ({"prompt_id": "../queue"},),
        ({"prompt_id": "job", "node_errors": {"sampler": {"error": "private error"}}},),
        ({"error": {"message": "private workflow"}},),
        ({"prompt_id": "job"}, {"job": {"status": "bad status"}}),
        ({"prompt_id": "job"}, {"job": {"status": {"completed": "false"}}}),
        ({"prompt_id": "job"}, {"job": {}}),
        ({"prompt_id": "job"}, httpx.Response(404, text="private response")),
    ],
)
async def test_unknown_job_state_blocks_retries(make_settings, comfy, simulate, responses):
    requests = simulate(*responses)
    with pytest.raises(ImageGenerationError) as error:
        await render(ImageGenerator(make_settings(**comfy)).generate("hello"))
    assert error.value.uncertain
    assert "private" not in str(error.value)
    assert len(requests) == len(responses)
    assert sum(r.method == "POST" for r in requests) == 1


@pytest.mark.parametrize("format_option", ["", "b64_json"])
async def test_openai_uses_only_its_own_settings(make_settings, simulate, format_option):
    config = dict(OPENAI)
    expected = {"prompt": "draw a tree", "model": "local-painter"}
    if format_option:
        config.update(
            image_generation_base_url="https://images.example",
            image_generation_response_format=format_option,
            image_generation_size="512x512",
            image_generation_api_key="image-only",
        )
        expected.update(response_format=format_option, size="512x512")
    settings = make_settings(**config, llm_provider="openai", openai_api_key="chat-only", speech_api_key="speech-only")
    requests = simulate(openai_response())
    image = await render(ImageGenerator(settings).generate("draw a tree"))
    assert (image.width, image.height) == (32, 24)
    [request] = requests
    assert str(request.url) == "https://images.example/v1/images/generations"
    assert request.method == "POST"
    assert request.headers["Accept-Encoding"] == "identity"
    assert request.headers.get("Authorization") == ("Bearer image-only" if format_option else None)
    assert json.loads(request.content) == expected


@pytest.mark.parametrize(
    "response,reason",
    [
        (httpx.Response(401, text="private response"), "HTTP 401"),
        (httpx.Response(503, text="private response"), "HTTP 503"),
        (httpx.Response(307, headers={"location": "https://private.example"}), "HTTP 307"),
        (httpx.ReadError("private URL"), "request failed"),
        (httpx.Response(200, text="private response"), "Invalid"),
        ({"data": []}, "no images"),
        ({"data": [{"url": "http://private.example"}]}, "b64_json"),
        ({"data": [{"b64_json": "!garbage"}]}, "base64"),
        (openai_response(b"private"), "invalid image"),
    ],
)
async def test_provider_errors_are_sanitized_and_never_retried(make_settings, simulate, response, reason):
    requests = simulate(response)
    with pytest.raises(ImageGenerationError, match=reason) as error:
        await render(ImageGenerator(make_settings(**OPENAI)).generate("hello"))
    assert len(requests) == 1
    assert "private" not in str(error.value)
    assert "images.example" not in str(error.value)


async def test_response_and_pixel_limits(make_settings, simulate, monkeypatch, comfy):
    saved = {"outputs": {"save": {"images": [{"type": "output", "filename": "p.png"}]}}}
    simulate({"prompt_id": "job"}, {"job": saved}, httpx.Response(200, content=png()))
    monkeypatch.setattr(generation, "MAX_IMAGE_BYTES", 50)
    with pytest.raises(ImageGenerationError, match="too large"):
        await render(ImageGenerator(make_settings(**comfy)).generate("hello"))
    monkeypatch.setattr(generation, "MAX_IMAGE_BYTES", 10000)
    monkeypatch.setattr(generation, "MAX_GENERATED_PIXELS", 10)
    with pytest.raises(ImageGenerationError, match="too large"):
        generation._clean_image(png())


def test_orientation_is_applied_before_removing_exif():
    data = BytesIO()
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise.
    exif[270] = "private description"
    Image.new("RGB", (100, 50)).save(data, format="JPEG", exif=exif)
    result = generation._clean_image(data.getvalue())
    assert (result.width, result.height) == (50, 100)
    with Image.open(result.png) as clean:
        assert clean.format == "PNG"
        assert not clean.getexif()
        assert not clean.info


def test_sixteen_bit_grayscale_preserves_dynamic_range():
    buf = BytesIO()
    image = Image.new("I;16", (5, 1))
    image.putdata([0, 255, 1000, 32768, 65535])
    image.save(buf, format="PNG")
    with Image.open(generation._clean_image(buf.getvalue(), source=True).png) as clean:
        assert [clean.getpixel((x, 0))[0] for x in range(5)] == [0, 1, 4, 128, 255]


def test_grayscale_transparency_uses_exact_original_sample():
    buf = BytesIO()
    image = Image.new("I;16", (2, 1))
    image.putdata([1000, 1001])
    image.save(buf, format="PNG", transparency=1000)
    with Image.open(generation._clean_image(buf.getvalue()).png) as clean:
        assert clean.getpixel((0, 0)) == (4, 4, 4, 0)
        assert clean.getpixel((1, 0)) == (4, 4, 4, 255)


@pytest.mark.parametrize("mode,lossless", [("RGB", False), ("RGB", True), ("RGBA", False)])
def test_webp_limit_precedes_decoder_allocation(monkeypatch, mode, lossless):
    buf = BytesIO()
    Image.new(mode, (12, 20)).save(buf, format="WEBP", lossless=lossless)
    data = buf.getvalue()
    assert generation._clean_image(data).height == 20
    monkeypatch.setattr(generation, "MAX_GENERATED_PIXELS", 239)
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("allocated decoder"))
    with pytest.raises(ImageGenerationError, match="too large"):
        generation._clean_image(data)


def test_normalized_source_has_separate_upload_budget(monkeypatch):
    buf = BytesIO()
    Image.effect_noise((128, 128), 60).convert("RGB").save(buf, format="JPEG", quality=65)
    data = buf.getvalue()
    monkeypatch.setattr(generation, "MAX_IMAGE_BYTES", len(data))
    assert len(generation._clean_image(data, source=True).png.getvalue()) > len(data)
    monkeypatch.setattr(generation, "MAX_SOURCE_UPLOAD_BYTES", len(data))
    with pytest.raises(ImageGenerationError, match="too large to upload"):
        generation._clean_image(data, source=True)


async def test_refuse_compressed_provider_response_before_read(make_settings, simulate):
    class Unreadable(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("compressed payload was read")
            yield b""

    requests = simulate(httpx.Response(200, headers={"content-encoding": "gzip"}, stream=Unreadable()))
    with pytest.raises(ImageGenerationError, match="Compressed") as error:
        await render(ImageGenerator(make_settings(**OPENAI)).generate("boat"))
    assert requests[0].headers["Accept-Encoding"] == "identity"
    assert error.value.uncertain


def test_animated_output_is_refused():
    data = BytesIO()
    frames = [Image.new("RGB", (32, 24), color) for color in ("blue", "white")]
    frames[0].save(data, "PNG", save_all=True, append_images=frames[1:])
    with pytest.raises(ImageGenerationError, match="animated"):
        generation._clean_image(data.getvalue())


async def test_cancellation_releases_slot_without_interrupting_other_comfy_jobs(make_settings, comfy, simulate):
    polling = asyncio.Event()

    async def wait(request):
        polling.set()
        await asyncio.Future()

    requests = simulate({"prompt_id": "job"}, wait, httpx.Response(400))
    generator = ImageGenerator(make_settings(**comfy))
    task = asyncio.create_task(render(generator.generate("first")))
    await asyncio.wait_for(polling.wait(), timeout=5)
    second = asyncio.create_task(render(generator.generate("second")))
    await asyncio.sleep(0)
    assert len(requests) == 2
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ImageGenerationError, match="HTTP 400"):
        await asyncio.wait_for(second, timeout=5)
    assert [r.url.path for r in requests] == ["/local/prompt", "/local/history/job", "/local/prompt"]


async def test_cancellation_during_conversion_keeps_slot_until_worker_finishes(make_settings, editor, monkeypatch):
    generator = ImageGenerator(make_settings(**editor))
    loop = asyncio.get_running_loop()
    converting = asyncio.Event()
    finish = threading.Event()

    def slow_conversion(data, *, source):
        loop.call_soon_threadsafe(converting.set)
        finish.wait(timeout=5)
        raise ImageGenerationError("abandoned")

    monkeypatch.setattr(generation, "_clean_image", slow_conversion)
    task = asyncio.create_task(render(generator.edit("red", AsyncMock(return_value=png()))))
    try:
        await asyncio.wait_for(converting.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert generator._slots.locked()
    finally:
        finish.set()
    await asyncio.wait_for(generator._slots.acquire(), timeout=5)
    generator._slots.release()


async def test_timeout_covers_queue_and_history_and_never_reposts(make_settings, comfy, simulate):
    async def wait(request):
        await asyncio.Future()

    requests = simulate({"prompt_id": "job"}, wait)
    generator = ImageGenerator(make_settings(**comfy, image_generation_timeout=0.3))
    async with generator._slots:
        with pytest.raises(ImageGenerationError, match="busy") as error:
            await render(generator.generate("waiting"))
        assert not error.value.uncertain
        assert not requests
    with pytest.raises(ImageGenerationError, match="timed out") as error:
        await render(generator.generate("hello"))
    assert error.value.uncertain
    assert [r.method for r in requests] == ["POST", "GET"]


async def test_disabled_by_default_and_svg_stays_available(make_context, make_update):
    context = make_context("unused")
    update = make_update(text="/image a sunset")
    names = {tool.name for tool in builtin_tools(update, context, context.bot_llm)}
    assert "generate_image" not in names
    assert "generate_svg" in names
    await image_cmd(update, context)
    assert "SECTOR_AI_IMAGE_GENERATION_PROVIDER" in update.message.shown()[0]


@pytest.mark.parametrize("size,method", [((32, 24), "reply_photo"), ((100, 2), "reply_document")])
async def test_direct_image_needs_no_chat_model_and_keeps_only_receipt(
    make_settings, make_context, make_update, simulate, size, method
):
    settings = make_settings(**OPENAI, agent_tools_enabled=False, disabled_tools=["generate_image"])
    context = make_context(model=ToolModel(responses=[]), settings=settings)
    update = make_update(text="/image@bot a blue sky", message_id=45)
    update.update_id = 92
    media = SimpleNamespace(file_id="sky")
    sent = SimpleNamespace(message_id=46, **({"photo": [media]} if method == "reply_photo" else {"document": media}))
    delivery = AsyncMock(return_value=sent)
    setattr(update.message, method, delivery)
    requests = simulate(openai_response(png(size)))
    await image_cmd(update, context)
    await image_cmd(update, context)  # Telegram redelivery.
    assert not context.bot_llm.received
    assert len(requests) == 1
    assert json.loads(requests[0].content)["prompt"] == "a blue sky"
    delivery.assert_awaited_once()
    kwargs = delivery.await_args.kwargs
    if method == "reply_document":
        assert kwargs["filename"] == "Image.png"
    assert not update.message.shown()
    user, receipt = context.chat_message_history
    assert isinstance(user, HumanMessage) and "/image" in user.content
    assert isinstance(receipt, AIMessage) and f"{size[0]}x{size[1]}" in receipt.content
    assert "secret graph" not in str(encode_message(receipt))
    assert image_generator(context.bot_data) is image_generator(context.bot_data)


async def test_image_usage_and_invalid_prompts(make_settings, make_context, make_update, simulate):
    context = make_context("unused", settings=make_settings(**OPENAI))
    update = make_update(text="/image  ")
    requests = simulate()
    await image_cmd(update, context)
    assert "Usage: /image" in update.message.shown()[0]
    tool = generate_image_tool(update, context)
    for value in (None, " ", "\0", "\ud800", "x" * 16001):
        result = await tool.invoke({"prompt": value})
        assert result["status"] == "error"
    assert not requests


async def test_direct_generation_error_is_safe_for_chat(make_settings, make_context, make_update, simulate):
    context = make_context("unused", settings=make_settings(**OPENAI))
    update = make_update(text="/image blue moon")
    requests = simulate(httpx.Response(400, text="private backend detail"))
    await image_cmd(update, context)
    [message] = update.message.shown()
    assert "400" in message
    assert "private" not in message
    assert not update.message.calls_to("reply_photo")
    assert len(requests) == 1


async def test_agent_exposes_image_and_svg_and_caches_delivery(make_context, make_settings, make_update, simulate):
    settings = make_settings(**OPENAI, context_length=16384, default_model_vision=False)
    model = ToolModel(
        responses=[
            tool_call("generate_image", "a boat"),
            tool_call("generate_image", "a boat", identifier="duplicate"),
            AIMessage(content=""),
        ]
    )
    context = make_context(model=model, settings=settings)
    update = make_update(text="paint a boat", message_id=61)
    update.message.reply_photo = AsyncMock(
        return_value=SimpleNamespace(message_id=62, photo=[SimpleNamespace(file_id="boat")])
    )
    requests = simulate(openai_response())
    await run_agent(update, context, force=True)
    names = {tool["function"]["name"] for tool in model.received_kwargs[0]["tools"]}
    assert {"generate_image", "generate_svg"} <= names
    assert any("generate_image" in m.content for m in model.received[0] if isinstance(m, SystemMessage))
    assert generate_image_tool(update, context).timeout > settings.image_generation_timeout
    assert len(requests) == update.message.reply_photo.await_count == 1
    first, second = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert first == second
    assert first["status"] == "delivered" and first["kind"] == "image"
    assert (first["width"], first["height"]) == (32, 24)
    assert first["telegram"]["message_id"] == 62
    assert not {"png", "prompt", "workflow", "b64_json", "revised_prompt"} & first.keys()
    assert "private prompt" not in str(first)


async def test_disabled_tool_is_removed_from_instructions(make_context, make_settings, make_update):
    settings = make_settings(**OPENAI, context_length=16384, disabled_tools=["generate_image"])
    model = ToolModel(responses=[AIMessage(content="ok")])
    context = make_context(model=model, settings=settings)
    await run_agent(make_update(text="hello"), context, force=True)
    assert "generate_image" not in str(model.received_kwargs[0]["tools"])
    assert not any("generate_image" in m.content for m in model.received[0] if isinstance(m, SystemMessage))


@pytest.mark.parametrize(
    "failure",
    [
        "timeout",
        "queued",
        "history",
        "empty_item",
        "partial",
        "malformed",
        "invalid_png",
        "redirect",
        "comfy_redirect",
        "view_missing",
        "view_oversized",
        "view_compressed",
        "view_no_output",
    ],
)
async def test_uncertain_provider_blocks_another_generation(
    make_context, make_settings, make_update, simulate, comfy, monkeypatch, failure
):
    use_comfy = failure in {"history", "partial", "comfy_redirect"} or failure.startswith("view_")
    settings = make_settings(**(comfy if use_comfy else OPENAI), context_length=16384)
    calls = tool_call("generate_image", "boat")
    calls.tool_calls.extend(tool_call("generate_image", "ship", identifier="different").tool_calls)
    context = make_context(
        model=ToolModel(responses=[calls, AIMessage(content="The job may still run.")]), settings=settings
    )
    if failure == "history":
        monkeypatch.setattr(generation, "MAX_JSON_BYTES", 100)
        requests = simulate({"prompt_id": "job"}, {"job": {"output": "x" * 100}})
    elif failure.startswith("view_"):
        monkeypatch.setattr(generation, "MAX_IMAGE_BYTES", 100)
        outputs = {} if failure == "view_no_output" else {"save": {"images": [{"type": "output", "filename": "x.png"}]}}
        response = {
            "view_missing": httpx.Response(404),
            "view_oversized": httpx.Response(200, content=b"x" * 101),
            "view_compressed": httpx.Response(200, headers={"content-encoding": "gzip"}),
        }.get(failure)
        requests = simulate({"prompt_id": "job"}, {"job": {"outputs": outputs}}, response)
    elif failure == "queued":
        requests = simulate(httpx.Response(202, json={"id": "abc", "status": "queued"}))
    elif failure == "empty_item":
        requests = simulate({"data": [{}]})
    elif failure == "partial":
        requests = simulate({"prompt_id": "abc", "node_errors": {"edit": "invalid"}})
    elif failure == "malformed":
        requests = simulate({"data": [{"b64_json": "unreadable!"}]})
    elif failure == "invalid_png":
        requests = simulate(openai_response(b"not an image"))
    elif failure in {"redirect", "comfy_redirect"}:
        requests = simulate(httpx.Response(303, headers={"location": "/queued/job"}))
    else:
        requests = simulate(httpx.ReadTimeout("private"))
    await run_agent(make_update(text="paint a boat"), context, force=True)
    assert sum(r.method == "POST" for r in requests) == 1
    assert all(r.url.path != "/queued/job" for r in requests)
    first, second = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert first["status"] == "execution_uncertain"
    assert "blocked" in second["error"]


async def test_uncertain_telegram_send_does_not_fall_back_to_a_document(
    make_context, make_settings, make_update, simulate
):
    context = make_context("unused", settings=make_settings(**OPENAI))
    update = make_update(text="draw")
    update.message.reply_photo = AsyncMock(side_effect=NetworkError("lost acknowledgement"))
    requests = simulate(openai_response())
    result = await generate_image_tool(update, context).invoke({"prompt": "cat"})
    assert result["status"] == "delivery_uncertain"
    update.message.reply_photo.assert_awaited_once()
    assert not update.message.calls_to("reply_document")
    assert len(requests) == 1


@pytest.mark.parametrize(
    "error", [TelegramError("Invalid server response"), KeyError("result"), True, SimpleNamespace(message_id=12)]
)
async def test_unreadable_send_ack_blocks_another_billable_call(make_update, edit_context, simulate, error):
    calls = tool_call("generate_image", "boat")
    calls.tool_calls.extend(tool_call("generate_image", "ship", identifier="different").tool_calls)
    context = edit_context(ToolModel(responses=[calls, AIMessage(content="Check the chat.")]), **OPENAI)
    update = make_update(text="draw a boat", message_id=10)
    update.message.reply_photo = (
        AsyncMock(side_effect=error) if isinstance(error, Exception) else AsyncMock(return_value=error)
    )
    requests = simulate(openai_response())
    await run_agent(update, context, force=True)
    assert len(requests) == 1
    first, second = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert first["status"] == "delivery_uncertain"
    assert "blocked" in second["error"]


async def test_rejected_photo_is_a_confirmed_failure(make_update, edit_context, simulate):
    context = edit_context(**OPENAI)
    update = make_update(text="draw")
    update.message.reply_photo = AsyncMock(side_effect=BadRequest("rejected"))
    simulate(openai_response())
    result = await generate_image_tool(update, context).invoke({"prompt": "cat"})
    assert result["status"] == "delivery_failed"
    assert "unconfirmed_image_delivery" not in context.conversation_data


@pytest.mark.parametrize(
    "response",
    [True, SimpleNamespace(message_id=0, document=SimpleNamespace(file_id="id")), SimpleNamespace(message_id=12)],
)
async def test_unconfirmed_svg_delivery_blocks_followup_generation(response, make_update, edit_context, simulate):
    calls = tool_call("generate_svg", "boat")
    calls.tool_calls.extend(tool_call("generate_image", "ship", identifier="second").tool_calls)
    model = ToolModel(responses=[calls, AIMessage(content=SVG), AIMessage(content="Check chat.")])
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    update = make_update(text="draw a boat", message_id=10)
    update.message.reply_photo = AsyncMock(return_value=response)
    requests = simulate()
    await run_agent(update, context, force=True)
    first, second = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert first["status"] == "delivery_uncertain"
    assert "blocked" in second["error"]
    assert context.conversation_data["unconfirmed_image_delivery"] is True
    assert not requests


async def test_provider_slot_is_held_until_telegram_finishes(make_update, edit_context, simulate):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    update = make_update(text="draw", message_id=1)
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_upload(**kwargs):
        started.set()
        await release.wait()
        return SimpleNamespace(message_id=2, photo=[SimpleNamespace(file_id="boat")])

    update.message.reply_photo = AsyncMock(side_effect=slow_upload)
    requests = simulate(openai_response(), openai_response())
    generator = image_generator(context.bot_data)
    tool = generate_image_tool(update, context)
    task = asyncio.create_task(tool.invoke({"prompt": "boat"}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert generator._slots.locked()
        download = AsyncMock(return_value=png())
        queued = asyncio.create_task(render(generator.edit("snow", download)))
        await asyncio.sleep(0)
        download.assert_not_awaited()
        assert len(requests) == 1
    finally:
        release.set()
        result = await asyncio.wait_for(task, timeout=5)
    assert result["status"] == "delivered"
    await asyncio.wait_for(queued, timeout=5)
    assert len(requests) == 2
    assert not generator._slots.locked()


@pytest.fixture
def editor(comfy, tmp_path):
    path = tmp_path / "edit.json"
    inputs = {"text": "Scene: %prompt%", "file": "%image%", "args": ["%strength%", "%width%", "%height%"]}
    path.write_text(json.dumps({"any": {"class_type": "MyEditor", "inputs": inputs}}), encoding="utf-8")
    return {**comfy, "image_edit_workflow": str(path), "image_edit_strength": 0.65}


@pytest.fixture
def photo(make_photo):
    def make(name):
        size = make_photo(file_unique_id=f"unique-{name}")
        size.file_id = name
        return size

    return make


@pytest.fixture
def edit_context(make_context, make_settings, tmp_path):
    def make(model=None, **settings):
        path = tmp_path / "telegram.png"
        path.write_bytes(png())
        context = make_context(model=model, settings=make_settings(context_length=16384, **settings))
        context.bot.get_file = AsyncMock(return_value=SimpleNamespace(file_path=str(path)))
        context.bot.get_chat = AsyncMock(return_value=SimpleNamespace(id=1, has_protected_content=None))
        context.bot.get_chat_member = AsyncMock(return_value=SimpleNamespace(user=context.bot, status="member"))
        context.bot.get_me = AsyncMock(
            return_value=SimpleNamespace(username="testbot", can_read_all_group_messages=True)
        )
        return context

    return make


@pytest.fixture
async def restart_editor(tmp_path, edit_context):
    url = f"sqlite:///{tmp_path / 'image-chat.db'}"
    await upgrade(url)
    applications = []

    async def boot(model=None, *, editing=True, full_visibility=True, crashed=False, **options):
        if applications:
            if not crashed:
                await polling_stopped(applications[-1])
            await applications[-1].bot_data["chat_store"].engine.dispose()
        context = edit_context(model, **OPENAI, image_edit_openai_enabled=editing, **options)
        context.bot.can_read_all_group_messages = full_visibility
        store = ChatStore(url, context.bot.id)
        await store.start(context.bot_data, can_read_all_group_messages=full_visibility)
        context.bot_data["chat_store"] = store
        applications.append(context.application)
        await load_topic(context, 0)
        return context

    yield boot
    for application in applications:
        await application.bot_data["chat_store"].engine.dispose()


def test_edit_configuration_is_explicit_and_provider_specific(make_settings, comfy, editor, tmp_path):
    for options in (
        {"image_edit_openai_enabled": True},
        {**OPENAI, "image_edit_workflow": "x"},
        {**comfy, "image_edit_openai_enabled": True},
        {**editor, "image_edit_strength": 0.0},
    ):
        with pytest.raises(ValidationError):
            make_settings(**options)
    assert not make_settings(**comfy).image_edit_enabled
    with pytest.raises(ValueError, match="cannot contain edit"):
        ImageGenerator(make_settings(**{**comfy, "image_generation_workflow": editor["image_edit_workflow"]}))
    for text in ("bad json", '{"x":{"class_type":"Custom","inputs":{"x":"%prompt%", "y":"file-%image%"}}}'):
        (tmp_path / "edit.json").write_text(text)
        with pytest.raises(ValueError, match="IMAGE_EDIT_WORKFLOW"):
            ImageGenerator(make_settings(**editor))


async def test_edit_requires_explicit_opt_in(make_update, edit_context, simulate):
    context = edit_context(**OPENAI)
    update = make_update(text="/edit-image paint", message_id=51)
    requests = simulate()
    assert "edit_image" not in {tool.name for tool in builtin_tools(update, context, context.bot_llm)}
    await edit_image_cmd(update, context)
    assert "disabled" in update.message.shown()[0]
    with pytest.raises(ImageGenerationError, match="disabled"):
        await render(image_generator(context.bot_data).edit("image", AsyncMock()))
    assert not requests


async def uploaded(request):
    body = await request.aread()
    assert b"secret graph" not in body and b"private path" not in body
    assert b"image/png" in body and b"\x89PNG" in body
    name = re.search(rb'filename="(sector-[a-f0-9]{32}\.png)"', body)[1].decode()
    return httpx.Response(200, json={"name": name, "type": "input", "subfolder": ""})


def edit_responses():
    record = {"outputs": {"xyz": {"images": [{"type": "output", "filename": "edited.png"}]}}}
    return uploaded, {"prompt_id": "edit"}, {"edit": record}, httpx.Response(200, content=png())


@pytest.mark.parametrize("strength", [None, 0.4])
async def test_edit_comfy_upload_and_substitution(strength, make_settings, editor, simulate, tmp_path):
    gen = ImageGenerator(make_settings(**editor, image_generation_size="512x512", image_generation_api_key="key"))
    (tmp_path / "edit.json").unlink()
    requests = simulate(*edit_responses())
    result = await render(gen.edit("%image% and %strength%", AsyncMock(return_value=png((40, 64))), strength))
    assert result.width == 32 and not Image.open(result.png).info
    assert [r.url.path for r in requests] == [
        "/local/upload/image",
        "/local/prompt",
        "/local/history/edit",
        "/local/view",
    ]
    assert all(r.headers["Authorization"] == "Bearer key" for r in requests)
    inputs = json.loads(requests[1].content)["prompt"]["any"]["inputs"]
    assert inputs["file"].encode() in requests[0].content
    assert inputs["args"] == [strength or 0.65, 40, 64]
    assert inputs["text"] == "Scene: %image% and %strength%"


@pytest.mark.parametrize("strength", [0, 1, True, "0.4", float("nan"), 0.00001])
async def test_refuse_bad_strength_before_download(make_settings, editor, strength):
    download = AsyncMock()
    with pytest.raises(ImageGenerationError, match="strength"):
        await render(ImageGenerator(make_settings(**editor)).edit("prompt", download, strength))
    download.assert_not_awaited()


async def test_source_and_upload_failures_never_submit(make_settings, editor, simulate):
    gen = ImageGenerator(make_settings(**editor))
    for source in (None, AsyncMock(return_value=b"bad")):
        requests = simulate()
        with pytest.raises(ImageGenerationError):
            await render(gen.edit("red", source))
        assert not requests
    for failure in (
        {"name": "../danger", "type": "input"},
        httpx.ReadTimeout("file URL"),
        httpx.Response(400),
        httpx.Response(503),
        httpx.Response(200, content=b"bad"),
    ):
        requests = simulate(failure)
        with pytest.raises(ImageGenerationError) as error:
            await render(gen.edit("red", AsyncMock(return_value=png())))
        assert not error.value.uncertain and "file URL" not in str(error.value)
        assert [r.url.path for r in requests] == ["/local/upload/image"]


async def test_edit_and_generation_share_slots(make_settings, editor):
    gen = ImageGenerator(make_settings(**editor, image_generation_timeout=0.1))
    download = AsyncMock()
    async with gen._slots:
        with pytest.raises(ImageGenerationError, match="busy"):
            await render(gen.edit("red", download))
    download.assert_not_awaited()


@pytest.mark.parametrize("use_comfy", [False, True])
async def test_local_image_edits_ignore_environment_proxies(use_comfy, editor, make_settings, simulate, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("NO_PROXY", "")
    proxies = []
    init = httpx.AsyncHTTPTransport.__init__

    def capture_transport(self, *args, **kwargs):
        if kwargs.get("proxy") is not None:
            proxies.append(kwargs["proxy"])
        init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__init__", capture_transport)
    options = editor if use_comfy else {**OPENAI, "image_edit_openai_enabled": True}
    url = "http://127.0.0.1:8188" if use_comfy else "http://host.docker.internal:8000"
    settings = make_settings(**{**options, "image_generation_base_url": url, "image_generation_api_key": "local-key"})
    requests = simulate(*(edit_responses() if use_comfy else [openai_response()]))
    await render(ImageGenerator(settings).edit("paint it", AsyncMock(return_value=png())))
    assert requests and all(str(r.url).startswith(url + "/") for r in requests)
    assert not proxies


async def test_openai_multipart_edit(make_update, edit_context, simulate):
    context = edit_context(
        **OPENAI,
        image_edit_openai_enabled=True,
        image_generation_size="512x512",
        image_generation_response_format="b64_json",
        image_generation_api_key="edit-key",
    )
    assert "strength" not in edit_image_tool(make_update(), context).parameters["properties"]
    gen = image_generator(context.bot_data)
    requests = simulate(openai_response())
    with pytest.raises(ImageGenerationError, match="support strength"):
        await render(gen.edit("paint", AsyncMock(), 0.3))
    await render(gen.edit("paint it blue", AsyncMock(return_value=png())))
    [request] = requests
    assert request.method == "POST" and str(request.url) == "https://images.example/v1/images/edits"
    assert request.headers["Authorization"] == "Bearer edit-key"
    body = await request.aread()
    assert all(
        v in body for v in [b"image/png", b'filename="source.png"', b"local-painter", b"paint it blue", b"b64_json"]
    )
    assert b"secret graph" not in body and b"512x512" not in body


@pytest.mark.parametrize("command", ["/edit-image", "/edit_image", "/EDIT-IMAGE@TestBot", "/edit_image@testbot"])
def test_edit_command_routing(command):
    handler = ImageCommandHandler("edit_image", edit_image_cmd)
    bot = SimpleNamespace(username="TestBot")

    def check(text, **values):
        message = {"message_id": 1, "chat": {"id": 1, "type": "private"}, "date": 1234, "text": text, **values}
        return handler.check_update(Update.de_json({"update_id": 1, "message": message}, bot))

    assert check(command + " frost", entities=[{"type": "bot_command", "offset": 0, "length": 5}]) == (["frost"], True)
    assert check(command) == ([], True)
    for kind in ("code", "pre", "blockquote", "expandable_blockquote"):
        assert not check(command + " frost", entities=[{"type": kind, "offset": 0, "length": len(command)}])
    assert check(command + " frost", entities=[{"type": "code", "offset": len(command) + 1, "length": 5}])
    for invalid in ["/edit", "/edit-image@OtherBot hi", "/edit-imagery", "discuss /edit-image"]:
        assert not check(invalid)
    assert not check(
        None, caption=command, photo=[{"file_id": "p", "file_unique_id": "uid", "width": 20, "height": 20}]
    )


def test_automatic_discussion_mirrors_cannot_trigger_raster_tools(edit_context, make_update):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    mirrored = make_update(text="@testbot make it blue", message_id=11)
    mirrored.message.is_automatic_forward = True
    names = {tool.name for tool in builtin_tools(mirrored, context, context.bot_llm)}
    assert names.isdisjoint({"generate_image", "edit_image"})


def test_story_reply_never_selects_an_older_photo(edit_context, make_update, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("old")], message_id=10).message)
    chat = {"id": 1, "type": "private"}
    message = {
        "message_id": 11,
        "chat": chat,
        "date": 1234,
        "text": "/edit-image blue",
        "reply_to_story": {"chat": chat, "id": 7},
    }
    update = Update.de_json({"update_id": 100, "message": message}, SimpleNamespace(username="TestBot"))
    assert ImageCommandHandler("edit_image", edit_image_cmd).check_update(update)
    for selection in (None, 10):
        with pytest.raises(ImageGenerationError):
            resolve_image(context, update, selection)


@pytest.mark.parametrize("text", ["/edit-image", "/edit-image --strength high blue", "/edit-image --strength 0.3"])
async def test_edit_command_usage(text, make_update, edit_context, editor):
    update = make_update(text=text, message_id=1)
    await edit_image_cmd(update, edit_context(**editor))
    assert "Usage: /edit-image" in update.message.shown()[0]


async def test_edit_command_prefers_reply_and_records_result(editor, make_update, edit_context, photo, simulate):
    context = edit_context(**editor, agent_tools_enabled=False, disabled_tools=["edit_image"])
    reply = make_update(text=None, message_id=1, photos=[photo("small"), photo("large")]).message
    update = make_update(text="/edit-image --strength 0.8 ice", message_id=4, reply_to_message=reply)
    update.update_id = 55
    sent = make_update(text=None, photos=[photo("result")], message_id=5).message
    update.message.reply_photo = AsyncMock(return_value=sent)
    requests = simulate(*edit_responses())
    await edit_image_cmd(update, context)
    await edit_image_cmd(update, context)
    context.bot.get_file.assert_awaited_once_with("large", read_timeout=30, connect_timeout=30)
    assert len(requests) == 4
    inputs = json.loads(requests[1].content)["prompt"]["any"]["inputs"]
    assert inputs["args"][0] == 0.8 and inputs["text"] == "Scene: ice"
    receipt = context.chat_message_history[-1]
    assert "message_id=5" in receipt.content and "result" not in receipt.content
    assert receipt.additional_kwargs[IMAGE_REFERENCE]["file_id"] == "result"
    assert resolve_image(context, make_update(message_id=6)) == ImageSource(5, "result")


async def test_history_round_trip_and_iterative_edits(make_update, restart_editor, photo, simulate):
    call = tool_call("edit_image")
    call.tool_calls[0]["args"] = {"message_id": 2, "prompt": "blue"}
    model = ToolModel(responses=[call, AIMessage(content="")])
    context = await restart_editor()
    first = make_update(text="/image a house", message_id=1)
    first.message.reply_photo = AsyncMock(return_value=make_update(message_id=2, photos=[photo("original")]).message)
    requests = simulate(openai_response(), openai_response(), openai_response())
    await image_cmd(first, context)
    context = await restart_editor(model)
    update = make_update(text="make it blue", message_id=3)
    update.message.reply_photo = AsyncMock(return_value=make_update(message_id=4, photos=[photo("blue-id")]).message)
    await run_agent(update, context, force=True)
    assert any("edit_image" in m.content for m in model.received[0] if isinstance(m, SystemMessage))
    assert any("message_id=2" in m.content for m in model.received[0] if isinstance(m, AIMessage))
    [receipt] = [m for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert json.loads(receipt.content)["source_message_id"] == 2
    assert "blue-id" not in receipt.content
    assert all(IMAGE_REFERENCE not in m.additional_kwargs for messages in model.received for m in messages)
    context.bot.get_file.assert_awaited_once_with("original", read_timeout=30, connect_timeout=30)
    context = await restart_editor()
    next_update = make_update(text="/edit_image snowy", message_id=5)
    next_update.message.reply_photo = AsyncMock(return_value=make_update(message_id=6, photos=[photo("snowy")]).message)
    assert resolve_image(context, next_update, 2) == ImageSource(2, "original")
    await edit_image_cmd(next_update, context)
    context.bot.get_file.assert_awaited_once_with("blue-id", read_timeout=30, connect_timeout=30)
    assert [r.url.path for r in requests] == ["/v1/images/generations", "/v1/images/edits", "/v1/images/edits"]
    context.clear_history()
    with pytest.raises(ImageGenerationError):
        resolve_image(context, next_update, 2)


def test_album_selection_scope_and_ambiguity(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    first = make_update(text=None, photos=[photo("first")], message_id=1).message
    last = make_update(text=None, photos=[photo("last")], message_id=3).message
    doc = SimpleNamespace(file_id="doc", file_name="photo.jpg", mime_type="image/jpeg")
    second = make_update(text=None, document=doc, message_id=2).message
    context.save_user_message(first, album=[first, second, last], documents=[document_record(second)])
    update = make_update(text="paint it", message_id=4)
    with pytest.raises(ImageGenerationError, match="multiple"):
        resolve_image(context, update)
    for mid, expected in enumerate(("first", "doc", "last"), 1):
        assert resolve_image(context, update, mid) == ImageSource(mid, expected)
    current = make_update(message_id=5, document=doc)
    assert resolve_image(context, current) == ImageSource(5, "doc")
    with pytest.raises(ImageGenerationError, match="conflicts"):
        resolve_image(context, current, 1)
    context.bind_topic(8)
    with pytest.raises(ImageGenerationError):
        resolve_image(context, update, 1)
    with pytest.raises(ImageGenerationError):
        resolve_image(context, make_update(reply_to_message=first))


@pytest.mark.parametrize("names", [("clip.gif", "dawn.png", "dusk.png"), ("dawn.png", "dusk.png", "clip.gif")])
def test_mixed_album_prompt_pairs_each_media_marker_with_its_id(names, edit_context, make_update):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    album = []
    for mid, name in enumerate(names, 10):
        doc = SimpleNamespace(file_id=f"private-{name}", file_name=name, mime_type=f"image/{name.split('.')[1]}")
        album.append(make_update(text=None, document=doc, message_id=mid).message)
    context.save_user_message(album[0], album=album, documents=[document_record(m) for m in album])
    context.chat_message_history = [decode_message(encode_message(m)) for m in context.chat_message_history]
    prompt = context._prompt_projection(context.chat_message_history)[0].content
    assert "private-" not in prompt
    markers = [line for line in prompt.splitlines() if line.startswith("[message_id=")]
    assert len(markers) == 3
    for mid, (line, name) in enumerate(zip(markers, names, strict=True), 10):
        assert line.startswith(f"[message_id={mid}] ")
        if name == "clip.gif":
            assert "[gif," in line
        else:
            assert name in line and "image file for editing" in line
            assert resolve_image(context, make_update(message_id=13), mid) == ImageSource(mid, f"private-{name}")


@pytest.mark.parametrize("kind", ["photo", "document", "generated"])
async def test_protected_images_cannot_be_sent_to_the_editor(kind, make_update, restart_editor, photo, simulate):
    context = await restart_editor()
    protected = make_update(text=None, photos=[photo("private")], message_id=10)
    protected.message.has_protected_content = True
    if kind == "document":
        protected.message.photo = []
        protected.message.document = SimpleNamespace(file_id="private", file_name="cabin.png", mime_type="image/png")
    if kind == "generated":
        command = make_update(text="/image cabin", message_id=9)
        command.message.reply_photo = AsyncMock(return_value=protected.message)
        simulate(openai_response())
        await image_cmd(command, context)
        reference = context.chat_message_history[-1].additional_kwargs[IMAGE_REFERENCE]
        with pytest.raises(ImageGenerationError, match="protected"):
            resolve_image(context, command, 10, image_outputs={10: reference})
    else:
        context.save_user_message(protected.message)
        await persist(context)
        with pytest.raises(ImageGenerationError, match="protected"):
            resolve_image(context, protected)
    restored = await restart_editor()
    requests = simulate()
    request = make_update(text="/edit-image red", message_id=11)
    for selected in (None, 10):
        with pytest.raises(ImageGenerationError, match="protected"):
            resolve_image(restored, request, selected)
    request.message.reply_to_message = protected.message
    await edit_image_cmd(request, restored)
    assert "protected" in request.message.last_text()
    restored.bot.get_file.assert_not_awaited()
    assert not requests


@pytest.mark.parametrize("when", ["before", "during", "lookup_failed"])
@pytest.mark.parametrize("live", [False, True])
async def test_chat_protection_is_checked_before_sending_pixels(when, live, make_update, edit_context, photo, simulate):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    original = make_update(text=None, photos=[photo("original")], message_id=10)
    request = make_update(text="/edit-image red", message_id=11, reply_to_message=original.message if live else None)
    context.save_user_message(original.message)
    protected = SimpleNamespace(id=1, has_protected_content=True)
    if when == "during":
        context.bot.get_chat.side_effect = [context.bot.get_chat.return_value, protected]
    elif when == "lookup_failed":
        context.bot.get_chat.side_effect = NetworkError("private Telegram URL")
    else:
        context.bot.get_chat.return_value = protected
    requests = simulate()
    await edit_image_cmd(request, context)
    assert not requests
    assert context.bot.get_file.await_count == int(when == "during")
    assert "private Telegram URL" not in request.message.last_text()
    assert ("verify" if when == "lookup_failed" else "protected") in request.message.last_text()


async def test_protected_reply_retires_older_unprotected_reference(make_update, restart_editor, photo, simulate):
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("original")], message_id=10)
    context.save_user_message(original.message)
    protected = make_update(text=None, photos=[photo("original")], message_id=10).message
    protected.has_protected_content = True
    request = make_update(text="/edit-image red", message_id=11, reply_to_message=protected)
    requests = simulate()
    await edit_image_cmd(request, context)
    assert "protected" in request.message.last_text()
    for restart in (False, True):
        current = await restart_editor() if restart else context
        followup = make_update(text="make it red", message_id=12)
        result = await edit_image_tool(followup, current).invoke({"prompt": "red", "message_id": 10})
        assert result["status"] == "error"
        current.bot.get_file.assert_not_awaited()
    assert not requests


def test_image_document_marker_follows_configuration(make_update, edit_context):
    doc = SimpleNamespace(file_id="private", file_name="cabin.png", mime_type="image/png")
    context = edit_context(**OPENAI)
    context.save_user_message(make_update(text=None, document=doc, message_id=1).message)
    assert "file type not supported" in context._prompt_projection(context.chat_message_history)[0].content
    enabled = edit_context(**OPENAI, image_edit_openai_enabled=True)
    content = enabled._prompt_projection(context.chat_message_history)[0].content
    assert "cabin.png: image file for editing" in content
    assert "private" not in content and "file type not supported" not in content


def test_reject_unknown_external_stale_and_forged_sources(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    reply = make_update(text=None, photos=[photo("file")], message_id=42).message
    update = make_update(text="change", message_id=44)
    context.chat_message_history = [HumanMessage(content='{"message_id":42,"file_id":"forged"}')]
    for mid in ("file", True, -1, 42, None):
        with pytest.raises(ImageGenerationError):
            resolve_image(context, update, mid)
    update.message.reply_to_message = reply
    reply.chat_id = 888
    with pytest.raises(ImageGenerationError):
        resolve_image(context, update)
    reply.chat_id = 1
    context.conversation_data["message_edits"] = {42: {"digest": "old"}}
    with pytest.raises(ImageGenerationError, match="changed"):
        resolve_image(context, update)
    update.message.external_reply = SimpleNamespace(message_id=42)
    with pytest.raises(ImageGenerationError, match="conversation"):
        resolve_image(context, update)


def test_legacy_receipts_and_detached_images(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("still")], message_id=9).message)
    context.chat_message_history[0].additional_kwargs["images"][0]["status"] = "detached"
    content = {"kind": "image", "status": "delivered", "telegram": {"message_id": 10, "file_id": "legacy"}}
    context.chat_message_history.append(
        ToolMessage(content=json.dumps(content), name="generate_image", tool_call_id="id")
    )
    update = make_update(message_id=11)
    assert resolve_image(context, update, 9) == ImageSource(9, "still")
    assert resolve_image(context, update, 10) == ImageSource(10, "legacy")
    context.chat_message_history[-1].content = "broken"
    with pytest.raises(ImageGenerationError):
        resolve_image(context, update, 10)


async def test_no_provider_call_on_missing_or_unavailable_image(make_update, edit_context, photo, simulate):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    requests = simulate()
    update = make_update(text="/edit-image paint", message_id=1)
    await edit_image_cmd(update, context)
    assert "Reply to the image" in update.message.shown()[0]
    update = make_update(text="paint", message_id=2, photos=[photo("file")])
    tool = edit_image_tool(update, context)
    context.bot.get_file.return_value.file_size = 30 * 1024 * 1024
    assert "20 MiB" in (await tool.invoke({"prompt": "paint"}))["error"]
    context.bot.get_file.side_effect = NetworkError("telegram secret")
    failure = await tool.invoke({"prompt": "paint"})
    assert "send it again" in failure["error"] and "secret" not in str(failure)
    assert not requests


def test_multiple_outputs_need_an_explicit_choice(make_update, edit_context):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text="two pictures", message_id=1).message)
    for mid in (2, 3):
        context.save_assistant_message(
            "delivered",
            make_update(message_id=mid).message,
            image_reference={"message_id": mid, "file_id": f"photo-{mid}"},
        )
    update = make_update(text="paint it", message_id=4)
    with pytest.raises(ImageGenerationError, match="multiple"):
        resolve_image(context, update)
    assert resolve_image(context, update, 2) == ImageSource(2, "photo-2")


@pytest.mark.parametrize("group", ["group", "supergroup"])
async def test_incomplete_group_history_requires_a_user_selection(group, make_update, edit_context, photo, simulate):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.bot.can_read_all_group_messages = False
    original = make_update(text=None, photos=[photo("alice")], message_id=11).message
    original.chat.type = group
    context.save_user_message(original)
    # Telegram hid Bob's intervening photo from the bot in privacy mode.
    bob = make_update(text="/edit_image@TestBot blue", message_id=13)
    bob.effective_chat.type = bob.message.chat.type = group
    bob.message.from_user.id = bob.effective_user.id = 100
    requests = simulate()
    await edit_image_cmd(bob, context)
    assert "Reply to the image" in bob.message.shown()[0]
    # A model-selected ID is still a guess when messages may be missing.
    result = await edit_image_tool(bob, context).invoke({"prompt": "blue", "message_id": 11})
    assert result["status"] == "error"
    context.bot.get_file.assert_not_awaited()
    assert not requests
    bob.message.reply_to_message = original
    assert resolve_image(context, bob) == ImageSource(11, "alice")
    bob.message.reply_to_message = None
    context.bot.can_read_all_group_messages = True
    with pytest.raises(ImageGenerationError):
        resolve_image(context, bob)


@pytest.mark.parametrize("when", ["join", "failed_join", "before", "during", "lookup_failed", "full"])
async def test_stale_profile_cannot_authorize_group_history(when, make_update, restart_editor, photo, simulate):
    context = await restart_editor()
    # The startup getMe result still says the bot can see every message.
    assert context.bot.can_read_all_group_messages
    full = context.bot.get_me.return_value
    hidden = SimpleNamespace(username="testbot", can_read_all_group_messages=False)
    error = NetworkError("private Telegram URL")
    if when in {"join", "failed_join"}:
        context.bot.get_me.side_effect = [hidden if when == "join" else error]
    await handle_bot_membership(membership_update(member("left"), member("member")), context)
    context.bot.get_me.side_effect = None
    original = make_update(text=None, photos=[photo("visible")], message_id=10)
    request = make_update(text="/edit_image red", message_id=11)
    for update in (original, request):
        update.effective_chat.type = update.message.chat.type = "supergroup"
    context.save_user_message(original.message)
    if when in {"join", "failed_join"}:
        # A later profile refresh cannot recover a hidden photo from this interval.
        await persist(context)
        context = await restart_editor()
    if when == "before":
        context.bot.get_me.return_value = hidden
    elif when == "during":
        context.bot.get_me.side_effect = [full, hidden]
    elif when == "lookup_failed":
        context.bot.get_me.side_effect = error
    request.message.reply_photo = AsyncMock(return_value=make_update(message_id=13, photos=[photo("blue")]).message)
    requests = simulate(openai_response())
    await edit_image_cmd(request, context)
    assert len(requests) == int(when == "full")
    assert context.bot.get_file.await_count == int(when in {"during", "full"})
    if when != "full":
        assert "private Telegram URL" not in request.message.last_text()
        assert "Reply to" in request.message.last_text()
        request.message.reply_to_message = original.message
        assert resolve_image(context, request) == ImageSource(10, "visible")


async def test_membership_refresh_cannot_certify_a_later_join(make_update, restart_editor, photo):
    context = await restart_editor()
    started, release = asyncio.Event(), asyncio.Event()

    async def profile():
        started.set()
        await release.wait()
        return context.bot.get_me.return_value

    context.bot.get_me.side_effect = profile
    joining = asyncio.create_task(
        handle_bot_membership(membership_update(member("left"), member("member"), update_id=100), context)
    )
    other = type(context)(context.application, chat_id=1, user_id=99)
    topic = type(context)(context.application, chat_id=1, user_id=99)
    await load_topic(topic, 7)
    topic.bind_topic(7)
    try:
        await asyncio.wait_for(started.wait(), 5)
        leaving = asyncio.create_task(
            handle_bot_membership(membership_update(member("member"), member("left"), update_id=101), other)
        )
        await until(lambda: len(context.conversation_data["turns"]) == 2)
    finally:
        release.set()
    await finish(joining, leaving)
    assert not topic.group_images_visible()
    context.bot.get_me.side_effect = None
    await handle_bot_membership(membership_update(member("left"), member("member"), update_id=102), other)
    assert topic.group_images_visible()
    fresh = make_update(text=None, photos=[photo("after")], message_id=10, thread_id=7)
    fresh.message.chat.type = "supergroup"
    topic.save_user_message(fresh.message)
    followup = make_update(message_id=11, thread_id=7)
    followup.effective_chat.type = "supergroup"
    assert resolve_image(topic, followup) == ImageSource(10, "after")


@pytest.mark.parametrize("gap", ["privacy", "editing_off", "legacy", "no_visible_update", "rejoined", "uninterrupted"])
async def test_only_continuously_observed_images_can_be_selected_after_restart(
    gap, make_update, restart_editor, photo, simulate
):
    context = await restart_editor(editing=gap != "editing_off", full_visibility=gap != "privacy")
    original = make_update(text=None, photos=[photo("alice")], message_id=10)
    original.effective_chat.type = original.message.chat.type = "supergroup"
    await run_agent(original, context, photos=[original.message], debounce=True, engage=False)
    if gap == "legacy":
        context.conversation_data.pop("group_image_history_start", None)
        await persist(context)
    if gap == "no_visible_update":
        # During a whole privacy-mode run, Telegram may deliver nothing in this topic.
        await restart_editor(full_visibility=False)
    if gap == "rejoined":
        context.chat_data["bot_membership"] = {"status": "member", "changed_at": "2026-12-01T00:00:00Z", "sequence": 44}
        await persist(context)
    if gap == "editing_off":
        other = make_update(text=None, message_id=11)
        other.effective_chat.type = other.message.chat.type = "supergroup"
        other.message.video = SimpleNamespace(file_id="bob")
        await handle_video(other, context)
    restored = await restart_editor()
    bob = make_update(text="/edit-image blue", message_id=12 if gap == "editing_off" else 11)
    bob.effective_chat.type = bob.message.chat.type = "supergroup"
    bob.message.from_user.id = bob.effective_user.id = 100
    if gap == "uninterrupted":
        assert resolve_image(restored, bob) == resolve_image(restored, bob, 10) == ImageSource(10, "alice")
        return
    requests = simulate()
    await edit_image_cmd(bob, restored)
    result = await edit_image_tool(bob, restored).invoke({"prompt": "blue", "message_id": 10})
    assert result["status"] == "error" and "Reply to" in result["error"]
    restored.bot.get_file.assert_not_awaited()
    assert not requests
    bob.message.reply_to_message = original.message
    assert resolve_image(restored, bob) == ImageSource(10, "alice")
    fresh = make_update(text=None, photos=[photo("bob")], message_id=13)
    fresh.effective_chat.type = fresh.message.chat.type = "supergroup"
    await run_agent(fresh, restored, photos=[fresh.message], debounce=True, engage=False)
    followup = make_update(message_id=14)
    followup.effective_chat.type = "supergroup"
    assert resolve_image(restored, followup) == ImageSource(13, "bob")
    with pytest.raises(ImageGenerationError):
        resolve_image(restored, followup, 10)


async def test_private_chat_edits_survive_group_privacy_but_require_continuous_tracking(
    make_update, restart_editor, photo
):
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("input")], message_id=10)
    context.save_user_message(original.message)
    await persist(context)
    private = await restart_editor(full_visibility=False)
    assert resolve_image(private, make_update(message_id=11)) == ImageSource(10, "input")
    await restart_editor(editing=False)
    restored = await restart_editor()
    for mid in (None, 10):
        with pytest.raises(ImageGenerationError):
            resolve_image(restored, make_update(message_id=12), mid)


@pytest.mark.parametrize("gap", ["crash", "expired", "clean"])
async def test_polling_gap_never_falls_back_to_a_stale_photo(
    gap, make_update, restart_editor, photo, simulate, monkeypatch
):
    clock = 1_800_000_000
    monkeypatch.setattr("sector_ai.sector_context.time", lambda: clock)
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("alice")], message_id=10, date=datetime.fromtimestamp(clock, UTC))
    original.effective_chat.type = original.message.chat.type = "supergroup"
    await run_agent(original, context, photos=[original.message], debounce=True, engage=False)
    # Bob's #11 was acknowledged before the process died, or expired at Telegram.
    clock += 86400 if gap == "expired" else 30
    restored = await restart_editor(crashed=gap == "crash")
    request = make_update(text="/edit-image blue", message_id=11 if gap == "clean" else 12)
    request.effective_chat.type = request.message.chat.type = "supergroup"
    request.effective_user.id = request.message.from_user.id = 100
    if gap == "clean":
        assert resolve_image(restored, request) == ImageSource(10, "alice")
        return
    assert restored.image_history_start(group=True) is None
    requests = simulate()
    await edit_image_cmd(request, restored)
    assert "Reply to the image" in request.message.last_text()
    result = await edit_image_tool(request, restored).invoke({"prompt": "blue", "message_id": 10})
    assert result["status"] == "error"
    restored.bot.get_file.assert_not_awaited()
    assert not requests
    request.message.reply_to_message = original.message
    assert resolve_image(restored, request) == ImageSource(10, "alice")


async def test_slow_ingestion_does_not_extend_polling_coverage(make_update, restart_editor, photo, monkeypatch):
    clock = 1_800_000_000
    monkeypatch.setattr("sector_ai.sector_context.time", lambda: clock)
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("early")], message_id=10, date=datetime.fromtimestamp(clock, UTC))
    async with context.conversation_lock:
        incoming = asyncio.create_task(
            run_agent(original, context, photos=[original.message], debounce=True, engage=False)
        )
        await until(lambda: context.conversation_data.get("turns"))
        # Polling stops here. Handlers and SQL finish two minutes later.
        clock += 120
    await finish(incoming)
    clock += 86400 - 60
    restored = await restart_editor()
    with pytest.raises(ImageGenerationError):
        resolve_image(restored, make_update(message_id=12))


@pytest.mark.parametrize("cold", [True, False])
async def test_failed_ingestion_read_cannot_leave_an_older_image_eligible(
    cold, make_update, restart_editor, photo, monkeypatch, simulate
):
    ctx = await restart_editor()
    await load_topic(ctx, 7)
    ctx.bind_topic(7)
    original = make_update(text=None, photos=[photo("alice")], message_id=10, thread_id=7).message
    original.chat.type = "supergroup"
    ctx.save_user_message(original)
    await persist(ctx)
    if cold:
        ctx = await restart_editor()
    store = ctx.bot_data["chat_store"]
    broken_read = AsyncMock(side_effect=RuntimeError("database unavailable"))
    incoming = make_update(text=None, photos=[photo("bob")], message_id=11, thread_id=7)
    request = make_update(text="/edit_image blue", message_id=12, thread_id=7)
    for update in (incoming, request):
        update.effective_chat.type = update.message.chat.type = "supergroup"
    with monkeypatch.context() as patch:
        if cold:
            patch.setattr(store, "_load", broken_read)
        else:
            patch.setattr(SkillStore, "list", broken_read)
        with pytest.raises(StoreStopped):
            await handle_photo(incoming, ctx)
        broken_read.assert_awaited_once()
    requests = simulate()
    with pytest.raises(StoreStopped):
        await edit_image_cmd(request, ctx)
    restored = await restart_editor()
    await edit_image_cmd(request, restored)
    assert "Reply to the image" in request.message.last_text()
    assert not requests
    restored.bot.get_file.assert_not_awaited()


@pytest.mark.parametrize("failure", ["chat_client", "save"])
async def test_failed_media_turn_cannot_expose_a_previous_users_photo(
    failure, make_update, restart_editor, photo, monkeypatch, simulate
):
    context = await restart_editor()
    alice = make_update(text=None, photos=[photo("alice")], message_id=10)
    bob = make_update(text=None, photos=[photo("bob")], message_id=11)
    request = make_update(text="/edit_image red", message_id=12)
    for update in (alice, bob, request):
        update.effective_chat.type = update.message.chat.type = "supergroup"
    context.save_user_message(alice.message)
    await persist(context)
    context = await restart_editor(default_model_vision=False)
    with monkeypatch.context() as patch:
        if failure == "chat_client":
            context.bot_data.pop("llm")
            error = httpx.InvalidURL("bad chat endpoint")
            patch.setattr(context, "load_model", Mock(side_effect=error))
        else:
            error = RuntimeError("save")
            patch.setattr(context, "save_user_message", Mock(side_effect=error))
        with pytest.raises(type(error), match=str(error)):
            await handle_photo(bob, context)
    requests = simulate(openai_response())
    request.message.reply_photo = AsyncMock(return_value=make_update(message_id=13, photos=[photo("result")]).message)
    await edit_image_cmd(request, context)
    if failure == "chat_client":
        context.bot.get_file.assert_awaited_once_with("bob", read_timeout=30, connect_timeout=30)
        assert len(requests) == 1
    else:
        context.bot.get_file.assert_not_awaited()
        assert not requests
        assert "Reply to" in request.message.last_text()
        with pytest.raises(ImageGenerationError):
            resolve_image(context, request, 10)


async def test_channel_membership_gaps_invalidate_history_independently_of_group_privacy(
    make_update, restart_editor, photo
):
    context = await restart_editor(full_visibility=False)
    original = make_update(text=None, photos=[photo("before")], message_id=10)
    request = make_update(text="paint it blue", message_id=14)
    for update in (original, request):
        update.effective_chat.type = update.message.chat.type = "channel"
    context.save_user_message(original.message)
    assert resolve_image(context, request) == ImageSource(10, "before")
    for sequence, (old, new) in enumerate([("administrator", "left"), ("left", "administrator")], 100):
        change = membership_update(member(old), member(new), update_id=sequence)
        payload = change.to_dict()
        payload["my_chat_member"]["chat"]["type"] = "channel"
        await handle_bot_membership(Update.de_json(payload, None), context)
    restored = await restart_editor(full_visibility=False)
    for selected in (None, 10):
        with pytest.raises(ImageGenerationError):
            resolve_image(restored, request, selected)
    request.message.reply_to_message = original.message
    assert resolve_image(restored, request) == ImageSource(10, "before")


@pytest.mark.parametrize("when", ["command", "model", "correction"])
async def test_rejoining_does_not_renew_a_waiting_live_reply(when, make_update, restart_editor, photo, simulate):
    gate = asyncio.Event()
    call = tool_call("edit_image", "red")
    call.tool_calls[0]["args"]["message_id"] = 10
    model = GatedModel(
        responses=[
            (AIMessage(content="superseded"), gate),
            (call, None),
            (AIMessage(content="Please reply again."), None),
        ]
        if when == "correction"
        else [(call, gate), (AIMessage(content="Please reply again."), None)]
    )
    root = await restart_editor(model)
    topic = type(root)(root.application, chat_id=1, user_id=99)
    await load_topic(topic, 7)
    topic.bind_topic(7)
    original = make_update(text=None, photos=[photo("old")], message_id=10, thread_id=7).message
    original.chat.type = "supergroup"
    prompt = "/edit_image red" if when == "command" else "@testbot make this red"
    request = make_update(text=prompt, message_id=11, thread_id=7, reply_to_message=original)
    request.effective_chat.type = request.message.chat.type = "supergroup"
    request.update_id = 99
    requests = simulate(openai_response())

    async def rejoin():
        for sequence, (old, new) in enumerate([("member", "left"), ("left", "member")], 100):
            await handle_bot_membership(membership_update(member(old), member(new), update_id=sequence), root)

    if when == "command":
        async with topic.conversation_lock:
            asking = asyncio.create_task(edit_image_cmd(request, topic))
            await until(lambda: topic.conversation_data.get("turns"))
            await rejoin()
        await finish(asking)
        assert "Reply to" in request.message.last_text()
    else:
        asking = asyncio.create_task(run_agent(request, topic, debounce=True))
        try:
            await until(lambda: len(model.received) == 1)
            await rejoin()
            if when == "correction":
                corrected = make_update(
                    text="@testbot red please", message_id=11, thread_id=7, reply_to_message=original
                )
                corrected.effective_chat.type = corrected.message.chat.type = "supergroup"
                corrected.update_id = 102
                corrected.edited_message, corrected.message = corrected.message, None
                corrected.edited_message.edit_date = corrected.edited_message.date
                await finish(handle_edited_message(corrected, type(root)(root.application, chat_id=1, user_id=99)))
        finally:
            gate.set()
            await finish(asking)
        [receipt] = [json.loads(m.content) for m in topic.chat_message_history if isinstance(m, ToolMessage)]
        assert receipt["status"] == "error" and "Reply to" in receipt["error"]
    root.bot.get_file.assert_not_awaited()
    assert not requests
    fresh = make_update(text="/edit_image red", message_id=12, thread_id=7, reply_to_message=original)
    fresh.effective_chat.type = fresh.message.chat.type = "supergroup"
    fresh.message.reply_photo = AsyncMock(return_value=make_update(message_id=13, photos=[photo("red")]).message)
    await edit_image_cmd(fresh, topic)
    assert len(requests) == 1


@pytest.mark.parametrize("group", ["supergroup", "channel"])
@pytest.mark.parametrize("status", ["left", "restricted", "unknown", "active"])
async def test_live_selection_rechecks_membership(group, status, make_update, restart_editor, photo, simulate):
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("original")], message_id=10).message
    request = make_update(text="/edit_image red", reply_to_message=original, message_id=11)
    request.message.chat.type = request.effective_chat.type = original.chat.type = group
    request.message.reply_photo = AsyncMock(return_value=make_update(message_id=12, photos=[photo("red")]).message)
    if status == "unknown":
        context.bot.get_chat_member.side_effect = NetworkError("private Telegram URL")
    else:
        context.bot.get_chat_member.return_value = SimpleNamespace(
            user=context.bot, status="restricted" if status == "active" else status, is_member=status == "active"
        )
    requests = simulate(openai_response())
    await edit_image_cmd(request, context)
    assert len(requests) == int(status == "active")
    if status == "active":
        assert context.bot.get_chat_member.await_count == 2
        return
    context.bot.get_file.assert_not_awaited()
    assert "membership" in request.message.last_text() and "private Telegram URL" not in request.message.last_text()
    restored = await restart_editor()
    if status == "unknown":
        assert resolve_image(restored, request) == ImageSource(10, "original")
    else:
        with pytest.raises(ImageGenerationError, match="membership"):
            resolve_image(restored, request)
        fresh = make_update(
            text="/edit_image red",
            reply_to_message=original,
            message_id=13,
            date=datetime.now(UTC) + timedelta(seconds=2),
        )
        fresh.message.chat.type = fresh.effective_chat.type = group
        fresh.message.reply_photo = AsyncMock(return_value=make_update(message_id=14, photos=[photo("red")]).message)
        await edit_image_cmd(fresh, restored)
        assert len(requests) == 1
        assert restored.bot.get_chat_member.await_count == 2


async def test_redelivered_request_must_follow_the_latest_join(make_update, restart_editor, photo):
    context = await restart_editor()
    at = datetime.now(UTC).replace(microsecond=0)
    original = make_update(text=None, photos=[photo("old")], message_id=10).message
    request = make_update(text="/edit_image red", reply_to_message=original, message_id=11, date=at)
    request.message.chat.type = request.effective_chat.type = original.chat.type = "supergroup"
    request.update_id = 101
    await handle_bot_membership(
        membership_update(member("member"), member("left"), update_id=100, date=int(at.timestamp())), context
    )
    with pytest.raises(ImageGenerationError, match="membership"):
        resolve_image(context, request)
    await handle_bot_membership(
        membership_update(member("left"), member("member"), update_id=102, date=int(at.timestamp())), context
    )
    restored = await restart_editor()
    with pytest.raises(ImageGenerationError, match="Reply to"):
        resolve_image(restored, request)
    request.update_id = 103
    assert resolve_image(restored, request) == ImageSource(10, "old")


@pytest.mark.parametrize("group", ["supergroup", "channel"])
async def test_fresh_reply_can_recover_after_a_missed_rejoin(group, make_update, restart_editor, photo, simulate):
    context = await restart_editor()
    departed = int(datetime.now(UTC).timestamp()) - 3 * 86400
    removal = membership_update(member("member"), member("left"), date=departed, update_id=500).to_dict()
    removal["my_chat_member"]["chat"]["type"] = group
    await handle_bot_membership(Update.de_json(removal, None), context)
    restored = await restart_editor()
    original = make_update(text=None, photos=[photo("fresh")], message_id=10).message
    request = make_update(text="/edit_image red", reply_to_message=original, message_id=11)
    original.chat.type = request.message.chat.type = request.effective_chat.type = group
    request.update_id = 505
    restored.save_user_message(original)
    sent = make_update(message_id=12, photos=[photo("red")]).message
    sent.chat.type = group
    request.message.reply_photo = AsyncMock(return_value=sent)
    requests = simulate(openai_response())
    await edit_image_cmd(request, restored)
    assert len(requests) == 1
    assert restored.bot.get_chat_member.await_count == 2
    recovered = await restart_editor()
    followup = make_update(message_id=13, date=request.message.date + timedelta(seconds=1))
    followup.effective_chat.type = group
    assert resolve_image(recovered, followup) == ImageSource(12, "red")
    with pytest.raises(ImageGenerationError):
        resolve_image(recovered, followup, 10)


@pytest.mark.parametrize("when", ["membership_read", "download", "permission_lookup"])
async def test_access_failure_during_download_stops_the_provider(
    when, make_update, restart_editor, photo, simulate, monkeypatch
):
    root = await restart_editor()
    topic = type(root)(root.application, chat_id=1, user_id=99)
    await load_topic(topic, 7)
    topic.bind_topic(7)
    store = root.bot_data["chat_store"]
    original = make_update(text=None, photos=[photo("old")], message_id=10, thread_id=7).message
    request = make_update(message_id=11, thread_id=7, reply_to_message=original)
    request.effective_chat.type = request.message.chat.type = original.chat.type = "supergroup"
    tool = edit_image_tool(request, topic)
    requests = simulate(openai_response())

    async def download(*args, **kwargs):
        if when == "download":
            raise StoreStopped("stopped")
        if when == "membership_read":
            store.topics.pop((1, 0))
            monkeypatch.setattr(store, "_load", AsyncMock(side_effect=RuntimeError("read failed")))
            with pytest.raises(StoreStopped):
                await handle_bot_membership(membership_update(member("member"), member("left")), root)
        return root.bot.get_file.return_value

    async def lookup(*args, **kwargs):
        if when == "permission_lookup" and root.bot.get_chat.await_count == 2:
            store.failed = True
        return root.bot.get_chat.return_value

    root.bot.get_file.side_effect = download
    root.bot.get_chat.side_effect = lookup
    with pytest.raises(StoreStopped):
        await tool.invoke({"prompt": "blue"})
    assert not requests


@pytest.mark.parametrize("when", ["model", "download", "slot"])
async def test_history_source_loses_eligibility_before_provider_upload(
    when, make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("original")], message_id=10)
    request = make_update(text="turn it blue", message_id=11)
    for update in (original, request):
        update.message.chat.type = update.effective_chat.type = "supergroup"
    context.save_user_message(original.message)
    assert resolve_image(context, request) == ImageSource(10, "original")
    tool = edit_image_tool(request, context)
    requests = simulate()
    generator = image_generator(context.bot_data)

    async def change():
        for sequence, (old, new) in enumerate([("member", "left"), ("left", "member")], 100):
            await handle_bot_membership(membership_update(member(old), member(new), update_id=sequence), context)

    async def download(*args, **kwargs):
        await change()
        return context.bot.get_file.return_value

    if when == "model":
        await change()
    elif when == "download":
        context.bot.get_file.side_effect = download
    else:
        await generator._slots.acquire()
    task = asyncio.create_task(tool.invoke({"prompt": "blue"}))
    if when == "slot":
        try:
            await asyncio.sleep(0)
            assert not task.done()
            await change()
        finally:
            generator._slots.release()
    result = await asyncio.wait_for(task, 5)
    assert result["status"] == "error" and "Reply to" in result["error"]
    assert context.bot.get_file.await_count == int(when == "download")
    assert not requests
    request.message.reply_to_message = original.message
    assert resolve_image(context, request) == ImageSource(10, "original")


@pytest.mark.parametrize("queued", [True, False])
async def test_membership_transition_invalidates_all_topics_at_admission(
    queued, make_update, restart_editor, photo, simulate
):
    root = await restart_editor()

    def handler():
        return type(root)(root.application, chat_id=1, user_id=99)

    topic = handler()
    await load_topic(topic, 7)
    topic.bind_topic(7)
    original = make_update(text=None, photos=[photo("before")], message_id=10, thread_id=7)
    original.effective_chat.type = original.message.chat.type = "supergroup"
    request = make_update(text="/edit-image blue", message_id=11, thread_id=7)
    request.effective_chat.type = request.message.chat.type = "supergroup"
    changes = [
        membership_update(member("member"), member("left"), update_id=100),
        membership_update(member("left"), member("member"), update_id=101),
    ]
    requests = simulate()
    if queued:
        async with topic.conversation_lock:
            incoming = asyncio.create_task(
                run_agent(original, handler(), photos=[original.message], debounce=True, engage=False)
            )
            await until(lambda: topic.conversation_data.get("turns"))
            for change in changes:
                await handle_bot_membership(change, handler())
        await finish(incoming)
        root = await restart_editor()
        await load_topic(root, 7)
        topic = root
        topic.bind_topic(7)
        await edit_image_cmd(request, topic)
    else:
        await run_agent(original, handler(), photos=[original.message], debounce=True, engage=False)
        assert resolve_image(topic, request) == ImageSource(10, "before")
        async with root.conversation_lock:
            pending = []
            for change in changes:
                pending.append(asyncio.create_task(handle_bot_membership(change, handler())))
                await until(lambda: len(root.conversation_data.get("turns", ())) == len(pending))
            await edit_image_cmd(request, topic)
            result = await edit_image_tool(request, topic).invoke({"prompt": "blue", "message_id": 10})
        await finish(*pending)
        assert result["status"] == "error"
    assert "Reply to the image" in request.message.last_text()
    assert not requests
    root.bot.get_file.assert_not_awaited()
    with pytest.raises(ImageGenerationError):
        resolve_image(topic, request, 10)


def test_group_can_edit_a_current_album_member_only(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("old")], message_id=1).message)
    updates = [make_update(text=None, photos=[photo(str(i))], message_id=i) for i in (2, 3)]
    members = [u.message for u in updates]
    for message in members:
        message.media_group_id = "album"
    update = updates[0]
    update.effective_chat.type = "supergroup"
    update.effective_message = AlbumMessage(members[0], members)
    context.save_user_message(members[0], album=members)
    with pytest.raises(ImageGenerationError, match="multiple"):
        resolve_image(context, update)
    assert resolve_image(context, update, 3) == ImageSource(3, "3")
    with pytest.raises(ImageGenerationError):
        resolve_image(context, update, 1)


async def test_command_waiting_for_prior_turn_cannot_select_a_later_delivery(
    make_update, edit_context, photo, simulate
):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("input")], message_id=10).message)
    update = make_update(text="/edit_image red", message_id=11)
    # The earlier turn finished delivery after the command arrived, but
    # before it could enter the serialized conversation.
    context.save_assistant_message(
        "delivered", make_update(message_id=12).message, image_reference={"message_id": 12, "file_id": "late"}
    )
    requests = simulate()
    await edit_image_cmd(update, context)
    assert "Reply to the image" in update.message.shown()[0]
    with pytest.raises(ImageGenerationError):
        resolve_image(context, update, 12)
    assert resolve_image(context, update, 10) == ImageSource(10, "input")
    context.bot.get_file.assert_not_awaited()
    assert not requests


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("missed_by", [None, 0, 1])
async def test_correction_cannot_move_the_original_request_past_a_replacement(
    explicit, missed_by, make_update, edit_context, photo, simulate
):
    gate = asyncio.Event()
    call = tool_call("edit_image", "red")
    if explicit:
        call.tool_calls[0]["args"]["message_id"] = 10
    model = GatedModel(
        responses=[
            (AIMessage(content="superseded"), gate),
            (call, None),
            (AIMessage(content="Please reply to the photo."), None),
        ]
    )
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    context.bot.can_read_all_group_messages = missed_by is None
    at = datetime.now(UTC).replace(microsecond=0)
    before = at - timedelta(seconds=5)
    original = make_update(text=None, photos=[photo("original")], message_id=10, date=before)
    request = make_update(text="@testbot paint it blue", message_id=11, date=at)
    changed = make_update(text=None, photos=[photo("replacement")], message_id=10, date=before)
    corrected = make_update(text="@testbot paint it red", message_id=11, date=at)
    for sequence, update in enumerate((original, request, changed, corrected), 100):
        update.update_id = sequence
        update.effective_chat.type = update.effective_message.chat.type = "supergroup"
    for update in (original, changed):
        update.message.from_user.id = update.effective_user.id = 100
    for update, moment in ((changed, at), (corrected, at + timedelta(seconds=2))):
        update.edited_message, update.message = update.message, None
        update.edited_message.edit_date = moment
    if missed_by is None:
        context.save_user_message(original.message)
    else:
        # In privacy mode, the only evidence of a replacement may be
        # Telegram's refreshed reply snapshot on the corrected instruction.
        request.message.reply_to_message = original.message
        changed.edited_message.edit_date = at + timedelta(seconds=missed_by)
        corrected.edited_message.reply_to_message = changed.edited_message
    other = type(context)(context.application, chat_id=1, user_id=100)
    restart = type(context)(context.application, chat_id=1, user_id=99)
    requests = simulate()
    asking = asyncio.create_task(run_agent(request, context, debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        if missed_by is None:
            replacing = asyncio.create_task(handle_edited_message(changed, other))
            await until(lambda: len(context.conversation_data.get("turns", ())) == 2)
            await finish(handle_edited_message(corrected, restart), replacing)
        else:
            await finish(handle_edited_message(corrected, restart))
    finally:
        gate.set()
        await finish(asking)
    [receipt] = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert receipt["status"] == "error" and "updated image" in receipt["error"]
    assert not requests
    context.bot.get_file.assert_not_awaited()


@pytest.mark.parametrize("selection", [None, 10])
async def test_correction_missing_the_original_reply_cannot_select_another_photo(
    selection, make_update, edit_context, photo, simulate
):
    gate = asyncio.Event()
    edit = tool_call("edit_image", "red")
    if selection is not None:
        edit.tool_calls[0]["args"]["message_id"] = selection
    model = GatedModel(
        responses=[(AIMessage(content="stale"), gate), (edit, None), (AIMessage(content="Please reply."), None)]
    )
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    context.bot.can_read_all_group_messages = True
    requested = make_update(text=None, photos=[photo("requested")], message_id=9)
    other = make_update(text=None, photos=[photo("other")], message_id=10)
    request = make_update(text="@testbot blue", message_id=11, reply_to_message=requested.message)
    correction = make_update(text="@testbot red", message_id=11)
    for update in (requested, other, request, correction):
        update.effective_chat.type = update.message.chat.type = "supergroup"
    context.save_user_message(requested.message)
    context.save_user_message(other.message)
    correction.update_id = 102
    correction.edited_message, correction.message = correction.message, None
    correction.edited_message.edit_date = correction.edited_message.date
    requests = simulate(openai_response())
    asking = asyncio.create_task(run_agent(request, context, debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        await finish(handle_edited_message(correction, type(context)(context.application, chat_id=1, user_id=99)))
    finally:
        gate.set()
        await finish(asking)
    [receipt] = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert not requests
    context.bot.get_file.assert_not_awaited()
    assert receipt["status"] == "error" and "Reply to" in receipt["error"]


async def test_restarted_edit_cannot_upload_another_users_later_photo(make_update, edit_context, photo, simulate):
    gate = asyncio.Event()
    model = GatedModel(
        responses=[
            (AIMessage(content="superseded"), gate),
            (tool_call("edit_image", "red"), None),
            (AIMessage(content="Please reply to the photo."), None),
        ]
    )
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    context.bot.can_read_all_group_messages = True
    previous = make_update(text=None, photos=[photo("alice")], message_id=10).message
    previous.chat.type = "supergroup"
    context.save_user_message(previous)
    alice = make_update(text="@testbot paint it blue", message_id=11)
    bob = make_update(text=None, photos=[photo("bob")], message_id=12)
    bob.effective_user.id = bob.message.from_user.id = 100
    revised = make_update(text="@testbot paint it red", message_id=11)
    revised.edited_message, revised.message = revised.message, None
    revised.edited_message.edit_date = revised.edited_message.date
    revised.update_id = 25
    for update in (alice, bob, revised):
        update.effective_chat.type = update.effective_message.chat.type = "supergroup"
    other = type(context)(context.application, chat_id=1, user_id=100)
    restart = type(context)(context.application, chat_id=1, user_id=99)
    requests = simulate()
    pending = asyncio.create_task(run_agent(alice, context, debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        incoming = asyncio.create_task(run_agent(bob, other, photos=[bob.message], debounce=True, engage=False))
        await until(lambda: len(context.conversation_data.get("turns", ())) == 2)
        await finish(handle_edited_message(revised, restart))
        await finish(incoming)
    finally:
        gate.set()
        await finish(pending)
    [receipt] = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert receipt["status"] == "error" and "Reply to the image" in receipt["error"]
    assert not requests
    context.bot.get_file.assert_not_awaited()


async def test_compaction_cannot_make_a_pending_photo_newer_than_an_evicted_photo(
    make_update, restart_editor, photo, simulate, monkeypatch
):
    gate = asyncio.Event()
    model = GatedModel(
        responses=[
            (AIMessage(content="superseded"), gate),
            (tool_call("react_to_message", emoji="👍"), None),
            (AIMessage(content=""), None),
        ]
    )
    context = await restart_editor(model, compaction_max_messages=6, compaction_keep_messages=2)
    context.bot.can_read_all_group_messages = True
    alice = make_update(text=None, caption="@testbot nice?", photos=[photo("alice")], message_id=10)
    bob = make_update(text=None, photos=[photo("bob")], message_id=11)
    bob.effective_user.id = bob.message.from_user.id = 100
    revised = make_update(text=None, caption="@testbot react please", photos=alice.message.photo, message_id=10)
    revised.edited_message, revised.message = revised.message, None
    revised.edited_message.edit_date = revised.edited_message.date
    revised.update_id = 25
    for update in (alice, bob, revised):
        update.effective_chat.type = update.effective_message.chat.type = "supergroup"
    other = type(context)(context.application, chat_id=1, user_id=100)
    restart = type(context)(context.application, chat_id=1, user_id=99)
    monkeypatch.setattr(restart, "_compact_chunks", AsyncMock(return_value=("Compacted.", 1)))
    pending = asyncio.create_task(run_agent(alice, context, photos=[alice.message], debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        incoming = asyncio.create_task(run_agent(bob, other, photos=[bob.message], debounce=True, engage=False))
        await until(lambda: len(context.conversation_data.get("turns", ())) == 2)
        await finish(handle_edited_message(revised, restart), incoming)
    finally:
        gate.set()
        await finish(pending)
    guess = tool_call("edit_image", "blue")
    guess.tool_calls[0]["args"]["message_id"] = 10
    restored = await restart_editor(ToolModel(responses=[guess, AIMessage(content="Please reply to the photo.")]))
    restored.bot.can_read_all_group_messages = True
    assert restored.context_summary == "Compacted."
    assert restored.image_history_start(group=True) == 10
    assert [
        m.additional_kwargs["telegram"]["message_id"]
        for m in restored.chat_message_history
        if m.additional_kwargs.get("images")
    ] == [10]
    when = revised.edited_message.date + timedelta(seconds=1)
    followup = make_update(text="/edit_image blue", message_id=12, date=when)
    followup.update_id = 26
    followup.effective_chat.type = followup.message.chat.type = "supergroup"
    requests = simulate(openai_response())
    await edit_image_cmd(followup, restored)
    assert not requests
    assert "Reply to the image" in followup.message.shown()[0]
    result = await edit_image_tool(followup, restored).invoke({"prompt": "blue"})
    assert result["status"] == "error"
    request = make_update(text="Make the last photo blue", message_id=13, date=when)
    request.update_id = 27
    request.effective_chat.type = request.message.chat.type = "supergroup"
    await run_agent(request, restored, force=True)
    assert not requests
    restored.bot.get_file.assert_not_awaited()
    receipt = next(m for m in reversed(restored.chat_message_history) if isinstance(m, ToolMessage))
    assert "Reply to" in json.loads(receipt.content)["error"]
    followup.message.reply_to_message = bob.message
    assert resolve_image(restored, followup) == ImageSource(11, "bob")
    restored.clear_history()
    assert "latest_media_id" not in restored.conversation_data


async def test_legacy_photo_without_still_provenance_requires_a_fresh_reply(
    make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("frame")], message_id=10).message
    context.save_user_message(original)
    # Before image editing, a live photo's preview was stored exactly like this still.
    context.chat_message_history[0].additional_kwargs["images"] = [
        {"id": "unique-frame", "file_id": "frame", "width": 320, "height": 240, "status": "detached"}
    ]
    await persist(context)
    restored = await restart_editor()
    followup = make_update(text="/edit_image blue", message_id=11)
    requests = simulate()
    await edit_image_cmd(followup, restored)
    assert "Reply to" in followup.message.shown()[0]
    assert not requests
    restored.bot.get_file.assert_not_awaited()
    with pytest.raises(ImageGenerationError):
        resolve_image(restored, followup, 10)
    followup.message.reply_to_message = original
    assert resolve_image(restored, followup) == ImageSource(10, "frame")
    original.live_photo = SimpleNamespace(file_id="movie")
    with pytest.raises(ImageGenerationError):
        resolve_image(restored, followup)


@pytest.mark.parametrize(
    ("delivery", "replacement"),
    [
        ("command", "photo"),
        ("generate_image", "photo"),
        ("edit_image", "document"),
        ("generate_svg", "video"),
        ("legacy", "document"),
    ],
)
async def test_replaced_channel_delivery_cannot_upload_the_original(
    delivery, replacement, make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    at = datetime(2026, 1, 1, tzinfo=UTC)
    original = make_update(text=None, message_id=10, photos=[photo("original")], date=at).message
    original.chat.type = "channel"
    ref = {"message_id": 10, "file_id": "original"}
    if delivery == "command":
        context.save_assistant_message("Delivered.", original, image_reference=ref)
    else:
        legacy = delivery == "legacy"
        kind = "svg" if delivery == "generate_svg" else "image"
        receipt = {"kind": kind, "status": "delivered", "telegram": ref if legacy else {"message_id": 10}}
        context.observe_image_history(original)
        context.append_history_message(
            ToolMessage(
                content=json.dumps(receipt),
                name="generate_image" if legacy else delivery,
                tool_call_id="call",
                additional_kwargs={} if legacy else {IMAGE_REFERENCE: ref},
            )
        )
    await persist(context)
    followup = make_update(text="paint it blue", message_id=11, date=at + timedelta(seconds=2))
    followup.effective_chat.type = followup.message.chat.type = "channel"
    assert resolve_image(context, followup) == ImageSource(10, "original")
    changed = make_update(text=None, message_id=10, date=at)
    changed.effective_chat.type = changed.message.chat.type = "channel"
    changed.edited_channel_post, changed.message = changed.message, None
    changed.update_id = 100
    message = changed.edited_channel_post
    message.edit_date = at + timedelta(seconds=1)
    if replacement == "photo":
        message.photo = [photo("new")]
    else:
        setattr(
            message,
            replacement,
            SimpleNamespace(file_id="new", file_unique_id="unique-new", file_name="new.png", mime_type="image/png"),
        )
    await handle_edited_message(changed, context)
    requests = simulate()
    for restart in (False, True):
        current = await restart_editor() if restart else context
        for selection in (None, 10):
            with pytest.raises(ImageGenerationError):
                resolve_image(current, followup, selection)
            args = {"prompt": "blue"}
            if selection:
                args["message_id"] = selection
            assert (await edit_image_tool(followup, current).invoke(args))["status"] == "error"
        current.bot.get_file.assert_not_awaited()
        followup.message.reply_to_message = original
        with pytest.raises(ImageGenerationError):
            resolve_image(current, followup)
        followup.message.reply_to_message = message
        if replacement == "video":
            with pytest.raises(ImageGenerationError):
                resolve_image(current, followup)
        else:
            assert resolve_image(current, followup) == ImageSource(10, "new")
        followup.message.reply_to_message = None
    assert not requests


async def test_group_photo_seen_only_through_a_reply_is_not_an_observed_post(make_update, restart_editor, photo):
    context = await restart_editor(default_model_vision=True)
    start = make_update(text="hello", message_id=10).message
    unseen = make_update(text=None, photos=[photo("other-bot")], message_id=11).message
    question = make_update(text="What is this?", message_id=12, reply_to_message=unseen)
    for message in (start, unseen, question.message):
        message.chat.type = "supergroup"
    context.save_user_message(start)
    context.save_user_message(question.message)
    context.conversation_data["reply_target"] = unseen
    assert await context.ensure_reply_target()
    await persist(context)
    restored = await restart_editor()
    request = make_update(text="Make that blue", message_id=13)
    request.effective_chat.type = request.message.chat.type = "supergroup"
    with pytest.raises(ImageGenerationError, match="Reply to"):
        resolve_image(restored, request, 11)
    request.message.reply_to_message = unseen
    assert resolve_image(restored, request, 11) == ImageSource(11, "other-bot")


@pytest.mark.parametrize("kind", ["restored", "photo", "document", "delivery"])
async def test_new_reply_snapshot_retires_the_superseded_image(kind, make_update, restart_editor, photo, simulate):
    context = await restart_editor(default_model_vision=True)
    chat = "channel" if kind == "delivery" else "supergroup"
    at = datetime.now(UTC) - timedelta(seconds=10)
    start = make_update(text="hello", message_id=10, date=at).message
    old = make_update(text=None, photos=[photo("old")], message_id=11, date=at).message
    first = make_update(text="Describe this", message_id=12, reply_to_message=old)
    current = make_update(text=None, photos=[photo("replacement")], message_id=11, date=at).message
    current.edit_date = at + timedelta(seconds=3)
    request = make_update(text="/edit-image blue", message_id=13, reply_to_message=current)
    sent = make_update(message_id=14, photos=[photo("blue")]).message
    for message in (start, old, first.message, current, request.message, sent):
        message.chat.type = chat
    request.effective_chat.type = chat
    context.save_user_message(start)
    if kind == "delivery":
        context.remember_sent(old)
        context.save_assistant_message("Delivered", old, image_reference={"message_id": 11, "file_id": "old"})
    elif kind != "restored":
        if kind == "document":
            old.photo = []
            old.document = SimpleNamespace(file_id="old", file_name="old.png", mime_type="image/png")
        context.save_user_message(old)
    context.save_user_message(first.message)
    if kind == "restored":
        context.conversation_data["reply_target"] = old
        assert await context.ensure_reply_target()
        context.conversation_data.pop("reply_target")
    requests = simulate(openai_response(), openai_response())
    request.message.reply_photo = AsyncMock(return_value=sent)
    await edit_image_cmd(request, context)
    context.bot.get_file.assert_awaited_once_with("replacement", read_timeout=30, connect_timeout=30)
    followup = make_update(text="Stripe the updated original", message_id=15)
    followup.effective_chat.type = followup.message.chat.type = chat
    with pytest.raises(ImageGenerationError):
        resolve_image(context, followup, 11)
    call = tool_call("edit_image", "striped")
    call.tool_calls[0]["args"]["message_id"] = 11
    restored = await restart_editor(ToolModel(responses=[call, AIMessage(content="Please reply to the image.")]))
    assert resolve_image(restored, followup) == ImageSource(14, "blue")
    await run_agent(followup, restored, force=True)
    restored.bot.get_file.assert_not_awaited()
    assert len(requests) == 1
    followup.message.reply_to_message = current
    assert resolve_image(restored, followup, 11) == ImageSource(11, "replacement")


@pytest.mark.parametrize("failed", [False, True])
async def test_agent_never_sees_old_pixels_while_editing_a_new_reply_snapshot(
    failed, make_update, make_photo, edit_context, photo, simulate
):
    model = ToolModel(responses=[tool_call("edit_image", "blue"), AIMessage(content="")])
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True, default_model_vision=True)
    at = datetime.now(UTC) - timedelta(seconds=10)
    original = make_update(text=None, photos=[photo("old")], message_id=10, date=at)
    await run_agent(original, context, photos=[original.message], engage=False)
    assert context.chat_message_history[0].additional_kwargs["images"][0]["data"]
    updated = make_photo(file_unique_id="unique-new", data=b"new pixels", fail=failed)
    updated.file_id = "new"
    target = make_update(text=None, photos=[updated], message_id=10, date=at).message
    target.edit_date = at + timedelta(seconds=3)
    request = make_update(text="Turn this blue", message_id=11, reply_to_message=target)
    request.message.reply_photo = AsyncMock(return_value=make_update(message_id=12, photos=[photo("blue")]).message)
    requests = simulate(openai_response())
    await run_agent(request, context, force=True)
    inputs = [
        block["base64"]
        for m in model.received[0]
        if isinstance(m.content, list)
        for block in m.content
        if block.get("type") == "image"
    ]
    assert inputs == ([] if failed else [base64.b64encode(b"new pixels").decode()])
    context.bot.get_file.assert_awaited_once_with("new", read_timeout=30, connect_timeout=30)
    assert len(requests) == 1


@pytest.mark.parametrize("clear", [False, True])
async def test_live_reply_can_prove_a_newer_version_after_a_missed_replacement(
    clear, make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    at = datetime(2026, 1, 1, tzinfo=UTC)
    original = make_update(text=None, photos=[photo("original")], message_id=10, date=at)
    context.save_user_message(original.message)
    edited = make_update(text=None, photos=[photo("observed")], message_id=10, date=at)
    edited.edited_message, edited.message = edited.message, None
    edited.edited_message.edit_date = at + timedelta(seconds=1)
    edited.update_id = 101
    await handle_edited_message(edited, context)
    restored = await restart_editor(crashed=True)
    if clear:
        restored.clear_history()
    assert 10 in restored.conversation_data["message_edits"]
    # The bot missed one replacement, but Telegram provides it on a direct reply.
    target = make_update(text=None, photos=[photo("current")], message_id=10, date=at).message
    request = make_update(
        text="/edit-image blue", message_id=11, reply_to_message=target, date=at + timedelta(seconds=3)
    )
    for seconds in (0, 1, 3, 4):
        target.edit_date = at + timedelta(seconds=seconds)
        with pytest.raises(ImageGenerationError, match="changed"):
            resolve_image(restored, request)
    target.edit_date = at + timedelta(seconds=2)
    assert resolve_image(restored, request, 10) == ImageSource(10, "current")
    request.message.reply_photo = AsyncMock(return_value=make_update(message_id=12, photos=[photo("blue")]).message)
    requests = simulate(openai_response())
    await edit_image_cmd(request, restored)
    restored.bot.get_file.assert_awaited_once_with("current", read_timeout=30, connect_timeout=30)
    assert len(requests) == 1


@pytest.mark.parametrize("reply", [False, True])
@pytest.mark.parametrize("when", ["slot", "download"])
async def test_replacement_waiting_on_command_lock_stops_image_upload(
    reply, when, make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    at = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=5)
    original = make_update(text=None, photos=[photo("original")], message_id=10, date=at)
    context.save_user_message(original.message)
    request = make_update(
        text="/edit_image blue",
        message_id=11,
        reply_to_message=original.message if reply else None,
        date=at + timedelta(seconds=1),
    )
    request.update_id = 101
    changed = make_update(text=None, photos=[photo("replacement")], message_id=10, date=at)
    changed.edited_message, changed.message = changed.message, None
    changed.edited_message.edit_date = at + timedelta(seconds=2)
    changed.update_id = 102
    other = type(context)(context.application, chat_id=1, user_id=100)
    requests = simulate(openai_response())
    waiting, release = asyncio.Event(), asyncio.Event()
    generator = image_generator(context.bot_data)

    async def download(*args, **kwargs):
        waiting.set()
        await release.wait()
        return context.bot.get_file.return_value

    if when == "slot":
        await generator._slots.acquire()
    else:
        context.bot.get_file.side_effect = download
    editing = asyncio.create_task(edit_image_cmd(request, context))
    try:
        if when == "slot":
            await until(lambda: generator._slots._waiters)
        else:
            await asyncio.wait_for(waiting.wait(), 5)
        handler = handle_message_edit if reply else handle_edited_message
        replacing = asyncio.create_task(handler(changed, other))
        await until(lambda: len(context.conversation_data.get("turns", ())) == 2)
        assert not replacing.done()
    finally:
        if when == "slot":
            generator._slots.release()
        release.set()
    await finish(editing, replacing)
    assert not requests
    assert context.bot.get_file.await_count == int(when == "download")
    assert "updated image" in request.message.last_text()
    later = make_update(message_id=12, date=at + timedelta(seconds=3))
    assert resolve_image(context, later, 10) == ImageSource(10, "replacement")


@pytest.mark.parametrize("queued", [True, False])
@pytest.mark.parametrize("replacement", ["video", "live_photo", "photo"])
async def test_replacing_a_photo_while_an_edit_is_pending(
    queued, replacement, make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    context.chat_autoreply_mode = False
    context.bot.can_read_all_group_messages = True
    at = datetime.now(UTC).replace(microsecond=0)
    previous = make_update(text=None, photos=[photo("alice")], message_id=10).message
    previous.chat.type = "supergroup"
    context.save_user_message(previous)
    original = make_update(text=None, photos=[photo("bob")], message_id=11, date=at)
    changed = make_update(
        text=None, photos=[photo("changed")] if replacement != "video" else [], message_id=11, date=at
    )
    if replacement != "photo":
        setattr(changed.message, replacement, SimpleNamespace(file_id="clip", file_unique_id="video"))
    changed.edited_message, changed.message = changed.message, None
    changed.edited_message.edit_date = at + timedelta(seconds=1)
    command = make_update(text="/edit_image blue", message_id=12, date=changed.edited_message.edit_date)
    for sequence, update in enumerate((original, command, changed), start=100):
        update.update_id = sequence
        update.effective_chat.type = update.effective_message.chat.type = "supergroup"
    for update in (original, changed):
        update.effective_user.id = update.effective_message.from_user.id = 100
    handler = type(context)(context.application, chat_id=1, user_id=100)
    requests = simulate()
    if queued:
        async with context.conversation_lock:
            storing = asyncio.create_task(handle_photo(original, handler))
            await until(lambda: len(context.conversation_data.get("turns", ())) == 1)
            editing = asyncio.create_task(edit_image_cmd(command, context))
            await until(lambda: len(context.conversation_data["turns"]) == 2)
            await finish(handle_edited_message(changed, type(context)(context.application, chat_id=1, user_id=100)))
        await finish(storing, editing)
    else:
        await handle_photo(original, handler)
        await handle_edited_message(changed, handler)
        await edit_image_cmd(command, context)
    assert not requests
    context.bot.get_file.assert_not_awaited()
    assert "Reply to" in command.message.shown()[0]
    restored = await restart_editor()
    restored.bot.can_read_all_group_messages = True
    assert restored.conversation_data["message_edits"][11]["sequence"] == 102
    if replacement == "photo":
        with pytest.raises(ImageGenerationError):
            resolve_image(restored, command, 11)
        # Telegram timestamps have second precision; update order breaks ties.
        later = make_update(message_id=13, date=changed.edited_message.edit_date)
        later.effective_chat.type = "supergroup"
        with pytest.raises(ImageGenerationError):
            resolve_image(restored, later, 11)
        later.update_id = 103
        assert resolve_image(restored, later, 11) == ImageSource(11, "changed")
        later.message.reply_to_message = changed.edited_message
        assert resolve_image(restored, later) == ImageSource(11, "changed")
        later.message.date -= timedelta(seconds=1)
        with pytest.raises(ImageGenerationError):
            resolve_image(restored, later, 11)
        later.message.date += timedelta(seconds=2)
        assert resolve_image(restored, later) == ImageSource(11, "changed")
    else:
        assert restored.conversation_data["unhandled_media_id"] == 11
        with pytest.raises(ImageGenerationError):
            resolve_image(restored, command, 10)


@pytest.mark.parametrize("kind", ["video", "video_note", "story", "paid_media", "live_photo"])
async def test_unsupported_visual_media_stops_older_image_selection(kind, make_update, edit_context, photo, simulate):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.bot.can_read_all_group_messages = True
    original = make_update(text=None, photos=[photo("alice")], message_id=10).message
    original.chat.type = "supergroup"
    context.save_user_message(original)
    unsupported = make_update(text=None, caption="private caption", message_id=11)
    unsupported.effective_chat.type = "supergroup"
    setattr(unsupported.message, kind, SimpleNamespace(file_id="private-video"))
    await handle_video(unsupported, context)
    assert len(context.chat_message_history) == 1
    saved = encode_topic(context.conversation_data)
    assert "private" not in saved
    restored = edit_context(**OPENAI, image_edit_openai_enabled=True)
    restored.bot.can_read_all_group_messages = True
    restored.conversation_data.update(decode_topic(saved, {}))
    restored.chat_message_history = list(context.chat_message_history)
    update = make_update(text="/edit_image remove background", message_id=12)
    update.effective_chat.type = "supergroup"
    requests = simulate()
    await edit_image_cmd(update, restored)
    assert "Reply to the image" in update.message.shown()[0]
    with pytest.raises(ImageGenerationError):
        resolve_image(restored, update, 10)
    assert not requests
    restored.bot.get_file.assert_not_awaited()
    update.message.reply_to_message = original
    assert resolve_image(restored, update) == ImageSource(10, "alice")
    restored.save_user_message(make_update(text=None, photos=[photo("new")], message_id=13).message)
    assert resolve_image(restored, make_update(message_id=14)) == ImageSource(13, "new")


@pytest.mark.parametrize("variants", [False, True])
async def test_compaction_cannot_turn_an_input_or_variant_into_an_implicit_choice(
    variants, make_update, restart_editor, photo, simulate, monkeypatch
):
    second = (
        tool_call("edit_image", "red", identifier="red")
        if variants
        else tool_call("react_to_message", identifier="react", emoji="👍")
    )
    model = ToolModel(responses=[tool_call("edit_image", "blue"), second, AIMessage(content="")])
    context = await restart_editor(model, compaction_max_messages=6, compaction_keep_messages=2)
    monkeypatch.setattr(context, "_compact_chunks", AsyncMock(return_value=("Image edited.", 1)))
    update = make_update(text=None, caption="recolor this", photos=[photo("input")], message_id=10)
    outputs = [make_update(message_id=i, photos=[photo(str(i))]).message for i in (11, 12)]
    update.message.reply_photo = AsyncMock(side_effect=outputs)
    requests = simulate(openai_response(), openai_response())
    await run_agent(update, context, force=True, photos=[update.message])
    assert len(requests) == (2 if variants else 1)
    assert context.context_summary == "Image edited."
    assert not any(
        m.additional_kwargs.get(IMAGE_REFERENCE, {}).get("message_id") == 11 for m in context.chat_message_history
    )
    assert any(m.additional_kwargs.get("images") for m in context.chat_message_history)
    guess = tool_call("edit_image", "striped", identifier="guess")
    guess.tool_calls[0]["args"]["message_id"] = 12 if variants else 10
    restored = await restart_editor(ToolModel(responses=[guess, AIMessage(content="Please reply to the image.")]))
    assert restored.conversation_data["last_image_outputs"] == ([11, 12] if variants else [11])
    followup = make_update(text="/edit_image add stripes", message_id=13)
    await edit_image_cmd(followup, restored)
    assert "Reply to" in followup.message.shown()[0]
    await run_agent(make_update(text="Add stripes to it", message_id=14), restored, force=True)
    restored.bot.get_file.assert_not_awaited()
    receipt = next(m for m in reversed(restored.chat_message_history) if isinstance(m, ToolMessage))
    assert "Reply to" in json.loads(receipt.content)["error"]
    followup.message.reply_to_message = outputs[0]
    assert resolve_image(restored, followup) == ImageSource(11, "11")
    restored.clear_history()
    assert "last_image_outputs" not in restored.conversation_data


@pytest.mark.parametrize("restart", ["none", "clean", "crash"])
async def test_late_album_item_can_select_an_earlier_member(restart, make_update, restart_editor, photo, simulate):
    call = tool_call("edit_image")
    call.tool_calls[0]["args"] = {"message_id": 10, "prompt": "blue"}
    model = ToolModel(responses=[call, AIMessage(content="")])
    context = await restart_editor(model, album_wait=0)
    context.save_user_message(make_update(text=None, photos=[photo("unrelated")], message_id=9).message)
    first = make_update(text=None, photos=[photo("first")], message_id=10)
    late = make_update(text=None, photos=[photo("late")], caption="@testbot paint the first photo blue", message_id=11)
    first.message.media_group_id = late.message.media_group_id = "album"
    tasks = capture_tasks(context)
    context.chat_autoreply_mode = False
    await handle_photo(first, context)
    await asyncio.gather(*tasks)
    context.chat_autoreply_mode = True
    assert not model.received
    if restart != "none":
        await persist(context)
        context = await restart_editor(model, album_wait=0, crashed=restart == "crash")
    late.message.reply_photo = AsyncMock(return_value=make_update(message_id=12, photos=[photo("blue")]).message)
    requests = simulate(openai_response())
    await handle_photo(late, context)
    if restart == "crash":
        context.bot.get_file.assert_not_awaited()
        assert not requests
        with pytest.raises(ImageGenerationError):
            resolve_image(context, late, 10)
        assert resolve_image(context, late, 11) == ImageSource(11, "late")
        return
    context.bot.get_file.assert_awaited_once_with("first", read_timeout=30, connect_timeout=30)
    assert len(requests) == 1
    with pytest.raises(ImageGenerationError):
        resolve_image(context, late, 9)


@pytest.mark.parametrize("agent", [False, True])
async def test_queued_photo_after_lost_ack_requires_selection_even_after_restart(
    agent, restart_editor, make_update, photo, simulate
):
    model = ToolModel(responses=[tool_call("generate_image"), AIMessage(content="Check the chat.")])
    context = await restart_editor(model)
    context.bot.can_read_all_group_messages = True
    alice = make_update(text="draw a boat" if agent else "/image a boat", message_id=10)
    bob = make_update(text=None, photos=[photo("bob")], message_id=11)
    bob.effective_user.id = bob.message.from_user.id = 100
    alice.effective_chat.type = bob.effective_chat.type = "supergroup"
    started, release = asyncio.Event(), asyncio.Event()

    async def lose_ack(**kwargs):
        started.set()
        await release.wait()
        raise NetworkError("ACK lost")

    alice.message.reply_photo = AsyncMock(side_effect=lose_ack)
    requests = simulate(openai_response(), openai_response())
    task = asyncio.create_task(
        run_agent(alice, context, force=True, debounce=True) if agent else image_cmd(alice, context)
    )
    try:
        await asyncio.wait_for(started.wait(), 5)
        other = type(context)(context.application, chat_id=1, user_id=100)
        incoming = asyncio.create_task(run_agent(bob, other, photos=[bob.message], debounce=True, engage=False))
        await until(lambda: len(context.conversation_data["turns"]) == 2)
    finally:
        release.set()
        await finish(task)
    await finish(incoming)
    restored = await restart_editor()
    restored.bot.can_read_all_group_messages = True
    followup = make_update(text="/edit_image make it rainy", message_id=13)
    followup.effective_chat.type = "supergroup"
    await edit_image_cmd(followup, restored)
    assert len(requests) == 1
    restored.bot.get_file.assert_not_awaited()
    assert "Reply to the version" in followup.message.shown()[0]
    assert restored.conversation_data["unconfirmed_image_delivery"] is True
    selected = make_update(text="/edit_image make it rainy", message_id=14, reply_to_message=bob.message)
    selected.message.reply_photo = AsyncMock(return_value=make_update(message_id=15, photos=[photo("rain")]).message)
    await edit_image_cmd(selected, restored)
    assert len(requests) == 2
    assert resolve_image(restored, make_update(message_id=16)) == ImageSource(15, "rain")
    assert "unconfirmed_image_delivery" not in restored.conversation_data


@pytest.mark.parametrize("handler", [image_cmd, svg_cmd])
async def test_clear_cancels_the_image_during_the_pre_upload_save(
    handler, restart_editor, make_update, simulate, monkeypatch
):
    context = await restart_editor(ToolModel(responses=[AIMessage(content=SVG)]))
    store = context.bot_data["chat_store"]
    reached, release = asyncio.Event(), asyncio.Event()
    fence = store._fence

    async def slow_fence(connection):
        await fence(connection)
        if context.conversation_data.get("unconfirmed_image_delivery") and not reached.is_set():
            reached.set()
            await release.wait()

    monkeypatch.setattr(store, "_fence", slow_fence)
    simulate(openai_response())
    update = make_update(text="/svg boat" if handler == svg_cmd else "/image boat", message_id=10)
    update.message.reply_photo = AsyncMock()
    clear = make_update(text="/clear", message_id=11)
    tasks = [asyncio.create_task(handler(update, context))]
    try:
        await asyncio.wait_for(reached.wait(), 5)
        other = type(context)(context.application, chat_id=1, user_id=99)
        tasks.append(asyncio.create_task(clear_cmd(clear, other)))
        await until(lambda: context.conversation_data.get("pending_history_resets"))
    finally:
        release.set()
        await finish(*tasks)
    update.message.reply_photo.assert_not_awaited()
    assert "Cleared" in clear.message.last_text()
    restored = await restart_editor()
    assert "unconfirmed_image_delivery" not in restored.conversation_data
    assert "image_history_start" not in restored.conversation_data


@pytest.mark.parametrize("previously_uncertain", [True, False])
async def test_cancel_before_upload_restores_the_previous_delivery_state(
    previously_uncertain, restart_editor, make_update, simulate, monkeypatch
):
    context = await restart_editor()
    if previously_uncertain:
        context.conversation_data["unconfirmed_image_delivery"] = True
    store = context.bot_data["chat_store"]
    save = store.save
    reached = asyncio.Event()

    async def slow_save(target, **kwargs):
        await save(target, **kwargs)
        if target._turn and target.conversation_data.get("unconfirmed_image_delivery") and not reached.is_set():
            reached.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(store, "save", slow_save)
    simulate(openai_response())
    update = make_update(text="/image boat", message_id=10)
    update.message.reply_photo = AsyncMock()
    task = asyncio.create_task(image_cmd(update, context))
    try:
        await asyncio.wait_for(reached.wait(), 5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    update.message.reply_photo.assert_not_awaited()
    restored = await restart_editor()
    assert restored.conversation_data.get("unconfirmed_image_delivery", False) is previously_uncertain


async def test_upload_interrupted_before_receipt_keeps_uncertainty_across_restart(
    restart_editor, make_update, photo, simulate
):
    context = await restart_editor()
    update = make_update(text="/image boat", message_id=10)
    started = asyncio.Event()

    async def interrupted(**kwargs):
        started.set()
        await asyncio.Event().wait()

    update.message.reply_photo = AsyncMock(side_effect=interrupted)
    simulate(openai_response())
    task = asyncio.create_task(image_cmd(update, context))
    try:
        await asyncio.wait_for(started.wait(), 5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    restored = await restart_editor()
    restored.save_user_message(make_update(text=None, photos=[photo("queued")], message_id=11).message)
    with pytest.raises(ImageGenerationError, match="Reply to the version"):
        resolve_image(restored, make_update(message_id=13))
    restored.clear_history()
    assert "unconfirmed_image_delivery" not in restored.conversation_data


@pytest.mark.parametrize("gap", ["lost", "compacted"])
async def test_new_output_cannot_restore_missing_context_for_an_earlier_choice(
    gap, make_update, edit_context, photo, simulate
):
    create = tool_call("generate_image", "a boat")
    guess = tool_call("edit_image", "striped", identifier="guess")
    guess.tool_calls[0]["args"]["message_id"] = 10
    model = ToolModel(responses=[create, guess, AIMessage(content="Please reply to the original.")])
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("original")], message_id=10).message)
    if gap == "lost":
        context.conversation_data["unconfirmed_image_delivery"] = True
    else:
        context.conversation_data["last_image_outputs"] = [11]
    request = make_update(text="Draw a boat and add stripes to the previous image", message_id=12)
    request.message.reply_photo = AsyncMock(return_value=make_update(message_id=13, photos=[photo("boat")]).message)
    requests = simulate(openai_response(), openai_response())
    await run_agent(request, context, force=True)
    assert [r.url.path for r in requests] == ["/v1/images/generations"]
    context.bot.get_file.assert_not_awaited()
    assert resolve_image(context, make_update(message_id=14)) == ImageSource(13, "boat")


@pytest.mark.parametrize("lost", [True, False])
async def test_agent_can_choose_an_original_only_with_confirmed_history(
    lost, make_update, restart_editor, photo, simulate
):
    context = await restart_editor()
    original = make_update(text=None, photos=[photo("original")], message_id=10).message
    context.save_user_message(original)
    first = make_update(text="/edit-image blue", message_id=11)
    first.message.reply_photo = AsyncMock(
        side_effect=NetworkError("lost confirmation") if lost else None,
        return_value=make_update(message_id=12, photos=[photo("blue")]).message,
    )
    requests = simulate(openai_response(), openai_response())
    await edit_image_cmd(first, context)
    assert len(requests) == 1
    call = tool_call("edit_image", "striped")
    call.tool_calls[0]["args"]["message_id"] = 10
    restored = await restart_editor(ToolModel(responses=[call, AIMessage(content="Please reply." if lost else "")]))
    followup = make_update(text="Add stripes to it" if lost else "Add stripes to the original", message_id=13)
    followup.message.reply_photo = AsyncMock(return_value=make_update(message_id=14, photos=[photo("striped")]).message)
    await run_agent(followup, restored, force=True)
    [receipt] = [json.loads(m.content) for m in restored.chat_message_history if isinstance(m, ToolMessage)]
    if lost:
        assert len(requests) == 1
        restored.bot.get_file.assert_not_awaited()
        assert "Reply to the version" in receipt["error"]
        followup.message.reply_to_message = original
        assert resolve_image(restored, followup, 10) == ImageSource(10, "original")
    else:
        assert len(requests) == 2 and receipt["status"] == "delivered"
        restored.bot.get_file.assert_awaited_once_with("original", read_timeout=30, connect_timeout=30)


@pytest.mark.parametrize("confirmed_first", [False, True])
async def test_uncertain_edit_requires_selection_on_followup(
    confirmed_first, make_update, edit_context, photo, simulate
):
    calls = tool_call("edit_image", "blue")
    sends = [NetworkError("lost confirmation")]
    if confirmed_first:
        calls.tool_calls.extend(tool_call("edit_image", "red", identifier="second").tool_calls)
        sends.insert(0, make_update(message_id=2, photos=[photo("blue")]).message)
    context = edit_context(
        ToolModel(responses=[calls, AIMessage(content="Check the chat.")]), **OPENAI, image_edit_openai_enabled=True
    )
    update = make_update(text=None, caption="recolor this", photos=[photo("original")], message_id=1)
    update.message.reply_photo = AsyncMock(side_effect=sends)
    requests = simulate(*(openai_response() for _ in sends))
    await run_agent(update, context, force=True, photos=[update.message])
    context.chat_message_history = [decode_message(encode_message(m)) for m in context.chat_message_history]
    followup = make_update(text="/edit_image add a hat", message_id=4)
    await edit_image_cmd(followup, context)
    assert "Reply to the version" in followup.message.shown()[0]
    assert len(requests) == len(sends) == context.bot.get_file.await_count
    with pytest.raises(ImageGenerationError, match="Reply to the version"):
        resolve_image(context, followup, 1)
    if confirmed_first:
        with pytest.raises(ImageGenerationError, match="Reply to the version"):
            resolve_image(context, followup, 2)
    # Compaction can retain a pending input while dropping all tool receipts.
    context.chat_message_history = context.chat_message_history[:1]
    with pytest.raises(ImageGenerationError, match="Reply to the version"):
        resolve_image(context, make_update(message_id=5))


def test_inherited_reply_and_callback_are_not_user_selections(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    old = make_update(text=None, photos=[photo("old")], message_id=1).message
    new = make_update(text=None, photos=[photo("new")], message_id=2)
    context.save_user_message(new.message)
    context.conversation_data["reply_target"] = old
    assert resolve_image(context, new, 2) == ImageSource(2, "new")
    click = make_update(callback_data="sector:button", reply_to_message=old, message_id=3)
    assert resolve_image(context, click, 2) == ImageSource(2, "new")
    with pytest.raises(ImageGenerationError):
        resolve_image(context, click)
    late = {"message_id": 4, "file_id": "sent-after-click"}
    context.save_assistant_message("delivered", make_update(message_id=4).message, image_reference=late)
    with pytest.raises(ImageGenerationError):
        resolve_image(context, click, 4)
    assert resolve_image(context, click, 4, image_outputs={4: late}) == ImageSource(4, "sent-after-click")


@pytest.mark.parametrize("source", ["restored", "album_photo", "album_document"])
async def test_old_button_cannot_use_a_replacement_after_receipt_eviction(source, restart_editor, make_update, photo):
    context = await restart_editor(default_model_vision=True)
    at = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=60)
    first = make_update(text=None, photos=[photo("first")], message_id=609, date=at).message
    changed = make_update(text=None, photos=[photo("changed")], message_id=610, date=at).message
    changed.edit_date = at + timedelta(seconds=20)
    click = make_update(callback_data="sector:button", message_id=611, date=at + timedelta(seconds=10))
    context.record_edit_version(610, {"at": changed.edit_date.isoformat(), "sequence": 100, "digest": "updated"})
    for mid in range(612, 1124):
        context.record_edit_version(mid, {"at": changed.edit_date.isoformat(), "sequence": mid, "digest": "other"})
    assert 610 not in context.conversation_data["message_edits"]
    if source == "restored":
        context.save_user_message(first)
        context.conversation_data["reply_target"] = changed
        assert await context.ensure_reply_target()
    else:
        documents = []
        if source == "album_document":
            changed.photo = []
            changed.document = SimpleNamespace(file_id="changed", file_name="photo.png", mime_type="image/png")
            documents.append(document_record(changed))
        context.save_user_message(first, album=[first, changed], documents=documents)
    await persist(context)
    restored = await restart_editor()
    assert resolve_image(restored, click, 609) == ImageSource(609, "first")
    with pytest.raises(ImageGenerationError, match="changed"):
        resolve_image(restored, click, 610)
    click.message.date = changed.edit_date
    with pytest.raises(ImageGenerationError, match="changed"):
        resolve_image(restored, click, 610)
    click.message.date += timedelta(seconds=1)
    assert resolve_image(restored, click, 610) == ImageSource(610, "changed")


def test_click_sequence_does_not_prove_which_photo_was_visible_when_keyboard_was_posted(
    make_update, edit_context, photo
):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    at = datetime(2026, 3, 1, tzinfo=UTC)
    context.save_user_message(make_update(text=None, photos=[photo("changed")], message_id=10, date=at).message)
    context.record_edit_version(10, {"at": "2026-03-01T00:00:00Z", "sequence": 21, "digest": "updated"})
    click = make_update(callback_data="sector:button", message_id=11, date=at)
    click.update_id = 22
    with pytest.raises(ImageGenerationError, match="updated image"):
        resolve_image(context, click, 10)
    click.message.date += timedelta(seconds=1)
    assert resolve_image(context, click, 10) == ImageSource(10, "changed")


@pytest.mark.parametrize("reply", [True, False])
async def test_conflicting_selection_never_submits_another_participants_photo(make_update, edit_context, photo, reply):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("alice")], message_id=2).message)
    other = make_update(text=None, photos=[photo("bob")], message_id=3)
    other.message.from_user.id = 100
    update = make_update(reply_to_message=other.message, message_id=4) if reply else other
    result = await edit_image_tool(update, context).invoke({"prompt": "blue", "message_id": 2})
    assert result["status"] == "error" and "conflicts" in result["error"]
    context.bot.get_file.assert_not_awaited()


async def test_svg_render_is_the_followup_image_after_restart(make_update, restart_editor, photo, simulate):
    model = ToolModel(responses=[tool_call("generate_svg"), AIMessage(content=SVG), AIMessage(content="")])
    context = await restart_editor(model)
    update = make_update(text=None, caption="trace this", photos=[photo("input")], message_id=10)
    sent = make_update(text=None, photos=[photo("render")], message_id=11).message
    update.message.reply_photo = AsyncMock(return_value=sent)
    await run_agent(update, context, force=True, photos=[update.message])
    context = await restart_editor()
    [receipt] = [m for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert "file_id" not in json.loads(receipt.content)["telegram"]
    followup = make_update(text="/edit-image yellow", message_id=12)
    followup.message.reply_photo = AsyncMock(return_value=make_update(message_id=13, photos=[photo("yellow")]).message)
    assert resolve_image(context, followup, 11) == ImageSource(11, "render")
    simulate(openai_response())
    await edit_image_cmd(followup, context)
    context.bot.get_file.assert_awaited_once_with("render", read_timeout=30, connect_timeout=30)


@pytest.mark.parametrize("selection", [None, 12])
@pytest.mark.parametrize("source", ["reply", "document_reply", "attachment"])
async def test_clarification_cannot_redirect_an_edit_to_an_intervening_photo(
    source, selection, make_update, edit_context, photo, simulate
):
    gate = asyncio.Event()
    edit = tool_call("edit_image", "pale blue")
    if selection is not None:
        edit.tool_calls[0]["args"]["message_id"] = selection
    model = GatedModel(
        responses=[(AIMessage(content="stale"), gate), (edit, None), (AIMessage(content="Please reply."), None)]
    )
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True, default_model_vision=False)
    context.bot.can_read_all_group_messages = True
    other = type(context)(context.application, chat_id=1, user_id=100)
    clarification = type(context)(context.application, chat_id=1, user_id=99)
    cabin = make_update(text=None, photos=[photo("cabin")], message_id=10).message
    cabin.chat.type = "supergroup"
    if source == "document_reply":
        cabin.photo = []
        cabin.document = SimpleNamespace(file_id="cabin", file_name="cabin.png", mime_type="image/png")
    context.remember_sent(cabin)
    context.save_assistant_message("Delivered.", cabin, image_reference={"message_id": 10, "file_id": "cabin"})
    if source == "attachment":
        alice = make_update(text=None, caption="@testbot paint this blue", photos=[photo("house")], message_id=11)
    else:
        alice = make_update(text="@testbot paint this blue", reply_to_message=cabin, message_id=11)
    bob = make_update(text=None, photos=[photo("unrelated")], message_id=12)
    bob.effective_user.id = bob.message.from_user.id = 100
    detail = make_update(text="A very pale blue, please", message_id=13)
    for update in (alice, bob, detail):
        update.effective_chat.type = update.message.chat.type = "supergroup"
    requests = simulate(openai_response())
    photos = [alice.message] if source == "attachment" else None
    pending = asyncio.create_task(run_agent(alice, context, photos=photos, debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        incoming = asyncio.create_task(run_agent(bob, other, photos=[bob.message], debounce=True, engage=False))
        await until(lambda: len(context.conversation_data["turns"]) == 2)
        await finish(run_agent(detail, clarification, debounce=True), incoming)
    finally:
        gate.set()
        await finish(pending)
    [receipt] = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert not requests
    context.bot.get_file.assert_not_awaited()
    assert receipt["status"] == "error" and "Reply to" in receipt["error"]


async def test_takeover_edits_new_participants_attachment(make_update, edit_context, photo, simulate):
    gate = asyncio.Event()
    edit = tool_call("edit_image", "blue")
    edit.tool_calls[0]["args"]["message_id"] = 3
    model = GatedModel(responses=[(AIMessage(content="stale"), gate), (edit, None), (AIMessage(content=""), None)])
    first = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    second = type(first)(first.application, chat_id=1, user_id=100)
    old = make_update(text=None, photos=[photo("old")], message_id=1).message
    alice = make_update(text="@testbot what is this?", message_id=2, reply_to_message=old)
    bob = make_update(text=None, caption="@testbot paint this blue", photos=[photo("new")], message_id=3)
    bob.message.reply_photo = AsyncMock(return_value=make_update(message_id=4, photos=[photo("blue")]).message)
    bob.message.from_user.id = bob.effective_user.id = 100
    simulate(openai_response())
    pending = asyncio.create_task(run_agent(alice, first, debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        await finish(run_agent(bob, second, photos=[bob.message], debounce=True))
    finally:
        gate.set()
        await finish(pending)
    assert not alice.message.shown()
    first.bot.get_file.assert_awaited_once_with("new", read_timeout=30, connect_timeout=30)


async def test_unsupported_current_media_never_edits_old_photo(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("old")], message_id=1).message)
    doc = SimpleNamespace(file_id="new", file_name="new.heic", mime_type="image/heic")
    update = make_update(text=None, caption="paint this", document=doc, message_id=2)
    context.save_user_message(update.message)
    tool = edit_image_tool(update, context)
    for args in ({}, {"message_id": 1}):
        assert "still PNG" in (await tool.invoke({"prompt": "paint", **args}))["error"]
    context.bot.get_file.assert_not_awaited()


@pytest.mark.parametrize(
    "kind", ["document", "animation", "video", "sticker", "video_note", "voice", "audio", "paid_media", "story"]
)
async def test_unsupported_reply_never_edits_another_participants_image(kind, make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("alice")], message_id=1).message)
    reply = make_update(text=None, message_id=2).message
    reply.from_user.id = 100
    setattr(reply, kind, SimpleNamespace(file_id="bob", file_name="new.heic", mime_type="image/heic"))
    update = make_update(text="paint this blue", reply_to_message=reply, message_id=3)
    result = await edit_image_tool(update, context).invoke({"prompt": "blue", "message_id": 1})
    assert result["status"] == "error" and "still PNG" in result["error"]
    context.bot.get_file.assert_not_awaited()


@pytest.mark.parametrize("kind", ["voice", "audio"])
def test_spoken_request_can_still_refer_to_a_photo(kind, make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.save_user_message(make_update(text=None, photos=[photo("original")], message_id=1).message)
    update = make_update(text=None, message_id=2, **{kind: SimpleNamespace(file_id="recording")})
    assert resolve_image(context, update, 1) == ImageSource(1, "original")


@pytest.mark.parametrize("same_batch", [False, True])
async def test_failed_edit_blocks_fresh_generation_this_turn_only(same_batch, make_update, edit_context, simulate):
    edit, generate = tool_call("edit_image", "blue"), tool_call("generate_image", "blue", identifier="fallback")
    if same_batch:
        edit.tool_calls.extend(generate.tool_calls)
    model = ToolModel(responses=[edit, *([] if same_batch else [generate]), AIMessage(content="Please send it.")])
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    requests = simulate(openai_response())
    await run_agent(make_update(text="edit this", message_id=1), context, force=True)
    results = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert len(results) == 2 and "failed edit" in results[1]["error"]
    assert not requests
    model.responses.extend([tool_call("generate_image", "blue", identifier="new"), AIMessage(content="")])
    later = make_update(text="draw a new image", message_id=2)
    later.message.reply_photo = AsyncMock(
        return_value=SimpleNamespace(message_id=3, photo=[SimpleNamespace(file_id="p")])
    )
    await run_agent(later, context, force=True)
    assert len(requests) == 1


async def test_reply_to_direct_image_restores_pixels_in_topic_only(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True, image_max_side=320)
    small = photo("preview")
    small.width, small.height = 320, 240
    reply = make_update(text=None, photos=[small, photo("sent")], message_id=2).message
    context.save_assistant_message("delivered", reply, image_reference={"message_id": 2, "file_id": "sent"})
    context.save_user_message(make_update(text="what is this?", reply_to_message=reply, message_id=3).message)
    context.conversation_data["reply_target"] = reply
    assert await context.ensure_reply_target()
    assert await context.ensure_reply_target()
    assert len(context.chat_message_history) == 3
    assert context.media_available(2)
    assert context.chat_message_history[1].additional_kwargs["images"][0]["file_id"] == "preview"
    assert resolve_image(context, make_update(message_id=4), 2) == ImageSource(2, "sent")
    context.bind_topic(7)
    context.conversation_data["reply_target"] = reply
    assert not await context.ensure_reply_target()
    assert not context.chat_message_history


async def test_split_album_requires_selection_after_restart(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    for mid in (10, 11):
        item = make_update(text=None, photos=[photo(str(mid))], message_id=mid).message
        item.media_group_id = "group"
        context.save_user_message(item)
    context.chat_message_history = [decode_message(encode_message(m)) for m in context.chat_message_history]
    update = make_update(text="/edit-image red", message_id=12)
    await edit_image_cmd(update, context)
    context.bot.get_file.assert_not_awaited()
    assert "multiple" in update.message.shown()[0]
    assert resolve_image(context, update, 11) == ImageSource(11, "11")


async def test_album_ids_survive_caption_edit(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    album = [make_update(text=None, photos=[photo(str(mid))], message_id=mid).message for mid in (10, 15)]
    context.save_user_message(album[0], album=album)
    edit = make_update(text=None, caption="new caption", photos=[photo("10")], message_id=10)
    edit.edited_message = edit.message
    edit.message.edit_date = edit.message.date
    assert await handle_message_edit(edit, context)
    restored = decode_message(encode_message(context.chat_message_history[0]))
    extra = restored.additional_kwargs
    assert extra["album_message_ids"] == [10, 15]
    assert "album_message_ids" not in extra["telegram"]
    assert '"album_message_ids":[10,15]' in context._prompt_projection([restored])[0].content


def test_topic_anchor_and_observations_do_not_hide_previous_image(make_update, edit_context, photo):
    context = edit_context(**OPENAI, image_edit_openai_enabled=True)
    context.bind_topic(7)
    anchor = make_update(text=None, message_id=7).message
    anchor.forum_topic_created = SimpleNamespace(name="Photos")
    context.save_user_message(make_update(text=None, photos=[photo("p")], message_id=8, thread_id=7).message)
    event = HumanMessage(content="reaction", additional_kwargs={"telegram": {"kind": "chat_event"}})
    context.chat_message_history.append(event)
    update = make_update(text="paint it", reply_to_message=anchor, message_id=9, thread_id=7)
    assert resolve_image(context, update) == ImageSource(8, "p")
    event.additional_kwargs["interaction"] = {"action": "explain"}
    with pytest.raises(ImageGenerationError):
        resolve_image(context, update)


@pytest.mark.parametrize("compact", [True, False])
async def test_restart_can_chain_only_its_own_deliveries(
    compact, make_update, edit_context, photo, simulate, monkeypatch
):
    gate = asyncio.Event()
    chain = tool_call("edit_image", "add stars", identifier="chain")
    chain.tool_calls[0]["args"]["message_id"] = 12 if compact else 13
    calls = [chain] if compact else [tool_call("edit_image", "blue"), chain]
    model = GatedModel(
        responses=[(AIMessage(content="superseded"), gate), *((c, None) for c in calls), (AIMessage(content=""), None)]
    )
    context = edit_context(
        model,
        **OPENAI,
        image_edit_openai_enabled=True,
        compaction_max_messages=5 if compact else 500,
        compaction_keep_messages=2,
    )
    context.bot.can_read_all_group_messages = False
    other = type(context)(context.application, chat_id=1, user_id=100)
    restart = type(context)(context.application, chat_id=1, user_id=99)
    monkeypatch.setattr(restart, "_compact_chunks", AsyncMock(return_value=("Compacted.", 1)))
    alice = make_update(text=None, caption="@testbot recolor this", photos=[photo("input")], message_id=10)
    bob = make_update(text="/image a house", message_id=11)
    bob.effective_user.id = bob.message.from_user.id = 100
    bob.message.reply_photo = AsyncMock(return_value=make_update(message_id=12, photos=[photo("other")]).message)
    revised = make_update(text=None, caption="@testbot blue, then add stars", photos=alice.message.photo, message_id=10)
    revised.edited_message, revised.message = revised.message, None
    revised.edited_message.edit_date = revised.edited_message.date
    revised.update_id = 25
    revised.edited_message.reply_photo = AsyncMock(
        side_effect=[make_update(message_id=i, photos=[photo(str(i))]).message for i in (13, 14)]
    )
    for update in (alice, bob, revised):
        update.effective_chat.type = "supergroup"
    requests = simulate(openai_response(), openai_response(), openai_response())
    pending = asyncio.create_task(run_agent(alice, context, photos=[alice.message], debounce=True))
    try:
        await until(lambda: len(model.received) == 1)
        command = asyncio.create_task(image_cmd(bob, other))
        await until(lambda: len(context.conversation_data["turns"]) == 2)
        await finish(handle_edited_message(revised, restart), command)
    finally:
        gate.set()
        await finish(pending)
    bob.message.reply_photo.assert_awaited_once()
    if compact:
        assert context.context_summary == "Compacted."
        assert len(requests) == 1
        context.bot.get_file.assert_not_awaited()
    else:
        assert [c.args[0] for c in context.bot.get_file.await_args_list] == ["input", "13"]
        assert len(requests) == 3


@pytest.mark.parametrize("selection", ["history", "reply", "attachment"])
async def test_sibling_variants_use_same_input_unless_explicit(make_update, edit_context, photo, simulate, selection):
    calls = tool_call("edit_image", "blue")
    calls.tool_calls.extend(tool_call("edit_image", "red", identifier="second").tool_calls)
    chain = tool_call("edit_image", "yellow", identifier="third")
    chain.tool_calls[0]["args"]["message_id"] = 3
    model = ToolModel(responses=[calls, chain, AIMessage(content="")])
    context = edit_context(model, **OPENAI, image_edit_openai_enabled=True)
    original = make_update(text=None, photos=[photo("original")], message_id=1).message
    update = make_update(text="make blue and red versions; then edit the blue one", message_id=2)
    if selection == "history":
        context.save_user_message(original)
    elif selection == "reply":
        update.message.reply_to_message = original
    else:
        update.message.photo = original.photo
        update.message.caption, update.message.text = update.message.text, None
    update.message.reply_photo = AsyncMock(
        side_effect=[make_update(message_id=i, photos=[photo(str(i))]).message for i in (3, 4, 5)]
    )
    simulate(openai_response(), openai_response(), openai_response())
    await run_agent(update, context, force=True)
    assert [call.args[0] for call in context.bot.get_file.await_args_list] == ["original", "original", "3"]


async def test_edit_schema_only_exposes_workflow_capabilities(make_update, edit_context, editor, tmp_path):
    update = make_update(message_id=1)
    context = edit_context(**editor)
    params = edit_image_tool(update, context).parameters
    assert set(params["properties"]) == {"strength", "message_id", "prompt"}
    assert "finished scene" in params["properties"]["prompt"]["description"]
    (tmp_path / "edit.json").write_text('{"z":{"class_type":"Any","inputs":{"f":"%image%","p":"%prompt%"}}}')
    fixed = edit_image_tool(update, edit_context(**editor))
    assert set(fixed.parameters["properties"]) == {"message_id", "prompt"}
    model = ToolModel(responses=[AIMessage(content="ok")])
    context = edit_context(model, **editor, disabled_tools=["edit_image"])
    await run_agent(make_update(text="hello", message_id=9), context, force=True)
    assert "edit_image" not in str(model.received_kwargs[0]["tools"])
    assert not any("edit_image" in m.content for m in model.received[0] if isinstance(m, SystemMessage))
