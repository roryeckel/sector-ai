"""Raster generation and edits. Only the operator chooses the endpoint and workflows."""

import asyncio
import base64
import binascii
import json
import logging
import re
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image, ImageOps, WebPImagePlugin
from telegram.constants import FileSizeLimit

from .errors import StoreStopped, UserFacingError
from .settings import MAX_GENERATED_PIXELS, Settings

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_SOURCE_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024
POLL_INTERVAL = 1.0


class ImageGenerationError(UserFacingError):
    """A safe explanation. An uncertain submission must never be repeated automatically."""

    def __init__(self, message: str, *, uncertain: bool = False):
        self.uncertain = uncertain
        if uncertain:
            message += " The provider may have processed the job. Do not automatically retry."
        super().__init__(message)


@dataclass
class GeneratedImage:
    png: BytesIO
    width: int
    height: int


def _map_inputs(workflow: dict, replace: Callable) -> dict:
    """Walk input values only, never reinterpreting substituted text or changing node metadata."""

    def substitute(value):
        if isinstance(value, dict):
            return {key: substitute(item) for key, item in value.items()}
        if isinstance(value, list):
            return [substitute(item) for item in value]
        return replace(value) if isinstance(value, str) else value

    return {key: {**node, "inputs": substitute(node["inputs"])} for key, node in workflow.items()}


def _render_workflow(workflow: dict, prompt: str, size: str, *, image: str = "", strength: float = 0.5) -> dict:
    width, height = map(int, (size or "1024x1024").split("x"))
    values = {"%seed%": secrets.randbits(53), "%width%": width, "%height%": height}
    if image:
        values.update({"%image%": image, "%strength%": strength})
    return _map_inputs(workflow, lambda text: values[text] if text in values else text.replace("%prompt%", prompt))


def _load_workflow(path: str, *, edit: bool = False) -> tuple[dict, bool]:
    setting = "SECTOR_AI_IMAGE_EDIT_WORKFLOW" if edit else "SECTOR_AI_IMAGE_GENERATION_WORKFLOW"
    try:
        graph = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        # Match the strict UTF-8 JSON that httpx will send, before accepting any photos.
        json.dumps({"prompt": graph}, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (OSError, ValueError, RecursionError):
        raise ValueError(f"Cannot read {setting} as UTF-8 JSON") from None
    if (
        not isinstance(graph, dict)
        or not graph
        or not all(
            isinstance(node, dict)
            and isinstance(node.get("class_type"), str)
            and node["class_type"].strip()
            and isinstance(node.get("inputs"), dict)
            for node in graph.values()
        )
    ):
        raise ValueError(f"{setting} must be a ComfyUI Export (API) graph")
    inputs = set()
    _map_inputs(graph, inputs.add)
    if not any("%prompt%" in text for text in inputs):
        raise ValueError(f"{setting} needs %prompt% in a node input")
    if edit and "%image%" not in inputs:
        raise ValueError(f"{setting} needs a whole %image% node input")
    if not edit and inputs.intersection({"%image%", "%strength%"}):
        raise ValueError(f"{setting} cannot contain edit inputs")
    return graph, "%strength%" in inputs


async def _read(client: httpx.AsyncClient, method: str, path: str, limit: int, **kwargs) -> bytearray:
    """Stream even JSON responses: a base64 image can be large."""
    # An accepted job may already have consumed GPU time or incurred a charge,
    # even if retrieving its history or saved output fails.
    retrieving = path.startswith("history/") or path == "view"
    awaiting_result = retrieving or path == "prompt" or path.startswith("images/")
    async with client.stream(method, path, **kwargs) as response:
        if response.status_code == 202 and path.startswith("images/"):
            raise ImageGenerationError("The image server accepted an asynchronous job.", uncertain=True)
        if not response.is_success:
            raise ImageGenerationError(
                f"Image provider returned HTTP {response.status_code}.",
                # A redirect after POST can point to the result of an accepted job.
                # Never follow it, and never assume it is safe to submit again.
                uncertain=response.is_server_error
                or response.status_code == 408
                or retrieving
                or (response.is_redirect and method == "POST" and awaiting_result),
            )
        if response.headers.get("content-encoding", "").strip().lower() not in {"", "identity"}:
            raise ImageGenerationError("Compressed image provider response.", uncertain=awaiting_result)
        data = bytearray()
        async for block in response.aiter_bytes(chunk_size=64 * 1024):
            if len(data) + len(block) > limit:
                raise ImageGenerationError("Image provider response was too large.", uncertain=awaiting_result)
            data.extend(block)
        return data


def _json_object(data: bytearray) -> dict:
    try:
        result = json.loads(data)
    except (ValueError, RecursionError):
        result = None
    if not isinstance(result, dict):
        raise ImageGenerationError("Invalid image provider response.", uncertain=True)
    return result


def _openai_image(data: bytearray) -> bytes:
    entries = _json_object(data).get("data")
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        raise ImageGenerationError("Image provider returned no images.", uncertain=True)
    # Never follow a provider-supplied URL or send our credentials to it.
    encoded = entries[0].get("b64_json")
    if not isinstance(encoded, str) or not encoded:
        raise ImageGenerationError("Image provider must return inline b64_json image data.", uncertain=True)
    try:
        return base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ImageGenerationError("Invalid base64 image from provider.", uncertain=True) from None


async def _openai(
    client: httpx.AsyncClient, settings: Settings, prompt: str, source: GeneratedImage | None
) -> bytearray:
    payload = {"model": settings.image_generation_model, "prompt": prompt}
    if settings.image_generation_size and source is None:
        payload["size"] = settings.image_generation_size
    if settings.image_generation_response_format:
        payload["response_format"] = settings.image_generation_response_format
    if source is None:
        data = await _read(client, "POST", "images/generations", 28 * 1024 * 1024, json=payload)
    else:
        files = {"image": ("source.png", source.png, "image/png")}
        data = await _read(client, "POST", "images/edits", 28 * 1024 * 1024, data=payload, files=files)
    return data


async def _upload_image(client: httpx.AsyncClient, source: GeneratedImage) -> str:
    # The source name is ours. Never let an upload response select a different file on the server.
    name = f"sector-{secrets.token_hex(16)}.png"
    files = {"image": (name, source.png, "image/png")}
    try:
        uploaded = _json_object(await _read(client, "POST", "upload/image", MAX_JSON_BYTES, files=files))
    except ImageGenerationError:
        # Even if the upload arrived, /prompt has not been called.
        raise ImageGenerationError("ComfyUI did not confirm the image upload. No job was submitted.") from None
    if uploaded.get("name") != name or uploaded.get("type") != "input" or uploaded.get("subfolder", "") != "":
        raise ImageGenerationError("ComfyUI did not confirm the uploaded image.")
    return name


def _saved_image(record: dict) -> dict:
    """Only saved outputs are deliverable. A temporary preview can be unrelated."""
    outputs = record.get("outputs")
    if isinstance(outputs, dict):
        for node in outputs.values():
            images = node.get("images") if isinstance(node, dict) else None
            if not isinstance(images, list):
                continue
            for image in images:
                if not isinstance(image, dict) or image.get("type") != "output":
                    continue
                filename, folder = image.get("filename"), image.get("subfolder", "")
                if (
                    isinstance(filename, str)
                    and filename
                    and isinstance(folder, str)
                    and not re.search(r"[/\\:\x00]", filename)
                    and not re.search(r"^[/\\]|[:\x00]", folder)
                    and ".." not in re.split(r"[/\\]", folder)
                ):
                    return {"type": "output", "filename": filename, "subfolder": folder}
    raise ImageGenerationError("ComfyUI returned no saved image. Check the workflow's image output.", uncertain=True)


async def _comfyui(client: httpx.AsyncClient, graph: dict) -> bytearray:
    submission = _json_object(await _read(client, "POST", "prompt", MAX_JSON_BYTES, json={"prompt": graph}))
    prompt_id = submission.get("prompt_id")
    if not isinstance(prompt_id, str) or not re.fullmatch(r"[\w-]{1,128}", prompt_id):
        raise ImageGenerationError("ComfyUI did not return a valid job ID.", uncertain=True)
    if submission.get("node_errors") or submission.get("error"):
        raise ImageGenerationError("ComfyUI could not validate the entire workflow.", uncertain=True)
    while True:
        history = _json_object(await _read(client, "GET", f"history/{prompt_id}", MAX_JSON_BYTES))
        record = history.get(prompt_id)
        if record is not None:
            if not isinstance(record, dict) or not isinstance(record.get("status", {}), dict):
                raise ImageGenerationError("Invalid ComfyUI job status.", uncertain=True)
            status = record.get("status", {})
            if status.get("status_str") == "error":
                raise ImageGenerationError("ComfyUI could not run the workflow. Check the ComfyUI log.")
            completed = status.get("completed", True if "outputs" in record else None)
            if type(completed) is not bool:
                raise ImageGenerationError("Invalid ComfyUI job status.", uncertain=True)
            if completed:
                return await _read(client, "GET", "view", MAX_IMAGE_BYTES, params=_saved_image(record))
        await asyncio.sleep(POLL_INTERVAL)


def _clean_image(data: bytes | bytearray, *, source: bool = False) -> GeneratedImage:
    """Decode and re-encode pixels only. ComfyUI PNGs can contain the entire graph."""
    label = "source" if source else "generated"
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageGenerationError(f"The {label} image is too large.")
    png = BytesIO()
    try:
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            # The pinned Pillow WebP decoder allocates the canvas inside
            # Image.open(). Apply our tighter limit with its header parser first.
            size = WebPImagePlugin._get_size(bytes(data[:30]))
            if not size or size[0] * size[1] > MAX_GENERATED_PIXELS:
                raise ImageGenerationError(f"The {label} WebP image is invalid or too large.")
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > MAX_GENERATED_PIXELS or getattr(image, "is_animated", False):
                raise ImageGenerationError(f"The {label} image is too large or animated.")
            ImageOps.exif_transpose(image, in_place=True)
            if image.mode == "I;16":
                # Direct RGB conversion clips every grayscale sample above 255.
                pixels = image.point(lambda value: value / 257 + 0.5).convert("RGB")
                if (transparent := image.info.get("transparency")) is not None:
                    # Compare full-resolution samples before rounding merges distinct tones.
                    alpha = [255] * 65536
                    alpha[transparent] = 0
                    pixels.putalpha(image.convert("I").point(alpha, "L"))
            else:
                pixels = image.convert("RGBA" if image.has_transparency_data else "RGB")
            pixels.info.clear()
            pixels.save(png, format="PNG")
    except ImageGenerationError:
        raise
    except Exception:
        if source:
            raise ImageGenerationError("Provide a still PNG, JPEG or WebP image.") from None
        raise ImageGenerationError("Image provider returned an invalid image.") from None
    if png.tell() > (MAX_SOURCE_UPLOAD_BYTES if source else FileSizeLimit.FILESIZE_UPLOAD):
        raise ImageGenerationError(f"The {label} image is too large to upload.")
    png.seek(0)
    return GeneratedImage(png, pixels.width, pixels.height)


class ImageGenerator:
    """One provider and one concurrency budget shared by all chats in the application."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._slots = asyncio.Semaphore(settings.image_generation_max_concurrent)
        self._base_url = settings.image_generation_base_url.rstrip("/")
        self._workflow = None
        self._edit_workflow = None
        self.supports_strength = False
        if settings.image_generation_provider == "comfyui":
            self._workflow, _ = _load_workflow(settings.image_generation_workflow)
            if settings.image_edit_workflow:
                self._edit_workflow, self.supports_strength = _load_workflow(settings.image_edit_workflow, edit=True)
        elif settings.image_generation_provider == "openai":
            if not self._base_url.endswith("/v1"):
                self._base_url += "/v1"
        else:
            raise ValueError("Image generation is disabled")

    def generate(self, prompt: str) -> AbstractAsyncContextManager[GeneratedImage]:
        return self._run(prompt)

    def edit(
        self,
        prompt: str,
        download: Callable[[], Awaitable[bytes]],
        strength: float | None = None,
        *,
        check_access: Callable[[], Awaitable[None]] | None = None,
    ) -> AbstractAsyncContextManager[GeneratedImage]:
        if not self.settings.image_edit_enabled:
            raise ImageGenerationError("Image editing is disabled.")
        if not callable(download):
            raise ImageGenerationError("A source image is required for editing.")
        if strength is not None:
            if not self.supports_strength:
                raise ImageGenerationError("This image editor does not support strength.")
            if type(strength) not in (float, int) or not 0.05 <= strength <= 0.95:
                raise ImageGenerationError("Edit strength must be a number from 0.05 to 0.95.")
        return self._run(prompt, download, strength, check_access=check_access)

    @asynccontextmanager
    async def _run(
        self,
        prompt: str,
        download: Callable[[], Awaitable[bytes]] | None = None,
        strength: float | None = None,
        *,
        check_access: Callable[[], Awaitable[None]] | None = None,
    ) -> AsyncIterator[GeneratedImage]:
        """Hold a slot from source preparation through the caller's upload to Telegram."""
        if not isinstance(prompt, str) or not prompt.strip() or "\0" in prompt or len(prompt) > 16000:
            raise ImageGenerationError("Provide an image prompt of 1 to 16,000 characters without NULs.")
        try:
            prompt.encode("utf-8")
        except UnicodeEncodeError:
            raise ImageGenerationError("Provide a valid UTF-8 image prompt.") from None
        key = self.settings.image_generation_api_key.get_secret_value().strip()
        headers = {"Accept-Encoding": "identity"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        timeout = self.settings.image_generation_timeout
        acquired = started = False
        worker = None

        async def process(function, data, **kwargs):
            nonlocal worker
            worker = asyncio.get_running_loop().run_in_executor(None, partial(function, data, **kwargs))
            return await asyncio.shield(worker)

        def release_after_worker(future):
            self._slots.release()
            if not future.cancelled():
                future.exception()  # Observe failures even if the caller has gone away.

        try:
            async with asyncio.timeout(timeout):
                await self._slots.acquire()
                acquired = True
                source = None
                if download is not None:
                    if check_access is not None:
                        await check_access()
                    source = await process(_clean_image, await download(), source=True)
                # Never route a local workflow, source photo or key through an ambient proxy.
                async with httpx.AsyncClient(
                    base_url=self._base_url, headers=headers, timeout=timeout, trust_env=False
                ) as client:
                    # Permissions can change during download or decoding.
                    if check_access is not None:
                        await check_access()
                    if self._workflow is not None:
                        if source is None:
                            graph = _render_workflow(self._workflow, prompt, self.settings.image_generation_size)
                        else:
                            name = await _upload_image(client, source)
                            graph = _render_workflow(
                                self._edit_workflow,
                                prompt,
                                f"{source.width}x{source.height}",
                                image=name,
                                strength=strength if strength is not None else self.settings.image_edit_strength,
                            )
                        started = True
                        data = await _comfyui(client, graph)
                    else:
                        started = True
                        data = await process(_openai_image, await _openai(client, self.settings, prompt, source))
                try:
                    image = await process(_clean_image, data)
                except ImageGenerationError as error:
                    # The provider may have billed us even for an unusable result.
                    raise ImageGenerationError(str(error), uncertain=True) from None
        except (ImageGenerationError, StoreStopped):
            raise
        except (TimeoutError, httpx.TimeoutException):
            if not acquired:
                raise ImageGenerationError("Image generator is busy. No job was submitted.") from None
            if not started:
                raise ImageGenerationError("Preparing the source image timed out. No job was submitted.") from None
            raise ImageGenerationError("Image generation timed out.", uncertain=True) from None
        except Exception as error:
            # No exception strings, response bodies, URLs or workflow details in receipts.
            logger.warning("Image generation failed (%s)", type(error).__name__)
            raise ImageGenerationError("Image generation request failed.", uncertain=started) from None
        else:
            # Delivery has its own deadlines and error handling. Drop the raw
            # result and source before waiting on the Telegram connection.
            del source, data
            yield image
        finally:
            # A timeout or /clear can cancel the await, but the thread still
            # owns its pixel buffers. Keep its slot until it actually stops.
            if worker is not None and not worker.done():
                worker.add_done_callback(release_after_worker)
            elif acquired:
                self._slots.release()


def image_generator(bot_data: dict) -> ImageGenerator:
    """Initialize at startup, also supporting an application embedded without main()."""
    if "image_generator" not in bot_data:
        bot_data["image_generator"] = ImageGenerator(bot_data["settings"])
    return bot_data["image_generator"]
