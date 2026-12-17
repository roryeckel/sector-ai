"""GIFs as a short sequence of still frames.

Telegram delivers a GIF as ``message.animation``: an H.264 MP4 without audio,
plus a small JPEG thumbnail. The default model reads still images, not video,
so a GIF is downloaded once and sampled into a few stills that join the
transcript exactly like photos. When decoding is impossible (no ffmpeg, an
oversized file, a broken download) the thumbnail is kept as a single still,
and the marker says so instead of pretending the motion was seen.

A GIF record lives in the same ``additional_kwargs["images"]`` list as photos::

    {"type": "gif", "id": "...", "width": 480, "height": 270, "duration": 2.0,
     "frames": ["<base64 jpeg>", ...], "frame_width": 480, "frame_height": 270,
     "sampled_frames": 8, "sample_interval": 0.25}

``sampled_frames`` and ``sample_interval`` let the text marker say that the
model received evenly spaced samples, not the animation's full frame count.
``still`` marks a thumbnail-only fallback and ``status``/``error`` report a
failure. ``measured_size`` is the animation's size in bytes once it was
downloaded (absent otherwise), and ``source`` what it was loaded from
(``animation_source``); no marker shows either. Frames are JPEG, so every
existing image block and token estimate applies unchanged.
"""

import asyncio
import base64
import logging
import shutil
import subprocess
import tempfile
from itertools import zip_longest
from pathlib import Path

from .errors import StoreStopped
from .logging_utils import unexpected_error_reason

logger = logging.getLogger(__name__)

GIF_MIME_TYPE = "image/gif"
#: A thumbnail is only a fallback; anything larger than this is not a thumbnail.
MAX_STILL_BYTES = 2 * 1024 * 1024
#: Upper bound even when a caller passes a silly setting.
MAX_FRAMES = 32
#: Overall bound for one loader call (photos, GIFs), which runs while the
#: conversation lock is held: a stalled download cannot stall the whole chat.
#: Each download is separately bounded; this covers the whole batch.
MEDIA_LOAD_TIMEOUT = 120.0


def is_gif(record: dict) -> bool:
    return isinstance(record, dict) and record.get("type") == "gif"


def record_data(record: dict) -> list[str]:
    """Every base64 JPEG in a media record, in display order."""
    if is_gif(record):
        frames = record.get("frames")
        return [frame for frame in frames if isinstance(frame, str) and frame] if isinstance(frames, list) else []
    data = record.get("data")
    return [data] if isinstance(data, str) and data else []


def gif_document(message):
    document = getattr(message, "document", None)
    mime = getattr(document, "mime_type", None)
    return document if isinstance(mime, str) and mime.lower() == GIF_MIME_TYPE else None


def _identifiable(media) -> bool:
    """A real Telegram media object, not an arbitrary attribute on a mock."""
    return any(isinstance(getattr(media, attribute, None), str) for attribute in ("file_id", "file_unique_id"))


def message_animation(message):
    """The animation or GIF document attached to a message, if any."""
    animation = getattr(message, "animation", None)
    if animation is not None and _identifiable(animation):
        return animation
    return gif_document(message)


def _positive_int(value) -> int:
    return value if type(value) is int and value > 0 else 0


def animation_record(message) -> dict | None:
    """Metadata-only record, enough to render a marker without downloading."""
    animation = message_animation(message)
    if animation is None:
        return None
    record = {"type": "gif"}
    identifier = getattr(animation, "file_unique_id", None) or getattr(animation, "file_id", None)
    if isinstance(identifier, str) and identifier:
        record["id"] = identifier
    # Kept after detaching so a reply can ask Telegram for the animation again.
    file_id = getattr(animation, "file_id", None)
    if isinstance(file_id, str) and file_id:
        record["file_id"] = file_id
    width, height = _positive_int(getattr(animation, "width", None)), _positive_int(getattr(animation, "height", None))
    if not width or not height:
        thumbnail = getattr(animation, "thumbnail", None)
        width = _positive_int(getattr(thumbnail, "width", None))
        height = _positive_int(getattr(thumbnail, "height", None))
    for key, value in (("width", width), ("height", height)):
        if value:
            record[key] = value
    duration = getattr(animation, "duration", None)
    if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
        record["duration"] = round(float(duration), 1)
    return record


def animation_source(message) -> dict | None:
    """What ``load_animations`` takes from a message's GIF: JSON-safe, kept in its record as ``source``.

    The animation, its size and duration (absent ones ``None``, as ``0`` is),
    its preview (its thumbnail is the frame shown when sampling is off or
    fails), and the size in bytes the limit judges.
    """
    record = animation_record(message)
    if record is None:
        return None
    animation = message_animation(message)
    thumbnail = getattr(animation, "thumbnail", None)
    identifier = getattr(thumbnail, "file_unique_id", None)
    return {
        **{key: record.get(key) for key in ("id", "width", "height", "duration")},
        "thumbnail": None
        if thumbnail is None
        else [
            identifier if isinstance(identifier, str) else None,
            _positive_int(getattr(thumbnail, "width", None)),
            _positive_int(getattr(thumbnail, "height", None)),
        ],
        "size": _positive_int(getattr(animation, "file_size", None)) or None,
    }


def animation_inputs(source: dict, settings, measured: int | None = None) -> dict:
    """An ``animation_source`` as it takes effect: two with the same inputs are sampled alike.

    The size limit counts by its outcome. The size is ``measured``, the one
    an earlier load downloaded (the same bytes, whatever a version
    declares), else the declared one.
    """
    size = source["size"] if measured is None else measured
    return {
        **{key: source[key] for key in ("id", "width", "height", "duration", "thumbnail")},
        "too_large": (size or 0) > int(settings.gif_max_bytes),
    }


def find_ffmpeg(settings) -> str | None:
    """The configured ffmpeg, or one on PATH, or None for still previews only."""
    configured = (getattr(settings, "ffmpeg_path", "") or "ffmpeg").strip() or "ffmpeg"
    found = shutil.which(configured)
    if found:
        return found
    path = Path(configured)
    return str(path) if path.is_file() else None


def frame_size(record: dict, side: int) -> tuple[int, int]:
    """The size ffmpeg produces after fitting the frame inside ``side``."""
    width, height = _positive_int(record.get("width")), _positive_int(record.get("height"))
    if not width or not height:
        return side, side
    scale = min(1.0, side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def extract_frames(data: bytes, duration: float | None, *, max_frames: int, side: int, timeout: float, ffmpeg: str):
    """Decode a video/GIF to evenly spaced JPEG frames, in order.

    Runs in a worker thread; the temporary directory keeps ffmpeg's seeking
    simple and is removed even when decoding fails.
    """
    count = max(1, min(int(max_frames), MAX_FRAMES))
    with tempfile.TemporaryDirectory(prefix="sector-ai-gif-") as directory:
        source = Path(directory) / "source"
        source.write_bytes(data)
        pattern = str(Path(directory) / "frame-%03d.jpg")
        # Telegram's animation.duration is whole seconds; a GIF document has
        # no duration, so sample two frames per second and let the cap decide.
        fps = count / duration if duration and duration > 0 else 2.0
        command = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vf",
            f"fps={fps:.6g},scale='min({int(side)},iw)':-1",
            "-frames:v",
            str(count),
            "-an",
            "-q:v",
            "4",
            pattern,
        ]
        completed = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        paths = sorted(Path(directory).glob("frame-*.jpg"))
        if not paths:
            detail = (completed.stderr or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(detail[:200] or "ffmpeg produced no frames")
        return [base64.b64encode(path.read_bytes()).decode("ascii") for path in paths]


async def _download(animation, *, timeout: float = 30.0) -> bytes:
    file = await animation.get_file(read_timeout=timeout, connect_timeout=timeout)
    return bytes(await file.download_as_bytearray())


async def _still(animation, record: dict, reason: str | None) -> dict:
    """Keep the thumbnail when motion cannot be sampled, or record a failure."""
    thumbnail = getattr(animation, "thumbnail", None)
    if thumbnail is None:
        record.update(status="failed", error=reason or "no preview")
        return record
    try:
        data = await _download(thumbnail)
    except StoreStopped:
        raise  # A stopped store stops the turn, as anywhere; not a failed download.
    except Exception as error:
        logger.warning("Could not download a GIF thumbnail: %s", error)
        record.update(status="failed", error="download failed")
        return record
    if not data:
        record.update(status="failed", error="empty download")
        return record
    if len(data) > MAX_STILL_BYTES:
        record.update(status="failed", error="preview too large")
        return record
    width = _positive_int(getattr(thumbnail, "width", None))
    height = _positive_int(getattr(thumbnail, "height", None))
    record.update(frames=[base64.b64encode(data).decode("ascii")], still=True)
    if reason:
        record["still_reason"] = reason
    if width and height:
        record["frame_width"], record["frame_height"] = width, height
    elif record.get("width") and record.get("height"):
        record["frame_width"], record["frame_height"] = record["width"], record["height"]
    return record


async def load_animations(messages, settings, mode: str, *, measured=()) -> list[dict]:
    """Download and sample every GIF in ``messages``, recording failures in place.

    The whole call is bounded by ``MEDIA_LOAD_TIMEOUT``, so a stalled download
    cannot hold the conversation lock indefinitely; unfinished records are
    marked failed, never left looking attached. One record is produced per
    message that has a GIF, even when the bound cuts the batch short.
    ``measured``: per message, the size an earlier load of the same animation
    downloaded, if one did; it decides the size limit, whatever the message
    declares.
    """
    targets = []
    records = []
    for message, known in zip_longest(messages or [], measured):
        record = animation_record(message)
        if record is None:
            continue
        record["source"] = animation_source(message)
        if known is not None:
            record["measured_size"] = known
        targets.append(message)
        records.append(record)
    ffmpeg = find_ffmpeg(settings) if mode != "off" else None
    try:
        async with asyncio.timeout(MEDIA_LOAD_TIMEOUT):
            for record, message in zip(records, targets, strict=True):
                try:
                    if mode == "off":
                        record["status"] = "unavailable"
                        continue
                    animation = message_animation(message)
                    limit = int(settings.gif_max_bytes)
                    size = record.get("measured_size")
                    if size is not None and size > limit:
                        await _still(animation, record, "too large")
                        continue
                    if size is None and _positive_int(getattr(animation, "file_size", None)) > limit:
                        await _still(animation, record, f"larger than {max(1, limit // (1024 * 1024))} MB")
                        continue
                    if int(settings.gif_max_frames) <= 0:
                        await _still(animation, record, "frame sampling is disabled")
                        continue
                    if ffmpeg is None:
                        await _still(animation, record, "ffmpeg not available")
                        continue
                    try:
                        data = await _download(animation)
                    except StoreStopped:
                        raise
                    except Exception as error:
                        logger.warning("Could not download a GIF: %s", error)
                        await _still(animation, record, "download failed")
                        continue
                    # Downloaded, so measured, also when it is empty: its size
                    # for every version since (``animation_inputs``).
                    record["measured_size"] = len(data)
                    if not data:
                        await _still(animation, record, "empty download")
                        continue
                    if len(data) > limit:
                        await _still(animation, record, "too large")
                        continue
                    try:
                        requested = min(int(settings.gif_max_frames), MAX_FRAMES)
                        frames = await asyncio.to_thread(
                            extract_frames,
                            data,
                            record.get("duration"),
                            max_frames=requested,
                            side=int(settings.gif_frame_side),
                            timeout=float(settings.gif_timeout),
                            ffmpeg=ffmpeg,
                        )
                    except Exception as error:
                        logger.warning("Could not sample GIF frames: %s", error)
                        await _still(animation, record, "could not decode motion")
                        continue
                    width, height = frame_size(record, int(settings.gif_frame_side))
                    duration = record.get("duration")
                    interval = float(duration) / requested if duration and requested else 0.5
                    record.update(
                        frames=frames,
                        frame_width=width,
                        frame_height=height,
                        sampled=True,
                        sampled_frames=len(frames),
                        sample_interval=interval,
                    )
                except StoreStopped:
                    raise
                except Exception as error:
                    # Only this item failed: the others keep what they loaded.
                    record.update(status="failed", error=unexpected_error_reason(error))
    except TimeoutError:
        logger.warning("GIF loading hit its %.0fs overall bound", MEDIA_LOAD_TIMEOUT)
    for record in records:
        # An unfinished record (the bound hit mid-download) must not render as
        # an ordinary attachment.
        if not record.get("frames") and "status" not in record:
            record["status"] = "failed"
            record.setdefault("error", "media load timed out")
    return records


def frame_interval(record: dict, count: int | None = None) -> float | None:
    """Seconds between adjacent samples, when the record knows it.

    Older records have no stored rate. Deriving it from duration and the
    number of frames returned would guess wrong whenever ffmpeg returned fewer
    frames than requested, so those records omit the interval.
    """
    if count is None:
        count = len(record_data(record))
    if count < 2:
        return None
    interval = record.get("sample_interval")
    if isinstance(interval, (int, float)) and not isinstance(interval, bool) and interval > 0:
        return float(interval)
    return None


def _sampled_total(record: dict, count: int) -> int:
    return max(
        count,
        _positive_int(record.get("sampled_frames")),
        _positive_int(record.get("trimmed_from")),
    )


def is_trimmed_sample(record: dict) -> bool:
    """A sampled frame kept as a still because a request cap reduced it."""
    if not record.get("still"):
        return False
    if record.get("sampled"):
        return True
    if _sampled_total(record, len(record_data(record))) > 1:
        return True
    reason = record.get("still_reason") or ""
    return reason == "newest media trimmed to the request cap" or reason.startswith("older pending media")


def _sampling_phrase(record: dict, count: int) -> str:
    """How many samples were attached, and how far apart they are."""
    total = _sampled_total(record, count)
    interval = frame_interval(record, count)
    timing = f", evenly spaced ~{interval:.3g}s apart" if interval else ""
    if total > count:
        first = "first " if count > 1 else ""
        return f"{first}{count} of {total} sampled frames{timing}"
    if count == 1:
        return "1 sampled frame"
    return f"{count} sampled frames{timing}"


def gif_marker(record: dict, number: int, total: int) -> str:
    """One stable text line per GIF, mirroring a photo marker."""
    label = "gif" if total == 1 else f"gif {number} of {total}"
    width, height = _positive_int(record.get("width")), _positive_int(record.get("height"))
    fields = [f"{width}x{height}" if width and height else "unknown size"]
    duration = record.get("duration")
    if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
        fields.append(f"{float(duration):g}s")
    meta = ", ".join(fields)
    description = record.get("description")
    if isinstance(description, str) and description:
        source = record.get("described_by") or "a separate vision model"
        if record.get("still"):
            reason = record.get("still_reason")
            note = f"still preview only{'; ' + reason if reason else ''}"
            return f"[{label}, {meta}: {note}; described by {source}; you did not see it directly: {description}]"
        described = _positive_int(record.get("described_frames")) or _positive_int(record.get("sampled_frames"))
        if described:
            return (
                f"[{label}, {meta}, described from {_sampling_phrase(record, described)} by {source}; "
                f"you did not see it directly: {description}]"
            )
        return f"[{label}, {meta}, described by {source}; you did not see it directly: {description}]"
    status = record.get("status")
    if status == "failed":
        return f"[{label}, {meta}: could not be loaded ({record.get('error') or 'unknown error'})]"
    if status == "unavailable":
        return f"[{label}, {meta}: image input is unavailable for this model]"
    if status == "skipped":
        return f"[{label}, {meta}: not described; only the newest images are described]"
    if status == "detached":
        return f"[{label}, {meta}: frames are no longer attached; rely on the earlier conversation about it]"
    if record.get("still"):
        reason = record.get("still_reason")
        kept = _positive_int(record.get("trimmed_from")) or _positive_int(record.get("sampled_frames"))
        origin = f" ({_sampling_phrase(record, 1)})" if kept > 1 else ""
        return f"[{label}, {meta}: still preview only{origin}{'; ' + reason if reason else ''}]"
    count = len(record_data(record))
    if count:
        trimmed = _sampled_total(record, count) > count
        suffix = " (trimmed to fit the request)" if trimmed else ""
        motion = "motion beyond this frame not seen" if count == 1 else "motion between frames not seen"
        return f"[{label}, {meta}, {_sampling_phrase(record, count)}: attached{suffix}; {motion}]"
    return f"[{label}, {meta}]"


async def handle_animation(update, context) -> None:
    """Route a GIF into the agent; its frames join the transcript like photos."""
    from .agent import run_agent
    from .images import album_group, handle_album_item

    if album_group(update.effective_message):
        # An album item: one message with every caption (rule 6).
        await handle_album_item(update, context)
        return
    await run_agent(update, context, animations=[update.effective_message], debounce=True)
