"""Inbound voice notes and audio files, transcribed to text.

Voice notes (``message.voice``) and audio files (``message.audio``) carry no
text, so without a transcription the model never sees them. This module sends
the original bytes to a separate, OpenAI-compatible transcription endpoint and
records the result as a provenance marker on the user's message, e.g.
``[voice, 4s, transcribed by whisper-1: Hello there]``.

The endpoint is configured independently of the main chat LLM
(``SECTOR_AI_TRANSCRIPTION_*``); it is never derived from
``SECTOR_AI_OPENAI_BASE_URL``, ``SECTOR_AI_OPENAI_API_KEY`` or the main model.
An empty base URL disables transcription: the message is still stored, with a
marker saying transcription is unavailable, so the bot can acknowledge it
instead of silently ignoring it.

Transcript text is logged like any other message content: the success line
records kind, duration, size and model, then the words. Errors never name the
endpoint or key (the URL itself can appear in the HTTP client's request lines,
as it does for the main LLM).
"""

import asyncio
import logging
import re
import subprocess
import tempfile
from itertools import zip_longest
from pathlib import Path

import httpx2
import openai

from .errors import StoreStopped
from .gifs import find_ffmpeg
from .logging_utils import unexpected_error_reason

logger = logging.getLogger(__name__)

VOICE_MIME_TYPE = "audio/ogg"
VOICE_FILENAME = "voice.ogg"
AUDIO_FALLBACK_FILENAME = "audio.ogg"
AUDIO_FALLBACK_MIME_TYPE = "audio/ogg"
#: Fallback re-encode target, when the endpoint rejects the original container.
WAV_MIME_TYPE = "audio/wav"
WAV_FILENAME = "audio.wav"
#: One bounded retry after a network error, 429 or a 5xx; never after a 4xx.
RETRY_DELAY_SECONDS = 1.0
#: A 429 ``Retry-After`` is honored up to this many seconds; longer waits fail.
RETRY_AFTER_MAX_SECONDS = 30.0
#: A very long transcript is truncated; the marker is a summary, not a book.
TRANSCRIPT_MAX_CHARS = 8000
#: Statuses that mean "the endpoint could not process this container"; ffmpeg
#: may help. A plain 400 can also mean a bad parameter or auth, so it is final.
FORMAT_REJECTION_STATUSES = {415, 422}
#: Multipart part headers cannot carry CRLF; a sender-defined MIME type must look like one.
MIME_TYPE_PATTERN = re.compile(r"^[\w.+-]+/[\w.+-]+$")

#: The SDK insists on a credential even when the endpoint needs none; this
#: placeholder never leaves the process, because the header is omitted per
#: request when no key is configured.
NO_AUTH_KEY = "not-needed"

# Test hook: an ``httpx2.MockTransport`` (or any async transport) used instead
# of a real connection.
_transport = None


class TranscriptionError(RuntimeError):
    """A failed transcription request; the message never names endpoint or key."""

    def __init__(
        self,
        detail: str,
        *,
        retryable: bool = False,
        status: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(detail)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after


def _identifiable(media) -> bool:
    """A real Telegram media object, not an arbitrary attribute on a mock."""
    return any(isinstance(getattr(media, attribute, None), str) for attribute in ("file_id", "file_unique_id"))


def message_voice(message):
    """The voice note or audio file attached to a message, and its kind."""
    voice = getattr(message, "voice", None)
    if voice is not None and _identifiable(voice):
        return voice, "voice"
    audio = getattr(message, "audio", None)
    if audio is not None and _identifiable(audio):
        return audio, "audio"
    return None, None


def _safe_filename(name: str) -> str:
    """A file name safe to quote in a transcript marker.

    Telegram audio file names are chosen by the sender. Line breaks, control
    characters and brackets would let one message forge extra marker lines or
    a fake ``[voice ...]`` marker, so they are flattened; the name is also
    capped, since it is metadata, not content.
    """
    cleaned = "".join(" " if (ord(char) < 32 or char in "[]") else char for char in name)
    return " ".join(cleaned.split())[:120]


def audio_record(message) -> dict | None:
    """Metadata-only record, enough to render a marker without downloading."""
    media, kind = message_voice(message)
    if media is None:
        return None
    record = {"type": kind}
    identifier = getattr(media, "file_unique_id", None) or getattr(media, "file_id", None)
    if isinstance(identifier, str) and identifier:
        record["id"] = identifier
    # Kept with the record like photos' and GIFs' ids; nothing re-fetches it
    # yet (a reply to a compacted voice note relies on the summary instead).
    file_id = getattr(media, "file_id", None)
    if isinstance(file_id, str) and file_id:
        record["file_id"] = file_id
    duration = getattr(media, "duration", None)
    if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
        record["duration"] = round(float(duration), 1)
    mime = getattr(media, "mime_type", None)
    if isinstance(mime, str) and mime:
        record["mime_type"] = mime
    name = getattr(media, "file_name", None)
    if isinstance(name, str) and name.strip():
        record["file_name"] = _safe_filename(name)
    return record


def message_audio_records(message) -> list[dict]:
    """The audio records attached to a stored message, if any."""
    records = getattr(message, "additional_kwargs", {}).get("audio") or []
    return [record for record in records if isinstance(record, dict)] if isinstance(records, list) else []


def duration_text(seconds) -> str:
    """``4s``, ``3:12`` or ``1:02:03``; ``unknown length`` when not known."""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds <= 0:
        return "unknown length"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def audio_marker(record: dict) -> str:
    """One provenance line for a voice note or audio file."""
    kind = record.get("type") if record.get("type") in {"voice", "audio"} else "voice"
    if kind == "audio" and record.get("file_name"):
        label = f"audio: {record['file_name']}, {duration_text(record.get('duration'))}"
    else:
        label = f"{kind}, {duration_text(record.get('duration'))}"
    transcript = record.get("transcript")
    if record.get("status") == "transcribed" and isinstance(transcript, str) and transcript:
        # The caption is already the message's own text; repeating it in the
        # marker would put it in the prompt twice.
        return f"[{label}, transcribed by {record.get('transcribed_by') or 'a transcription model'}: {transcript}]"
    return f"[{label}: transcription unavailable ({record.get('error') or 'unknown error'})]"


def audio_markers(records) -> list[str]:
    """One marker line per voice note or audio file."""
    return [audio_marker(record) for record in records or []]


def transcription_url(base_url: str) -> str:
    """``{base}/audio/transcriptions``, tolerating a missing or trailing ``/v1``.

    Only the OpenAI layout (base URL ending in ``/v1``, or a bare host that
    gets ``/v1`` appended) is supported; other path layouts are not mangled.
    """
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return ""
    if not base.lower().endswith("/v1"):
        base = f"{base}/v1"
    return f"{base}/audio/transcriptions"


def transcription_enabled(settings) -> bool:
    """Whether a transcription endpoint is configured at all.

    The main LLM endpoint is never used as a fallback: an empty base URL
    simply disables transcription.
    """
    return bool((getattr(settings, "transcription_base_url", "") or "").strip())


def _transcription_failure(error: Exception) -> TranscriptionError | None:
    """Map an SDK error to our bounded-retry failure, without its details.

    The exception carries the endpoint and sometimes the request body; only the
    status and its retryability are kept.
    """
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        retry_after = _retry_after_seconds(error.response) if status == 429 else None
        return TranscriptionError(
            f"HTTP {status}",
            retryable=status == 429 or status >= 500,
            status=status,
            retry_after=retry_after,
        )
    if isinstance(error, openai.APITimeoutError):
        return TranscriptionError("timed out", retryable=True)
    if isinstance(error, openai.APIConnectionError):
        return TranscriptionError("network error", retryable=True)
    return None


def _retry_after_seconds(response) -> float | None:
    """A numeric ``Retry-After``; the date form is ignored (default delay applies)."""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


async def _request_transcription(client, data, *, filename: str, mime_type: str, model: str, key: str) -> str:
    """One POST to ``/audio/transcriptions``; reads the ``text`` field."""
    # The SDK refuses to build a request without a credential. With no key
    # configured the header is omitted explicitly, so an unauthenticated
    # endpoint sees exactly what it saw before: no Authorization header.
    extra_headers = None if key else {"Authorization": openai.Omit()}
    response = await client.audio.transcriptions.create(
        file=(filename, data, mime_type),
        model=model,
        extra_headers=extra_headers,
    )
    if isinstance(response, str):
        # A 200 whose body is not the JSON document the endpoint promises.
        raise TranscriptionError("invalid response")
    text = getattr(response, "text", None)
    if not isinstance(text, str):
        raise TranscriptionError("response without text")
    return text


def transcription_key(settings) -> str:
    """The configured key, or ``""`` when none is set.

    ``getattr`` keeps the module usable with test doubles that stand in for
    settings; an empty ``SecretStr`` is falsy in pydantic, so the value is
    unwrapped without an ``or`` fallback that would return a plain string.
    """
    secret = getattr(settings, "transcription_api_key", "")
    raw = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret or "")
    return raw.strip()


def _retry_delay(error: TranscriptionError) -> float:
    """The wait before the one retry: the server's ``Retry-After`` if given."""
    if error.retry_after is None:
        return RETRY_DELAY_SECONDS
    return min(max(error.retry_after, 0.0), RETRY_AFTER_MAX_SECONDS)


async def transcribe_bytes(data: bytes, *, filename: str, mime_type: str, settings) -> str:
    """Send ``data`` to the configured endpoint; one bounded retry.

    Retried on network errors, 429 and 5xx only; a 4xx answer (an auth
    failure, a rejected format) is final. Error details are redacted: they
    name neither the endpoint nor the key.
    """
    url = transcription_url(settings.transcription_base_url)
    base = url[: -len("/audio/transcriptions")]
    model = (getattr(settings, "transcription_model", "") or "").strip()
    key = transcription_key(settings)
    timeout = float(settings.transcription_timeout)
    # The SDK's own retries, redirects and timeouts are all replaced by ours:
    # max_retries=0, a client that does not follow a 3xx, and transcription_timeout.
    async with httpx2.AsyncClient(timeout=timeout, transport=_transport, follow_redirects=False) as http_client:
        client = openai.AsyncOpenAI(
            base_url=base,
            api_key=key or NO_AUTH_KEY,
            max_retries=0,
            http_client=http_client,
        )
        for attempt in range(2):
            try:
                return await _request_transcription(
                    client, data, filename=filename, mime_type=mime_type, model=model, key=key
                )
            except TranscriptionError as error:
                if not error.retryable or attempt == 1:
                    raise
                failure = error
            except openai.OpenAIError as error:
                failure = _transcription_failure(error)
                if failure is None:
                    raise
                if not failure.retryable or attempt == 1:
                    raise failure from None
            # One bounded retry, then the failure is recorded on the message.
            await asyncio.sleep(_retry_delay(failure))
        raise failure


def convert_to_wav(data: bytes, *, timeout: float, ffmpeg: str) -> bytes:
    """Re-encode audio as mono 16 kHz WAV, for servers that reject OGG."""
    with tempfile.TemporaryDirectory(prefix="sector-ai-audio-") as directory:
        source = Path(directory) / "source"
        source.write_bytes(data)
        target = Path(directory) / WAV_FILENAME
        command = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(target),
        ]
        completed = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        if not target.is_file():
            detail = (completed.stderr or b"").decode("utf-8", "replace").strip()
            raise TranscriptionError(detail[:200] or "ffmpeg produced no audio")
        return target.read_bytes()


def _upload_name(record: dict) -> tuple[str, str]:
    """Filename and MIME for the upload: the original bytes, correctly labelled.

    The MIME type is sender-defined; a value that does not look like a plain
    type/subtype is dropped in favor of the default, so it cannot inject part
    headers into the multipart request.
    """
    mime = record.get("mime_type")
    # fullmatch: ``$`` alone would accept a trailing newline.
    safe_mime = mime if isinstance(mime, str) and MIME_TYPE_PATTERN.fullmatch(mime) else None
    if record.get("type") == "voice":
        return VOICE_FILENAME, safe_mime or VOICE_MIME_TYPE
    return (
        record.get("file_name") or AUDIO_FALLBACK_FILENAME,
        safe_mime or AUDIO_FALLBACK_MIME_TYPE,
    )


def audio_source(message) -> dict | None:
    """What ``load_audios`` takes from a message's audio: JSON-safe, kept in its record as ``source``.

    The file and its kind, the name and MIME type it is uploaded under
    (``_upload_name``, so an absent MIME type is the default it falls back
    to), and what the limits judge. The name counts as the multipart encoder
    sends it (``"`` as ``%22``): two names sent alike are one upload.
    """
    record = audio_record(message)
    if record is None:
        return None
    media, _ = message_voice(message)
    size = getattr(media, "file_size", None)
    name, mime = _upload_name(record)
    encoded = name.replace("\\", "\\\\").replace('"', "%22")
    return {
        "type": record["type"],
        "id": record.get("id"),
        "upload": [encoded, mime],
        "duration": record.get("duration"),
        "size": size if type(size) is int else None,
    }


def audio_inputs(source: dict, settings, measured: int | None = None) -> dict:
    """An ``audio_source`` as it takes effect: two with the same inputs are transcribed alike.

    Each limit counts by its outcome. The size is ``measured``, the one an
    earlier load downloaded (the same bytes, whatever a version declares),
    else the declared one.
    """
    limit_duration = float(getattr(settings, "transcription_max_duration", 0) or 0)
    limit_bytes = int(getattr(settings, "transcription_max_bytes", 0) or 0)
    size = source["size"] if measured is None else measured
    return {
        **{key: source[key] for key in ("type", "id", "upload")},
        "too_long": bool(limit_duration) and (source["duration"] or 0) > limit_duration,
        "too_large": bool(limit_bytes) and (size or 0) > limit_bytes,
    }


async def _download(media) -> bytes | None:
    try:
        file = await media.get_file(read_timeout=30, connect_timeout=30)
        return bytes(await file.download_as_bytearray())
    except StoreStopped:
        raise  # A stopped store stops the turn, as anywhere; not a failed download.
    except Exception as error:
        logger.warning("Could not download an audio file: %s", error)
        return None


async def load_audios(messages, settings, *, measured=()) -> list[dict]:
    """Download and transcribe every voice/audio message, recording failures in place.

    A message is never dropped: a disabled configuration, a cap or a failed
    request all leave a record whose marker says transcription is unavailable.
    ``measured``: per message, the size an earlier load of the same file
    downloaded, if one did; it decides the size limit. A record keeps what it
    was loaded from (``source``) and the size downloaded (``measured_size``)
    for ``media.load_items``; no marker shows either.
    """
    records = []
    for message, known in zip_longest(messages or [], measured):
        record = audio_record(message)
        if record is None:
            continue
        record["source"] = audio_source(message)
        if known is not None:
            record["measured_size"] = known
        records.append(record)
        try:
            await _transcribe_record(record, message, settings)
        except StoreStopped:
            raise
        except Exception as error:
            # Only this file failed: the others keep their transcripts.
            record.update(status="failed", error=unexpected_error_reason(error))
        if record.get("status") == "transcribed":
            logger.info(
                "Transcribed %s (%s, %s) via %s: %s",
                record.get("type"),
                duration_text(record.get("duration")),
                _size_text(record.get("measured_size")),
                record.get("transcribed_by"),
                record.get("transcript"),
            )
        elif record.get("status"):
            logger.info(
                "%s not transcribed (%s, %s): %s",
                record.get("type").capitalize(),
                duration_text(record.get("duration")),
                _size_text(record.get("measured_size")),
                record.get("error"),
            )
    return records


def _size_text(size) -> str:
    if not isinstance(size, int) or size <= 0:
        return "unknown size"
    return f"{max(1, size // 1024)} KB"


def _overall_timeout(settings) -> float:
    """The bound for the whole download+transcribe sequence of one message.

    Two request attempts plus a possible conversion. The bound keeps a slow or
    hanging endpoint from holding the conversation lock indefinitely.
    """
    return float(settings.transcription_timeout) * 2 + 10.0


async def _transcribe_record(record: dict, message, settings) -> None:
    """Fill ``record`` in place: transcript plus model, or a failure reason.

    This never raises: like the photo and GIF loaders, any unexpected failure
    is recorded on the message, so the turn still stores it. The whole request
    sequence is bounded by an overall timeout, because it runs while the
    conversation lock is held.
    """
    media, _ = message_voice(message)
    if not transcription_enabled(settings):
        record.update(status="unavailable", error="transcription is not configured")
        return
    model = (getattr(settings, "transcription_model", "") or "").strip()
    if not model:
        record.update(status="failed", error="no transcription model configured")
        return
    limit_duration = float(getattr(settings, "transcription_max_duration", 0) or 0)
    duration = record.get("duration") or 0
    if limit_duration and duration > limit_duration:
        record.update(status="failed", error=f"longer than {duration_text(limit_duration)}")
        return
    limit_bytes = int(getattr(settings, "transcription_max_bytes", 0) or 0)
    measured = record.get("measured_size")
    if measured is not None and limit_bytes and measured > limit_bytes:
        record.update(status="failed", error="too large")
        return
    declared = getattr(media, "file_size", None)
    if measured is None and type(declared) is int and limit_bytes and declared > limit_bytes:
        record.update(status="failed", error=f"larger than {max(1, limit_bytes // (1024 * 1024))} MB")
        return
    if media is None:
        record.update(status="failed", error="media missing")
        return
    # The bound covers the download too: a slow-trickling Telegram fetch runs
    # while the conversation lock is held, so the per-read timeout alone is
    # not enough (a read timeout only fires when the stream stalls).
    try:
        async with asyncio.timeout(_overall_timeout(settings)):
            data = await _download(media)
            if data is None:
                record.update(status="failed", error="download failed")
                return
            # Downloaded, so measured: its size for every version since (``audio_inputs``).
            record["measured_size"] = len(data)
            if not data:
                record.update(status="failed", error="empty download")
                return
            if limit_bytes and len(data) > limit_bytes:
                record.update(status="failed", error="too large")
                return
            text = await _transcribe_with_fallback(record, data, settings, limit_bytes)
    except TranscriptionError as error:
        record.update(status="failed", error=str(error))
        return
    except TimeoutError:
        record.update(status="failed", error="timed out")
        return
    except StoreStopped:
        raise
    except Exception as error:
        # A malformed URL or any other unexpected failure must not drop the
        # message; the detail could name the endpoint, so only the kind is kept.
        logger.warning("Transcription request failed unexpectedly: %s", type(error).__name__)
        record.update(status="failed", error="request failed")
        return
    if not text.strip():
        record.update(status="failed", error="empty transcript")
        return
    if len(text) > TRANSCRIPT_MAX_CHARS:
        text = text[:TRANSCRIPT_MAX_CHARS].rstrip() + "…"
    record.update(transcript=text, transcribed_by=model, status="transcribed")


async def _transcribe_with_fallback(record, data, settings, limit_bytes) -> str:
    """One request; a 415/422 may trigger the single ffmpeg re-encode attempt."""
    filename, mime_type = _upload_name(record)
    try:
        return await transcribe_bytes(data, filename=filename, mime_type=mime_type, settings=settings)
    except TranscriptionError as error:
        text = await _retry_converted(record.get("mime_type"), data, error, settings, limit_bytes)
        if text is None:
            raise
        return text


async def _retry_converted(original_mime, data, error, settings, limit_bytes):
    """Re-encode with ffmpeg once, when the endpoint rejected the container."""
    if error.status not in FORMAT_REJECTION_STATUSES or original_mime == WAV_MIME_TYPE:
        return None
    ffmpeg = find_ffmpeg(settings)
    if ffmpeg is None:
        return None
    try:
        wav = await asyncio.to_thread(
            convert_to_wav, data, timeout=float(settings.transcription_timeout), ffmpeg=ffmpeg
        )
    except Exception as conversion_error:
        # Redacted detail only: ffmpeg's stderr can name paths, never chat text.
        logger.warning("Audio conversion fallback failed: %s", conversion_error)
        return None
    if limit_bytes and len(wav) > limit_bytes:
        return None
    try:
        return await transcribe_bytes(wav, filename=WAV_FILENAME, mime_type=WAV_MIME_TYPE, settings=settings)
    except Exception as retry_error:
        logger.warning("Converted audio transcription failed: %s", type(retry_error).__name__)
        return None


async def handle_audio(update, context) -> None:
    """Route a voice note or audio file into the agent with its transcript.

    ``run_agent`` binds the update and registers the debounce turn
    synchronously, before any download or transcription await — the same
    pattern as GIFs — so a text sent right after a voice note cannot overtake
    it in history, and the turn is registered in the right forum topic.
    """
    from .agent import run_agent
    from .images import album_group, handle_album_item

    if album_group(update.effective_message):
        # Audio files sent together are one message with every caption (rule 6).
        await handle_album_item(update, context)
        return
    await run_agent(update, context, audios=[update.effective_message], debounce=True)
