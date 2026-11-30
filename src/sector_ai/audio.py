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

Transcript text is conversation content, not log material: only kind,
duration, size and status are logged. Errors never name the endpoint or key.
"""

import asyncio
import logging
import subprocess
import tempfile
from pathlib import Path

import httpx

from .gifs import find_ffmpeg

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
#: A very long transcript is truncated; the marker is a summary, not a book.
TRANSCRIPT_MAX_CHARS = 8000
#: Statuses that mean "the endpoint refused this container"; ffmpeg may help.
FORMAT_REJECTION_STATUSES = {400, 415, 422}

# Test hook: an ``httpx.MockTransport`` (or any async transport) used instead
# of a real connection.
_transport = None


class TranscriptionError(RuntimeError):
    """A failed transcription request; the message never names endpoint or key."""

    def __init__(self, detail: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(detail)
        self.retryable = retryable
        self.status = status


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


def audio_record(message) -> dict | None:
    """Metadata-only record, enough to render a marker without downloading."""
    media, kind = message_voice(message)
    if media is None:
        return None
    record = {"type": kind}
    identifier = getattr(media, "file_unique_id", None) or getattr(media, "file_id", None)
    if isinstance(identifier, str) and identifier:
        record["id"] = identifier
    # Kept after storing so a later turn can ask Telegram for the file again.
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
    if isinstance(name, str) and name:
        record["file_name"] = name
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
        parts = []
        caption = record.get("caption")
        if isinstance(caption, str) and caption.strip():
            parts.append(f"caption: {caption.strip()}")
        parts.append(f"transcribed by {record.get('transcribed_by') or 'a transcription model'}")
        return f"[{label}, {', '.join(parts)}: {transcript}]"
    return f"[{label}: transcription unavailable ({record.get('error') or 'unknown error'})]"


def audio_markers(records) -> list[str]:
    """One marker line per voice note or audio file."""
    return [audio_marker(record) for record in records or []]


def transcription_url(base_url: str) -> str:
    """``{base}/audio/transcriptions``, tolerating a missing or trailing ``/v1``."""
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


def _sanitize(error: Exception) -> str:
    """A few words about a failed request, without the endpoint or key."""
    if isinstance(error, httpx.TimeoutException):
        return "timed out"
    if isinstance(error, httpx.NetworkError):
        return "network error"
    return "request failed"


async def _request_transcription(client, url, headers, data, *, filename: str, mime_type: str, model: str) -> str:
    """One POST to ``/audio/transcriptions``; parses ``{"text": "..."}``."""
    response = await client.post(
        url,
        headers=headers,
        data={"model": model},
        files={"file": (filename, data, mime_type)},
    )
    if response.status_code >= 400:
        retryable = response.status_code == 429 or response.status_code >= 500
        raise TranscriptionError(f"HTTP {response.status_code}", retryable=retryable, status=response.status_code)
    try:
        payload = response.json()
    except ValueError:
        raise TranscriptionError("invalid response", status=response.status_code) from None
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str):
        raise TranscriptionError("response without text", status=response.status_code)
    return text


async def transcribe_bytes(data: bytes, *, filename: str, mime_type: str, settings) -> str:
    """Send ``data`` to the configured endpoint; one bounded retry.

    Retried on network errors, 429 and 5xx only; a 4xx answer (an auth
    failure, a rejected format) is final. Error details are redacted: they
    name neither the endpoint nor the key, and transcript text is never
    logged.
    """
    url = transcription_url(settings.transcription_base_url)
    model = (getattr(settings, "transcription_model", "") or "").strip()
    key = (getattr(settings, "transcription_api_key", "") or "").get_secret_value().strip()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    timeout = float(settings.transcription_timeout)
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=_transport) as client:
                return await _request_transcription(
                    client, url, headers, data, filename=filename, mime_type=mime_type, model=model
                )
        except TranscriptionError as error:
            if not error.retryable or attempt == 1:
                raise
            failure = error
        except httpx.HTTPError as error:
            failure = TranscriptionError(_sanitize(error), retryable=True)
            if attempt == 1:
                raise failure from None
        # One bounded retry, then the failure is recorded on the message.
        await asyncio.sleep(RETRY_DELAY_SECONDS)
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
    """Filename and MIME for the upload: the original bytes, correctly labelled."""
    if record.get("type") == "voice":
        return VOICE_FILENAME, record.get("mime_type") or VOICE_MIME_TYPE
    return (
        record.get("file_name") or AUDIO_FALLBACK_FILENAME,
        record.get("mime_type") or AUDIO_FALLBACK_MIME_TYPE,
    )


async def _download(media) -> bytes | None:
    try:
        file = await media.get_file(read_timeout=30, connect_timeout=30)
        return bytes(await file.download_as_bytearray())
    except Exception as error:
        logger.warning("Could not download an audio file: %s", error)
        return None


async def load_audios(messages, settings) -> list[dict]:
    """Download and transcribe every voice/audio message, recording failures in place.

    A message is never dropped: a disabled configuration, a cap or a failed
    request all leave a record whose marker says transcription is unavailable.
    """
    records = []
    for message in messages or []:
        record = audio_record(message)
        if record is None:
            continue
        caption = getattr(message, "caption", None)
        if isinstance(caption, str) and caption.strip():
            record["caption"] = caption.strip()
        records.append(record)
        await _transcribe_record(record, message, settings)
        if record.get("status") == "transcribed":
            logger.info(
                "Transcribed %s (%s, %s) via %s",
                record.get("type"),
                duration_text(record.get("duration")),
                _size_text(record.pop("size_bytes", None)),
                record.get("transcribed_by"),
            )
        elif record.get("status"):
            logger.info(
                "%s not transcribed (%s, %s): %s",
                record.get("type").capitalize(),
                duration_text(record.get("duration")),
                _size_text(record.pop("size_bytes", None)),
                record.get("error"),
            )
    return records


def _size_text(size) -> str:
    if not isinstance(size, int) or size <= 0:
        return "unknown size"
    return f"{max(1, size // 1024)} KB"


async def _transcribe_record(record: dict, message, settings) -> None:
    """Fill ``record`` in place: transcript plus model, or a failure reason."""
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
    declared = getattr(media, "file_size", None)
    if type(declared) is int and limit_bytes and declared > limit_bytes:
        record.update(status="failed", error=f"larger than {max(1, limit_bytes // (1024 * 1024))} MB")
        return
    if media is None:
        record.update(status="failed", error="media missing")
        return
    data = await _download(media)
    if data is None:
        record.update(status="failed", error="download failed")
        return
    if not data or (limit_bytes and len(data) > limit_bytes):
        record.update(status="failed", error="too large")
        return
    record["size_bytes"] = len(data)
    filename, mime_type = _upload_name(record)
    try:
        text = await transcribe_bytes(data, filename=filename, mime_type=mime_type, settings=settings)
    except TranscriptionError as error:
        converted = await _retry_converted(record, error, data, settings, model)
        if converted is None:
            record.update(status="failed", error=str(error))
            return
        filename, mime_type, text = converted
    if not text.strip():
        record.update(status="failed", error="empty transcript")
        return
    if len(text) > TRANSCRIPT_MAX_CHARS:
        text = text[:TRANSCRIPT_MAX_CHARS].rstrip() + "…"
    record.update(transcript=text, transcribed_by=model, status="transcribed")


async def _retry_converted(record, error, data, settings, model):
    """Re-encode with ffmpeg once, when the endpoint rejected the container."""
    if error.status not in FORMAT_REJECTION_STATUSES or record.get("mime_type") == WAV_MIME_TYPE:
        return None
    ffmpeg = find_ffmpeg(settings)
    if ffmpeg is None:
        return None
    try:
        wav = await asyncio.to_thread(
            convert_to_wav, data, timeout=float(settings.transcription_timeout), ffmpeg=ffmpeg
        )
        text = await transcribe_bytes(wav, filename=WAV_FILENAME, mime_type=WAV_MIME_TYPE, settings=settings)
    except Exception as conversion_error:
        # Redacted detail only: ffmpeg's stderr can name paths, never chat text.
        logger.warning("Audio conversion fallback failed: %s", conversion_error)
        return None
    return WAV_FILENAME, WAV_MIME_TYPE, text


async def handle_audio(update, context) -> None:
    """Route a voice note or audio file into the agent with its transcript.

    The debounce turn is registered synchronously, before any download or
    transcription await, so a text sent right after a voice note cannot
    overtake it in history.
    """
    from . import debounce
    from .agent import run_agent

    turn = None
    if context.settings.debounce_max_restarts > 0:
        turn = debounce.register(update, context)
    await run_agent(update, context, audios=[update.effective_message], debounce=True, turn=turn)
