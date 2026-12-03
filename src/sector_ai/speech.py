"""Outbound speech: speak text as a Telegram voice note.

The bot sends text to a separate, OpenAI-compatible text-to-speech endpoint and
delivers the returned audio to the chat. The endpoint is configured with
``SECTOR_AI_SPEECH_*`` and is independent of the main chat LLM and of
transcription: it is never derived from ``SECTOR_AI_OPENAI_*``,
``SECTOR_AI_TRANSCRIPTION_*`` or either model. An empty base URL disables
speech, so the ``send_voice`` tool is not exposed and ``/speak`` explains how
to configure it.

The bot POSTs JSON to ``{base_url}/audio/speech`` (a missing ``/v1`` is added)
with ``model``, ``input``, ``voice`` and ``response_format``. ``instructions``
is sent only when configured, because other compatible servers may reject an
unknown field. The API key is optional: with no key configured, no
``Authorization`` header is sent at all, so an unauthenticated local server
works.

Opus (Telegram's native voice-note format) and MP3 are sent directly. Other
formats are converted to OGG/Opus with ffmpeg when it is available; if it is
not, or conversion fails, the raw bytes are delivered as an audio file rather
than losing the reply. Errors and logs never name the endpoint or the key. Success-path request logs
from the HTTP client can still include the URL, as they do for transcription.
"""

import asyncio
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

import httpx2
from telegram import Update

from .history import record_content_command
from .settings import SPEECH_FORMATS
from .typing_indicator import typing

logger = logging.getLogger(__name__)

#: One bounded retry after a network error, 429 or a 5xx; never after a 4xx.
RETRY_DELAY_SECONDS = 1.0
#: A 429 ``Retry-After`` is honored up to this many seconds; longer waits fail.
RETRY_AFTER_MAX_SECONDS = 30.0
#: A speech response larger than this is refused (Telegram's own upload cap is
#: higher; a runaway response is not worth buffering).
SPEECH_MAX_RESPONSE_BYTES = 20 * 1024 * 1024
#: Response formats Telegram can take as a voice note without conversion.
VOICE_COMPATIBLE_FORMATS = frozenset({"opus", "mp3", "m4a"})
SPEECH_MIME_TYPES = {
    "opus": "audio/ogg",
    "mp3": "audio/mpeg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "m4a": "audio/mp4",
    "webm": "audio/webm",
}
SPEECH_EXTENSIONS = {
    "opus": "ogg",
    "mp3": "mp3",
    "aac": "aac",
    "flac": "flac",
    "wav": "wav",
    "pcm": "pcm",
    "m4a": "m4a",
    "webm": "webm",
}
#: Content types that identify the response's real format even when the
#: endpoint ignored ``response_format``. Unknown ``audio/*`` keeps the request.
CONTENT_TYPE_FORMATS = {
    "audio/ogg": "opus",
    "audio/opus": "opus",
    "application/ogg": "opus",
    "application/x-ogg": "opus",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mpeg3": "mp3",
    "audio/x-mpeg-3": "mp3",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/pcm": "pcm",
    "audio/l16": "pcm",
    "audio/webm": "webm",
    "video/webm": "webm",
}
#: A missing or generic content type is accepted; an explicit non-audio type
#: (an HTML error page, JSON error object) is not.
GENERIC_CONTENT_TYPES = frozenset({"", "application/octet-stream", "binary/octet-stream"})

# Test hook: an ``httpx2.MockTransport`` (or any async transport) used instead
# of a real connection.
_transport = None


class SpeechError(RuntimeError):
    """A failed speech request; the message never names endpoint or key."""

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


class SpeechAudio(NamedTuple):
    """The synthesized bytes plus the format and MIME type they arrived as."""

    data: bytes
    format: str
    mime_type: str


def speech_url(base_url: str) -> str:
    """``{base}/audio/speech``, tolerating a missing or trailing ``/v1``.

    Only the OpenAI layout (base URL ending in ``/v1``, or a bare host that
    gets ``/v1`` appended) is supported; other path layouts are not mangled.
    """
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return ""
    if not base.lower().endswith("/v1"):
        base = f"{base}/v1"
    return f"{base}/audio/speech"


def speech_enabled(settings) -> bool:
    """Whether a speech endpoint is configured at all.

    The main LLM and transcription endpoints are never used as a fallback: an
    empty base URL simply disables speech.
    """
    return bool((getattr(settings, "speech_base_url", "") or "").strip())


def speech_key(settings) -> str:
    """The configured key, or ``""`` when none is set."""
    secret = getattr(settings, "speech_api_key", "")
    raw = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret or "")
    return raw.strip()


def speech_format(settings) -> str:
    """The validated response format, with a conservative fallback for doubles."""
    audio_format = (getattr(settings, "speech_format", "") or "").strip().lower()
    return audio_format if audio_format in SPEECH_FORMATS else "opus"


def speech_filename(audio_format: str) -> str:
    """A Telegram-safe filename whose extension matches the audio format."""
    return f"voice.{SPEECH_EXTENSIONS.get(audio_format, 'audio')}"


def _retry_after_seconds(response) -> float | None:
    """A numeric ``Retry-After``; the date form is ignored (default delay applies)."""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _retry_delay(error: SpeechError) -> float:
    """The wait before the one retry: the server's ``Retry-After`` if given."""
    if error.retry_after is None:
        return RETRY_DELAY_SECONDS
    return min(max(error.retry_after, 0.0), RETRY_AFTER_MAX_SECONDS)


def _payload(text: str, settings) -> dict:
    """The JSON body; optional fields are omitted rather than sent empty."""
    payload = {
        "model": (getattr(settings, "speech_model", "") or "").strip(),
        "input": text,
        "voice": (getattr(settings, "speech_voice", "") or "alloy").strip() or "alloy",
        "response_format": speech_format(settings),
    }
    instructions = (getattr(settings, "speech_instructions", "") or "").strip()
    if instructions:
        payload["instructions"] = instructions
    return payload


def _is_audio_content_type(content_type: str) -> bool:
    return content_type in GENERIC_CONTENT_TYPES or content_type.startswith("audio/")


def _response_format(content_type: str, configured: str) -> str:
    return CONTENT_TYPE_FORMATS.get(content_type, configured)


def _sniff_audio(data: bytes, configured: str | None = None) -> str | None:
    """Identify a container from its first bytes, independent of Content-Type."""
    if data[:4] == b"OggS":
        return "opus"
    # MPEG frame sync, but the layer bits must be non-zero: AAC ADTS shares
    # 0xFF 0xF1/0xF9, whose layer bits are zero. Raw PCM (configured as pcm)
    # is never guessed from a coincidental frame sync.
    if configured != "pcm" and (
        data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0 and data[1] & 0x06)
    ):
        return "mp3"
    if configured != "pcm" and len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xF6) == 0xF0:
        # AAC ADTS: 12-bit sync, zero layer bits and a valid profile.
        return "aac"
    if data[4:8] == b"ftyp":
        return "m4a"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:4] == b"\x1aE\xdf\xa3":
        return "webm"
    return None


def pcm_to_wav(data: bytes, *, rate: int = 24000) -> bytes:
    """Wrap headerless 16-bit mono PCM in a playable WAV container."""
    import wave
    from io import BytesIO

    output = BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(data)
    return output.getvalue()


async def _read_response_audio(response, configured_format: str) -> SpeechAudio:
    """Validate the status body shape and return the bytes with their format."""
    content_type = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if not _is_audio_content_type(content_type):
        raise SpeechError("response is not audio")
    declared = response.headers.get("content-length")
    if declared:
        try:
            if int(declared) > SPEECH_MAX_RESPONSE_BYTES:
                raise SpeechError("response too large")
        except ValueError:
            pass
    chunks = []
    size = 0
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > SPEECH_MAX_RESPONSE_BYTES:
            raise SpeechError("response too large")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise SpeechError("empty response")
    sniffed = _sniff_audio(data, configured_format)
    if sniffed:
        audio_format = sniffed
    elif content_type in GENERIC_CONTENT_TYPES:
        if configured_format != "pcm":
            # A generic type and no recognizable container cannot be trusted;
            # sending the bytes as the configured format risks an unplayable
            # voice note.
            raise SpeechError("response is not audio")
        audio_format = "pcm"
    else:
        audio_format = _response_format(content_type, configured_format)
    return SpeechAudio(data, audio_format, SPEECH_MIME_TYPES.get(audio_format, "audio/ogg"))


def _status_failure(response) -> SpeechError:
    """Map an HTTP status to a retryable failure without keeping its body."""
    status = response.status_code
    retry_after = _retry_after_seconds(response) if status == 429 else None
    return SpeechError(
        f"HTTP {status}",
        retryable=status == 429 or status >= 500,
        status=status,
        retry_after=retry_after,
    )


async def _request_speech(url: str, payload: dict, headers: dict, timeout: float) -> SpeechAudio:
    """One POST with at most one bounded retry for transient failures."""
    configured_format = payload["response_format"]
    async with httpx2.AsyncClient(timeout=timeout, transport=_transport, follow_redirects=False) as client:
        failure = None
        for attempt in range(2):
            try:
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code >= 300:
                        # A 4xx is final; 429/5xx are retried once below. A
                        # redirect is not followed, because the endpoint was
                        # configured explicitly.
                        failure = _status_failure(response)
                    else:
                        return await _read_response_audio(response, configured_format)
            except httpx2.TimeoutException:
                failure = SpeechError("timed out", retryable=True)
            except httpx2.RequestError:
                # The exception text can contain the URL, so only the kind is
                # kept.
                failure = SpeechError("network error", retryable=True)
            if not failure.retryable or attempt == 1:
                raise failure
            await asyncio.sleep(_retry_delay(failure))


async def synthesize(text: str, settings) -> SpeechAudio:
    """Send ``text`` to the configured endpoint, bounded by ``speech_timeout``.

    Retried once on a network error, 429 and 5xx only; any other 4xx (an auth
    failure, a rejected model or voice) is final. Error details are redacted:
    they name neither the endpoint nor the key.
    """
    url = speech_url(getattr(settings, "speech_base_url", ""))
    if not url:
        raise SpeechError("speech is not configured")
    model = (getattr(settings, "speech_model", "") or "").strip()
    if not model:
        raise SpeechError("no speech model configured")
    key = speech_key(settings)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    timeout = float(getattr(settings, "speech_timeout", 60.0) or 60.0)
    payload = _payload(text, settings)
    # The spoken text is the only reliable way to diagnose pacing; keep the
    # excerpt bounded and show whitespace/punctuation exactly as the endpoint
    # receives it.
    logger.info("Speech input (%d chars): %r", len(text), text[:500])
    try:
        async with asyncio.timeout(timeout):
            return await _request_speech(url, payload, headers, timeout)
    except TimeoutError:
        raise SpeechError("timed out") from None
    except SpeechError:
        raise
    except Exception as error:
        # A malformed URL or any other unexpected failure must not leak its
        # detail, which can name the endpoint.
        logger.warning("Speech request failed unexpectedly: %s", type(error).__name__)
        raise SpeechError("request failed") from None


def convert_to_voice(data: bytes, source_format: str, ffmpeg: str, *, timeout: float = 60.0) -> bytes:
    """Convert arbitrary synthesized audio to mono OGG/Opus for ``sendVoice``."""
    extension = SPEECH_EXTENSIONS.get(source_format, "audio")
    with tempfile.TemporaryDirectory(prefix="sector-ai-speech-") as directory:
        source = Path(directory) / f"source.{extension}"
        source.write_bytes(data)
        target = Path(directory) / "voice.ogg"
        # OpenAI's raw PCM response is 24 kHz, 16-bit, mono and carries no
        # container header, so ffmpeg needs the format stated explicitly.
        source_args = ["-f", "s16le", "-ar", "24000", "-ac", "1"] if source_format == "pcm" else []
        command = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            *source_args,
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
            "-f",
            "ogg",
            str(target),
        ]
        completed = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        if not target.is_file() or target.stat().st_size == 0:
            detail = (completed.stderr or b"").decode("utf-8", "replace").strip()
            raise SpeechError(detail[:200] or "ffmpeg produced no audio")
        return target.read_bytes()


@record_content_command
async def speak_cmd(update: Update, context) -> None:
    """``/speak <text>``: synthesize and deliver a voice note without a model."""
    settings = context.settings
    if not speech_enabled(settings):
        await update.effective_message.reply_text(
            "Voice replies are not configured. Set SECTOR_AI_SPEECH_BASE_URL and "
            "SECTOR_AI_SPEECH_MODEL to enable /speak."
        )
        return
    parts = (update.effective_message.text or "").split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await update.effective_message.reply_text("Usage: /speak <text> — speak the text as a Telegram voice note.")
        return
    text = parts[1].strip()
    if len(text) > settings.speech_max_chars:
        await update.effective_message.reply_text(
            f"That text is longer than {settings.speech_max_chars:,} characters; shorten it and try again."
        )
        return
    try:
        async with typing(update.effective_message):
            audio = await synthesize(text, settings)
    except SpeechError as error:
        await update.effective_message.reply_text(f"Speech synthesis failed ({error}).")
        return
    # Imported here to keep speech.py independent of the delivery module at
    # import time; capabilities imports synthesize and the format helpers.
    from .capabilities import deliver_voice

    result = await deliver_voice(
        audio,
        text,
        update,
        context,
        history_text=f"[voice note: {text}]",
    )
    if result.get("status") != "delivered":
        await update.effective_message.reply_text(result.get("error") or "The voice note could not be delivered.")
