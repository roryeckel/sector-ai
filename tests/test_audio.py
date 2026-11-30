"""Inbound voice/audio transcription against a separate OpenAI-compatible endpoint.

The transcription endpoint is configured independently of the main chat LLM;
no test ever dials a real server (``httpx.MockTransport`` answers instead, and
conftest refuses every real connection).
"""

import asyncio
import logging
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import HumanMessage

from sector_ai import audio as audio_module
from sector_ai.agent import run_agent
from sector_ai.audio import (
    audio_marker,
    audio_record,
    duration_text,
    handle_audio,
    load_audios,
    transcription_url,
)
from sector_ai.chat_metadata import render_metadata

ENABLED = {
    "transcription_base_url": "https://transcribe.example/v1",
    "transcription_api_key": "secret-key",
    "transcription_model": "whisper-1",
}


@pytest.fixture
def audio_context(make_context, make_settings, fake_model):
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


@pytest.fixture
def no_engage(monkeypatch):
    """Store every message without running the engagement model."""
    monkeypatch.setattr("sector_ai.agent.should_respond", AsyncMock(return_value=False))


@pytest.fixture
def engaged(monkeypatch):
    """The engagement decision answers, so the turn replies without a model call."""
    monkeypatch.setattr("sector_ai.agent.should_respond", AsyncMock(return_value=True))


def last_user_prompt(model):
    return [message for message in model.received[-1] if isinstance(message, HumanMessage)][-1]


def prompt_text(message):
    return message.content if isinstance(message.content, str) else message.content[0]["text"]


def canned(responses, requests_log):
    """A MockTransport popping canned responses; records every request."""

    def handler(request):
        request.read()
        requests_log.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    return httpx.MockTransport(handler)


def use_transport(monkeypatch, transport):
    monkeypatch.setattr(audio_module, "_transport", transport)


def json_response(text):
    return httpx.Response(200, json={"text": text})


async def wait_for_turns(context, count):
    """Wait until ``count`` turns are registered, without sleeping on purpose."""
    async with asyncio.timeout(5):
        while len(context.conversation_data.get("turns", [])) < count:
            await asyncio.sleep(0.01)


# --- Pure helpers ----------------------------------------------------------


def test_transcription_url_accepts_base_urls_with_or_without_v1():
    assert transcription_url("https://api.example.com/v1") == "https://api.example.com/v1/audio/transcriptions"
    assert transcription_url("https://api.example.com") == "https://api.example.com/v1/audio/transcriptions"
    assert transcription_url("https://api.example.com/v1/") == "https://api.example.com/v1/audio/transcriptions"
    assert transcription_url("https://api.example.com ") == "https://api.example.com/v1/audio/transcriptions"
    assert transcription_url("") == ""
    assert transcription_url("   ") == ""


def test_duration_text():
    assert duration_text(4) == "4s"
    assert duration_text(192) == "3:12"
    assert duration_text(3723) == "1:02:03"
    assert duration_text(None) == "unknown length"
    assert duration_text(0) == "unknown length"


def test_voice_record_carries_metadata(make_update, make_voice):
    message = make_update(text=None, voice=make_voice(duration=4.0)).message

    record = audio_record(message)

    assert record["type"] == "voice"
    assert record["id"] == "voice-1"
    assert record["file_id"] == "file-voice-1"
    assert record["duration"] == 4.0


def test_audio_record_carries_the_file_name(make_update, make_voice):
    message = make_update(
        text=None, audio=make_voice(kind="audio", duration=192, mime_type="audio/mpeg", file_name="song.mp3")
    ).message

    record = audio_record(message)

    assert record["type"] == "audio"
    assert record["file_name"] == "song.mp3"
    assert record["mime_type"] == "audio/mpeg"


def test_audio_record_is_none_without_audio(make_update):
    assert audio_record(make_update(text="hello").message) is None


def test_marker_examples():
    transcribed = {
        "type": "voice",
        "duration": 4,
        "status": "transcribed",
        "transcribed_by": "whisper-1",
        "transcript": "Hello there",
    }
    assert audio_marker(transcribed) == "[voice, 4s, transcribed by whisper-1: Hello there]"
    audio = {
        "type": "audio",
        "file_name": "song.mp3",
        "duration": 192,
        "status": "transcribed",
        "transcribed_by": "whisper-1",
        "transcript": "Lyrics",
        "caption": "what song",
    }
    assert audio_marker(audio) == "[audio: song.mp3, 3:12, caption: what song, transcribed by whisper-1: Lyrics]"


def test_marker_reports_why_transcription_is_unavailable():
    assert (
        audio_marker({"type": "voice", "duration": 4, "status": "failed", "error": "HTTP 500"})
        == "[voice, 4s: transcription unavailable (HTTP 500)]"
    )
    assert (
        audio_marker({"type": "voice", "duration": 4, "status": "unavailable"})
        == "[voice, 4s: transcription unavailable (unknown error)]"
    )


# --- Disabled configuration ------------------------------------------------


async def test_disabled_config_stores_a_marker_and_never_uses_the_main_llm(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    context, model = audio_context("unused", openai_base_url="https://llm.example/v1", openai_api_key="llm-key")
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(200, json={"text": "never"})], requests))
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert requests == []
    assert model.call_count == 0
    stored = context.chat_message_history[0]
    assert "[voice, 4s: transcription unavailable (transcription is not configured)]" in prompt_text(
        render_metadata(stored)
    )


# --- Success ---------------------------------------------------------------


async def test_voice_is_transcribed_via_the_separate_endpoint(
    audio_context, make_update, make_voice, engaged, monkeypatch, caplog
):
    context, model = audio_context("Heard you.", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([json_response("Hello there")], requests))
    update = make_update(text=None, voice=make_voice(duration=4))

    with caplog.at_level(logging.DEBUG, logger="sector_ai.audio"):
        await handle_audio(update, context)

    [request] = requests
    assert request.method == "POST"
    assert request.url.path == "/v1/audio/transcriptions"
    assert request.url.host == "transcribe.example"
    assert request.headers["Authorization"] == "Bearer secret-key"
    body = request.content
    assert b'name="model"\r\n\r\nwhisper-1' in body
    assert b'filename="voice.ogg"' in body
    assert b"audio/ogg" in body
    assert b"Hello there" not in body

    stored = context.chat_message_history[0]
    assert "[voice, 4s, transcribed by whisper-1: Hello there]" in prompt_text(render_metadata(stored))
    assert stored.additional_kwargs["audio"][0]["status"] == "transcribed"
    # The bot can still answer the turn.
    assert context.chat_message_history[-1].content == "Heard you."
    # Privacy: the transcript text is never logged, only duration and model.
    assert not any("Hello there" in record.getMessage() for record in caplog.records)
    assert any("whisper-1" in record.getMessage() for record in caplog.records)


async def test_the_transcript_reaches_the_model_prompt(audio_context, make_update, make_voice, monkeypatch):
    context, model = audio_context("A voice answer.", **ENABLED)
    use_transport(monkeypatch, canned([json_response("What is the plan?")], []))
    update = make_update(text=None, voice=make_voice())

    await run_agent(update, context, audios=[update.message], force=True)

    assert "[voice, 4s, transcribed by whisper-1: What is the plan?]" in prompt_text(last_user_prompt(model))


async def test_audio_file_uses_its_name_and_caption(audio_context, make_update, make_voice, engaged, monkeypatch):
    context, model = audio_context("Nice song.", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([json_response("Song lyrics")], requests))
    update = make_update(
        text=None,
        caption="what song",
        audio=make_voice(kind="audio", duration=192, mime_type="audio/mpeg", file_name="song.mp3"),
    )

    await handle_audio(update, context)

    [request] = requests
    assert b'filename="song.mp3"' in request.content
    assert b"audio/mpeg" in request.content
    stored = context.chat_message_history[0]
    rendered = prompt_text(render_metadata(stored))
    assert "[audio: song.mp3, 3:12, caption: what song, transcribed by whisper-1: Song lyrics]" in rendered
    assert "testuser: what song" in rendered
    assert context.chat_message_history[-1].content == "Nice song."


# --- Failure and retries ---------------------------------------------------


async def test_a_failed_request_still_lets_the_turn_proceed(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    context, model = audio_context("unused", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(500), httpx.Response(500)], requests))
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert len(requests) == 2
    stored = context.chat_message_history[0]
    assert "[voice, 4s: transcription unavailable (HTTP 500)]" in prompt_text(render_metadata(stored))
    assert model.call_count == 0  # stored without engagement, not dropped


async def test_client_errors_are_not_retried(audio_context, make_update, make_voice, no_engage, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    context, model = audio_context("unused", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(401)], requests))
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert len(requests) == 1
    assert "[voice, 4s: transcription unavailable (HTTP 401)]" in prompt_text(
        render_metadata(context.chat_message_history[0])
    )


async def test_rate_limit_is_retried_once(audio_context, make_update, make_voice, no_engage, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    context, model = audio_context("unused", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(429), json_response("Recovered")], requests))
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert len(requests) == 2
    assert "[voice, 4s, transcribed by whisper-1: Recovered]" in prompt_text(
        render_metadata(context.chat_message_history[0])
    )


async def test_network_errors_are_retried_once(audio_context, make_update, make_voice, no_engage, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    context, model = audio_context("unused", **ENABLED)
    requests = []
    use_transport(
        monkeypatch,
        canned([httpx.ConnectError("boom"), json_response("Recovered")], requests),
    )
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert len(requests) == 2
    assert "[voice, 4s, transcribed by whisper-1: Recovered]" in prompt_text(
        render_metadata(context.chat_message_history[0])
    )


async def test_persistent_network_failure_records_a_sanitized_marker(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    context, model = audio_context("unused", **ENABLED)
    requests = []
    use_transport(
        monkeypatch,
        canned([httpx.ConnectError("boom"), httpx.ConnectError("boom")], requests),
    )
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert len(requests) == 2
    rendered = prompt_text(render_metadata(context.chat_message_history[0]))
    assert "[voice, 4s: transcription unavailable (network error)]" in rendered
    assert "transcribe.example" not in rendered


# --- Caps ------------------------------------------------------------------


async def test_duration_cap_skips_download_and_request(make_settings, make_update, make_voice):
    settings = make_settings(**ENABLED)
    message = make_update(text=None, voice=make_voice(duration=660.0)).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "longer than 10:00"
    assert "downloads" not in record
    assert record.get("file_id") == "file-voice-1"


async def test_size_cap_skips_download_and_request(make_settings, make_update, make_voice):
    settings = make_settings(**ENABLED)
    message = make_update(text=None, voice=make_voice(file_size=21 * 1024 * 1024)).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "larger than 20 MB"


async def test_an_oversized_download_is_rejected(make_settings, make_update, make_voice):
    settings = make_settings(**ENABLED, transcription_max_bytes=1024)
    message = make_update(text=None, voice=make_voice(file_size=2, data=b"x" * 4096)).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "too large"


async def test_a_failed_download_records_a_marker(make_settings, make_update, make_voice):
    settings = make_settings(**ENABLED)
    message = make_update(text=None, voice=make_voice(fail=True)).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "download failed"


async def test_an_empty_transcript_is_recorded_as_a_failure(make_settings, make_update, make_voice, monkeypatch):
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([json_response("")], requests))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "empty transcript"


# --- Optional ffmpeg conversion fallback -----------------------------------


async def test_a_format_rejection_uses_the_optional_ffmpeg_fallback(
    make_settings, make_update, make_voice, monkeypatch
):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(audio_module, "find_ffmpeg", lambda settings: "ffmpeg")

    def convert(data, *, timeout, ffmpeg):
        assert data == b"ogg-bytes"
        return b"wav-bytes"

    monkeypatch.setattr(audio_module, "convert_to_wav", convert)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(415), json_response("Converted text")], requests))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "transcribed"
    assert record["transcript"] == "Converted text"
    assert len(requests) == 2
    assert b'filename="voice.ogg"' in requests[0].content
    assert b'filename="audio.wav"' in requests[1].content
    assert b"audio/wav" in requests[1].content


async def test_conversion_is_skipped_without_ffmpeg(make_settings, make_update, make_voice, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(audio_module, "find_ffmpeg", lambda settings: None)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(415)], requests))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "HTTP 415"
    assert len(requests) == 1


# --- Order and integration -------------------------------------------------


async def test_a_voice_message_stays_ahead_of_text_sent_after_it(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    context, model = audio_context("unused", **ENABLED)
    started = asyncio.Event()
    release = asyncio.Event()
    requests = []

    async def handler(request):
        request.read()
        requests.append(request)
        started.set()
        await release.wait()
        return json_response("slow transcript")

    use_transport(monkeypatch, httpx.MockTransport(handler))

    voice_update = make_update(text=None, message_id=11, voice=make_voice())
    voice_task = asyncio.create_task(handle_audio(voice_update, context))
    # The transcription is awaited only after the turn is registered; the text
    # sent "while it was transcribing" must not overtake it in history.
    await started.wait()
    text_update = make_update(text="hello", message_id=12)
    text_task = asyncio.create_task(handle_message_later(text_update, context))
    await wait_for_turns(context, 2)
    release.set()
    await asyncio.wait_for(asyncio.gather(voice_task, text_task), 5)

    stored = list(context.chat_message_history)
    assert "[voice, 4s, transcribed by whisper-1: slow transcript]" in prompt_text(render_metadata(stored[0]))
    assert stored[1].content == "testuser: hello"


async def handle_message_later(update, context):
    from sector_ai.__main__ import handle_message

    await handle_message(update, context)


async def test_voice_with_caption_keeps_both_text_and_marker(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    context, model = audio_context("unused", **ENABLED)
    use_transport(monkeypatch, canned([json_response("Transcript text")], []))
    update = make_update(text=None, caption="listen to this", voice=make_voice())

    await handle_audio(update, context)

    stored = context.chat_message_history[0]
    rendered = prompt_text(render_metadata(stored))
    assert "[voice, 4s, caption: listen to this, transcribed by whisper-1: Transcript text]" in rendered
    assert "testuser: listen to this" in rendered
