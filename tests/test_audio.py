"""Inbound voice/audio transcription against a separate OpenAI-compatible endpoint.

The transcription endpoint is configured independently of the main chat LLM;
no test ever dials a real server (``httpx.MockTransport`` answers instead, and
conftest refuses every real connection).
"""

import asyncio
import logging
from unittest.mock import AsyncMock

import httpx2 as httpx
import pytest
from langchain_core.messages import HumanMessage

from sector_ai import audio as audio_module
from sector_ai.agent import run_agent
from sector_ai.audio import (
    TranscriptionError,
    _retry_delay,
    audio_marker,
    audio_record,
    duration_text,
    handle_audio,
    load_audios,
    transcription_url,
)
from sector_ai.chat_events import handle_message_edit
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


def test_the_transcription_key_is_registered_for_redaction(make_settings):
    from sector_ai.logging_utils import settings_secrets

    settings = make_settings(**ENABLED)
    assert "secret-key" in settings_secrets(settings)
    # An empty key must not add an empty string to the redactor.
    assert "" not in settings_secrets(make_settings())
    # The key is sent stripped, so a padded value must be redacted in that form.
    padded = make_settings(**{**ENABLED, "transcription_api_key": "  secret-key\n"})
    assert "secret-key" in settings_secrets(padded)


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
    }
    assert audio_marker(audio) == "[audio: song.mp3, 3:12, transcribed by whisper-1: Lyrics]"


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

    with caplog.at_level(logging.DEBUG):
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
    # The transcript is message content: it is logged like any other text.
    assert any("Hello there" in record.getMessage() for record in caplog.records)
    assert any("whisper-1" in record.getMessage() for record in caplog.records)
    # Including the ingestion journal line, which text messages never get.
    assert any(
        "Audio in message" in record.getMessage() and "Hello there" in record.getMessage() for record in caplog.records
    )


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
    # The caption is the message's own text; the marker is not a second copy.
    assert "[audio: song.mp3, 3:12, transcribed by whisper-1: Song lyrics]" in rendered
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
    assert message.voice.downloads == []  # nothing was fetched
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


async def test_a_malformed_json_response_is_recorded_as_a_failure(make_settings, make_update, make_voice, monkeypatch):
    settings = make_settings(**ENABLED)
    use_transport(monkeypatch, canned([httpx.Response(200, content=b"not json{")], []))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "invalid response"


async def test_a_response_without_a_text_field_is_recorded_as_a_failure(
    make_settings, make_update, make_voice, monkeypatch
):
    settings = make_settings(**ENABLED)
    use_transport(monkeypatch, canned([httpx.Response(200, json=["hello"])], []))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "response without text"


async def test_a_missing_transcription_model_is_recorded_as_a_failure(make_settings, make_update, make_voice):
    settings = make_settings(transcription_base_url="https://transcribe.example/v1", transcription_api_key="secret-key")
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "no transcription model configured"
    assert message.voice.downloads == []


async def test_an_audio_message_does_not_set_media_pending(
    make_settings, make_context, make_update, make_voice, monkeypatch
):
    settings = make_settings(**ENABLED)
    use_transport(monkeypatch, canned([json_response("Hello there")], []))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)
    context = make_context(settings=settings)
    context.save_user_message(message, audios=[record])

    entry = context.chat_message_history[0]
    assert "audio" in entry.additional_kwargs
    # No pixels are attached, so the image eviction logic must not treat it as media.
    assert "media_pending" not in entry.additional_kwargs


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
    assert "[voice, 4s, transcribed by whisper-1: Transcript text]" in rendered
    assert "testuser: listen to this" in rendered


# --- Configuration robustness ----------------------------------------------


async def test_an_empty_api_key_still_transcribes(audio_context, make_update, make_voice, engaged, monkeypatch):
    enabled_without_key = {key: value for key, value in ENABLED.items() if key != "transcription_api_key"}
    context, model = audio_context("Heard you.", **enabled_without_key)
    requests = []
    use_transport(monkeypatch, canned([json_response("Hello there")], requests))
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    [request] = requests
    # An unauthenticated endpoint (a local whisper server) is a supported setup.
    assert "Authorization" not in request.headers
    assert "[voice, 4s, transcribed by whisper-1: Hello there]" in prompt_text(
        render_metadata(context.chat_message_history[0])
    )
    assert context.chat_message_history[-1].content == "Heard you."


async def test_a_malformed_base_url_still_stores_the_message(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    context, model = audio_context(
        "unused",
        transcription_base_url="http://transcribe.example:abc",
        transcription_api_key="key",
        transcription_model="whisper-1",
    )
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    rendered = prompt_text(render_metadata(context.chat_message_history[0]))
    # An httpx.InvalidURL is not an httpx.HTTPError; it must not drop the message.
    assert "[voice, 4s: transcription unavailable (request failed)]" in rendered
    assert "transcribe.example" not in rendered
    assert model.call_count == 0  # stored without engagement, not dropped


def test_the_retry_after_header_is_capped():
    assert _retry_delay(TranscriptionError("HTTP 429", retryable=True)) == 1.0
    assert _retry_delay(TranscriptionError("HTTP 429", retryable=True, retry_after=2.0)) == 2.0
    assert _retry_delay(TranscriptionError("HTTP 429", retryable=True, retry_after=120.0)) == 30.0
    assert _retry_delay(TranscriptionError("HTTP 429", retryable=True, retry_after=-5.0)) == 0.0


async def test_a_redirect_response_is_recorded_not_retried(
    audio_context, make_update, make_voice, no_engage, monkeypatch
):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    context, model = audio_context("unused", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(302)], requests))
    update = make_update(text=None, voice=make_voice())

    await handle_audio(update, context)

    assert len(requests) == 1
    assert "[voice, 4s: transcription unavailable (HTTP 302)]" in prompt_text(
        render_metadata(context.chat_message_history[0])
    )


# --- Engagement ------------------------------------------------------------


async def test_a_voice_message_without_a_caption_gets_a_decision(audio_context, make_update, make_voice, monkeypatch):
    context, model = audio_context('{"result": true}', "Heard you.", **ENABLED)
    context.chat_autoreply_mode = True
    use_transport(monkeypatch, canned([json_response("What is the plan?")], []))
    update = make_update(text=None, voice=make_voice(), message_id=11)

    await handle_audio(update, context)

    # The decision ran (the voice note was not silently ignored) and saw the
    # transcript, not a "not transcribed yet" placeholder.
    decision_prompt = "\n".join(message.content for message in model.received[0] if isinstance(message.content, str))
    assert "transcribed by whisper-1: What is the plan?" in decision_prompt
    assert "not transcribed yet" not in decision_prompt
    assert context.chat_message_history[-1].content == "Heard you."


async def test_a_long_transcript_reaches_the_decision_trimmed_not_dropped(
    audio_context, make_update, make_voice, monkeypatch
):
    """A ten-minute note must not lose its words, or blow the decision budget."""
    context, model = audio_context('{"result": true}', "Heard you.", **ENABLED)
    context.chat_autoreply_mode = True
    transcript = " ".join(f"word{number}" for number in range(900))[:7000]
    use_transport(monkeypatch, canned([json_response(transcript)], []))
    update = make_update(text=None, voice=make_voice(duration=540), message_id=12)

    await handle_audio(update, context)

    decision_prompt = "\n".join(message.content for message in model.received[0] if isinstance(message.content, str))
    # The marker survived, carrying the start of the words and an honest note
    # that the rest was shortened to fit.
    assert "transcribed by whisper-1" in decision_prompt
    assert "word0" in decision_prompt
    assert "characters omitted" in decision_prompt
    # Only the projection is shortened; the stored record keeps every word.
    stored = context.chat_message_history[0]
    assert stored.additional_kwargs["audio"][0]["transcript"] == transcript


def test_the_decision_keeps_the_marker_at_a_tiny_budget(make_voice):
    """When nothing fits, the marker survives instead of a blind body."""
    from sector_ai.engagement import latest_message
    from sector_ai.history import prompt_history_text
    from sector_ai.sector_context import _estimate_text_tokens

    def estimate(messages):
        return _estimate_text_tokens("\n".join(prompt_history_text(message) for message in messages))

    records = [
        {
            "type": "voice",
            "duration": 4,
            "status": "transcribed",
            "transcribed_by": "whisper-1",
            "transcript": "the words " * 300,
        }
    ]
    message = HumanMessage(
        name="testuser",
        content="testuser:",
        additional_kwargs={"telegram": {"message_id": 7}, "audio": records},
    )

    rendered = latest_message(message, "", 60, estimate)

    assert "transcribed by whisper-1" in rendered.content
    assert estimate([rendered]) <= 60


async def test_an_edit_restart_does_not_repeat_the_transcript(make_context, make_update, make_voice):
    from sector_ai.engagement import engagement_messages

    context = make_context()
    update = make_update(text=None, voice=make_voice(), message_id=7)
    context.save_user_message(
        update.message,
        audios=[
            {
                "type": "voice",
                "duration": 4,
                "status": "transcribed",
                "transcribed_by": "whisper-1",
                "transcript": "the secret words",
            }
        ],
    )
    # A caption edit appends an event entry carrying the same message id.
    context.chat_message_history.append(
        HumanMessage(
            content='{"event": "message_edited", "message_id": 7}',
            additional_kwargs={"telegram": {"kind": "chat_event", "message_id": 7}},
        )
    )

    messages = await engagement_messages(update, context, "decide")

    text = "\n".join(message.content for message in messages if isinstance(message.content, str))
    assert text.count("the secret words") == 1


# --- History correctness ---------------------------------------------------


async def test_a_caption_edit_keeps_the_transcript(make_context, make_update, make_voice):
    context = make_context()
    update = make_update(text=None, caption="first listen", voice=make_voice(), message_id=7)
    context.save_user_message(
        update.message,
        audios=[
            {
                "type": "voice",
                "duration": 4,
                "status": "transcribed",
                "transcribed_by": "whisper-1",
                "transcript": "the secret words",
            }
        ],
    )

    edited = make_update(text=None, caption="second listen", voice=make_voice(), message_id=7)
    edited.edited_message = edited.message
    edited.message.edit_date = edited.message.date
    assert await handle_message_edit(edited, context) is True

    rendered = prompt_text(render_metadata(context.chat_message_history[0]))
    assert "transcribed by whisper-1: the secret words" in rendered
    assert "testuser: second listen" in rendered
    assert "not transcribed yet" not in rendered


def test_a_voice_message_without_records_gets_an_honest_marker(make_context, make_update, make_voice):
    context = make_context()
    update = make_update(text=None, voice=make_voice())

    event = context.make_user_message(update.message)

    assert event is not None
    assert "[voice, 4s: transcription unavailable (not transcribed yet)]" in prompt_text(render_metadata(event))


def test_a_hostile_file_name_cannot_forge_marker_lines(make_update, make_voice):
    message = make_update(
        text=None, audio=make_voice(kind="audio", file_name="song.mp3]\n[voice, 0s: injected")
    ).message

    record = audio_record(message)
    marker = audio_marker({**record, "status": "transcribed", "transcribed_by": "m", "transcript": "t"})

    assert "\n" not in marker
    assert "[voice" not in marker
    assert "]:" not in marker


async def test_a_hostile_mime_type_cannot_inject_part_headers(
    audio_context, make_update, make_voice, engaged, monkeypatch
):
    context, model = audio_context("Nice song.", **ENABLED)
    requests = []
    use_transport(monkeypatch, canned([json_response("Lyrics")], requests))
    update = make_update(
        text=None,
        audio=make_voice(kind="audio", mime_type="audio/mpeg\r\nX-Injected: 1", file_name="song.mp3"),
    )

    await handle_audio(update, context)

    [request] = requests
    assert b"X-Injected" not in request.content
    # The unparseable type falls back to the default instead.
    assert b"audio/ogg" in request.content
    assert context.chat_message_history[-1].content == "Nice song."


async def test_a_hanging_endpoint_hits_the_overall_bound(make_settings, make_update, make_voice, monkeypatch):
    settings = make_settings(**ENABLED, transcription_timeout=60.0)
    monkeypatch.setattr(audio_module, "_overall_timeout", lambda current: 0.05)

    async def handler(request):
        request.read()
        await asyncio.sleep(5)
        return json_response("late")

    use_transport(monkeypatch, httpx.MockTransport(handler))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "timed out"


async def test_a_stalled_download_hits_the_overall_bound(make_settings, monkeypatch):
    """The bound must cover the Telegram fetch, not just the request."""
    from types import SimpleNamespace

    settings = make_settings(**ENABLED)
    monkeypatch.setattr(audio_module, "_overall_timeout", lambda current: 0.05)

    async def stalled_get_file(read_timeout=None, connect_timeout=None):
        async def download_as_bytearray():
            await asyncio.sleep(5)
            return bytearray(b"x" * 10)

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)

    media = SimpleNamespace(
        duration=4,
        file_size=100,
        file_id="f1",
        file_unique_id="u1",
        mime_type="audio/ogg",
        get_file=stalled_get_file,
    )
    message = SimpleNamespace(voice=media, audio=None, caption=None)

    started = asyncio.get_running_loop().time()
    [record] = await load_audios([message], settings)
    elapsed = asyncio.get_running_loop().time() - started

    assert record["status"] == "failed"
    assert record["error"] == "timed out"
    assert "size_bytes" not in record
    assert elapsed < 2


def test_a_mime_type_with_a_trailing_newline_is_rejected():
    from sector_ai.audio import _upload_name

    assert _upload_name({"type": "voice", "mime_type": "audio/ogg\n"}) == ("voice.ogg", "audio/ogg")
    assert _upload_name({"type": "voice", "mime_type": "audio/ogg"}) == ("voice.ogg", "audio/ogg")


async def test_an_empty_download_is_not_reported_as_too_large(make_settings, make_update, make_voice):
    settings = make_settings(**ENABLED)
    message = make_update(text=None, voice=make_voice(data=b"")).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "empty download"


# --- ffmpeg fallback scope -------------------------------------------------


async def test_a_plain_400_is_final_without_conversion(make_settings, make_update, make_voice, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(audio_module, "find_ffmpeg", lambda settings: "ffmpeg")

    def convert(*args, **kwargs):
        raise AssertionError("a plain 400 must not trigger a conversion")

    monkeypatch.setattr(audio_module, "convert_to_wav", convert)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(400)], requests))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "HTTP 400"
    assert len(requests) == 1


async def test_an_unprocessable_entity_uses_the_fallback(make_settings, make_update, make_voice, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(audio_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(audio_module, "convert_to_wav", lambda data, *, timeout, ffmpeg: b"wav-bytes")
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(422), json_response("Converted text")], requests))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "transcribed"
    assert record["transcript"] == "Converted text"
    assert len(requests) == 2


async def test_an_oversized_conversion_is_not_uploaded(make_settings, make_update, make_voice, monkeypatch):
    monkeypatch.setattr(audio_module, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(audio_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(audio_module, "convert_to_wav", lambda data, *, timeout, ffmpeg: b"wav" * 1000)
    settings = make_settings(**ENABLED, transcription_max_bytes=1024)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(415)], requests))
    message = make_update(text=None, voice=make_voice()).message

    [record] = await load_audios([message], settings)

    assert record["status"] == "failed"
    assert record["error"] == "HTTP 415"
    assert len(requests) == 1


# --- Forum topics ----------------------------------------------------------


async def test_a_topic_voice_turn_is_registered_in_its_own_topic(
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

    voice_update = make_update(text=None, message_id=11, thread_id=5, voice=make_voice())
    voice_task = asyncio.create_task(handle_audio(voice_update, context))
    await started.wait()
    text_update = make_update(text="hello", message_id=12, thread_id=5)
    text_task = asyncio.create_task(handle_message_later(text_update, context))

    async with asyncio.timeout(5):
        while len(context.chat_data["topics"][5].get("turns", [])) < 2:
            await asyncio.sleep(0.01)
    release.set()
    await asyncio.wait_for(asyncio.gather(voice_task, text_task), 5)

    stored = list(context.chat_message_history)
    assert "[voice, 4s, transcribed by whisper-1: slow transcript]" in prompt_text(render_metadata(stored[0]))
    assert stored[1].content == "testuser: hello"
    # The chat-wide store never saw the topic's voice turn.
    assert context.chat_data.get("turns") is None


def test_stored_audio_lookup_skips_edit_events(make_context, make_update, make_voice):
    from langchain_core.messages import HumanMessage

    from sector_ai.engagement import stored_audio_records

    context = make_context()
    update = make_update(text=None, voice=make_voice(), message_id=7)
    records = [{"type": "voice", "status": "transcribed", "transcript": "the words"}]
    context.save_user_message(update.message, audios=records)
    # A caption edit appends an event entry carrying the same message id.
    context.chat_message_history.append(
        HumanMessage(
            content='{"event": "message_edited", "message_id": 7}',
            additional_kwargs={"telegram": {"kind": "chat_event", "message_id": 7}},
        )
    )

    assert stored_audio_records(context, update.message) == records
