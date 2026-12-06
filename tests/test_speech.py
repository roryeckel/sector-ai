"""Outbound speech: a separate OpenAI-compatible text-to-speech endpoint."""

import asyncio
import json
import logging
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2 as httpx
import pytest
from telegram.error import BadRequest, NetworkError

from sector_ai import speech as speech_module
from sector_ai.capabilities import builtin_tools, deliver_voice, reply_media
from sector_ai.prompts import agent_system_prompt
from sector_ai.speech import (
    SpeechAudio,
    SpeechError,
    _read_response_audio,
    _retry_after_seconds,
    _retry_delay,
    _sniff_audio,
    convert_to_voice,
    pcm_to_wav,
    speak_cmd,
    speech_enabled,
    speech_url,
    synthesize,
)

ENABLED = {
    "speech_base_url": "https://speak.example/v1",
    "speech_api_key": "secret-key",
    "speech_model": "tts-1",
}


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
    monkeypatch.setattr(speech_module, "_transport", transport)


def audio_response(data=b"ogg-bytes", content_type="audio/ogg", status=200):
    return httpx.Response(status, content=data, headers={"Content-Type": content_type} if content_type else {})


@pytest.fixture
def voice_context(make_context, make_settings):
    def _make(*answers, **overrides):
        settings = make_settings(
            context_length=16384,
            streaming_interval_sec=999,
            streaming_chunk_size=999999,
            **{**ENABLED, **overrides},
        )
        return make_context(*answers, settings=settings)

    return _make


def send_voice_tool(update, context):
    return next(tool for tool in builtin_tools(update, context, context.bot_llm) if tool.name == "send_voice")


# --- Configuration helpers -------------------------------------------------


def test_speech_url_accepts_base_urls_with_or_without_v1():
    assert speech_url("https://api.example.com/v1") == "https://api.example.com/v1/audio/speech"
    assert speech_url("https://api.example.com") == "https://api.example.com/v1/audio/speech"
    assert speech_url("https://api.example.com/v1/") == "https://api.example.com/v1/audio/speech"
    assert speech_url("https://api.example.com ") == "https://api.example.com/v1/audio/speech"
    assert speech_url("") == ""
    assert speech_url("   ") == ""


def test_speech_enabled_only_needs_a_base_url(make_settings):
    assert speech_enabled(make_settings(**ENABLED)) is True
    assert speech_enabled(make_settings()) is False
    assert speech_enabled(make_settings(speech_base_url="   ")) is False


def test_the_speech_key_is_registered_for_redaction(make_settings):
    from sector_ai.logging_utils import settings_secrets

    settings = make_settings(**ENABLED)
    assert "secret-key" in settings_secrets(settings)
    assert "" not in settings_secrets(make_settings())
    padded = make_settings(**{**ENABLED, "speech_api_key": "  secret-key\n"})
    assert "secret-key" in settings_secrets(padded)


# --- Request shape ---------------------------------------------------------


async def test_synthesize_posts_the_openai_request_and_returns_audio(make_settings, monkeypatch):
    settings = make_settings(**{**ENABLED, "speech_voice": "nova", "speech_instructions": "Speak warmly."})
    requests = []
    use_transport(
        monkeypatch,
        canned([audio_response(b"ogg-bytes")], requests),
    )

    audio = await synthesize("Hello there", settings)

    assert audio == SpeechAudio(b"ogg-bytes", "opus", "audio/ogg")
    assert audio.data == b"ogg-bytes"
    [request] = requests
    assert request.method == "POST"
    assert request.url.path == "/v1/audio/speech"
    assert request.url.host == "speak.example"
    assert request.headers["Authorization"] == "Bearer secret-key"
    assert json.loads(request.content) == {
        "model": "tts-1",
        "input": "Hello there",
        "voice": "nova",
        "response_format": "opus",
        "instructions": "Speak warmly.",
    }


@pytest.mark.parametrize("enabled", [True, False])
async def test_speech_logs_prompt_content_with_the_shared_setting(make_settings, monkeypatch, caplog, enabled):
    settings = make_settings(**ENABLED, log_prompts=enabled)
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))
    text = "Hello... there.\nSpeak secret-key exactly."

    with caplog.at_level(logging.INFO, logger="sector_ai.speech"):
        await synthesize(text, settings)

    assert json.loads(requests[0].content)["input"] == text
    logs = [record.getMessage() for record in caplog.records if record.name == "sector_ai.speech"]
    assert not any("characters" in record for record in logs)
    if enabled:
        (prompt,) = [record.removeprefix("Speech prompt: ") for record in logs if record.startswith("Speech prompt: ")]
        assert json.loads(prompt) == "Hello... there.\nSpeak <redacted> exactly."
    else:
        assert not any("Speech prompt: " in record for record in logs)


async def test_instructions_are_omitted_unless_configured(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))

    await synthesize("Hello", settings)

    [request] = requests
    assert "instructions" not in json.loads(request.content)


async def test_an_empty_key_omits_the_authorization_header(make_settings, monkeypatch):
    settings = make_settings(**{key: value for key, value in ENABLED.items() if key != "speech_api_key"})
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))

    await synthesize("Hello", settings)

    [request] = requests
    # An unauthenticated local server is a supported setup; there must be no
    # header at all, not an empty Bearer token.
    assert "Authorization" not in request.headers


async def test_the_response_content_type_decides_the_real_format(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([audio_response(b"mp3-bytes", "audio/mpeg")], requests))

    audio = await synthesize("Hello", settings)

    assert audio.format == "mp3"
    assert audio.mime_type == "audio/mpeg"


# --- Retries and failures --------------------------------------------------


def test_retry_after_is_capped():
    assert _retry_delay(SpeechError("HTTP 429", retryable=True)) == 1.0
    assert _retry_delay(SpeechError("HTTP 429", retryable=True, retry_after=2.0)) == 2.0
    assert _retry_delay(SpeechError("HTTP 429", retryable=True, retry_after=120.0)) == 30.0
    assert _retry_delay(SpeechError("HTTP 429", retryable=True, retry_after=-5.0)) == 0.0


def test_retry_after_accepts_only_a_number():
    assert _retry_after_seconds(SimpleNamespace(headers={})) is None
    assert _retry_after_seconds(SimpleNamespace(headers={"Retry-After": "2.5"})) == 2.5
    # The HTTP-date form is ignored; the default bounded delay applies.
    assert _retry_after_seconds(SimpleNamespace(headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None


async def test_a_rate_limit_is_retried_once(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(
        monkeypatch,
        canned(
            [httpx.Response(429, headers={"Retry-After": "0"}), audio_response(b"recovered")],
            requests,
        ),
    )

    audio = await synthesize("Hello", settings)

    assert audio.data == b"recovered"
    assert len(requests) == 2


async def test_network_errors_are_retried_once(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(
        monkeypatch,
        canned([httpx.ConnectError("boom"), audio_response(b"recovered")], requests),
    )

    audio = await synthesize("Hello", settings)

    assert audio.data == b"recovered"
    assert len(requests) == 2


async def test_read_timeouts_are_retried_once(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(
        monkeypatch,
        canned([httpx.ReadTimeout("slow"), audio_response(b"recovered")], requests),
    )

    audio = await synthesize("Hello", settings)

    assert audio.data == b"recovered"
    assert len(requests) == 2


async def test_a_persistent_read_timeout_reports_timed_out(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    use_transport(
        monkeypatch,
        canned([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")], []),
    )

    with pytest.raises(SpeechError, match="timed out"):
        await synthesize("Hello", settings)


async def test_a_persistent_network_error_is_redacted(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(
        monkeypatch,
        canned([httpx.ConnectError("boom at speak.example"), httpx.ConnectError("boom")], requests),
    )

    with pytest.raises(SpeechError, match="network error") as info:
        await synthesize("Hello", settings)

    assert len(requests) == 2
    assert "speak.example" not in str(info.value)
    assert "secret-key" not in str(info.value)


async def test_server_errors_are_retried_once_then_fail(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(500), httpx.Response(503)], requests))

    with pytest.raises(SpeechError, match="HTTP 503"):
        await synthesize("Hello", settings)

    assert len(requests) == 2


async def test_client_errors_are_final(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(401)], requests))

    with pytest.raises(SpeechError, match="HTTP 401"):
        await synthesize("Hello", settings)

    assert len(requests) == 1


async def test_a_redirect_is_final_and_not_followed(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([httpx.Response(302)], requests))

    with pytest.raises(SpeechError, match="HTTP 302"):
        await synthesize("Hello", settings)

    assert len(requests) == 1


async def test_the_whole_call_is_bounded_by_the_timeout(make_settings, monkeypatch):
    settings = make_settings(**{**ENABLED, "speech_timeout": 0.05})
    requests = []

    async def slow_handler(request):
        request.read()
        requests.append(request)
        await asyncio.sleep(1)
        return audio_response()

    use_transport(monkeypatch, httpx.MockTransport(slow_handler))

    with pytest.raises(SpeechError, match="timed out"):
        await synthesize("Hello", settings)

    assert len(requests) == 1


async def test_an_empty_response_is_rejected(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    use_transport(monkeypatch, canned([audio_response(b"", "audio/ogg")], []))

    with pytest.raises(SpeechError, match="empty response"):
        await synthesize("Hello", settings)


async def test_a_non_audio_response_is_rejected(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    response = httpx.Response(200, json={"error": "not audio"})
    use_transport(monkeypatch, canned([response], []))

    with pytest.raises(SpeechError, match="not audio"):
        await synthesize("Hello", settings)


async def test_an_oversized_response_is_rejected(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "SPEECH_MAX_RESPONSE_BYTES", 4)
    settings = make_settings(**ENABLED)
    use_transport(monkeypatch, canned([audio_response(b"12345")], []))

    with pytest.raises(SpeechError, match="response too large"):
        await synthesize("Hello", settings)


async def test_a_declared_oversized_response_is_rejected(make_settings, monkeypatch):
    monkeypatch.setattr(speech_module, "SPEECH_MAX_RESPONSE_BYTES", 4)
    settings = make_settings(**ENABLED)
    response = httpx.Response(
        200,
        content=b"",
        headers={"Content-Type": "audio/ogg", "Content-Length": "5"},
    )
    use_transport(monkeypatch, canned([response], []))

    with pytest.raises(SpeechError, match="response too large"):
        await synthesize("Hello", settings)


async def test_a_bad_content_length_is_ignored(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    response = httpx.Response(
        200,
        content=b"ogg",
        headers={"Content-Type": "audio/ogg", "Content-Length": "not-a-number"},
    )
    use_transport(monkeypatch, canned([response], []))

    audio = await synthesize("Hello", settings)

    assert audio.data == b"ogg"


async def test_the_streamed_body_is_size_capped(monkeypatch):
    class ChunkedResponse:
        headers = {"content-type": "audio/ogg"}

        async def aiter_bytes(self):
            yield b"12"
            yield b"345"

    monkeypatch.setattr(speech_module, "SPEECH_MAX_RESPONSE_BYTES", 4)

    with pytest.raises(SpeechError, match="response too large"):
        await _read_response_audio(ChunkedResponse(), "opus")


async def test_synthesize_rejects_a_disabled_or_modelless_endpoint():
    with pytest.raises(SpeechError, match="not configured"):
        await synthesize("Hello", SimpleNamespace(speech_base_url=""))
    with pytest.raises(SpeechError, match="no speech model"):
        await synthesize("Hello", SimpleNamespace(speech_base_url="https://speak.example/v1", speech_model=""))


async def test_a_malformed_endpoint_is_redacted(make_settings, monkeypatch):
    settings = make_settings(**{**ENABLED, "speech_base_url": "http://speak.example:abc"})

    with pytest.raises(SpeechError, match="request failed") as info:
        await synthesize("Hello", settings)

    assert "speak.example" not in str(info.value)


# --- ffmpeg conversion -----------------------------------------------------


def test_convert_to_voice_invokes_ffmpeg_for_ogg_opus(tmp_path, monkeypatch):
    commands = []

    def fake_run(command, capture_output, timeout, check):
        commands.append(command)
        Path(command[-1]).write_bytes(b"ogg-opus")
        return SimpleNamespace(stderr=b"", returncode=0)

    monkeypatch.setattr(speech_module.subprocess, "run", fake_run)

    assert convert_to_voice(b"wav-bytes", "wav", "ffmpeg") == b"ogg-opus"
    [command] = commands
    assert command[0] == "ffmpeg"
    assert "libopus" in command
    assert command[-1].endswith("voice.ogg")


def test_convert_to_voice_reports_ffmpeg_failure(monkeypatch):
    def fake_run(command, capture_output, timeout, check):
        return SimpleNamespace(stderr=b"encoder not found", returncode=1)

    monkeypatch.setattr(speech_module.subprocess, "run", fake_run)

    with pytest.raises(SpeechError, match="encoder not found"):
        convert_to_voice(b"wav-bytes", "wav", "ffmpeg")


# --- The send_voice tool ---------------------------------------------------


def test_the_tool_is_absent_when_speech_is_disabled(make_context, make_update):
    context = make_context("unused")
    update = make_update(text="speak")

    names = {tool.name for tool in builtin_tools(update, context, context.bot_llm)}

    assert "send_voice" not in names


def test_the_tool_is_available_and_binds_the_character_limit(voice_context, make_update):
    context = voice_context("unused")
    context.settings.speech_max_chars = 123
    update = make_update(text="speak", message_id=11)

    tool = send_voice_tool(update, context)

    assert tool.schema["function"]["name"] == "send_voice"
    properties = tool.schema["function"]["parameters"]["properties"]
    assert properties["text"]["maxLength"] == 123
    assert tool.marks_side_effects is True


async def test_invalid_text_is_rejected_before_synthesis(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    context.settings.speech_max_chars = 5
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))

    for arguments, error in [
        ({}, "text"),
        ({"text": ""}, "text"),
        ({"text": None}, "text"),
        ({"text": "abcdef"}, "longer than 5"),
        ({"text": "a\x00b"}, "NUL"),
        ({"text": "ok \ud800"}, "UTF-8"),
    ]:
        result = await tool.invoke(arguments)
        assert result["status"] == "error"
        assert error in result["error"]

    assert requests == []
    assert update.message.calls_to("reply_voice") == []
    assert update.message.calls_to("reply_audio") == []


async def test_a_valid_request_is_delivered_as_a_voice_note(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    requests = []
    use_transport(monkeypatch, canned([audio_response(b"ogg-bytes")], requests))

    result = await tool.invoke({"text": "Hello there"})

    assert result["status"] == "delivered"
    assert result["kind"] == "voice"
    assert result["text"] == "Hello there"
    assert result["model"] == "tts-1"
    assert result["voice"] == "alloy"
    assert result["format"] == "opus"
    assert result["sent_as"] == "voice"
    assert result["message_id"] == 11
    assert "do not duplicate" in result["note"].lower()
    [(args, kwargs)] = update.message.calls_to("reply_voice")
    assert kwargs["voice"].getvalue() == b"ogg-bytes"
    assert kwargs["filename"] == "voice.ogg"
    assert context.conversation_data.get("side_effect_started") is None


async def test_the_receipt_reports_the_delivered_duration(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    update.message.voice = SimpleNamespace(duration=2.5)
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response()], []))

    result = await tool.invoke({"text": "Hello"})

    assert result["duration"] == 2.5


async def test_a_network_failure_is_uncertain_and_not_resent(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    update.message.reply_voice = AsyncMock(side_effect=NetworkError("connection lost"))
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response()], []))

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "delivery_uncertain"
    assert "do not automatically resend" in result["error"]
    assert update.message.reply_voice.await_count == 1


async def test_a_cancelled_voice_send_is_persisted_as_uncertain(voice_context, make_update):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    update.message.reply_voice = AsyncMock(side_effect=asyncio.CancelledError)
    update.message.reply_voice.return_value = None
    context.conversation_data["active_tool_call_id"] = "call-9"

    with pytest.raises(asyncio.CancelledError):
        await deliver_voice(SpeechAudio(b"ogg", "opus", "audio/ogg"), "Hello", update, context)

    interrupted = context.conversation_data["interrupted_delivery"]
    assert interrupted["tool_call_id"] == "call-9"
    assert interrupted["result"]["status"] == "delivery_uncertain"
    assert context.conversation_data["side_effect_started"] == {"call_id": "call-9"}


async def test_a_bad_request_fails_without_uncertainty(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    update.message.reply_voice = AsyncMock(side_effect=BadRequest("VOICE_MESSAGES_FORBIDDEN"))
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response()], []))

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "delivery_failed"
    assert "does not allow voice messages" in result["error"]


async def test_a_synthesis_failure_changes_nothing_in_telegram(voice_context, make_update, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([httpx.Response(500), httpx.Response(500)], []))

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "error"
    assert "HTTP 500" in result["error"]
    assert update.message.calls_to("reply_voice") == []
    assert update.message.calls_to("reply_audio") == []
    assert context.conversation_data.get("side_effect_started") is None


async def test_a_wav_response_without_ffmpeg_falls_back_to_audio(voice_context, make_update, monkeypatch):
    context = voice_context("unused", speech_format="wav")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response(b"wav-bytes", "audio/wav")], []))
    monkeypatch.setattr("sector_ai.capabilities.find_ffmpeg", lambda settings: None)

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "delivered"
    assert result["sent_as"] == "audio"
    assert result["format"] == "wav"
    [(args, kwargs)] = update.message.calls_to("reply_audio")
    assert kwargs["audio"].getvalue() == b"wav-bytes"
    assert kwargs["filename"] == "voice.wav"
    assert update.message.calls_to("reply_voice") == []


async def test_a_failed_conversion_falls_back_to_audio(voice_context, make_update, monkeypatch):
    context = voice_context("unused", speech_format="wav")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response(b"wav-bytes", "audio/wav")], []))
    monkeypatch.setattr("sector_ai.capabilities.find_ffmpeg", lambda settings: "ffmpeg")

    def fail(*args, **kwargs):
        raise SpeechError("ffmpeg broke")

    monkeypatch.setattr("sector_ai.capabilities.convert_to_voice", fail)

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "delivered"
    assert result["sent_as"] == "audio"
    [(args, kwargs)] = update.message.calls_to("reply_audio")
    assert kwargs["audio"].getvalue() == b"wav-bytes"
    assert kwargs["filename"] == "voice.wav"


async def test_a_converted_response_is_sent_as_a_voice_note(voice_context, make_update, monkeypatch):
    context = voice_context("unused", speech_format="wav")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response(b"wav-bytes", "audio/wav")], []))
    monkeypatch.setattr("sector_ai.capabilities.find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr("sector_ai.capabilities.convert_to_voice", lambda *args, **kwargs: b"ogg-opus")

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "delivered"
    assert result["sent_as"] == "voice"
    assert result["format"] == "opus"
    [(args, kwargs)] = update.message.calls_to("reply_voice")
    assert kwargs["voice"].getvalue() == b"ogg-opus"
    assert kwargs["filename"] == "voice.ogg"


# --- The /speak command ----------------------------------------------------


async def test_speak_works_without_tools_or_autoreply(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    context.settings.agent_tools_enabled = False
    context.chat_autoreply_mode = False
    update = make_update(text="/speak Hello there", message_id=11)
    requests = []
    use_transport(monkeypatch, canned([audio_response(b"ogg-bytes")], requests))

    await speak_cmd(update, context)

    [(args, kwargs)] = update.message.calls_to("reply_voice")
    assert kwargs["voice"].getvalue() == b"ogg-bytes"
    assert context.chat_message_history[0].content.endswith("/speak Hello there")
    assert context.chat_message_history[-1].content == "[voice note: Hello there]"


async def test_speak_with_no_text_shows_usage(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    update = make_update(text="/speak   ", message_id=11)
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))

    await speak_cmd(update, context)

    assert "Usage: /speak <text>" in update.message.last_text()
    assert requests == []
    assert update.message.calls_to("reply_voice") == []


async def test_speak_when_disabled_explains_the_configuration(make_context, make_update, monkeypatch):
    context = make_context("unused")  # speech_base_url is empty by default
    update = make_update(text="/speak Hello", message_id=11)
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))

    await speak_cmd(update, context)

    shown = update.message.last_text()
    assert "not configured" in shown
    assert "SECTOR_AI_SPEECH_BASE_URL" in shown
    assert requests == []


async def test_speak_rejects_text_over_the_limit(voice_context, make_update, monkeypatch):
    context = voice_context("unused", speech_max_chars=5)
    update = make_update(text="/speak abcdef", message_id=11)
    requests = []
    use_transport(monkeypatch, canned([audio_response()], requests))

    await speak_cmd(update, context)

    assert "longer than 5" in update.message.last_text()
    assert requests == []
    assert update.message.calls_to("reply_voice") == []


async def test_speak_reports_a_synthesis_failure(voice_context, make_update, monkeypatch):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    context = voice_context("unused")
    update = make_update(text="/speak Hello", message_id=11)
    use_transport(monkeypatch, canned([httpx.Response(500), httpx.Response(500)], []))

    await speak_cmd(update, context)

    assert "Speech synthesis failed (HTTP 500)" in update.message.last_text()
    assert update.message.calls_to("reply_voice") == []


async def test_speak_reports_a_telegram_delivery_failure(voice_context, make_update, monkeypatch):
    context = voice_context("unused")
    update = make_update(text="/speak Hello", message_id=11)
    update.message.reply_voice = AsyncMock(side_effect=BadRequest("VOICE_MESSAGES_FORBIDDEN"))
    use_transport(monkeypatch, canned([audio_response()], []))

    await speak_cmd(update, context)

    assert "does not allow voice messages" in update.message.last_text()


# --- Redaction -------------------------------------------------------------


async def test_neither_the_endpoint_nor_the_key_reaches_the_error_or_logs(make_settings, monkeypatch, caplog):
    monkeypatch.setattr(speech_module, "RETRY_DELAY_SECONDS", 0)
    settings = make_settings(**ENABLED)
    requests = []
    boom = httpx.ConnectError("failed at https://speak.example/v1/audio/speech with secret-key")
    use_transport(monkeypatch, canned([boom, boom], requests))

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(SpeechError) as info:
            await synthesize("Hello", settings)

    assert "speak.example" not in str(info.value)
    assert "secret-key" not in str(info.value)
    assert not any("speak.example" in record.getMessage() for record in caplog.records)
    assert not any("secret-key" in record.getMessage() for record in caplog.records)


def test_audio_containers_are_identified_from_bytes():
    assert _sniff_audio(b"OggS....") == "opus"
    assert _sniff_audio(b"ID3....") == "mp3"
    assert _sniff_audio(b"\xff\xfb....") == "mp3"
    assert _sniff_audio(b"....ftypM4A ") == "m4a"
    assert _sniff_audio(b"RIFF....WAVE") == "wav"
    assert _sniff_audio(b"fLaC....") == "flac"
    assert _sniff_audio(b"\x1aE\xdf\xa3....") == "webm"
    assert _sniff_audio(b"junk") is None


def test_aac_and_raw_pcm_are_not_mistaken_for_mp3():
    # AAC ADTS shares the MPEG frame sync but has zero layer bits.
    assert _sniff_audio(b"\xff\xf1....", "aac") == "aac"
    assert _sniff_audio(b"\xff\xf9....") == "aac"
    # Raw PCM is never guessed by a coincidental 0xFF byte.
    assert _sniff_audio(b"\xff\xfe....", "pcm") is None
    # A real container still wins even when PCM was requested.
    assert _sniff_audio(b"OggS....", "pcm") == "opus"


async def test_reply_media_rewinds_an_upload_before_retrying():
    calls = []

    class Message:
        async def reply_voice(self, voice, **kwargs):
            calls.append(voice.read())
            if len(calls) == 1:
                raise BadRequest("message to be replied not found")
            return SimpleNamespace(message_id=1)

    sent = await reply_media(Message(), "reply_voice", voice=BytesIO(b"audio-bytes"))

    assert sent.message_id == 1
    assert calls == [b"audio-bytes", b"audio-bytes"]


async def test_a_generic_content_type_is_checked_for_a_real_container(make_settings, monkeypatch):
    settings = make_settings(**ENABLED)
    requests = []
    use_transport(monkeypatch, canned([audio_response(b"not-a-container", None)], requests))

    with pytest.raises(SpeechError, match="response is not audio"):
        await synthesize("Hello", settings)

    use_transport(
        monkeypatch,
        canned([audio_response(b"\x1aE\xdf\xa3webm-bytes", None)], requests),
    )
    audio = await synthesize("Hello", settings)
    assert audio.format == "webm"


async def test_pcm_is_wrapped_as_a_playable_wav_when_ffmpeg_is_missing(voice_context, make_update, monkeypatch):
    context = voice_context("unused", speech_format="pcm")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)
    use_transport(monkeypatch, canned([audio_response(b"\x00\x00\x01\x00", "audio/pcm")], []))
    monkeypatch.setattr("sector_ai.capabilities.find_ffmpeg", lambda settings: None)

    result = await tool.invoke({"text": "Hello"})

    assert result["status"] == "delivered"
    assert result["format"] == "wav"
    assert result["sent_as"] == "audio"
    [(args, kwargs)] = update.message.calls_to("reply_audio")
    assert kwargs["filename"] == "voice.wav"
    assert kwargs["audio"].getvalue().startswith(b"RIFF")
    assert b"WAVE" in kwargs["audio"].getvalue()[:16]


def test_pcm_to_wav_uses_the_standard_header():
    data = pcm_to_wav(b"\x00\x00\x01\x00")
    assert data.startswith(b"RIFF")
    assert data[8:12] == b"WAVE"


async def test_a_deleted_reply_target_falls_back_to_an_unquoted_send(voice_context, make_update):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    accepted = SimpleNamespace(message_id=12, voice=SimpleNamespace(duration=1.0))
    update.message.reply_voice = AsyncMock(side_effect=[BadRequest("message to be replied not found"), accepted])

    result = await deliver_voice(SpeechAudio(b"OggS", "opus", "audio/ogg"), "Hello", update, context)

    assert result["status"] == "delivered"
    assert update.message.reply_voice.await_count == 2
    assert update.message.reply_voice.await_args.kwargs["do_quote"] is False


def test_the_voice_tool_timeout_covers_synthesis_and_conversion(voice_context, make_update):
    context = voice_context("unused")
    update = make_update(text="speak", message_id=11)
    tool = send_voice_tool(update, context)

    assert tool.timeout >= context.settings.speech_timeout * 2


def test_the_agent_prompt_mentions_speech_only_when_configured():
    assert "send_voice" not in agent_system_prompt()
    assert "send_voice" in agent_system_prompt(speech=True)
    assert "describe_sticker" not in agent_system_prompt()
    assert "describe_sticker" in agent_system_prompt(describe=True)
