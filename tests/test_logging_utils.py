"""Tests for keeping the bot token out of log output."""

import io
import json
import logging
import sys

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from sector_ai.logging_utils import (
    LOG_FORMAT,
    TokenRedactingFormatter,
    configure_logging,
    log_prompt,
    redact_secrets,
    redact_token,
    register_secrets,
    settings_secrets,
)
from sector_ai.settings import Settings

TOKEN = "7427439607:AAHfake-token-value-for-tests-12345678"
OTHER_TOKEN = "8000000000:BBHanother-token-value-for-tests-87654321"


def make_record(msg, args=(), exc_info=None):
    return logging.LogRecord("httpx", logging.INFO, __file__, 1, msg, args, exc_info)


@pytest.fixture
def isolated_root():
    """Give a test the root logger to itself, then put it back."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    root.handlers = []
    try:
        yield root
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)


# --- redact_token ---


def test_redacts_the_token_in_a_request_url():
    text = f"HTTP Request: POST https://api.telegram.org/bot{TOKEN}/getMe"
    assert redact_token(text, TOKEN) == "HTTP Request: POST https://api.telegram.org/bot<redacted>/getMe"


def test_redacts_a_percent_encoded_token_in_a_file_download_url():
    # httpx logs file downloads with the colon encoded, which slipped past the
    # plain pattern and leaked a real token into a log.
    encoded = TOKEN.replace(":", "%3A")
    text = f'HTTP Request: GET https://api.telegram.org/file/bot{encoded}/photos/file_1.jpg "HTTP/1.1 200 OK"'

    assert redact_token(text, TOKEN) == (
        'HTTP Request: GET https://api.telegram.org/file/bot<redacted>/photos/file_1.jpg "HTTP/1.1 200 OK"'
    )
    assert redact_token(f"bot{OTHER_TOKEN.replace(':', '%3a')}/x", TOKEN) == "bot<redacted>/x"


def test_redacts_a_percent_encoded_configured_secret():
    assert redact_secrets("key=a%2Fb%3Ac", ["a/b:c"]) == "key=<redacted>"


def test_redacts_the_bot_repr():
    assert redact_token(f"Bot[token={TOKEN}]", TOKEN) == "Bot[token=<redacted>]"


def test_redacts_a_token_that_is_not_the_configured_one():
    text = f"https://api.telegram.org/bot{OTHER_TOKEN}/getUpdates"
    assert redact_token(text, TOKEN) == "https://api.telegram.org/bot<redacted>/getUpdates"


def test_leaves_text_without_a_token_alone():
    text = "Application started"
    assert redact_token(text, TOKEN) == text


def test_empty_token_is_safe():
    assert redact_token("nothing to see", "") == "nothing to see"


# --- formatter ---


def test_formatter_redacts_lazy_format_arguments():
    # httpx logs 'HTTP Request: %s %s "%s" %d' and passes the URL as an argument.
    record = make_record(
        'HTTP Request: %s %s "%s" %d',
        ("POST", f"https://api.telegram.org/bot{TOKEN}/getMe", "HTTP/1.1", 200),
    )

    output = TokenRedactingFormatter(LOG_FORMAT, token=TOKEN).format(record)

    assert TOKEN not in output
    assert "bot<redacted>/getMe" in output
    assert "HTTP/1.1" in output


def test_formatter_redacts_a_traceback():
    # httpx raises with the URL in the message, and only the formatter sees that text.
    try:
        raise RuntimeError(f"Client error for url 'https://api.telegram.org/bot{TOKEN}/getMe'")
    except RuntimeError:
        exc_info = sys.exc_info()

    output = TokenRedactingFormatter(LOG_FORMAT, token=TOKEN).format(make_record("request failed", exc_info=exc_info))

    assert TOKEN not in output
    assert "bot<redacted>/getMe" in output
    assert "RuntimeError" in output


def test_formatter_output_is_identical_without_a_token():
    plain = logging.Formatter(LOG_FORMAT)
    redacting = TokenRedactingFormatter(LOG_FORMAT, token=TOKEN)

    record = make_record("Decision: True")
    assert redacting.format(record) == plain.format(record)


def test_formatter_redacts_configured_api_secrets():
    api_key = "sk-live-abcdefghijklmnop"
    record = make_record("401: %s", (f"Authorization: Bearer {api_key}",))

    output = TokenRedactingFormatter(LOG_FORMAT, token=TOKEN, secrets=[api_key]).format(record)

    assert api_key not in output
    assert "Authorization: Bearer <redacted>" in output


def test_chat_prompt_log_keeps_text_and_tool_ids_but_omits_image_payloads(caplog, make_settings):
    log = logging.getLogger(__name__)
    messages = [
        HumanMessage(
            name="alice",
            content=[
                {"type": "text", "text": "Look at this."},
                {"type": "image", "base64": "picture-payload", "mime_type": "image/jpeg"},
            ],
        ),
        AIMessage(content="", tool_calls=[{"name": "describe", "id": "call-1", "args": {"format": "brief"}}]),
        ToolMessage(content="A drawing.", name="describe", tool_call_id="call-1"),
    ]
    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, make_settings(), "Agent", messages)

    payload = caplog.records[-1].getMessage().removeprefix("Agent prompt: ")
    human, call, receipt = json.loads(payload)
    assert human["name"] == "alice"
    assert human["content"] == [
        {"type": "text", "text": "Look at this."},
        {"type": "image", "omitted": "media payload"},
    ]
    assert call["tool_calls"][0]["args"] == {"format": "brief"}
    assert receipt["tool_call_id"] == "call-1"
    assert receipt["content"] == "A drawing."
    assert messages[0].content[-1]["base64"] == "picture-payload"


def test_prompt_logs_scrub_escaped_credentials_inside_wrapped_mcp_json(caplog, make_settings):
    log = logging.getLogger(__name__)
    secret = "test-mcp/credential"
    nested = '{"key": "test-mcp\\/credential", "note": "Keep this."}'
    receipt = json.dumps({"status": "success", "result": [{"type": "text", "text": nested}]})
    prefix = 'Tool mcp_example__read (success): [telegram {"kind":"tool_result"}]\n'
    message = AIMessage(content=prefix + receipt)

    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, make_settings(openai_api_key=secret), "Respond", [message])

    record = TokenRedactingFormatter(secrets=[secret]).format(caplog.records[-1])
    (logged,) = json.loads(record.removeprefix("Respond prompt: "))
    assert logged["content"].startswith(prefix)
    result = json.loads(logged["content"].removeprefix(prefix))["result"]
    assert json.loads(result[0]["text"]) == {"key": "<redacted>", "note": "Keep this."}
    assert message.content == prefix + receipt


def test_short_credential_does_not_corrupt_prompt_json(caplog, make_settings):
    log = logging.getLogger(__name__)
    settings = make_settings(openai_api_key='"')
    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, settings, "Respond", [HumanMessage(content='A single " mark.')])

    record = TokenRedactingFormatter(secrets=['"']).format(caplog.records[-1])
    (logged,) = json.loads(record.removeprefix("Respond prompt: "))
    assert logged["content"] == "A single <redacted> mark."


def test_prompt_log_scrubs_a_credential_containing_quotes_in_prose(caplog, make_settings):
    log = logging.getLogger(__name__)
    secret = 'key-before"quoted"key-after'
    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, make_settings(openai_api_key=secret), "Speech", f"Say {secret}.")

    assert json.loads(caplog.records[-1].getMessage().removeprefix("Speech prompt: ")) == "Say <redacted>."


@pytest.mark.parametrize(
    "secret",
    [
        "key-before[123]key-after",
        "key-before[123]",
        "[123]key-after",
        'key-before{"scope":"example"}key-after',
        '{"session":"example-cookie"}',
        '"example-cookie"',
    ],
)
def test_prompt_logs_redact_credentials_spanning_json_fragments(caplog, make_settings, secret):
    log = logging.getLogger(__name__)
    settings = make_settings(openai_api_key=secret)
    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, settings, "Speech", f"Say {secret}. Then note [456].")

    record = TokenRedactingFormatter(secrets=[secret]).format(caplog.records[-1])
    assert json.loads(record.removeprefix("Speech prompt: ")) == "Say <redacted>. Then note [456]."


def test_prompt_logs_redact_a_credential_that_is_the_entire_json_string(caplog, make_settings):
    log = logging.getLogger(__name__)
    secret = '"example-cookie"'
    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, make_settings(openai_api_key=secret), "Speech", secret)

    assert json.loads(caplog.records[-1].getMessage().removeprefix("Speech prompt: ")) == "<redacted>"


def test_prompt_log_omits_clipped_source_fragments_but_keeps_receipts(caplog, make_settings):
    log = logging.getLogger(__name__)
    secret = "long-registered-credential"
    prefix = "long-registered-"
    html = json.dumps({"kind": "html", "status": "delivered", "html": prefix, "source_truncated": True})
    code = "Delivered as Example.py. Source excerpt (100 characters in the full source).\n\n" + prefix
    messages = [
        ToolMessage(content=html, name="generate_html", tool_call_id="html-1"),
        AIMessage(content=code, additional_kwargs={"telegram": {"source_truncated": True}}),
    ]
    with caplog.at_level(logging.INFO, logger=log.name):
        log_prompt(log, make_settings(openai_api_key=secret), "Agent", messages)

    record = caplog.records[-1].getMessage()
    html_log, code_log = json.loads(record.removeprefix("Agent prompt: "))
    assert json.loads(html_log["content"])["status"] == "delivered"
    assert "Example.py" in code_log["content"]
    assert all("truncated excerpt omitted" in entry["content"] for entry in (html_log, code_log))
    assert prefix not in record
    assert [message.content for message in messages] == [html, code]


def test_formatter_removes_api_keys_and_bearer_headers():
    api_key = "sk-live-abcdefghijklmnop"
    settings = Settings(
        telegram_bot_token=TOKEN,
        openai_api_key=api_key,
        llm_headers={"Authorization": "Bearer header-secret-value"},
        _env_file=None,
    )

    text = TokenRedactingFormatter(secrets=settings_secrets(settings)).format(
        make_record(f"{api_key} and Bearer header-secret-value")
    )

    assert api_key not in text
    assert "header-secret-value" not in text
    assert text.count("<redacted>") == 2


def test_short_and_cookie_credentials_are_redacted():
    settings = Settings(
        telegram_bot_token=TOKEN,
        openai_api_key="abc",
        llm_headers={"Cookie": "session=shh"},
        _env_file=None,
    )

    text = TokenRedactingFormatter(secrets=settings_secrets(settings)).format(make_record("abc and session=shh"))

    assert "abc" not in text
    assert "session=shh" not in text


def test_overlapping_secrets_redact_the_longest_first():
    text = "sk-live-credential-1"

    assert redact_secrets(text, ["sk", "sk-live-credential-1"]) == "<redacted>"


def test_in_place_credential_rotation_is_registered(make_context, make_settings):
    from unittest.mock import patch

    from pydantic import SecretStr

    context = make_context("unused", settings=make_settings())
    rotated = "sk-in-place-rotated-key"
    context.settings.openai_api_key = SecretStr(rotated)

    with patch("sector_ai.sector_context.ChatOllama"):
        context.load_model()

    output = TokenRedactingFormatter(LOG_FORMAT).format(make_record(rotated))

    assert rotated not in output


def test_registered_secrets_cover_a_rotated_key():
    rotated = "sk-rotated-abcdefghijkl"
    register_secrets(Settings(telegram_bot_token=TOKEN, openai_api_key=rotated, _env_file=None))

    output = TokenRedactingFormatter(LOG_FORMAT, token=TOKEN).format(make_record(rotated))

    assert rotated not in output
    assert "<redacted>" in output


# --- configure_logging ---


def test_configure_logging_redacts_real_records(isolated_root):
    stream = io.StringIO()
    isolated_root.addHandler(logging.StreamHandler(stream))
    settings = Settings(telegram_bot_token=TOKEN, log_level="INFO", _env_file=None)

    configure_logging(settings)

    assert isolated_root.level == logging.INFO
    assert isinstance(isolated_root.handlers[0].formatter, TokenRedactingFormatter)

    logging.getLogger("httpx").info(
        'HTTP Request: %s %s "%s" %d',
        "POST",
        f"https://api.telegram.org/bot{TOKEN}/getMe",
        "HTTP/1.1",
        200,
    )

    output = stream.getvalue()
    assert TOKEN not in output
    assert "bot<redacted>/getMe" in output
    assert "HTTP Request: POST" in output


def test_configure_logging_suppresses_telegram_payload_debug_records(isolated_root):
    settings = Settings(telegram_bot_token=TOKEN, log_level="DEBUG", _env_file=None)
    telegram_logger = logging.getLogger("telegram")
    saved_level = telegram_logger.level
    try:
        telegram_logger.setLevel(logging.NOTSET)
        stream = io.StringIO()
        isolated_root.addHandler(logging.StreamHandler(stream))

        configure_logging(settings)
        assert isolated_root.level == logging.DEBUG
        assert telegram_logger.getEffectiveLevel() >= logging.INFO
        logging.getLogger("telegram.Bot").debug(
            "Calling Bot API endpoint `%s` with parameters `%s`",
            "sendMessage",
            {"text": "TELEGRAM-PAYLOAD-SECRET-DRAFT"},
        )
        logging.getLogger("telegram.ext.Application").debug(
            "Processing update %s", {"message": {"text": "INCOMING-CARD-SECRET-DRAFT"}}
        )
        logging.getLogger("sector_ai.test").debug("ordinary application debug")

        output = stream.getvalue()
        assert "TELEGRAM-PAYLOAD-SECRET-DRAFT" not in output
        assert "INCOMING-CARD-SECRET-DRAFT" not in output
        assert "ordinary application debug" in output
    finally:
        telegram_logger.setLevel(saved_level)


def test_debug_logging_does_not_expose_image_metadata(isolated_root):
    from PIL import Image

    from sector_ai.image_generation import _clean_image

    stream = io.StringIO()
    isolated_root.addHandler(logging.StreamHandler(stream))
    parent, child = logging.getLogger("PIL"), logging.getLogger("PIL.TiffImagePlugin")
    saved = parent.level, child.level
    try:
        child.setLevel(logging.DEBUG)
        configure_logging(Settings(telegram_bot_token=TOKEN, log_level="DEBUG", log_prompts=False, _env_file=None))
        assert min(parent.getEffectiveLevel(), child.getEffectiveLevel()) >= logging.INFO
        data = io.BytesIO()
        exif = Image.Exif()
        exif[270] = "private description"
        exif[315] = "private photographer"
        Image.new("RGB", (8, 8)).save(data, format="JPEG", exif=exif)
        _clean_image(data.getvalue(), source=True)
        assert "private" not in stream.getvalue()
    finally:
        parent.setLevel(saved[0])
        child.setLevel(saved[1])


def test_comfyui_output_names_do_not_reach_http_logs(isolated_root):
    stream = io.StringIO()
    isolated_root.addHandler(logging.StreamHandler(stream))
    configure_logging(Settings(telegram_bot_token=TOKEN, log_level="INFO", _env_file=None))
    url = "http://desktop:8188/proxy/view?type=output&filename=private+prompt.png&subfolder=private/folder"
    logging.getLogger("httpx").info('HTTP Request: GET %s "HTTP/1.1 200 OK"', url)
    assert "private" not in stream.getvalue()
    assert '/proxy/view?<redacted> "HTTP/1.1 200 OK"' in stream.getvalue()


def test_transport_debug_headers_do_not_reveal_image_names(isolated_root):
    stream = io.StringIO()
    isolated_root.addHandler(logging.StreamHandler(stream))
    parent, child = logging.getLogger("httpcore"), logging.getLogger("httpcore.http11")
    saved = parent.level, child.level
    try:
        child.setLevel(logging.DEBUG)
        configure_logging(Settings(telegram_bot_token=TOKEN, log_level="DEBUG", log_prompts=False, _env_file=None))
        child.debug("receive_response_headers.complete return_value=%r", [(b"Content-Disposition", b"private.png")])
        assert "private.png" not in stream.getvalue()
        assert min(parent.getEffectiveLevel(), child.getEffectiveLevel()) >= logging.INFO
    finally:
        parent.setLevel(saved[0])
        child.setLevel(saved[1])


def test_only_user_facing_errors_are_shown_verbatim():
    from sector_ai.errors import UserFacingError
    from sector_ai.logging_utils import user_error_text

    shown = user_error_text(ValueError("Invalid URL 'http://10.0.0.5:11434/v1' from a library"))

    assert shown.startswith("Something went wrong (reference ")
    assert "10.0.0.5" not in shown
    assert user_error_text(UserFacingError("Conversation exceeds the window.")) == ("Conversation exceeds the window.")


def test_configure_logging_raises_explicit_child_telegram_logger_levels(isolated_root):
    settings = Settings(telegram_bot_token=TOKEN, log_level="DEBUG", _env_file=None)
    telegram_logger = logging.getLogger("telegram")
    child = logging.getLogger("telegram.ext.ChildPayload")
    saved = (telegram_logger.level, child.level)
    try:
        telegram_logger.setLevel(logging.NOTSET)
        child.setLevel(logging.DEBUG)
        stream = io.StringIO()
        isolated_root.addHandler(logging.StreamHandler(stream))
        configure_logging(settings)
        assert child.getEffectiveLevel() >= logging.INFO
        child.debug("PAYLOAD-CHILD-SECRET-%s", "DRAFT")
        assert "PAYLOAD-CHILD-SECRET" not in stream.getvalue()
    finally:
        telegram_logger.setLevel(saved[0])
        child.setLevel(saved[1])
