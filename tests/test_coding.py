"""Contract tests for /code, /html and /svg: what actually goes out."""

import json
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from PIL import Image
from telegram.error import NetworkError

from sector_ai.artifacts import code_filename, html_filename, source_excerpt
from sector_ai.coding import code_cmd, html_cmd, svg_cmd

VALID_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><rect width="50" height="50" fill="red"/></svg>'
)


@pytest.fixture(autouse=True)
def local_context_budget(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr("sector_ai.sector_context.SectorContext.get_context_budget", AsyncMock(return_value=8192))


async def test_code_cmd_sends_markdown(make_context, make_update):
    context = make_context("print(1)")
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    assert update.message.calls_to("reply_markdown_v2")[0][0] == ("print(1)",)


async def test_code_cmd_reports_a_refusal(make_context, make_update):
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content=[{"type": "refusal", "refusal": "I cannot write that."}])])
    )
    context = make_context(model=model)
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    assert update.message.texts("reply_text")[0] == "I cannot write that."
    assert update.message.calls_to("reply_markdown_v2") == []


@pytest.mark.parametrize(
    ("kind", "command", "content", "cap", "send"),
    [
        ("code", code_cmd, "print(1)", 512, "reply_markdown_v2"),
        ("svg", svg_cmd, VALID_SVG, 1024, "reply_photo"),
        ("html", html_cmd, "<html><body>hi</body></html>", 2048, "reply_document"),
    ],
)
async def test_each_generator_uses_its_own_profile(
    make_context, make_settings, make_update, kind, command, content, cap, send
):
    settings = make_settings(
        llm_provider="openai",
        generation={
            "chat": {"reasoning": "low", "max_output_tokens": 256},
            "code": {"reasoning": "xhigh", "max_output_tokens": 512},
            "svg": {"reasoning": "xhigh", "max_output_tokens": 1024},
            "html": {"reasoning": "xhigh", "max_output_tokens": 2048},
        },
    )
    context = make_context(content, settings=settings)
    update = make_update(text=f"/{kind} example")

    await command(update, context)

    assert len(update.message.calls_to(send)) == 1
    (request,) = context.bot_llm.received_kwargs
    assert request["extra_body"] == {"reasoning_effort": "xhigh", "max_completion_tokens": cap}


@pytest.mark.parametrize(
    ("kind", "command", "send"),
    [("code", code_cmd, "reply_markdown_v2"), ("svg", svg_cmd, "reply_photo"), ("html", html_cmd, "reply_document")],
)
@pytest.mark.parametrize("output_cap", [0, 30])
async def test_generators_do_not_send_truncated_artifacts(
    make_context, make_settings, make_update, kind, command, send, output_cap
):
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="truncated output", response_metadata={"finish_reason": "length"})])
    )
    settings = make_settings(generation={kind: {"max_output_tokens": output_cap}})
    context = make_context(model=model, settings=settings)
    update = make_update(text=f"/{kind} example")

    await command(update, context)

    assert update.message.calls_to(send) == []
    assert "output limit" in update.message.texts("reply_text")[-1]


async def test_code_cmd_prompt_includes_user_input_and_template_vars(make_context, make_update):
    context = make_context("print(1)")
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    sent = "\n".join(message.content for message in context.bot_llm.received[0])
    assert "print one" in sent
    assert "64000" in sent  # MAX_LEN is the code source cap, not Telegram's message cap.


@pytest.mark.parametrize(
    ("header", "line", "filename"),
    [
        ("[[filename: indented-example.py]]\n", "    print('indentation matters')\n" * 160, "indented-example.py"),
        ("", "# " + "🦙" * 2100 + "\n", "Code.py"),
        ("[[filename: ../../program.exe]]\n", "# " + "x" * 4500 + "\n", "Code.py"),
    ],
)
async def test_long_code_is_sent_as_an_exact_unfenced_file(
    make_context, make_settings, make_update, header, line, filename
):
    context = make_context(
        f"{header}```python\n{line}```",
        settings=make_settings(artifact_history_max_chars=50),
    )
    update = make_update(text="/code write a script")

    await code_cmd(update, context)

    assert update.message.calls_to("reply_markdown_v2") == []
    [(_, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["filename"] == filename
    assert kwargs["document"].getvalue().decode("utf-8") == line
    stored = context.chat_message_history[-1].content
    assert stored.startswith(f"Delivered as {filename}. Only a source excerpt was retained")
    assert stored.split("\n\n", 1)[1] == line[:50]


async def test_code_file_network_error_does_not_resend_or_record_success(make_context, make_update):
    context = make_context("x" * 5000)
    update = make_update(text="/code a long script")
    update.message.reply_document = AsyncMock(side_effect=NetworkError("timed out"))

    await code_cmd(update, context)

    update.message.reply_document.assert_awaited_once()
    assert context.bot_llm.call_count == 1
    assert len(context.chat_message_history) == 1
    assert "did not confirm" in update.message.texts("reply_text")[-1]


async def test_filename_header_is_not_shown_with_short_code(make_context, make_update):
    code = "```python\nprint(1)\n```"
    context = make_context(f"[[filename: print-one.py]]\n{code}")
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    assert update.message.calls_to("reply_markdown_v2")[0][0] == (code,)
    assert update.message.calls_to("reply_document") == []
    assert context.chat_message_history[-1].content == code


@pytest.mark.parametrize(
    ("opener", "closer"), [("``` python", "`````"), ("~~~ python", "~~~"), ("  ```python", " ```")]
)
async def test_download_preserves_envelope_literals_and_line_endings(make_context, make_update, opener, closer):
    source = "    sample = '[telegram {\"message_id\": 7}]'\r\n" + "# " + "x" * 4500 + "\r\n"
    context = make_context(f"{opener}\r\n{source}{closer}")
    update = make_update(text="/code generate")

    await code_cmd(update, context)

    [(_, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["filename"] == "Code.py"
    assert kwargs["document"].getvalue() == source.encode("utf-8")


async def test_html_preserves_source_literals_after_removing_the_filename(make_context, make_update):
    source = '<!doctype html>\r\n<p>[telegram {"message_id": 7}]</p>\r\n'
    context = make_context(f"[[filename: source.html]]\r\n{source}")
    update = make_update(text="/html generate")

    await html_cmd(update, context)

    [(_, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["document"].getvalue() == source.encode("utf-8")


@pytest.mark.parametrize(
    ("suggestion", "language", "expected"),
    [
        ("widget.test.ts", "typescript", "widget.test.ts"),
        ("extract-data", "python", "extract-data.py"),
        ("example.exe", "c++", "Code.cpp"),
        ("AUX.py", "", "Code.txt"),
        ("hidden\u202e.py", "", "Code.txt"),
        (None, "unrecognized", "Code.txt"),
        ("Makefile", "make", "Makefile"),
    ],
)
def test_code_names_use_safe_source_extensions(suggestion, language, expected):
    assert code_filename(suggestion, language) == expected


@pytest.mark.parametrize(
    ("suggestion", "expected"),
    [
        ("trip planner", "trip planner.html"),
        ("party.htm", "party.html"),
        ("landing.HTML", "landing.html"),
        (r"C:\folder\landing.html", "Website.html"),
        ("landing.pdf", "Website.html"),
        ("CON.html", "Website.html"),
        ("x" * 100 + ".html", "Website.html"),
    ],
)
def test_html_names_use_html_extension_and_safe_basename(suggestion, expected):
    assert html_filename(suggestion) == expected


def test_source_excerpt_redacts_values_before_cutting(make_settings):
    settings = make_settings(openai_api_key="example-secret", artifact_history_max_chars=9)
    excerpt, truncated = source_excerpt("xyz example-secret tail", settings)
    assert truncated
    assert excerpt == "xyz <reda"


async def test_code_cmd_retries_before_succeeding(make_context, make_update):
    context = make_context("first", "second", "third")
    update = make_update(text="/code print one", fail_times=2)

    await code_cmd(update, context)

    assert len(update.message.calls_to("reply_markdown_v2")) == 3
    assert context.bot_llm.call_count == 3
    assert "Failed" not in update.message.texts("reply_text")


async def test_code_cmd_gives_up_after_three_attempts(make_context, make_update):
    context = make_context("a", "b", "c")
    update = make_update(text="/code print one", fail_times=3)

    await code_cmd(update, context)

    assert context.bot_llm.call_count == 3
    assert update.message.texts("reply_text")[-1] == "Failed to generate valid code snippet."


@pytest.mark.parametrize(
    ("header", "filename"),
    [("", "Website.html"), ("[[filename: example-report.html]]\n", "example-report.html")],
)
async def test_html_cmd_sends_html_document(make_context, make_update, header, filename):
    context = make_context(f"{header}<html><body>hi</body></html>")
    update = make_update(text="/html a page")

    await html_cmd(update, context)

    _, kwargs = update.message.calls_to("reply_document")[0]
    assert kwargs["filename"] == filename
    # Never the request as a caption: in the agent path the model writes it.
    assert kwargs["caption"] is None
    assert isinstance(kwargs["document"], BytesIO)
    assert kwargs["document"].getvalue() == b"<html><body>hi</body></html>"
    receipt = json.loads(context.chat_message_history[-1].content)
    assert receipt["filename"] == filename
    assert filename in receipt["note"]


@pytest.mark.parametrize(
    ("kind", "command", "short_source", "send"),
    [
        ("html", html_cmd, "<html><body>hi</body></html>", "reply_document"),
        ("svg", svg_cmd, VALID_SVG, "reply_photo"),
    ],
)
async def test_large_artifacts_are_delivered_with_only_an_excerpt_in_history(
    make_context, make_settings, make_update, kind, command, short_source, send
):
    source = short_source.replace(">", "><!-- " + "x" * 9000 + " -->", 1)
    settings = make_settings(artifact_history_max_chars=64, tool_result_max_chars=1024)
    context = make_context(source, settings=settings)
    update = make_update(text=f"/{kind} generate")

    await command(update, context)

    [(_, kwargs)] = update.message.calls_to(send)
    if kind == "html":
        assert kwargs["document"].getvalue().decode("utf-8") == source
    else:
        assert kwargs["photo"].getvalue().startswith(b"\x89PNG")
    receipt = json.loads(context.chat_message_history[-1].content)
    assert receipt["status"] == "delivered"
    assert receipt[kind] == source[:64]
    assert receipt["source_truncated"] is True
    assert receipt["source_chars"] == len(source)
    prompt = "\n".join(message.content for message in context.bot_llm.received[0])
    assert str(getattr(settings, f"{kind}_max_source_chars")) in prompt


@pytest.mark.parametrize("command", [code_cmd, svg_cmd, html_cmd])
async def test_configured_source_caps_reject_oversized_artifacts(make_context, make_settings, make_update, command):
    kind = command.__name__.removesuffix("_cmd")
    settings = make_settings(**{f"{kind}_max_source_chars": 31})
    context = make_context("x" * 32, settings=settings)
    update = make_update(text=f"/{kind} generate")

    await command(update, context)

    assert not any(update.message.calls_to(method) for method in ("reply_markdown_v2", "reply_document", "reply_photo"))
    assert "31-character source limit" in update.message.texts("reply_text")[-1]


@pytest.mark.parametrize("command", [code_cmd, svg_cmd, html_cmd])
async def test_generator_reserves_output_space_before_invoking(make_context, make_settings, make_update, command):
    kind = command.__name__.removesuffix("_cmd")
    context = make_context("unused", settings=make_settings(generation={kind: {"max_output_tokens": 7500}}))
    update = make_update(text=f"/{kind} " + "a" * 3800)

    await command(update, context)

    assert context.bot_llm.call_count == 0
    assert "context window" in update.message.texts("reply_text")[-1]


async def test_svg_repairs_are_checked_against_the_remaining_input_budget(make_context, make_settings, make_update):
    settings = make_settings(generation={"svg": {"max_output_tokens": 7500}})
    context = make_context("x" * 3100, VALID_SVG, settings=settings)
    update = make_update(text="/svg a small square")

    await svg_cmd(update, context)

    assert context.bot_llm.call_count == 1
    assert "SVG repair no longer fits" in update.message.texts("reply_text")[-1]


async def test_html_cmd_does_not_regenerate_a_rejected_delivery(make_context, make_update):
    context = make_context("first page", "second page")
    update = make_update(text="/html a page", fail_times=1)

    await html_cmd(update, context)

    assert len(update.message.calls_to("reply_document")) == 1
    assert context.bot_llm.call_count == 1
    assert json.loads(context.chat_message_history[-1].content)["status"] == "delivery_failed"


async def test_html_cmd_records_generated_source_when_delivery_fails(make_context, make_update):
    context = make_context("a", "b", "c")
    update = make_update(text="/html a page", fail_times=1)

    await html_cmd(update, context)

    assert len(update.message.calls_to("reply_document")) == 1
    assert json.loads(context.chat_message_history[-1].content)["html"] == "a"
    assert "reply_document failed" in update.message.texts("reply_text")[-1]


async def test_svg_cmd_sends_png_photo(make_context, make_update):
    context = make_context(VALID_SVG)
    update = make_update(text="/svg a red square")

    await svg_cmd(update, context)

    _, kwargs = update.message.calls_to("reply_photo")[0]
    photo = kwargs["photo"]
    assert isinstance(photo, BytesIO)
    assert photo.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


async def test_svg_cmd_scales_to_configured_size(make_context, make_update):
    context = make_context(VALID_SVG)
    update = make_update(text="/svg a red square")

    await svg_cmd(update, context)

    _, kwargs = update.message.calls_to("reply_photo")[0]
    with Image.open(BytesIO(kwargs["photo"].getvalue())) as image:
        assert image.size == (context.chat_svg_size * 2, context.chat_svg_size * 2)


async def test_svg_cmd_retries_invalid_output(make_context, make_update):
    context = make_context("not an svg", "still not svg", VALID_SVG)
    update = make_update(text="/svg a red square")

    await svg_cmd(update, context)

    assert context.bot_llm.call_count == 3
    assert len(update.message.calls_to("reply_photo")) == 1


async def test_svg_cmd_gives_up_after_three_attempts(make_context, make_update):
    context = make_context("nope", "nope", "nope")
    update = make_update(text="/svg a red square")

    await svg_cmd(update, context)

    assert update.message.calls_to("reply_photo") == []
    assert update.message.texts("reply_text")[-1] == "Failed to generate valid SVG snippet."


@pytest.mark.parametrize("command", ["/code", "/html", "/svg"])
async def test_commands_without_prompt(command, make_context, make_update):
    context = make_context("unused")
    update = make_update(text=command)

    module = {"/code": code_cmd, "/html": html_cmd, "/svg": svg_cmd}[command]
    await module(update, context)

    assert update.message.texts("reply_text") == ["No prompt provided."]
