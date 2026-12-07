"""Contract tests for /code, /html and /svg: what actually goes out."""

import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from PIL import Image
from telegram import MessageEntity
from telegram.error import NetworkError

from sector_ai.agent import run_agent
from sector_ai.artifacts import ARTIFACT_SOURCE, code_filename, html_filename, source_excerpt
from sector_ai.coding import code_cmd, html_cmd, svg_cmd

VALID_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><rect width="50" height="50" fill="red"/></svg>'
)


@pytest.fixture(autouse=True)
def local_context_budget(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr("sector_ai.sector_context.SectorContext.get_context_budget", AsyncMock(return_value=8192))


def inline_code_calls(update):
    return [(args, kwargs) for args, kwargs in update.message.calls_to("reply_text") if kwargs.get("entities")]


async def test_code_cmd_sends_a_preformatted_entity(make_context, make_update):
    context = make_context("print(1)")
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    [((text,), kwargs)] = inline_code_calls(update)
    assert text == "print(1)"
    assert kwargs["parse_mode"] is None
    assert kwargs["entities"][0].type == MessageEntity.PRE


async def test_code_cmd_reports_a_refusal(make_context, make_update):
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content=[{"type": "refusal", "refusal": "I cannot write that."}])])
    )
    context = make_context(model=model)
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    assert update.message.texts("reply_text")[0] == "I cannot write that."
    assert not inline_code_calls(update)


@pytest.mark.parametrize(
    ("kind", "command", "content", "cap", "send"),
    [
        ("code", code_cmd, "print(1)", 512, "reply_text"),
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
    [("code", code_cmd, "reply_text"), ("svg", svg_cmd, "reply_photo"), ("html", html_cmd, "reply_document")],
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

    assert not (inline_code_calls(update) if kind == "code" else update.message.calls_to(send))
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

    assert not inline_code_calls(update)
    [(_, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["filename"] == filename
    assert kwargs["document"].getvalue().decode("utf-8") == line
    stored = context.chat_message_history[-1]
    assert stored.content.startswith(f"Delivered as {filename}. Source excerpt")
    assert stored.content.split("\n\n", 1)[1] == line[:50]
    assert stored.additional_kwargs[ARTIFACT_SOURCE].source == line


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
    source = 'sample = "`backticks` and \\\\ 🦙"\n'
    code = f"```python\n{source}```"
    context = make_context(f"[[filename: print-one.py]]\n{code}")
    update = make_update(text="/code print one")

    await code_cmd(update, context)

    [((text,), kwargs)] = inline_code_calls(update)
    assert text == source
    assert kwargs["entities"][0].language == "python"
    assert kwargs["entities"][0].length == len(source) + 1  # Emoji occupies two Telegram UTF-16 units.
    assert update.message.calls_to("reply_document") == []
    assert context.chat_message_history[-1].content == source
    assert context.chat_message_history[-1].additional_kwargs[ARTIFACT_SOURCE].source == source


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


def test_source_excerpt_keeps_exact_text_before_cutting(make_settings):
    settings = make_settings(openai_api_key="example-secret", artifact_history_max_chars=9)
    excerpt, truncated = source_excerpt("xyz example-secret tail", settings)
    assert truncated
    assert excerpt == "xyz examp"


async def test_code_cmd_retries_before_succeeding(make_context, make_update):
    context = make_context("first", "second", "third")
    update = make_update(text="/code print one", fail_times=2)

    await code_cmd(update, context)

    assert len(inline_code_calls(update)) == 3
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
async def test_large_artifacts_keep_full_source_beside_the_bounded_receipt(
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
    stored = context.chat_message_history[-1]
    receipt = json.loads(stored.content)
    assert receipt["status"] == "delivered"
    assert receipt[kind] == source[:64]
    assert receipt["source_truncated"] is True
    assert receipt["source_chars"] == len(source)
    assert stored.additional_kwargs[ARTIFACT_SOURCE].source == source
    prompt = "\n".join(message.content for message in context.bot_llm.received[0])
    assert str(getattr(settings, f"{kind}_max_source_chars")) in prompt


@pytest.mark.parametrize(
    ("command", "source"),
    [
        (code_cmd, "# " + "x" * 5000 + "\n# keep-this-tail\n"),
        (html_cmd, "<p>" + "x" * 5000 + "</p><!-- keep-this-tail -->"),
        (svg_cmd, VALID_SVG.replace("</svg>", "<!-- " + "x" * 5000 + " keep-this-tail --></svg>")),
    ],
)
async def test_full_source_is_used_for_direct_replies_not_ordinary_prompts(
    make_context, make_settings, make_update, command, source
):
    settings = make_settings(artifact_history_max_chars=64, agent_tools_enabled=False, compaction_enabled=False)
    context = make_context(source, "I can revise it.", "Here is what I would change.", source, settings=settings)
    kind = command.__name__.removesuffix("_cmd")
    original = make_update(text=f"/{kind} generate", message_id=1)
    delivered = make_update(text=None, message_id=2).message
    delivered.from_user.id = context.bot.id
    for method in ("reply_photo", "reply_document"):
        setattr(original.message, method, AsyncMock(return_value=delivered))
    await command(original, context)

    await run_agent(make_update(text="What did you make?", message_id=3), context, force=True)
    ordinary = context.bot_llm.received[-1]
    assert all("keep-this-tail" not in message.content for message in ordinary)
    assert all(ARTIFACT_SOURCE not in message.additional_kwargs for message in ordinary)

    reply = make_update(text="Which part needs revision?", message_id=4, reply_to_message=delivered)
    await run_agent(reply, context, force=True)
    request = context.bot_llm.received[-1]
    assert any(message.content.endswith("\n\n" + source) for message in request)
    assert all(ARTIFACT_SOURCE not in message.additional_kwargs for message in request)

    revision = make_update(text=f"/{kind} revise this", message_id=5, reply_to_message=delivered)
    await command(revision, context)
    assert any(message.content.endswith("\n\n" + source) for message in context.bot_llm.received[-1])


async def test_full_source_that_does_not_fit_is_not_sent_to_the_model(make_context, make_settings, make_update):
    source = "<p>" + "123" * 8667 + "</p><!-- keep-this-tail -->"
    settings = make_settings(artifact_history_max_chars=64, agent_tools_enabled=False, compaction_enabled=False)
    context = make_context(source, "Please point me to the part you want to change.", settings=settings)
    original = make_update(text="/html generate", message_id=1)
    delivered = make_update(text=None, message_id=2).message
    original.message.reply_document = AsyncMock(return_value=delivered)
    await html_cmd(original, context)
    assert context.chat_message_history[-1].additional_kwargs[ARTIFACT_SOURCE].source == source

    update = make_update(text="Revise this page", message_id=3, reply_to_message=delivered)
    await run_agent(update, context, force=True)

    request = context.bot_llm.received[-1]
    assert all("keep-this-tail" not in message.content for message in request)
    assert any("does not fit this request" in message.content for message in request)
    assert "Please point me" in "".join(update.message.shown())


async def test_full_source_budget_accounts_for_dense_non_ascii_code(make_context, make_settings, make_update):
    source = "# " + "龘" * 4500 + "\n# keep-this-tail"
    context = make_context(source, "pass", settings=make_settings(artifact_history_max_chars=64))
    original = make_update(text="/code document", message_id=1)
    delivered = make_update(text=None, message_id=2).message
    original.message.reply_document = AsyncMock(return_value=delivered)
    await code_cmd(original, context)

    await code_cmd(make_update(text="/code revise", message_id=3, reply_to_message=delivered), context)

    request = context.bot_llm.received[-1]
    assert all("keep-this-tail" not in message.content for message in request)
    assert any("does not fit this request" in message.content for message in request)
    assert any(
        entry.additional_kwargs.get(ARTIFACT_SOURCE).source == source
        for entry in context.chat_message_history
        if ARTIFACT_SOURCE in entry.additional_kwargs
    )


@pytest.mark.parametrize("excerpt_limit", [0, 12])
async def test_retained_source_is_verbatim_and_can_be_disabled_or_cleared(
    make_context, make_settings, make_update, excerpt_limit
):
    secret = "example-secret"
    settings = make_settings(openai_api_key=secret, artifact_history_max_chars=excerpt_limit)
    source = f"<p>{'x' * 1000}</p><!-- {secret} -->"
    context = make_context(source, settings=settings)
    update = make_update(text="/html generate", message_id=1)
    await html_cmd(update, context)
    stored = context.chat_message_history[-1]
    if excerpt_limit:
        assert stored.additional_kwargs[ARTIFACT_SOURCE].source == source
    else:
        assert ARTIFACT_SOURCE not in stored.additional_kwargs
        assert "html" not in json.loads(stored.content)

    context.clear_history()
    assert context.chat_message_history == []


@pytest.mark.parametrize("clear", [True, False])
async def test_inline_code_reply_does_not_restore_discarded_source(make_context, make_settings, make_update, clear):
    source = "print('discarded-code-marker')"
    settings = make_settings(artifact_history_max_chars=64 if clear else 0, agent_tools_enabled=False)
    context = make_context(source, "I need the source.", "What else?", settings=settings)
    original = make_update(text="/code test", message_id=1)
    delivered = make_update(text=source, message_id=2).message
    delivered.from_user = SimpleNamespace(id=context.bot.id, is_bot=True)
    delivered.entities = (MessageEntity(MessageEntity.PRE, 0, len(source)),)
    original.message.reply_text = AsyncMock(return_value=delivered)
    await code_cmd(original, context)
    if clear:
        context.clear_history()
    update = make_update(text="Revise this", message_id=3, reply_to_message=delivered)
    update.message.quote = SimpleNamespace(text=source)
    await run_agent(update, context, force=True)
    assert all("discarded-code-marker" not in message.content for message in context.bot_llm.received[-1])
    await run_agent(make_update(text="Another question", message_id=4), context, force=True)
    assert all("discarded-code-marker" not in message.content for message in context.bot_llm.received[-1])


@pytest.mark.parametrize("command", [code_cmd, svg_cmd, html_cmd])
async def test_configured_source_caps_reject_oversized_artifacts(make_context, make_settings, make_update, command):
    kind = command.__name__.removesuffix("_cmd")
    settings = make_settings(**{f"{kind}_max_source_chars": 31})
    context = make_context("x" * 32, settings=settings)
    update = make_update(text=f"/{kind} generate")

    await command(update, context)

    assert not inline_code_calls(update)
    assert not any(update.message.calls_to(method) for method in ("reply_document", "reply_photo"))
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


async def test_svg_repair_drops_optional_source_before_giving_up(make_context, make_settings, make_update, monkeypatch):
    monkeypatch.setattr("sector_ai.sector_context.SectorContext.get_context_budget", AsyncMock(return_value=4096))
    source = VALID_SVG.replace("</svg>", "<!-- " + "x" * 2000 + " keep-this-tail --></svg>")
    settings = make_settings(artifact_history_max_chars=64, compaction_enabled=False)
    context = make_context(source, "x" * 5000, VALID_SVG, settings=settings)
    original = make_update(text="/svg draw", message_id=1)
    delivered = make_update(text=None, message_id=2).message
    original.message.reply_photo = AsyncMock(return_value=delivered)
    await svg_cmd(original, context)

    update = make_update(text="/svg revise", message_id=3, reply_to_message=delivered)
    await svg_cmd(update, context)
    first, repair = context.bot_llm.received[-2:]
    assert any(message.content.endswith(source) for message in first)
    assert all("keep-this-tail" not in message.content for message in repair)
    assert len(update.message.calls_to("reply_photo")) == 1


async def test_code_delivery_triggers_compaction_for_full_source_pressure(
    make_context, make_settings, make_update, monkeypatch
):
    monkeypatch.setattr("sector_ai.sector_context.MAX_RETAINED_ARTIFACT_CHARS", 6000)
    settings = make_settings(artifact_history_max_chars=16, compaction_max_messages=0, compaction_keep_messages=1)
    first = "# " + "x" * 5000
    second = "# " + "y" * 5000
    context = make_context(first, second, "Two code files generated.", settings=settings)
    await code_cmd(make_update(text="/code first", message_id=1), context)
    await code_cmd(make_update(text="/code second", message_id=2), context)

    assert context.context_summary == "Two code files generated."
    retained = [message.additional_kwargs[ARTIFACT_SOURCE].source for message in context.chat_message_history]
    assert retained == [second]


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
    assert "Telegram rejected" in update.message.texts("reply_text")[-1]


async def test_svg_cmd_sends_png_photo(make_context, make_update):
    context = make_context(VALID_SVG)
    update = make_update(text="/svg a red square")

    await svg_cmd(update, context)

    _, kwargs = update.message.calls_to("reply_photo")[0]
    photo = kwargs["photo"]
    assert isinstance(photo, BytesIO)
    assert photo.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


async def test_svg_checks_for_external_tools_before_generation(make_context, make_settings, make_update):
    context = make_context(VALID_SVG, settings=make_settings(resvg_path="missing-svg-test-tool"))
    update = make_update(text="/svg a red square")

    await svg_cmd(update, context)

    assert context.bot_llm.call_count == 0
    assert not update.message.calls_to("reply_photo")
    assert "SVG renderer is not available" in update.message.texts("reply_text")[-1]


async def test_svg_cmd_scales_longest_edge_to_configured_size(make_context, make_settings, make_update):
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400"><rect width="400" height="100"/></svg>'
    context = make_context(svg, settings=make_settings(default_svg_size=300))
    update = make_update(text="/svg a horizontal bar")

    await svg_cmd(update, context)

    _, kwargs = update.message.calls_to("reply_photo")[0]
    with Image.open(kwargs["photo"]) as image:
        assert image.size == pytest.approx((600, 150), abs=1)


@pytest.mark.parametrize(("width", "height", "expected"), [(2000, 40, (500, 10)), (40, 2000, (10, 500))])
async def test_svg_cmd_sends_extreme_aspect_ratios_as_png_documents(make_context, make_update, width, height, expected):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 60">'
        f'<rect x="-25" y="-30" width="{width}" height="{height}" fill="red"/></svg>'
    )
    context = make_context(svg)
    update = make_update(text="/svg a very thin bar")

    await svg_cmd(update, context)

    assert not update.message.calls_to("reply_photo")
    [(_, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["filename"] == "Drawing.png"
    with Image.open(kwargs["document"]) as image:
        assert image.format == "PNG"
        assert image.size == pytest.approx(expected, abs=1)
    entry = context.chat_message_history[-1]
    assert entry.additional_kwargs[ARTIFACT_SOURCE].source == svg
    receipt = json.loads(entry.content)
    assert receipt["status"] == "delivered"
    assert "Drawing.png" in receipt["note"]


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
