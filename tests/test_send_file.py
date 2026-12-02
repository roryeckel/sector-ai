"""The send_file tool: validated generated files delivered as documents."""

import asyncio
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest, NetworkError

from sector_ai.capabilities import builtin_tools, deliver_file, outbound_filename, send_file_type


@pytest.fixture
def file_context(make_context, make_settings):
    context = make_context(
        "Done.",
        settings=make_settings(
            context_length=16384,
            streaming_interval_sec=999,
            streaming_chunk_size=999999,
        ),
    )
    return context


def send_file_tool(update, context):
    return next(tool for tool in builtin_tools(update, context, context.bot_llm) if tool.name == "send_file")


# --- Argument validation ---------------------------------------------------


def test_outbound_filenames_are_flattened_to_safe_components():
    assert outbound_filename("data.csv") == "data.csv"
    assert outbound_filename("..\\..\\evil.csv") == "evil.csv"
    assert outbound_filename("sub/dir/report.csv") == "report.csv"
    assert outbound_filename("re[port\n].json") == "re port .json"
    assert outbound_filename("re\u202eport.csv") == "re port.csv"
    # Format characters and look-alike brackets cannot survive either.
    assert outbound_filename("re\u200fport.csv") == "re port.csv"
    assert outbound_filename("re［port］.csv") == "re port .csv"
    # Fullwidth slashes normalize to real ones, so they must be split before
    # the name is flattened, not after.
    assert outbound_filename("..／..／etc／passwd.txt") == "passwd.txt"
    assert outbound_filename("a＼b.csv") == "b.csv"
    assert outbound_filename("data\u2215secret.csv") == "secret.csv"
    assert outbound_filename("") is None
    assert outbound_filename("..") is None
    assert outbound_filename(None) is None


def test_only_allowed_extensions_are_deliverable():
    assert send_file_type("data.csv") == "text/csv"
    assert send_file_type("DATA.JSON") == "application/json"
    assert send_file_type("notes.md") == "text/markdown"
    assert send_file_type("readme.txt") == "text/plain"
    assert send_file_type("values.tsv") == "text/tab-separated-values"
    assert send_file_type("report.pdf") is None
    assert send_file_type("script.py") is None
    assert send_file_type(".csv") is None
    assert send_file_type("data") is None


async def test_invalid_arguments_are_errors_without_a_send(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)
    tool = send_file_tool(update, file_context)

    for arguments, error in [
        ({"content": "a,b"}, "filename"),
        ({"filename": "", "content": "a"}, "filename"),
        ({"filename": "report.pdf", "content": "a"}, "filename must end with one of"),
        ({"filename": "data.csv", "content": ""}, "content"),
        ({"filename": "data.csv", "content": None}, "content"),
        ({"filename": "data.csv", "content": "a\x00b"}, "NUL"),
    ]:
        result = await tool.invoke(arguments)
        assert result["status"] == "error"
        assert error in result["error"]
    assert update.message.calls_to("reply_document") == []


async def test_invalid_json_is_rejected_before_any_side_effect(file_context, make_update):
    update = make_update(text="make json", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.json", "content": '{"a": 1'})

    assert result["status"] == "error"
    assert "not valid JSON" in result["error"]
    assert update.message.calls_to("reply_document") == []


async def test_oversized_content_is_rejected(file_context, make_update):
    file_context.settings.send_file_max_chars = 10
    update = make_update(text="make a csv", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.csv", "content": "abcdefghijk"})

    assert result["status"] == "error"
    assert "longer than 10" in result["error"]
    assert update.message.calls_to("reply_document") == []


async def test_unencodable_content_is_a_clean_error(file_context, make_update):
    update = make_update(text="make a file", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.txt", "content": "ok \ud800"})

    assert result["status"] == "error"
    assert "UTF-8" in result["error"]
    assert update.message.calls_to("reply_document") == []


async def test_nonstandard_json_constants_are_rejected(file_context, make_update):
    update = make_update(text="make json", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.json", "content": '{"a": NaN}'})

    assert result["status"] == "error"
    assert "not valid JSON" in result["error"]
    assert update.message.calls_to("reply_document") == []


async def test_deeply_nested_json_is_a_clean_error(file_context, make_update):
    update = make_update(text="make json", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.json", "content": "[" * 20000 + "]" * 20000})

    assert result["status"] == "error"
    assert "nested too deeply" in result["error"]
    assert update.message.calls_to("reply_document") == []


async def test_json_with_a_very_long_integer_is_valid(file_context, make_update):
    """Valid JSON is not rejected by CPython's int/str digit limit."""
    update = make_update(text="make json", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.json", "content": '{"n": ' + "9" * 5000 + "}"})

    assert result["status"] == "delivered"
    assert len(update.message.calls_to("reply_document")) == 1


async def test_non_ascii_content_round_trips(file_context, make_update):
    update = make_update(text="make a file", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "notes.txt", "content": "héllo wörld"})

    assert result["status"] == "delivered"
    [(args, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["document"].getvalue().decode("utf-8") == "héllo wörld"


async def test_a_long_filename_keeps_its_extension(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "x" * 200 + ".csv", "content": "a,b"})

    assert result["status"] == "delivered"
    [(args, kwargs)] = update.message.calls_to("reply_document")
    assert len(kwargs["filename"]) <= 128
    assert kwargs["filename"].endswith(".csv")


def test_the_schema_binds_the_configured_content_limit(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)
    tool = send_file_tool(update, file_context)

    assert tool.schema["function"]["name"] == "send_file"
    properties = tool.schema["function"]["parameters"]["properties"]
    assert properties["content"]["maxLength"] == file_context.settings.send_file_max_chars
    assert properties["filename"]["maxLength"] == 128
    assert tool.marks_side_effects is True


# --- Delivery --------------------------------------------------------------


async def test_a_valid_file_is_delivered_as_a_document(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.csv", "content": "a,b\n1,2\n"})

    assert result["status"] == "delivered"
    assert result["kind"] == "file"
    assert result["filename"] == "data.csv"
    assert result["mime_type"] == "text/csv"
    assert result["characters"] == 8
    assert result["note"] == "Delivered as data.csv in this chat. Do not repeat or restate its contents."
    assert "telegram" in result
    [(args, kwargs)] = update.message.calls_to("reply_document")
    assert kwargs["filename"] == "data.csv"
    assert isinstance(kwargs["document"], BytesIO)
    assert kwargs["document"].getvalue() == b"a,b\n1,2\n"


async def test_delivery_failure_is_reported_not_repeated(file_context, make_update):
    update = make_update(text="make a csv", message_id=11, fail_times=1)
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.csv", "content": "a,b\n"})

    assert result["status"] == "delivery_failed"
    assert "error" in result
    assert "note" not in result


async def test_a_network_failure_is_uncertain(file_context, make_update, monkeypatch):
    update = make_update(text="make a csv", message_id=11)
    update.message.reply_document = AsyncMock(side_effect=NetworkError("connection lost"))
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.csv", "content": "a,b\n"})

    assert result["status"] == "delivery_uncertain"
    assert "do not automatically resend" in result["error"]


async def test_a_bad_request_fails_without_uncertainty(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)
    update.message.reply_document = AsyncMock(side_effect=BadRequest("File too big"))
    tool = send_file_tool(update, file_context)

    result = await tool.invoke({"filename": "data.csv", "content": "a,b\n"})

    assert result["status"] == "delivery_failed"


async def test_a_cancellation_is_persisted_as_uncertain(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)
    update.message.reply_document = AsyncMock(side_effect=asyncio.CancelledError)
    update.message.reply_document.return_value = None
    file_context.conversation_data["active_tool_call_id"] = "call-9"

    with pytest.raises(asyncio.CancelledError):
        await deliver_file("data.csv", "text/csv", "a,b\n", update, file_context)

    interrupted = file_context.conversation_data["interrupted_delivery"]
    assert interrupted["tool_call_id"] == "call-9"
    assert interrupted["result"]["status"] == "delivery_uncertain"
    # The marker survives a cancellation, like deliver_output's does: the
    # agent's interrupt handling clears it once the run is accounted for.
    assert file_context.conversation_data["side_effect_started"] == {"call_id": "call-9"}


async def test_the_tool_is_available_to_the_agent(file_context, make_update):
    update = make_update(text="make a csv", message_id=11)

    names = {tool.name for tool in builtin_tools(update, file_context, file_context.bot_llm)}

    assert "send_file" in names
