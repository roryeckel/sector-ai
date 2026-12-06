"""Tests for context compaction and summary injection."""

import logging
import re
from datetime import UTC, datetime
from itertools import repeat
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models import BaseChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from telegram.error import NetworkError

from sector_ai.admin import compact_cmd
from sector_ai.artifacts import ARTIFACT_SOURCE, ArtifactSource
from sector_ai.chat import chat_cmd, handle_chat


class ExplodingModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "exploding"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("model unavailable")


class RefusingModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "refusing"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        refusal = AIMessage(content=[{"type": "refusal", "refusal": "I cannot summarize that."}])
        return ChatResult(generations=[ChatGeneration(message=refusal)])


def _fill(context, count: int, size: int = 0) -> None:
    suffix = "x" * size
    for i in range(count):
        context.chat_message_history.append(HumanMessage(name="alice", content=f"alice: message {i} {suffix}"))


async def test_short_history_is_not_compacted(make_context, monkeypatch):
    context = make_context("summary")
    _fill(context, 8)
    count = AsyncMock(return_value=10_000)
    monkeypatch.setattr(context, "count_context_tokens", count)

    assert await context.maybe_compact() is False
    count.assert_not_awaited()


async def test_artifact_cap_preserves_all_receipts_in_an_oversized_batch(make_context, make_settings, monkeypatch):
    monkeypatch.setattr("sector_ai.sector_context.MAX_RETAINED_ARTIFACT_CHARS", 100)
    context = make_context(settings=make_settings(compaction_enabled=False))
    entries = [
        HumanMessage(content="Make two pages"),
        AIMessage(
            content="",
            tool_calls=[{"name": "generate_html", "args": {}, "id": identifier} for identifier in ("a", "b")],
        ),
        *[
            ToolMessage(
                content=f"excerpt-{i}",
                tool_call_id=identifier,
                additional_kwargs={ARTIFACT_SOURCE: ArtifactSource("html", i, str(i) * 75)},
            )
            for i, identifier in enumerate(("a", "b"), start=1)
        ],
    ]
    context.chat_message_history = list(entries)

    assert await context.maybe_compact() is False
    history = context.chat_message_history
    assert [entry.content for entry in history] == [entry.content for entry in entries]
    assert [entry.tool_call_id for entry in history[2:]] == ["a", "b"]
    assert ARTIFACT_SOURCE not in history[2].additional_kwargs
    assert len(history[3].additional_kwargs[ARTIFACT_SOURCE].source) == 75


async def test_a_small_history_still_resolves_the_window(make_context, monkeypatch):
    context = make_context("summary")
    _fill(context, 9)
    lookup = AsyncMock(return_value=262144)
    monkeypatch.setattr(context, "get_context_length", lookup)

    assert await context.maybe_compact() is False
    lookup.assert_awaited_once()


async def test_history_below_the_threshold_is_not_compacted(make_context, monkeypatch):
    context = make_context("summary")
    _fill(context, 10, size=150)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=1000))
    count = AsyncMock(return_value=500)
    monkeypatch.setattr(context, "count_context_tokens", count)

    assert await context.maybe_compact() is False
    assert len(context.chat_message_history) == 10
    assert context.context_summary == ""
    count.assert_awaited_once()


async def test_oversized_context_is_not_sent_to_an_inference_counting_probe(make_context, make_settings, monkeypatch):
    context = make_context("short summary", settings=make_settings(context_length=2000))
    _fill(context, 10, size=1200)
    count = AsyncMock(side_effect=AssertionError("An oversized inference probe must not run"))
    monkeypatch.setattr(context, "count_context_tokens", count)

    await context.maybe_compact()

    count.assert_not_awaited()


async def test_large_tool_schemas_alone_do_not_buy_a_counting_probe(make_context, monkeypatch):
    context = make_context("summary")
    _fill(context, 10, size=40)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=8000))
    monkeypatch.setattr(context, "_message_pressure", lambda: False)
    real_estimate = context._estimate_token_count

    def estimate(messages, include_tools=False):
        # Schemas push the full prompt near, but not over, the threshold.
        return real_estimate(messages) + (5000 if include_tools else 0)

    monkeypatch.setattr(context, "_estimate_token_count", estimate)
    count = AsyncMock(side_effect=AssertionError("Tool overhead alone must not probe"))
    monkeypatch.setattr(context, "count_context_tokens", count)

    assert await context.maybe_compact() is False
    count.assert_not_awaited()


async def test_tool_schemas_that_overflow_the_window_still_trim_history(make_context, monkeypatch):
    context = make_context("summary")
    _fill(context, 12, size=40)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=8000))
    monkeypatch.setattr(context, "_message_pressure", lambda: False)
    real_estimate = context._estimate_token_count

    def estimate(messages, include_tools=False):
        # Messages are far below the threshold, but schemas overflow the window.
        return real_estimate(messages) + (9000 if include_tools else 0)

    monkeypatch.setattr(context, "_estimate_token_count", estimate)
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(side_effect=AssertionError("no probe")))
    compact = AsyncMock(return_value={"compacted": True})
    trim = AsyncMock()
    monkeypatch.setattr(context, "compact", compact)
    monkeypatch.setattr(context, "_trim_to_budget", trim)

    assert await context.maybe_compact() is True
    compact.assert_awaited_once()
    trim.assert_awaited_once_with(7200)


async def test_old_messages_are_folded_into_the_summary(make_context, monkeypatch):
    context = make_context("Rory likes teal.")
    _fill(context, 12, size=200)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=1000))
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=900))

    assert await context.maybe_compact() is True

    assert context.context_summary == "Rory likes teal."
    assert len(context.chat_message_history) == 8
    assert context.chat_message_history[-1].content.startswith("alice: message 11")
    assert context.chat_data["context_compaction"]["evicted"] == 4
    # The whole context still changes after a compaction.
    assert "token_count" not in context.chat_data

    sent = context.bot_llm.received[0]
    assert isinstance(sent[0], SystemMessage)
    assert "running memory" in sent[0].content
    assert "alice: message 0" in sent[1].content
    assert "alice: message 4" not in sent[1].content


async def test_compaction_merges_the_previous_summary(make_context, make_settings, monkeypatch):
    context = make_context("merged summary", settings=make_settings(compaction_keep_messages=2))
    context.context_summary = "Rory lives in Ohio."
    _fill(context, 4)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=8192))

    result = await context.compact()

    assert result["compacted"] is True
    assert result["evicted"] == 2
    assert len(context.chat_message_history) == 2
    sent = context.bot_llm.received[0]
    assert "Rory lives in Ohio." in sent[1].content
    assert "alice: message 1" in sent[1].content


@pytest.mark.parametrize(
    ("provider", "disable_reasoning", "output_cap", "expected"),
    [
        ("openai", False, 0, {}),
        ("openai", True, 0, {"extra_body": {"reasoning_effort": "none"}}),
        ("openai", False, 1536, {"extra_body": {"max_completion_tokens": 1536}}),
        ("ollama", False, 0, {}),
        ("ollama", True, 1536, {"reasoning": False, "options": {"num_predict": 1536}}),
    ],
)
async def test_compaction_generation_settings_are_request_local(
    make_context, make_settings, fake_model, provider, disable_reasoning, output_cap, expected
):
    settings = make_settings(
        llm_provider=provider,
        prompt_cache_mode="off",
        compaction_keep_messages=1,
        compaction_disable_reasoning=disable_reasoning,
        compaction_max_output_tokens=output_cap,
    )
    context = make_context(model=fake_model("summary", "normal reply"), settings=settings)
    _fill(context, 3)

    assert (await context.compact())["summary"] == "summary"
    await context.bind_cache(context.bot_llm, "chat").ainvoke([HumanMessage(content="normal prompt")])

    compact_args, reply_args = context.bot_llm.received_kwargs
    generation_keys = {"extra_body", "reasoning", "options"}
    assert {key: compact_args[key] for key in generation_keys & compact_args.keys()} == expected
    assert not (generation_keys & reply_args.keys())


async def test_compaction_generation_settings_keep_request_cache_fields(make_context, make_settings):
    settings = make_settings(
        llm_provider="openai",
        prompt_cache_mode="openrouter",
        compaction_keep_messages=1,
        compaction_max_output_tokens=4096,
        generation={"compaction": {"reasoning": "off", "max_output_tokens": 2048}},
    )
    context = make_context("summary", settings=settings)
    _fill(context, 3)
    extra_body = context.cache_request_options("compaction")["extra_body"]

    await context.compact()

    assert context.bot_llm.received_kwargs[0]["extra_body"] == {
        **extra_body,
        "reasoning_effort": "none",
        "max_completion_tokens": 2048,
    }


def test_compaction_reserves_space_for_the_configured_output_cap(make_context, make_settings):
    default = make_context("unused")
    capped = make_context("unused", settings=make_settings(generation={"compaction": {"max_output_tokens": 1536}}))
    # Besides the output reserve, the capped version needs room for its
    # instructions to produce a digest that stops before the actual cap.
    assert default._chunk_capacity(8192, "", 4000) - capped._chunk_capacity(8192, "", 4000) >= 536
    assert "at most 768 tokens" in capped._compaction_system_prompt(4000)


async def test_an_oversized_transcript_is_summarized_in_chunks(make_context, make_settings, fake_model, monkeypatch):
    settings = make_settings(compaction_keep_messages=1)
    context = make_context(model=fake_model("first", "second"), settings=settings)
    for _ in range(5):
        context.chat_message_history.append(HumanMessage(content="x" * 3000))
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=4000))

    result = await context.compact()

    assert result["compacted"] is True
    assert result["summary"] == "second"
    assert context.bot_llm.call_count == 2
    assert "first" in context.bot_llm.received[1][1].content


def test_take_summary_chunk_stops_at_the_limit():
    from sector_ai.sector_context import SectorContext

    messages = [HumanMessage(content="x" * 40) for _ in range(5)]

    chunk, rest = SectorContext._take_summary_chunk(messages, limit=30)

    assert len(chunk) == 3
    assert rest == messages[3:]


def test_take_summary_chunk_splits_a_single_oversized_message():
    from sector_ai.sector_context import SectorContext

    chunk, rest = SectorContext._take_summary_chunk([HumanMessage(content="x" * 400)], limit=20)

    assert len(chunk) == 1
    assert len(chunk[0].content) == 80
    assert len(rest) == 4
    assert chunk[0].content + "".join(message.content for message in rest) == "x" * 400


async def test_a_single_message_cannot_be_compacted(make_context):
    context = make_context("summary")
    _fill(context, 1)

    result = await context.compact()

    assert result["compacted"] is False
    assert context.bot_llm.call_count == 0


async def test_output_capped_chunk_is_retried_without_committing_a_partial_summary(make_context, make_settings):
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="incomplete", response_metadata={"finish_reason": "length"}),
                AIMessage(content="first complete summary", response_metadata={"finish_reason": "stop"}),
                AIMessage(content="second complete summary", response_metadata={"finish_reason": "stop"}),
            ]
        )
    )
    context = make_context(model=model, settings=make_settings(context_length=8192, compaction_keep_messages=1))
    _fill(context, 3, size=200)
    latest = context.chat_message_history[-1]

    result = await context.compact()

    assert result["summary"] == "second complete summary"
    assert result["evicted"] == 2
    assert context.chat_message_history == [latest]
    assert context.context_summary == "second complete summary"


async def test_failed_manual_compaction_leaves_transcript_and_previous_summary_untouched(
    make_context, make_settings, make_update, monkeypatch
):
    model = GenericFakeChatModel(
        messages=repeat(AIMessage(content="partial", response_metadata={"finish_reason": "length"}))
    )
    settings = make_settings(context_length=8192, compaction_keep_messages=1, admin_usernames=["ex0dus"])
    context = make_context(model=model, settings=settings)
    _fill(context, 6, size=400)
    before = list(context.chat_message_history)
    context.context_summary = "Previous complete summary."
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=900))
    update = make_update(text="/compact", username="ex0dus")

    await compact_cmd(update, context)

    assert "history was left unchanged" in update.message.shown()[0]
    assert context.chat_message_history == before
    assert context.context_summary == "Previous complete summary."
    assert "context_compaction" not in context.conversation_data


async def test_summary_failure_keeps_the_transcript_when_it_fits(make_context, monkeypatch):
    context = make_context(model=ExplodingModel())
    _fill(context, 12, size=250)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=2000))
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=1800))

    assert await context.maybe_compact() is False
    assert len(context.chat_message_history) == 12
    assert context.context_summary == ""


async def test_summary_failure_drops_messages_when_the_request_cannot_fit(make_context, monkeypatch):
    context = make_context(model=ExplodingModel())
    _fill(context, 12, size=300)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=1000))
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=900))

    assert await context.maybe_compact() is False
    assert len(context.chat_message_history) < 12
    assert context.context_summary == ""


async def test_trimming_keeps_history_if_even_the_newest_message_does_not_fit(make_context):
    context = make_context("unused")
    _fill(context, 3, size=3000)
    history = list(context.chat_message_history)
    context.context_summary = "Previous summary."

    await context._trim_to_budget(200)

    assert context.chat_message_history == history
    assert context.context_summary == "Previous summary."


async def test_a_long_summary_is_truncated(make_context, make_settings, monkeypatch):
    settings = make_settings(compaction_keep_messages=2, compaction_summary_max_chars=200)
    context = make_context("x" * 500, settings=settings)
    _fill(context, 4)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=8192))

    await context.compact()

    assert len(context.context_summary) == 200


async def test_compaction_trace_correlates_request_and_actual_output_without_text(
    make_context,
    make_settings,
    fake_model,
    caplog,
):
    summary = "private summary " * 20
    model = fake_model(
        summary,
        usage_metadata={
            "input_tokens": 700,
            "output_tokens": 250,
            "total_tokens": 950,
            "output_token_details": {"reasoning": 150},
        },
    )
    context = make_context(
        model=model, settings=make_settings(compaction_keep_messages=1, compaction_summary_max_chars=200)
    )
    _fill(context, 3)

    with caplog.at_level(logging.DEBUG, logger="sector_ai.sector_context"):
        await context.compact()

    request = next(line for line in caplog.messages if line.startswith("Compaction request trace="))
    response = next(line for line in caplog.messages if line.startswith("Compaction response trace="))
    trace = re.search(r"trace=(\w+/1)", request).group(1)
    assert f"trace={trace}" in response
    assert "estimated_input_tokens=" in request
    assert "summary_char_target=200" in request
    assert f"visible_chars={len(summary)}" in response
    assert "'reasoning_tokens': 150" in response
    assert "alice: message" not in request
    assert "private summary" not in response
    assert len(context.context_summary) == 200


async def test_failed_compaction_trace_reports_elapsed_time_without_error_body(make_context, caplog):
    context = make_context(model=ExplodingModel())
    _fill(context, 12)

    with caplog.at_level(logging.DEBUG, logger="sector_ai.sector_context"), pytest.raises(RuntimeError):
        await context.compact()

    failure = next(line for line in caplog.messages if line.startswith("Compaction request failed trace="))
    assert "elapsed_ms=" in failure
    assert "error_type=RuntimeError" in failure
    assert "model unavailable" not in failure


async def test_the_summary_is_injected_after_the_system_prompt(make_context, make_settings, _update):
    settings = make_settings(streaming_interval_sec=999, streaming_chunk_size=999_999)
    context = make_context("fresh reply", settings=settings)
    context.context_summary = "Rory likes teal."

    await chat_cmd(_update(), context)

    sent = context.bot_llm.received[0]
    assert [type(message) for message in sent] == [
        SystemMessage,
        SystemMessage,
        SystemMessage,
        HumanMessage,
        SystemMessage,
    ]
    assert "observed data" in sent[1].content
    assert sent[2].content == "Summary of the earlier conversation:\nRory likes teal."
    assert sent[3].content.endswith("testuser: hello")
    assert "current_time_utc" in sent[4].content


async def test_handle_chat_compacts_before_replying(make_context, make_settings, fake_model, monkeypatch, _update):
    settings = make_settings(streaming_interval_sec=999, streaming_chunk_size=999_999)
    context = make_context(model=fake_model("compacted summary", "fresh reply"), settings=settings)
    _fill(context, 12, size=200)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=1000))
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=900))

    await handle_chat(_update(), context)

    assert context.context_summary == "compacted summary"
    # The static context note and system prompt add overhead, so this tight
    # synthetic budget keeps only a few messages; the count shifts as prompts
    # grow, so assert that compaction happened and the reply was appended.
    assert 2 <= len(context.chat_message_history) < 12
    assert isinstance(context.chat_message_history[-1], AIMessage)

    reply_prompt = context.bot_llm.received[-1]
    assert isinstance(reply_prompt[1], SystemMessage)
    assert any("compacted summary" in item.content for item in reply_prompt if isinstance(item, SystemMessage))


async def test_a_failed_delivery_does_not_regenerate(make_context, make_settings, fake_model, monkeypatch, _update):
    monkeypatch.setattr("sector_ai.retry.asyncio.sleep", AsyncMock())
    settings = make_settings(streaming_interval_sec=999, streaming_chunk_size=999_999)
    context = make_context(model=fake_model("first answer", "second answer"), settings=settings)
    update = _update()
    update.message.reply_text = AsyncMock(side_effect=NetworkError("502"))

    await handle_chat(update, context)

    assert context.chat_message_history == []
    # A streamed generation records itself in _stream and in _generate; the
    # delivery failure must not start another one.
    assert len(context.bot_llm.received) == 2


async def test_typing_is_shown_before_compaction(make_context, make_update, monkeypatch):
    context = make_context("reply")
    update = make_update(text="/chat hello")
    seen = {}

    async def compact():
        seen["typing"] = update.message.typing_count()
        seen["posted"] = update.message.shown()
        return False

    monkeypatch.setattr(context, "maybe_compact", compact)

    await handle_chat(update, context)

    # Folding a long transcript is another model call; the chat shows typing
    # meanwhile, without posting a placeholder message.
    assert seen["typing"] >= 1
    assert seen["posted"] == []


async def test_clear_history_drops_the_summary(make_context):
    context = make_context("unused")
    _fill(context, 3)
    context.context_summary = "old summary"
    context.chat_data["token_count"] = {"tokens": 42}

    context.clear_history()

    assert context.chat_message_history == []
    assert context.context_summary == ""
    assert "context_compaction" not in context.chat_data
    assert "token_count" not in context.chat_data


async def test_a_tail_that_still_does_not_fit_is_trimmed(make_context, make_settings, fake_model, monkeypatch):
    settings = make_settings(compaction_keep_messages=4, generation={"chat": {"max_output_tokens": 1200}})
    context = make_context(model=fake_model("first", "second"), settings=settings)
    for _ in range(10):
        context.chat_message_history.append(HumanMessage(content="x" * 3000))
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=4000))
    monkeypatch.setattr(context, "count_context_tokens", AsyncMock(return_value=3800))

    assert await context.maybe_compact() is True
    # Four kept messages at ~750 tokens each cannot fit once the summary and
    # prompt overhead are counted.
    assert len(context.chat_message_history) < 4
    assert context.context_summary == "second"


async def test_a_refusal_is_not_saved_as_a_summary(make_context, monkeypatch):
    context = make_context(model=RefusingModel())
    _fill(context, 10)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=8192))

    with pytest.raises(RuntimeError, match="refused"):
        await context.compact()

    assert len(context.chat_message_history) == 10
    assert context.context_summary == ""


def test_passive_messages_respect_the_cap(make_context, make_settings):
    context = make_context(settings=make_settings(compaction_max_messages=5))

    for i in range(12):
        context.save_user_message(SimpleNamespace(text=f"hello {i}", from_user=SimpleNamespace(username="alice")))

    assert len(context.chat_message_history) == 5
    assert context.chat_message_history[-1].content == "alice: hello 11"


def test_zero_message_cap_keeps_everything_for_the_token_guardrail(make_context, make_settings):
    context = make_context(settings=make_settings(compaction_max_messages=0))

    for i in range(12):
        context.save_user_message(SimpleNamespace(text=f"hello {i}", from_user=SimpleNamespace(username="alice")))

    assert len(context.chat_message_history) == 12


async def test_a_failed_count_pressure_summary_does_not_trim_a_small_transcript(
    make_context, make_settings, monkeypatch
):
    context = make_context(
        model=ExplodingModel(),
        settings=make_settings(compaction_max_messages=5, compaction_keep_messages=1),
    )
    _fill(context, 4)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=100000))

    assert await context.maybe_compact() is False
    assert len(context.chat_message_history) == 4


async def test_message_pressure_compacts_before_the_cap(make_context, make_settings, fake_model, monkeypatch):
    context = make_context(
        model=fake_model("summary"),
        settings=make_settings(compaction_max_messages=5, compaction_keep_messages=1),
    )
    _fill(context, 4)
    monkeypatch.setattr(context, "get_context_budget", AsyncMock(return_value=100000))
    count = AsyncMock(side_effect=AssertionError("message pressure should not probe tokens"))
    monkeypatch.setattr(context, "count_context_tokens", count)

    assert await context.maybe_compact() is True
    assert context.context_summary == "summary"
    assert len(context.chat_message_history) == 1
    count.assert_not_awaited()


async def test_disabling_compaction_only_enforces_the_cap(make_context, make_settings):
    context = make_context("summary", settings=make_settings(compaction_enabled=False, compaction_max_messages=5))
    _fill(context, 8)

    assert await context.maybe_compact() is False
    assert len(context.chat_message_history) == 5
    assert context.context_summary == ""


@pytest.fixture
def _update():
    def make(text="/chat hello"):
        message = SimpleNamespace(
            text=text,
            from_user=SimpleNamespace(username="testuser"),
            date=datetime.now(UTC),
            reply_text=AsyncMock(),
            edit_text=AsyncMock(),
            reply_chat_action=AsyncMock(return_value=True),
            reply_to_message=None,
        )
        return SimpleNamespace(message=message, effective_message=message, effective_user=message.from_user)

    return make
