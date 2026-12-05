"""Contracts for per-request model settings and deadlines."""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk
from langchain_ollama import ChatOllama

from sector_ai.generation import GenerationRequest
from sector_ai.settings import GenerationControls


async def test_generation_timeout_cancels_the_model_call():
    closed = asyncio.Event()

    async def invoke(_messages):
        try:
            await asyncio.Future()
        finally:
            closed.set()

    request = GenerationRequest(SimpleNamespace(ainvoke=invoke), GenerationControls(timeout=0.01))

    with pytest.raises(TimeoutError):
        await request.ainvoke([])
    assert closed.is_set()


async def test_generation_timeout_closes_a_stalled_stream_after_delivering_a_chunk():
    closed = asyncio.Event()
    first = AIMessageChunk(content="partial")

    async def stream(_messages):
        try:
            yield first
            await asyncio.Future()
        finally:
            closed.set()

    request = GenerationRequest(SimpleNamespace(astream=stream), GenerationControls(timeout=0.1))
    output = request.astream([])

    assert await anext(output) == first
    with pytest.raises(TimeoutError):
        await anext(output)
    assert closed.is_set()


async def test_stream_deadline_does_not_cancel_the_consumer_or_reset_between_chunks():
    async def stream(_messages):
        yield AIMessageChunk(content="first")
        yield AIMessageChunk(content="second")

    request = GenerationRequest(SimpleNamespace(astream=stream), GenerationControls(timeout=0.01))
    output = request.astream([])

    assert (await anext(output)).content == "first"
    # Simulate Telegram work between model reads.
    await asyncio.sleep(0.02)
    with pytest.raises(TimeoutError):
        await anext(output)


@pytest.mark.parametrize(("reasoning", "expected"), [("off", False), ("on", True), ("low", "low")])
def test_native_ollama_cap_keeps_other_model_options(make_context, make_settings, reasoning, expected):
    context = make_context(
        settings=make_settings(
            llm_provider="ollama",
            generation={"chat": {"reasoning": reasoning, "max_output_tokens": 512}},
        )
    )
    model = ChatOllama(model="local", temperature=0.7, num_ctx=8192)
    request = context.generation_request(model, "chat")

    params = request.model.bound._chat_params([], **request.model.kwargs)
    assert params["think"] == expected
    assert params["options"] == {"num_predict": 512, "temperature": 0.7, "num_ctx": 8192}
    original = model._chat_params([])
    assert original["think"] is None
    assert original["options"] == {"temperature": 0.7, "num_ctx": 8192}
