"""Contracts for per-request model settings and deadlines."""

import asyncio
import json
from types import SimpleNamespace

import httpx2
import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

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


async def test_stream_deadline_closes_a_blocked_producer_but_preserves_its_buffer():
    closed = asyncio.Event()

    async def stream(_messages):
        try:
            for part in ("first", "buffered", "blocked"):
                yield AIMessageChunk(content=part)
        finally:
            closed.set()

    request = GenerationRequest(SimpleNamespace(astream=stream), GenerationControls(timeout=0.1))
    output = request.astream([])

    assert (await anext(output)).content == "first"
    # The consumer stalls; the full queue must not keep the reader open.
    await asyncio.wait_for(closed.wait(), timeout=1)
    assert (await anext(output)).content == "buffered"
    with pytest.raises(TimeoutError):
        await anext(output)


@pytest.mark.parametrize("backend", ["modern", "rejects_modern", "ignores_modern"])
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_generation_caps_on_wire(make_context, make_settings, backend, stream):
    payloads = []

    async def server(request):
        payload = json.loads(request.content)
        payloads.append(payload)
        if backend == "rejects_modern" and "max_completion_tokens" in payload:
            return httpx2.Response(
                400,
                json={
                    "error": {
                        "message": "Unknown parameter: max_completion_tokens",
                        "param": "max_completion_tokens",
                        "code": "unknown_parameter",
                    }
                },
            )
        # Ollama's compatible endpoint accepts the modern parameter but only
        # enforces the cap when the request used max_tokens.
        cap = "max_completion_tokens" if backend == "modern" else "max_tokens"
        content = "ok" if payload.get(cap) == 512 else "uncapped"
        common = {"id": "artifact-test", "created": 0, "model": "test-model"}
        if payload.get("stream"):
            frames = [
                {"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ]
            body = "".join(
                "data: " + json.dumps({**common, "object": "chat.completion.chunk", "choices": [choice]}) + "\n\n"
                for choice in frames
            )
            return httpx2.Response(200, text=body + "data: [DONE]\n\n", headers={"Content-Type": "text/event-stream"})
        return httpx2.Response(
            200,
            json={
                **common,
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            },
        )

    settings = make_settings(
        llm_provider="openai",
        openai_output_token_parameter="max_tokens" if backend == "ignores_modern" else "max_completion_tokens",
        generation={"chat": {"reasoning": "low", "max_output_tokens": 512}},
    )
    context = make_context(settings=settings)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(server)) as client:
        model = ChatOpenAI(
            model="test-model",
            api_key="test",
            base_url="https://example.test/v1",
            http_async_client=client,
            use_responses_api=False,
            max_retries=0,
        )
        request = context.generation_request(model, "chat")
        prompt = [HumanMessage(content="hello")]
        if stream:
            assert "".join(chunk.content for chunk in [chunk async for chunk in request.astream(prompt)]) == "ok"
        else:
            assert (await request.ainvoke(prompt)).content == "ok"

    expected = {
        "modern": [{"max_completion_tokens": 512}],
        "rejects_modern": [{"max_completion_tokens": 512}, {"max_tokens": 512}],
        "ignores_modern": [{"max_tokens": 512}],
    }
    assert [
        {key: value for key, value in payload.items() if key in {"max_tokens", "max_completion_tokens"}}
        for payload in payloads
    ] == expected[backend]
    assert all(payload["reasoning_effort"] == "low" for payload in payloads)


@pytest.mark.parametrize("already_streamed", [False, True])
async def test_stream_never_retries_after_output_or_an_unrelated_error(already_streamed):
    class Rejected(ValueError):
        status_code = 400

    async def primary(_):
        if already_streamed:
            yield AIMessageChunk(content="partial")
            raise Rejected("Unknown parameter: max_completion_tokens")
        raise Rejected("Unrelated validation error")

    async def legacy(_):
        pytest.fail("unsafe retry")
        yield  # pragma: no cover

    request = GenerationRequest(SimpleNamespace(astream=primary), GenerationControls(), SimpleNamespace(astream=legacy))
    output = request.astream([])
    if already_streamed:
        assert (await anext(output)).content == "partial"
    with pytest.raises(Rejected):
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
