"""Request-local generation settings and deadlines."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from .settings import GenerationControls


@asynccontextmanager
async def closing_stream(stream: AsyncIterator):
    """Close even if the consumer exits between chunks."""
    try:
        yield stream
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


def _rejects_completion_token_parameter(error: Exception) -> bool:
    if getattr(error, "status_code", None) not in {400, 422}:
        return False
    body = getattr(error, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    details = body if isinstance(body, dict) else {}
    param = details.get("param")
    if param not in (None, "max_completion_tokens"):
        return False
    if param == "max_completion_tokens" and details.get("code") in ("unsupported_parameter", "unknown_parameter"):
        return True
    text = str(details.get("message") or error).lower()
    return "max_completion_tokens" in text and any(
        marker in text
        for marker in (
            "unsupported",
            "unknown",
            "unrecognized",
            "unexpected",
            "not supported",
            "not allowed",
            "use max_tokens",
        )
    )


@dataclass(frozen=True)
class GenerationRequest:
    model: Runnable
    controls: GenerationControls
    legacy_cap_model: Runnable | None = None

    async def ainvoke(self, messages: list[BaseMessage]) -> BaseMessage:
        async with asyncio.timeout(self.controls.timeout):
            try:
                return await self.model.ainvoke(messages)
            except Exception as error:
                if self.legacy_cap_model is None or not _rejects_completion_token_parameter(error):
                    raise
                return await self.legacy_cap_model.ainvoke(messages)

    def astream(self, messages: list[BaseMessage]) -> AsyncGenerator[BaseMessage, None]:
        stream = self._stream(messages)
        return stream if self.controls.timeout is None else _stream_with_deadline(stream, self.controls.timeout)

    async def _stream(self, messages: list[BaseMessage]) -> AsyncGenerator[BaseMessage, None]:
        started = False
        try:
            async with closing_stream(self.model.astream(messages)) as stream:
                async for chunk in stream:
                    started = True
                    yield chunk
        except Exception as error:
            if started or self.legacy_cap_model is None or not _rejects_completion_token_parameter(error):
                raise
            async with closing_stream(self.legacy_cap_model.astream(messages)) as stream:
                async for chunk in stream:
                    yield chunk


async def _stream_with_deadline(
    stream: AsyncIterator[BaseMessage], timeout: float
) -> AsyncGenerator[BaseMessage, None]:
    """Bound the producer even if Telegram stalls while consuming a chunk."""
    queue: asyncio.Queue[BaseMessage] = asyncio.Queue(maxsize=1)
    ready = asyncio.Event()

    async def read() -> None:
        async with closing_stream(stream):
            async with asyncio.timeout(timeout):
                async for chunk in stream:
                    await queue.put(chunk)
                    ready.set()

    reader = asyncio.create_task(read())
    reader.add_done_callback(lambda _: ready.set())
    try:
        while True:
            if not queue.empty():
                # Keep chunks received before the deadline even if the
                # producer timed out while the consumer was busy.
                yield queue.get_nowait()
            elif reader.done():
                await reader
                return
            else:
                ready.clear()
                await ready.wait()
    finally:
        if not reader.done():
            reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
