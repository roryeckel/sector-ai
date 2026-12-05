"""Request-local generation settings and deadlines."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from .settings import GenerationControls


@dataclass(frozen=True)
class GenerationRequest:
    model: Runnable
    controls: GenerationControls

    async def ainvoke(self, messages: list[BaseMessage]) -> BaseMessage:
        async with asyncio.timeout(self.controls.timeout):
            return await self.model.ainvoke(messages)

    def astream(self, messages: list[BaseMessage]) -> AsyncIterator[BaseMessage]:
        stream = self.model.astream(messages)
        return stream if self.controls.timeout is None else _stream_with_deadline(stream, self.controls.timeout)


async def _stream_with_deadline(stream: AsyncIterator[BaseMessage], timeout: float) -> AsyncIterator[BaseMessage]:
    """Use one deadline for the stream without timing out the consumer's work."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        while True:
            if loop.time() >= deadline:
                raise TimeoutError
            try:
                async with asyncio.timeout_at(deadline):
                    chunk = await anext(stream)
            except StopAsyncIteration:
                return
            yield chunk
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()
