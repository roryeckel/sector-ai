"""Protocol-safe conversation history shared by commands and the graph.

Tool calls and their results are indivisible when trimming history. Text-only
models and summarizers receive an attributed projection, not orphan tool roles.
"""

import json
from contextlib import nullcontext
from functools import partial, wraps

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .chat_metadata import is_message_edit, render_metadata, render_prompt_message
from .message_text import message_text
from .storage.hooks import bind_update, changing, persist


def _history_text(message: BaseMessage, render) -> str:
    text = message_text(render(message))
    if isinstance(message, AIMessage) and message.tool_calls:
        text += "\nTool calls: " + json.dumps(message.tool_calls, ensure_ascii=False)
    if isinstance(message, ToolMessage):
        text = f"Tool {message.name or 'unknown'} ({message.status}): {text}"
    return text


def history_text(message: BaseMessage) -> str:
    """Projection used for compaction and token accounting."""
    return _history_text(message, render_metadata)


def prompt_history_text(message: BaseMessage) -> str:
    """Projection used in prompts; assistant envelopes are never repeated."""
    return _history_text(message, render_prompt_message)


def _tool_call_note(message: AIMessage) -> str:
    """A human-readable attribution of a tool call for text-only prompts.

    The raw ``Tool calls: [{...}]`` shape is exactly what a model may copy as
    its own reply when it has no tools, so never expose it. Arguments still
    appear, because a summarizer or a custom prompt may need what was asked.
    """
    parts = []
    for call in message.tool_calls:
        name = call.get("name") if isinstance(call, dict) else None
        args = call.get("args") if isinstance(call, dict) else None
        parts.append(f"{name or 'unknown'} with arguments {json.dumps(args or {}, ensure_ascii=False)}")
    return "\n(Assistant used " + "; ".join(parts) + ".)"


def plain_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Project tool events into assistant text for non-tool-calling requests."""
    result = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            text = message_text(render_prompt_message(message))
            result.append(AIMessage(content=(text + _tool_call_note(message)).strip()))
        elif isinstance(message, ToolMessage):
            result.append(AIMessage(content=prompt_history_text(message)))
        else:
            result.append(message)
    return result


def history_groups(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    groups = []
    index = 0
    while index < len(messages):
        group = [messages[index]]
        index += 1
        if isinstance(group[0], AIMessage) and group[0].tool_calls:
            while index < len(messages) and isinstance(messages[index], ToolMessage):
                group.append(messages[index])
                index += 1
        groups.append(group)
    return groups


def safe_cut(messages: list[BaseMessage], index: int) -> int:
    """Move a cut backwards so the retained tail cannot begin with a result."""
    while 0 < index < len(messages) and isinstance(messages[index], ToolMessage):
        index -= 1
    return index


def record_content_command(function):
    """Give legacy content commands the same ingestion/serialization boundary."""

    @wraps(function)
    async def wrapped(update, context, *args, **kwargs):
        if is_message_edit(update):
            from .chat_events import handle_message_edit

            await handle_message_edit(update, context)
            return
        await bind_update(context, update)
        # The reset barrier: queued on the lock only after whatever arrived
        # before it and is still waiting for a reset (arrival order).
        if not await context.wait_for_resets(update, queues_on_lock=True):
            return  # A reset sent after it cleared meanwhile, forgetting it.
        async with changing(context, incoming=update):
            if not context.accept_update(update):
                return
            context.save_user_message(update.effective_message, include_command=True)
            await persist(context)
            return await function(update, context, *args, **kwargs)

    return wrapped


def scoped_control(function, *, resets_history=False, cancels_answers=False):
    """Serialize conversation controls without adding them to model history.

    ``resets_history`` registers the control's arrival boundary before it
    waits; ``cancels_answers`` also cancels, at arrival, answers to messages
    before it that have sent nothing yet (/clear, which always clears). Any
    other control passes the reset barrier first, so it queues on the lock
    behind what arrived before it and is waiting for a reset; a reset itself
    never waits there, and takes its place in the lock queue at arrival.
    """

    @wraps(function)
    async def wrapped(update, context, *args, **kwargs):
        await bind_update(context, update)
        if not resets_history and not await context.wait_for_resets(update, queues_on_lock=True):
            return  # A reset sent after it cleared meanwhile, forgetting it.
        reset = context.pending_history_reset(update, cancels_answers=cancels_answers) if resets_history else None
        with reset or nullcontext() as pending:
            if resets_history:
                kwargs["pending_before_clear"] = pending
            async with changing(context, incoming=update):
                try:
                    return await function(update, context, *args, **kwargs)
                finally:
                    if pending is not None:
                        # Input that waited for this reset goes on while it
                        # still holds the lock: ahead of whatever queued for
                        # the lock behind it, as if sent just after it.
                        context.finish_reset(pending)

    return wrapped


#: A control that may clear history (/characterize: only if it succeeds).
resetting_control = partial(scoped_control, resets_history=True)
#: /clear: a line in time from its arrival (rule 1).
clearing_control = partial(scoped_control, resets_history=True, cancels_answers=True)
