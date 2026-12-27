"""Protocol-safe conversation history shared by commands and the graph.

Tool calls and their results are indivisible when trimming history. Text-only
models and summarizers receive an attributed projection, not orphan tool roles.
"""

import contextlib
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
    """Give legacy content commands the same ingestion/serialization boundary.

    A content command (``/code``, ``/emoji``, ``/decide``, ``/speak``, ``/image``, ``/edit-image``) adds to
    the conversation: its text is stored, and its answer. It keeps arrival
    order (the reset barrier, then its place among the topic's turns, behind
    every earlier one), a reset after it forgets it, and a /clear arriving
    before its answer has sent anything cancels that answer (rule 1).
    """

    @wraps(function)
    async def wrapped(update, context, *args, **kwargs):
        if is_message_edit(update):
            from .chat_events import handle_message_edit

            await handle_message_edit(update, context)
            return
        from . import debounce

        await bind_update(context, update)
        if not await context.wait_for_resets(update, queues_on_lock=True, answers=True):
            return  # A /clear sent after it arrived while it waited, forgetting it.
        turn = debounce.register_place(update, context, answers=True)
        try:
            # Its route at once, before it waits: a reset that runs meanwhile
            # retires it with what came before that reset.
            with context.pending_message_routes([update]):
                await debounce.wait_for_earlier(context, turn)
                async with changing(context):
                    if not context.accept_update(update):
                        return  # A redelivery, or input a reset before it retired.
                    context.save_user_message(update.effective_message, include_command=True)
                    debounce.mark_stored(turn)
                    await persist(context)
                    if turn.superseded:
                        # A /clear arrived before it answered: its text stays for
                        # that /clear to forget, its answer is cancelled (rule 1).
                        return
                    return await _answer_content_command(function, update, context, turn, *args, **kwargs)
        finally:
            debounce.leave(context, turn)

    return wrapped


async def usage_reply(update, context, text: str) -> None:
    """A command's usage or validation reply, sent in the command's place in line (rule 1).

    It waits like any answer (the reset barrier, then its place among the
    topic's turns, behind every earlier one), and a /clear arriving before it
    is sent cancels it: a command sent before a /clear is answered before it,
    or not at all. Its update's receipt is taken with the reply, as any
    command's (``accept_update``), and saved before it is sent: a redelivery,
    after a restart too, is not answered again, nor is one a reset retired
    (the reset recorded it as processed). Nothing else is stored.
    """
    from . import debounce

    await bind_update(context, update)
    if not await context.wait_for_resets(update, queues_on_lock=True, answers=True):
        return  # A /clear sent after it arrived while it waited, forgetting it.
    place = debounce.register_place(update, context, answers=True)
    async with in_place(context, place, incoming=update):
        if place.superseded or not context.accept_update(update):
            return  # A /clear arrived before it answered, or it was handled (or forgotten) already.
        await persist(context)
        if place.superseded:
            return  # A /clear arrived while its receipt was saved.
        place.committed = True
        await update.effective_message.reply_text(text)


async def _answer_content_command(function, update, context, turn, *args, **kwargs):
    """Run a content command's answer as its turn: a /clear cancels it until it sends something."""
    import asyncio

    from . import debounce

    context._turn = turn
    # A separate task, so a /clear can cancel the answer without the handler
    # that owns the turn.
    task = asyncio.ensure_future(function(debounce.gated_update(update, context), context, *args, **kwargs))
    turn.task = task
    try:
        return await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if turn.superseded and task.cancelled() and not (current is not None and current.cancelling()):
            return  # Cancelled by a /clear before it sent anything (rule 1).
        raise
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        context._turn = None


def scoped_control(
    function,
    *,
    resets_history=False,
    cancels_answers=False,
    conversation=False,
    changes_settings=False,
    after_bind=None,
):
    """Serialize conversation controls without adding them to model history.

    Every control runs in its place in arrival order: after everything sent
    before it, before everything sent after it, a reset included.

    ``after_bind`` runs synchronously right after the update's topic is bound
    and before any reset or conversation-lock wait, for exclusions that must
    cover concurrent edits/quotes while this control is still queued.

    ``resets_history`` registers the control's arrival boundary at arrival,
    in one synchronous step: its snapshot, its arrival number and a closed
    reset barrier, and with ``cancels_answers`` (/clear, which always clears)
    the cancelling of every answer to what was sent before it that has sent
    nothing yet, those still waiting at the barrier included (rule 1). Then
    it waits in its place in line for everything else sent before it
    (``SectorContext.wait_in_reset_place``: controls, events, edits, answers
    already sending) to finish, and runs. Any other control passes the barrier
    first (behind updates already waiting there), then holds its place among
    the topic's turns and waits for every earlier one, a reset's included, to
    be stored before it queues on the lock. A settings or report control's
    effect outlasts a reset after it; ``conversation`` marks an event recorded
    into history (a chat event), which that reset then forgets with the
    conversation. ``changes_settings`` marks a settings control (autoreply
    mode, system prompt): a message sent after it never takes over what was
    sent before it until it applied (``debounce.across_pending_settings``),
    unless it is a redelivery, which applies nothing.
    """

    @wraps(function)
    async def wrapped(update, context, *args, **kwargs):
        await bind_update(context, update)
        if after_bind is not None:
            after_bind(update, context)
        from . import debounce

        if resets_history:
            reset = context.pending_history_reset(update, cancels_answers=cancels_answers)
            with reset as pending:
                kwargs["pending_before_clear"] = pending
                # Its place in line, from its arrival: later updates wait for it.
                place = debounce.register_place(update, context, answers=False)
                try:
                    with context.pending_message_routes([update], command=True):
                        # What it cancelled at arrival is before its line: it
                        # retires that input once it clears. So is a /clear's
                        # album still collecting, which ingests nothing before
                        # the line whenever it flushes. A /characterize cancels
                        # nothing: what came before it is answered first.
                        await context.wait_in_reset_place(
                            place, cancelled=lambda turn: turn.superseded or (cancels_answers and turn.collecting)
                        )
                        async with changing(context):
                            debounce.mark_stored(place)
                            try:
                                return await function(update, context, *args, **kwargs)
                            finally:
                                # Input that waited for this reset goes on while it
                                # still holds the lock: ahead of whatever queued for
                                # the lock behind it, as if sent just after it.
                                context.finish_reset(pending)
                finally:
                    debounce.leave(context, place)

        await context.wait_for_resets(update, queues_on_lock=True)
        # A redelivered control changes nothing (it finds its receipt and
        # returns): it keeps its place in line, but no message waits for it
        # as for a settings control that has not applied yet. So is a second
        # delivery of one still queued (no receipt yet): it is the same update.
        pending_change = (
            changes_settings and not context.is_processed(update) and not debounce.holds_place(context, update)
        )
        place = debounce.register_place(update, context, answers=False, changes_settings=pending_change)
        async with in_place(context, place, incoming=update, command=not conversation):
            result = await function(update, context, *args, **kwargs)
        if pending_change:
            # Applied: what waited for it to combine is checked now, under it.
            await debounce.retry_put_off(context, place.sequence)
        return result

    return wrapped


@contextlib.asynccontextmanager
async def in_place(context, place, *, incoming=None, command=False):
    """Hold the conversation lock in ``place``'s turn (``debounce.register_place``), then leave it.

    Queues on the lock once every earlier turn is stored, so it never
    overtakes what was sent before it. The place counts as stored once its
    work under the lock is done (a settings control's change applied): what
    came after it, waiting for it, resumes only then (a takeover put off for
    it is tried under the new settings), and queues behind it. ``incoming``'s pending route is
    registered at once, before that wait, so a reset that runs meanwhile
    finds it (``command``: a settings or report control's, which no reset
    forgets). Always leaves the place, so nothing waits for it after.
    """
    from . import debounce

    routes = context.pending_message_routes([incoming], command=command) if incoming is not None else nullcontext()
    try:
        with routes:
            await debounce.wait_for_earlier(context, place)
            async with changing(context):
                yield
                debounce.mark_stored(place)
    finally:
        debounce.leave(context, place)


#: A control that may clear history (/characterize: only if it succeeds).
resetting_control = partial(scoped_control, resets_history=True)
#: /clear: a line in time from its arrival (rule 1).
clearing_control = partial(scoped_control, resets_history=True, cancels_answers=True)
#: A control that changes the topic's autoreply mode or system prompt (/autoreply, /system).
settings_control = partial(scoped_control, changes_settings=True)
#: An event recorded into history (a chat event, the bot's membership): it adds
#: to the conversation, so a reset after it forgets it.
conversation_event = partial(scoped_control, conversation=True)
