"""One bounded LangGraph workflow for chat, explicit capabilities and MCP.

``conversation`` is the canonical mutable in-process state exposed by
SectorContext. The graph never maintains a second transcript/checkpoint copy.
"""

import asyncio
import contextlib
import json
import logging
from typing import TypedDict
from uuid import uuid4

from jsonschema import ValidationError as SchemaError
from jsonschema.validators import validator_for
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, message_chunk_to_message
from langgraph.graph import END, START, StateGraph
from referencing import Registry
from telegram.error import NetworkError, TelegramError

from . import debounce as debounce_turns
from .arrival import ARRIVAL
from .artifacts import ARTIFACT_SOURCE, reply_artifact
from .audio import audio_inputs, audio_record, load_audios
from .autoreply import should_respond
from .capabilities import builtin_tools
from .chat_events import accept_queued_edits, flush_deferred_poll_events
from .chat_metadata import is_message_edit, message_metadata, utc_now
from .documents import document_inputs, document_record, load_documents
from .engagement import album_addresses_bot
from .errors import StoreStopped, UserFacingError
from .generation import closing_stream
from .gifs import animation_inputs, animation_record, load_animations, message_animation
from .images import describe_pending_images, image_mode, load_photos, photo_records, remember_ingested_album
from .interactions import (
    clear_pending_actions,
    interaction_answered_instruction,
    interaction_instruction,
    interaction_registry,
    mark_reply_delivered,
    reset_reply_delivery,
    take_attach_to_delivered,
)
from .logging_utils import log_prompt, unexpected_error_reason, user_error_text
from .mcp_tools import MCPRegistry
from .prompts import agent_system_prompt
from .stickers import sticker_record
from .storage.hooks import bind_update, changing, persist
from .streaming_handler import LazyReply, handle_streaming_response
from .tools import NONE, TELEGRAM, result_content
from .typing_indicator import typing

logger = logging.getLogger(__name__)

#: Shown when a tool's side effect is uncertain and the model explains nothing.
UNCERTAIN_DELIVERY_NOTICE = (
    "Something I just tried may not have gone through, such as a message, reaction or poll change. "
    "Check the chat before asking again, so it is not done twice."
)
#: Seconds allowed to put buttons on text this response already sent.
ATTACH_TIMEOUT_SEC = 15.0
#: Tools whose delivery does not by itself answer a button press: a reaction
#: or a keyboard is not the explanation or content the press asked for.
PRESS_NEUTRAL_TOOLS = frozenset({"react_to_message", "offer_actions"})


class AgentState(TypedDict, total=False):
    conversation: dict
    engage: bool
    pending: list[dict]
    iterations: int
    calls: int
    delivered: bool
    finished: bool
    tools_blocked: bool


def unsupported_tools(error: Exception) -> bool:
    if isinstance(error, NotImplementedError):
        return True
    text = str(error).lower()
    return getattr(error, "status_code", None) in {400, 404, 422} and any(
        phrase in text
        for phrase in (
            "does not support tools",
            "tools are not supported",
            "tool calling is not supported",
            "does not support tool",
            "unsupported tool",
            "unknown parameter: tools",
            "unrecognized request argument supplied: tools",
        )
    )


async def run_agent(
    update,
    context,
    *,
    command=None,
    prompt=None,
    force=False,
    ingest=True,
    system_prompt=None,
    save_ai_message=True,
    photos=None,
    album_updates=None,
    animations=None,
    audios=None,
    documents=None,
    stickers=None,
    debounce=False,
    engage=None,
    edited=False,
    restarts=0,
    turn=None,
    interaction=None,
    topic_bound=False,
    context_only_if=None,
) -> None:
    """Run one turn. ``photos`` lists the messages whose photos belong to it (an album).

    ``animations`` lists GIF messages; their sampled frames join the same
    transcript as photos. ``audios`` lists voice/audio messages; their
    transcripts (or an "unavailable" marker) join it as text. ``documents``
    lists document messages; their extracted text (or a failure marker) joins
    it as text. ``stickers`` lists sticker messages; their metadata markers join
    it as text, and no artwork is downloaded. ``debounce`` lets a newer message
    that combines with it cancel this turn while it has not sent anything yet (see
    :mod:`sector_ai.debounce`). ``engage`` skips the engagement decision.
    ``edited`` runs a turn for an edit that restarted one. ``context_only_if``
    (with ``engage=False``) is checked under the lock with the current
    clear_epoch: once it is false, the message is not context only but new
    conversation, and decides for itself (a late photo of an album a /clear
    has since put before its line).
    """
    if is_message_edit(update) and not edited:
        from .chat_events import handle_message_edit

        await handle_message_edit(update, context)
        return
    if not topic_bound:
        await bind_update(context, update)
    # A content-producing command (/chat, /summarize, /topic, an artifact
    # command) only queues on the lock; its answer is a turn of its own that
    # takes over nothing and that nothing takes over.
    from_command = turn is None and not edited and interaction is None and (command is not None or bool(force))
    if turn is None and not edited:
        # The reset barrier: input that arrives while a reset is queued in
        # this topic waits for it before registering anything, so it is new
        # conversation after it. Nothing awaits between here and registration.
        # A command waits only behind what is already waiting there.
        if not await context.wait_for_resets(update, queues_on_lock=from_command, answers=True):
            return  # A /clear sent after it arrived while it waited, forgetting it.
    can_restart = context.settings.debounce_max_restarts > 0
    if turn is None and debounce and not command:
        # A caller may register earlier to claim its place in arrival order.
        # Registered even with combining disabled: a /clear arriving before
        # its first Telegram write must still be able to cancel it (rule 1).
        turn = debounce_turns.register(update, context, photos=photos, restarts=restarts, edited=edited)
        if turn is None:
            return
    elif from_command:
        # Its place in line, and its answer, which a /clear arriving before it
        # has sent anything cancels (rule 1), as a message's.
        turn = debounce_turns.register_place(update, context, answers=True)
    with contextlib.ExitStack() as cleanup:
        if turn is not None:
            cleanup.callback(debounce_turns.leave, context, turn)
            if turn.ticket is not None:
                # What it writes was produced by the update it answers (an
                # album's, an edit restart's edit), whichever task runs it.
                ARRIVAL.set(turn.ticket)
            # An album that took something over while it collected (a mention
            # in one of its captions) answers on that takeover, as one that
            # takes over below does (``images._take_over_while_collecting``).
            took_over_already = turn.ingests and bool(turn.replaced) and engage is not False
            turn.engaged = True if force or took_over_already else engage
            if turn.ingests:
                # Only its caller asking owns an answer. An edit restart keeps
                # what it copied: engagement passed along to it is not owned.
                turn.owns_engagement = bool(force)
        if ingest:
            cleanup.enter_context(context.pending_message_routes(album_updates or [update], turn=turn))
        # A command's or a button press's answer combines with nothing.
        combines = turn is not None and can_restart and not turn.command

        async def take_over(judging=context) -> None:
            # ``judging``: the context of the handler trying it (this one, or
            # the handler of an edit that reached this turn while it waits).
            candidate = update
            if album_updates:
                # The album as one message, with every caption: every caption
                # a queued /clear leaves. What it will retire (caption, reply,
                # photo) never addresses the bot for it (rule 1).
                kept = [
                    member
                    for member in album_updates
                    if not judging.is_processed(member)
                    and not debounce_turns.before_a_queued_clear(judging, member.effective_message.message_id)
                ]
                candidate = _album_primary(kept, turn.edits) if kept else None
            elif turn.edits:
                # As edited since it registered (an edit that added a mention).
                candidate = _edited_update(update, turn.edits)
            # A silent straggler never takes over. An edit replacement also
            # keeps its place: it inherits or decides engagement on the corrected input.
            # The caller's engage stays as it was: _run_turn answers on the
            # takeover only while what made it combine is still owed, as
            # saved and edited (debounce.settle_takeover).
            if (
                candidate is not None
                and turn.ingests
                and engage is not False
                and await debounce_turns.take_over(candidate, judging, turn)
            ):
                turn.engaged = True

        if combines:
            if album_updates and all(context.is_processed(member) for member in album_updates):
                return
            # Tried again while it waits, when an edit reaches it
            # (``debounce.take_over_again``).
            turn.retake = take_over
            cleanup.callback(setattr, turn, "retake", None)
            await take_over()
        if turn is not None:
            # Arrival order, with combining disabled too: every earlier turn,
            # and every earlier place in line (a control, a reaction, a button
            # press), is stored first.
            await debounce_turns.wait_for_earlier(context, turn)
            # A takeover put off for a settings control before it is tried
            # now that the control applied.
            while combines and await debounce_turns.take_over_put_off(context, turn):
                await debounce_turns.wait_for_earlier(context, turn)
        await _run_turn(
            update,
            context,
            turn,
            command=command,
            prompt=prompt,
            force=force,
            ingest=ingest,
            system_prompt=system_prompt,
            save_ai_message=save_ai_message,
            photos=photos,
            album_updates=album_updates,
            animations=animations,
            audios=audios,
            documents=documents,
            stickers=stickers,
            engage=engage,
            interaction=interaction,
            context_only_if=context_only_if,
        )


@contextlib.asynccontextmanager
async def _changing_turn(context, turn):
    while True:
        async with changing(context):
            if turn is None or turn.ingests or not turn.edit_updates:
                yield
                return
        # A correction announced itself while the replacement waited for the
        # lock. Let its handler validate and commit it in queue order. Yield
        # even if the handler was cancelled so its finally can release the claim.
        await asyncio.sleep(0)


async def _run_turn(
    update,
    context,
    turn,
    *,
    command,
    prompt,
    force,
    ingest,
    system_prompt,
    save_ai_message,
    photos,
    album_updates,
    animations,
    audios,
    documents,
    stickers,
    engage,
    interaction,
    context_only_if=None,
) -> None:
    async with _changing_turn(context, turn):
        epoch = context.conversation_data.get("clear_epoch", 0)
        took_over = turn is not None and turn.ingests and bool(turn.replaced)
        if took_over:
            debounce_turns.inherit_reply_target(turn, epoch)
        if turn is not None and context_only_if is not None and not context_only_if(epoch):
            # A late photo of an album that is now before a /clear's line, or
            # that saved nothing: new conversation, judged for itself (rule 1).
            engage = turn.engaged = None
        if turn is not None and not turn.ingests:
            if debounce_turns.retired(turn, context):
                # A reset retired all it answers (it restarted an answer to
                # messages before the reset). One that kept a message sent
                # after it still answers that (rules 2 and 7).
                return
            # No accepted correction can slip between choosing the winning
            # update and marking it stored: both run under this lock, without awaiting.
            # It answers what the restarted turn answered, as edited, whichever
            # message of the batch was edited (an album as one message). The
            # restarted turn may have saved it only after this one registered.
            restarted = turn.replaced[0] if turn.replaced else None
            update = turn.filed_update or getattr(restarted, "filed_update", None) or turn.latest_edit or update
            turn.filed_update = update
            if restarted is not None and turn.saved_epoch is None:
                # Registered before the restarted turn saved its message: what
                # it copied then was empty. Take what that turn saved, as
                # edited since, so that a decision this one makes counts.
                debounce_turns.adopt_saved(turn, restarted)
            debounce_turns.mark_stored(turn)
            if engage is not True and len(turn.replaced) > 1:
                # Beside the turn it restarted, it holds an answer ahead of it
                # covering its album, which yielded to it while it waited
                # (``debounce.fold_into_album_restart``): it answers on that
                # takeover, as any takeover does, while anything in its batch
                # is still owed (settled below).
                engage = True
            if engage is True and not turn.owns_engagement and not debounce_turns.settle_takeover(turn, epoch):
                # The answer was passed along to it; nothing in the batch is
                # owed one as edited (a withdrawn mention, an edited decision).
                engage = turn.engaged = None
        if turn is not None:
            # Its items are read now, under the lock: no late item joins them
            # from here on (``images.handle_album_item``).
            turn.album_members = None
        if album_updates:
            # A clear can fall between two members of an album still collecting.
            # One still queued has not retired the members before its line yet:
            # it runs in its own place, maybe after this flush, and the album
            # ingests none of them, whichever runs first (rule 1).
            album_updates = [
                member
                for member in album_updates
                if not context.is_processed(member)
                and not context.has_ingested_album_member(member.effective_message.message_id)
                and not debounce_turns.before_a_queued_clear(context, member.effective_message.message_id)
            ]
            if not album_updates:
                return
            update = album_updates[0]
            photos = [member.effective_message for member in album_updates]
            if turn is not None:
                # It answers only these: a member /clear retired must not
                # reach it, or an edit restart of it, through its message IDs.
                turn.message_ids &= {member.effective_message.message_id for member in album_updates}
        if ingest and context.is_processed(update):
            return
        if ingest and photos and getattr(update.effective_message, "media_group_id", None):
            if context.has_ingested_album_member(getattr(update.effective_message, "message_id", None)):
                return
        if interaction is not None and interaction.generation is not None:
            current_generation = context.conversation_data.get("interaction_generation")
            if interaction.generation != (current_generation if type(current_generation) is int else 0):
                logger.info("Ignoring an interaction from before the conversation was cleared")
                return
        await context.remove_pending_placeholder()
        clear_pending_actions(context)
        reset_reply_delivery(context)
        for key in (
            "active_tool_call_id",
            "started_tool_call_ids",
            "interrupted_delivery",
            "side_effect_started",
            "marked_tool_call_ids",
            "turn_system_suffix",
            "interaction_source_user_id",
        ):
            context.conversation_data.pop(key, None)
        if interaction is not None:
            context.conversation_data["turn_system_suffix"] = interaction_instruction(interaction)
            if interaction.source_user_id is not None:
                context.conversation_data["interaction_source_user_id"] = interaction.source_user_id
        # A previous turn may have staged a poll-closed event it never
        # flushed; it is recorded here rather than lost.
        flush_deferred_poll_events(context)
        model = context.bot_llm
        context._request_model_name = context.get_model()
        context._request_model = model
        tools = {}
        bound_model = None
        # Posted on the first visible text; never an empty placeholder.
        placeholder = None
        # The reply that carried the text of a response which also called
        # tools, with that text: offer_actions in the same response attaches
        # its buttons there.
        text_reply = None
        # Whether this turn has answered a button press: visible text, or a tool
        # that delivered content. A reaction alone does not answer "explain this".
        press_answered = False
        # Accumulated over the whole turn: text or a tool can deliver, then a
        # later step may fail. Media release must not depend on the last step.
        delivered_any = False
        # Typing starts once the turn has committed to responding.
        indicator = contextlib.AsyncExitStack()
        executions = {}
        pending_message = None
        # Tool requests and results recorded before the turn's first visible
        # effect: a turn cancelled before it had none, so they are dropped.
        unsent = []
        model_key = context._model_config(context.get_model())
        unsupported = context.bot_data.setdefault("non_tool_models", set())
        answered_extra: set[int] = set()
        reply_target = None if command else getattr(turn, "reply_target", None)
        needs_post_tool_check = False
        if reply_target is not None:
            answered_extra.add(getattr(reply_target, "message_id", None))
        context.conversation_data.pop("reply_target", None)

        async def ingest_message():
            nonlocal update, reply_target
            edits = turn.edits if turn is not None else {}
            original_update = update
            if ingest:
                # Before the last await: the stored messages are checked for
                # mentions without awaiting, below.
                username = await context.get_username() if turn is not None and context.chat_autoreply_mode else None
                media = [*(photos or ()), *(animations or ()), *(audios or ()), *(documents or ()), *(stickers or ())]
                if not media and getattr(update.effective_message, "message_id", None) in edits:
                    media = [update.effective_message]
                in_album = bool(album_updates) or len(photos or ()) > 1
                try:
                    images, audio_records, document_records = await _load_turn_media(
                        context.settings, edits, media, album=in_album
                    )
                except Exception as error:
                    if isinstance(error, StoreStopped):
                        raise
                    # Its attachment could not be loaded: the message is saved
                    # all the same, with a failure marker in place of each item
                    # (its caption kept), and goes on like any message (rules
                    # 3, 5, 7). The model sees the marker; no error reply.
                    images, audio_records, document_records = _failed_turn_media(
                        context.settings, edits, media, album=in_album, reason=_load_failure(error)
                    )
                # Read after the last download. An edit may have moved the
                # album's only caption to a different photo while it waited.
                update = _album_primary(album_updates, edits) if album_updates else _edited_update(update, edits)
                if turn is not None:
                    # What an edit restart of this turn, or of one that takes
                    # it over, answers: this message as saved, then as edited.
                    turn.filed_update = update
            message = update.effective_message
            reply = getattr(message, "reply_to_message", None)
            has_reply_media = reply is not None and (
                message_animation(reply) is not None or bool(getattr(reply, "photo", None))
            )
            if has_reply_media and not command:
                # Keep the target even if it was already compacted out of
                # history; ensure_reply_target() refreshes or inserts it only
                # once the engagement decision actually answers. A slash
                # command is not an answer about the replied-to media.
                reply_target = reply
                answered_extra.add(reply.message_id)
                if turn is not None:
                    turn.reply_target_owner = turn
            if turn is not None and reply_target is not None:
                turn.reply_target = reply_target
            if not ingest:
                context.observe_update(update)
            if interaction is not None:
                reply_text = interaction.reply_text
                if interaction.token:
                    state = interaction_registry(context).get(interaction.token)
                    if state is not None:
                        # Spent with the press it records: both commit in the persist below.
                        state.used = True
                        if state.reply_text:
                            reply_text = state.reply_text
                context.save_interaction_event(
                    action=interaction.action,
                    label=interaction.label,
                    prompt=interaction.prompt,
                    reply_text=reply_text,
                    message_id=interaction.message_id,
                )
            if ingest:
                include_command = bool(command) or bool(system_prompt)
                sticker_records = []
                if stickers:
                    # No download: a sticker's marker is built from the message
                    # that ingestion is about to store, including its edited
                    # version when an edit arrived while the turn waited.
                    for item in stickers:
                        candidate = edits.get(getattr(item, "message_id", None), item)
                        if getattr(candidate, "message_id", None) == getattr(message, "message_id", None):
                            candidate = message
                        record = sticker_record(candidate)
                        if record:
                            sticker_records.append(record)
                context.save_user_message(
                    message,
                    include_command=include_command,
                    album=[edits.get(getattr(item, "message_id", None), item) for item in photos] if photos else None,
                    images=images,
                    # Only kinds this turn ingested pass records; for the
                    # rest, None keeps the derived metadata-only marker.
                    audios=audio_records,
                    documents=document_records,
                    stickers=sticker_records or None,
                )
                if photos:
                    remember_ingested_album(context, message)
                # Nothing above the final media await publishes a deduplication
                # key or wakes a reaction. Cancellation leaves this input retryable.
                for member in album_updates or [original_update]:
                    context.accept_update(member)
                accept_queued_edits(context, turn, album_updates)
                if turn is not None:
                    turn.saved_epoch = epoch
                    if turn.album_group is not None:
                        # Its album's items that it saved: what a late item of
                        # the album is judged with, after a restart too (rule 6).
                        debounce_turns.record_album_items(context, turn, debounce_turns.judged_ids(message))
                    if turn.album_turn is not None and turn.album_turn.saved_epoch is None:
                        # A late item of an album whose own turn saved nothing:
                        # the album is in history through it, and keeps its
                        # group (``images.album_epoch``).
                        turn.album_turn.late_saved_epoch = epoch
                    if engage is not False:
                        # What it saved, as edited, is what a turn that takes
                        # this one over owes an answer to (debounce.settle_takeover);
                        # never context its caller ruled out answering.
                        turn.addressed_ids = _addressed_ids(message, context, username)
            if turn is None or turn.ingests:
                # An edit replacement's input was already committed by its
                # edit handler; it only needs to run the graph on that input.
                debounce_turns.mark_stored(turn)
                await persist(context)

        judged = False

        async def engagement_node(state):
            if turn is not None and turn.superseded:
                # A newer message took over; this one is context for its answer.
                return {"engage": False}
            result = await decide()
            if turn is not None:
                if turn.superseded:
                    return {"engage": False}
                if result:
                    turn.engaged = True
                    if judged:
                        # A relevance decision, under the lock, on the current
                        # conversation and this version of the message; an edit
                        # of it since undoes it (debounce.settle_takeover). An
                        # answer passed along, asked for or owed to a mention
                        # is not one.
                        debounce_turns.record_decision(turn, update.effective_message, epoch)
            if result and reply_target is not None:
                # Only an answering turn may give the reply target priority in
                # the image cap; a silent turn must not evict its own incoming
                # photo for a target it will not download.
                context.conversation_data["reply_target"] = reply_target
            return {"engage": result}

        async def decide() -> bool:
            nonlocal judged
            if force or command:
                return True
            if engage is False:
                return False
            if debounce_turns.waited_too_long(update, turn, epoch):
                # The staleness cutoff applies to everything not asked for
                # explicitly: an answer passed along by a takeover or an edit
                # restart, and a message to the bot after a /clear (rule 7).
                # A batch is as fresh as its freshest message: a delayed one
                # that took a fresh one over never drops it.
                return False
            if engage is True:
                return True
            # An explicitly addressed bot should not run an LLM just to decide
            # whether it was addressed. Respect autoreply=off for mentions.
            spent = turn is not None and debounce_turns.album_mention_spent(context, turn)
            if not spent and await debounce_turns.addressed_to_bot(update, context):
                # Not a late album item's own mention once its album's answer
                # started: that answer covered it (rule 6).
                return True
            if turn is not None and await album_addresses_bot(update, context):
                # A late album item judged as a message of its own, or a batch
                # holding one: a caption of its album, as history holds it now,
                # that mentions or replies to the bot addresses the bot for it
                # too, under the autoreply mode in force now, as its own
                # message just above (an album is one message, rule 6).
                return True
            judged = True
            return bool(await should_respond(update, context))

        async def prepare_node(state):
            nonlocal bound_model, placeholder, pending_message
            await indicator.enter_async_context(typing(update.effective_message))
            if not command:
                placeholder = LazyReply(context, update.effective_message, allow_buttons=not system_prompt)
            specs = builtin_tools(update, context, model, topic=command == "topic")
            if command or (context.settings.agent_tools_enabled and model_key not in unsupported and not system_prompt):
                tools.update((tool.name, tool) for tool in specs)
                if not command and context.settings.mcp_config:
                    registry = context.bot_data.get("mcp_registry")
                    if registry is None:
                        registry = MCPRegistry.from_file(context.settings.mcp_config)
                        context.bot_data["mcp_registry"] = registry
                    for tool in await registry.tools_for_chat(update.effective_chat.id):
                        if tool.name in tools:
                            raise ValueError(f"Duplicate tool name: {tool.name}")
                        tools[tool.name] = tool
                if not command:
                    # The operator's opt-out covers built-in and MCP tools alike.
                    # A command names its capability explicitly and keeps it.
                    for name in getattr(context.settings, "disabled_tools", ()):
                        tools.pop(name, None)
                # With every tool disabled this is plain chat: an empty tool
                # list is not bound, and no tool instructions are sent.
                if not command and tools:
                    try:
                        schemas = [tool.schema for tool in sorted(tools.values(), key=lambda item: item.name)]
                        bound_model = context.generation_request(model, "chat", workload="agent", tool_schemas=schemas)
                    except Exception as error:
                        if not unsupported_tools(error):
                            raise
                        unsupported.add(model_key)
                        tools.clear()
            context.conversation_data["tool_schemas"] = (
                [tool.schema for tool in sorted(tools.values(), key=lambda item: item.name)]
                if bound_model is not None
                else []
            )
            if command:
                await context.maybe_compact(for_chat=False)
                name = {
                    "svg": "generate_svg",
                    "html": "generate_html",
                    "poll": "create_poll",
                    "topic": "create_poll",
                    "quiz": "create_poll",
                }[command]
                if command == "topic":
                    prompt_text = prompt or "Create a poll about the recent conversation."
                else:
                    # artifact_command requires a prompt, so it is always set here.
                    prompt_text = prompt
                args = {"prompt": prompt_text}
                if command == "quiz":
                    args["quiz"] = True
                call = {
                    "name": name,
                    "args": args,
                    "id": uuid4().hex,
                    "type": "tool_call",
                }
                pending_message = AIMessage(
                    content="",
                    tool_calls=[call],
                    additional_kwargs={"origin": f"/{command}", "telegram": {"kind": "tool_call", "at": utc_now()}},
                )
                context.chat_message_history.append(pending_message)
                await persist(context)
                return {"pending": [call]}
            return {}

        async def model_node(state):
            nonlocal bound_model, placeholder, pending_message, delivered_any, text_reply, press_answered
            nonlocal needs_post_tool_check
            reset_reply_delivery(context)
            text_reply = None
            if interaction is not None and press_answered:
                # The press is answered; repeating its instruction on the next
                # call reads as a second press and draws a second answer.
                context.conversation_data["turn_system_suffix"] = interaction_answered_instruction(interaction)
            # An uncertain side effect outranks the iteration limit: the blocked
            # fallback below is a single tool-free reply, so it cannot loop, and
            # the user must hear about the uncertainty either way.
            if not state.get("tools_blocked") and state.get("iterations", 0) >= context.settings.agent_max_iterations:
                text = "Stopped after reaching the configured agent iteration limit."
                await placeholder.notify(text)
                context.save_assistant_message(text, placeholder.message)
                return {"finished": True}
            if state.get("tools_blocked") or state.get("calls", 0) >= context.settings.agent_max_tool_calls:
                bound_model = None
                context.conversation_data["tool_schemas"] = []
            if bound_model is None:
                # Keep the existing streaming and network-retry behavior for
                # plain chat. Tools are projected to attributed assistant text.
                from .chat import stream_chat

                final_prompt = system_prompt
                if state.get("tools_blocked"):
                    final_prompt = context.chat_system_prompt + (
                        "\nA tool's side effect is uncertain. Do not claim success or retry. "
                        "Explain the uncertainty to the user. No more tools are available this turn."
                    )
                    if placeholder is not None:
                        placeholder.allow_buttons = False
                else:
                    # The tool budget is exhausted. Earlier turns are projected
                    # as prose (see plain_history), but say so explicitly so the
                    # model cannot mistake the old format for a reply it should
                    # imitate.
                    if state.get("calls", 0) >= context.settings.agent_max_tool_calls:
                        final_prompt = (final_prompt or context.chat_system_prompt) + (
                            "\nNo tools are available in this reply. "
                            "Do not write tool-call JSON or 'Tool calls:' lines."
                        )
                blocked = bool(state.get("tools_blocked"))
                # Text or a delivery earlier in this turn already answered, so
                # an empty final reply is a finished turn, not a model failure.
                # An uncertain side effect is different: it gets its own notice
                # below rather than the generic "empty response" one.
                needs_post_tool_check = False  # stream_chat checks before sending.
                chat_delivered = await stream_chat(
                    update,
                    context,
                    final_prompt,
                    save_ai_message,
                    response_message=placeholder,
                    allow_empty=delivered_any or blocked,
                )
                if blocked and not chat_delivered:
                    # The user must learn that something may not have happened,
                    # even when the model says nothing or its explanation failed
                    # to send. notify never raises and never replaces shown text.
                    await placeholder.notify(UNCERTAIN_DELIVERY_NOTICE)
                delivered_any = delivered_any or bool(chat_delivered)
                return {"finished": True}

            artifact = reply_artifact(context.chat_message_history, update.effective_message)
            await context.maybe_compact()
            needs_post_tool_check = False
            await context.ensure_reply_target()
            await describe_pending_images(context)
            await persist(context)
            budget = await context.get_context_budget()

            async def tool_prompt():
                prompt = context.get_templated_messages(tool_history=True).format_messages(
                    **await context.get_system_template_dict()
                )
                prompt.insert(
                    1,
                    SystemMessage(
                        content=agent_system_prompt(
                            speech=bool(getattr(context.settings, "speech_base_url", "").strip()),
                            describe=image_mode(context.settings) != "off",
                            source="inspect_source" in tools,
                            disabled=getattr(context.settings, "disabled_tools", ()),
                        )
                    ),
                )
                return prompt

            messages = await tool_prompt()
            exceeds = await context.chat_prompt_exceeds(messages, budget, include_tools=True)
            if exceeds and len(tools) > 1 and tools.pop("inspect_source", None) is not None:
                # Source inspection is the one tool nobody asked for by
                # configuring it. On a small context window, give up its schema
                # for the rest of the turn before refusing to answer at all.
                logger.info("inspect_source is left out of this turn: the prompt does not fit the context window")
                schemas = [tool.schema for tool in sorted(tools.values(), key=lambda item: item.name)]
                bound_model = context.generation_request(model, "chat", workload="agent", tool_schemas=schemas)
                context.conversation_data["tool_schemas"] = schemas
                messages = await tool_prompt()
                exceeds = await context.chat_prompt_exceeds(messages, budget, include_tools=True)
            if exceeds:
                raise UserFacingError(
                    "Conversation and enabled tools exceed the model's context window. Reduce the tool allowlist or clear context."
                )
            messages = context.add_reply_artifact(
                messages, artifact, "chat", limit=context.chat_input_limit(budget), include_tools=True
            )
            log_prompt(logger, context.settings, "Agent", messages)
            aggregate = None
            complete = False
            stream_error = None
            termination_error = None

            async def stream():
                nonlocal aggregate, complete, stream_error, termination_error
                try:
                    async with closing_stream(bound_model.astream(messages)) as chunks:
                        async for chunk in chunks:
                            termination_error = termination_error or _tool_termination_error(chunk)
                            aggregate = chunk if aggregate is None else aggregate + chunk
                            yield chunk
                    complete = True
                except Exception as error:
                    stream_error = error
                    if not unsupported_tools(error):
                        raise

            # A tool-only completion is not an empty-answer error. Tool
            # arguments are never passed to Telegram's text renderer.
            delivered_text = await handle_streaming_response(
                context,
                placeholder,
                stream(),
                "Agent",
                allow_empty=True,
                defer_markup=True,
            )
            delivered_any = delivered_any or bool(delivered_text)
            press_answered = press_answered or bool(delivered_text)
            if stream_error is not None and unsupported_tools(stream_error) and not state.get("calls"):
                unsupported.add(model_key)
                bound_model = None
                context.conversation_data["tool_schemas"] = []
                if placeholder is not None and placeholder.message is not None:
                    # Text already on screen stays: keep it in history and let
                    # the plain retry post its own message instead of editing it.
                    if delivered_text and save_ai_message:
                        context.save_assistant_message(delivered_text, placeholder.message)
                        await persist(context)
                    placeholder = LazyReply(context, update.effective_message, allow_buttons=placeholder.allow_buttons)
                return await model_node(state)
            if not complete:
                # The stream failed after some text reached the chat. Keep it
                # in history: the user saw it, and the next turn may refer to
                # it. No incomplete tool call is retained.
                if delivered_text and save_ai_message:
                    context.save_assistant_message(delivered_text, placeholder.message)
                return {"finished": True}
            response = message_chunk_to_message(aggregate) if aggregate is not None else AIMessage(content="")
            if response.tool_calls or response.invalid_tool_calls or getattr(aggregate, "tool_call_chunks", None):
                if termination_error:
                    raise ValueError(termination_error)
                response.tool_calls = _strict_tool_calls(aggregate)
                # Call IDs supplied by a model are not necessarily unique
                # across turns, or even across calls in the same batch.
                used_ids = {
                    call["id"]
                    for item in context.chat_message_history
                    if isinstance(item, AIMessage)
                    for call in item.tool_calls
                }
                for call in response.tool_calls:
                    if not call.get("id") or call["id"] in used_ids:
                        call["id"] = uuid4().hex
                    used_ids.add(call["id"])
                response.additional_kwargs["telegram"] = {"kind": "tool_call", "at": utc_now()}
                if delivered_text and placeholder is not None and not placeholder.failed:
                    text_reply = (placeholder, delivered_text)
                elif placeholder is not None and placeholder.failed:
                    # This response wrote text that did not fully arrive. Its
                    # buttons belong to that text, so offer_actions must take the
                    # same-response path and fail, never wait for a later reply.
                    mark_reply_delivered(context)
                if placeholder is not None and placeholder.message is not None:
                    # This response's visible text already has its own Telegram
                    # message. Record its ID so later target checks can tell it
                    # apart from user messages, then start a fresh reply object
                    # for the next model step. Reusing the old one would edit
                    # text the user has already seen.
                    sent = message_metadata(placeholder.message)
                    if sent.get("message_id") != getattr(update.effective_message, "message_id", None):
                        response.additional_kwargs["telegram"].update(sent)
                    response.additional_kwargs["telegram"]["sender"] = {"is_bot": True}
                    placeholder = LazyReply(context, update.effective_message, allow_buttons=placeholder.allow_buttons)
                context.chat_message_history.append(response)
                pending_message = response
                if turn is not None and not turn.committed:
                    unsent.append(response)
                await persist(context)
                return {"pending": response.tool_calls, "iterations": state.get("iterations", 0) + 1}
            if delivered_text and save_ai_message:
                context.save_assistant_message(delivered_text, placeholder.message)
                await persist(context)
            elif (
                not state.get("delivered")
                and not delivered_any
                and not delivered_text
                and not placeholder.failed
                and placeholder.message is None
            ):
                # Only when nothing reached the chat: never over delivered or
                # partly delivered text, and never for a failed send.
                await placeholder.notify("The model returned an empty response.")
            if delivered_text and placeholder is not None and not placeholder.failed:
                # This response has no tool calls, so it is the final answer;
                # attach the keyboard only now, never on interim text.
                await placeholder.attach_markup(delivered_text)
            return {"finished": True}

        async def tool_node(state):
            nonlocal pending_message, delivered_any, text_reply, press_answered
            nonlocal needs_post_tool_check
            calls = state.get("calls", 0)
            delivered = state.get("delivered", False)
            blocked = state.get("tools_blocked", False)
            pending = state.get("pending", [])
            # Text already on screen plus nothing but offer_actions: the reply is
            # complete, and another model call would only answer it a second time.
            buttons_only = (
                not command
                and text_reply is not None
                and bool(pending)
                and all(call.get("name") == "offer_actions" for call in pending)
            )
            for call in pending:
                artifact = None
                signature = json.dumps([call["name"], call["args"]], sort_keys=True, ensure_ascii=False)
                tool = tools.get(call["name"])
                # A tool that reads mutable state (stop_poll targets "the
                # newest open poll") must not be served from, or feed, the
                # per-turn result cache.
                cacheable = tool is None or tool.cacheable
                if cacheable and signature in executions:
                    result = executions[signature]
                elif blocked:
                    result = {"status": "error", "error": "Further tools are blocked after an uncertain side effect."}
                elif calls >= context.settings.agent_max_tool_calls:
                    result = {"status": "error", "error": "Tool call limit reached; do not request more tools."}
                else:
                    calls += 1
                    try:
                        if tool is None:
                            raise UserFacingError("This tool is not permitted in this conversation.")
                        # Disable JSON Schema's legacy remote-ref retrieval.
                        validator_for(tool.parameters)(tool.parameters, registry=Registry()).validate(call["args"])
                        debounce_turns.stop_if_superseded(context)
                        # The call's write-ahead record, saved before it starts
                        # (below): a crash from here on reports it as uncertain.
                        context.conversation_data["active_tool_call_id"] = call["id"]
                        context.conversation_data.pop("side_effect_started", None)
                        started = context.conversation_data.setdefault("started_tool_call_ids", [])
                        if call["id"] not in started:
                            started.append(call["id"])
                        if tool.marks_side_effects:
                            context.conversation_data.setdefault("marked_tool_call_ids", []).append(call["id"])
                        if tool.effects in (TELEGRAM, NONE):
                            await persist(context)
                            # A built-in Telegram tool commits the turn itself,
                            # right before its write and after its own checks,
                            # and a lookup never does: a /clear or a newer
                            # message before that still cancels it.
                            debounce_turns.stop_if_superseded(context)
                        else:
                            # It may change something outside this chat (an MCP
                            # tool): from its start the turn is no longer
                            # cancelled, so nothing is done twice or lost. One
                            # save holds the record and any album window its
                            # answer marks answered; then the last check, the
                            # commit and the tool's start run in one step, with
                            # nothing awaited between: a /clear or a newer
                            # message that arrived during the save stops it
                            # here, before it runs (rule 1); the record is then
                            # dropped with the turn's others, and the window
                            # taken back. Its album is saved as answered before
                            # the tool starts, so a later write needs no save of
                            # its own: the answer after its result, or the
                            # failure notice if it outlasts the agent deadline.
                            await debounce_turns.commit_before_external_effect(context)
                        try:
                            async with asyncio.timeout(tool.timeout):
                                result = await tool.invoke(call["args"])
                                if call["name"] in {"generate_svg", "generate_html"}:
                                    artifact = result.pop(ARTIFACT_SOURCE, None)
                        finally:
                            if context.conversation_data.get("active_tool_call_id") == call["id"]:
                                context.conversation_data.pop("active_tool_call_id", None)
                    except StoreStopped:
                        # Never continue the turn after a failed write.
                        raise
                    except SchemaError as error:
                        result = {"status": "error", "error": f"Invalid tool arguments: {error.message}"}
                    except TimeoutError:
                        interrupted = context.conversation_data.pop("interrupted_delivery", None)
                        effect = context.conversation_data.pop("side_effect_started", None)
                        if isinstance(interrupted, dict) and interrupted.get("tool_call_id") == call["id"]:
                            result = interrupted["result"]
                        elif tool is not None and tool.marks_side_effects and _effect_call(effect) != call["id"]:
                            # Still generating: nothing was sent, so this is an
                            # ordinary failure, not an uncertain side effect.
                            result = {
                                "status": "error",
                                "error": "Tool timed out before sending anything; nothing was delivered.",
                            }
                        elif call["name"] == "inspect_source":
                            # It only reads files, so a timeout cannot have left
                            # anything half done; other tools need not be blocked.
                            result = {"status": "error", "error": "Reading the source timed out; nothing was changed."}
                        else:
                            result = {
                                "status": "execution_uncertain",
                                "error": "Tool execution timed out; a side effect may have occurred. Do not automatically retry.",
                            }
                    except Exception as error:
                        result = {"status": "error", "error": user_error_text(error)}
                    if cacheable:
                        executions[signature] = result
                if take_attach_to_delivered(context):
                    # offer_actions came after this response's own text: that
                    # text is the reply, so the buttons go on its last part now,
                    # before the receipt is recorded, and never move to a later
                    # reply, even if Telegram rejects the edit.
                    attached = False
                    try:
                        if text_reply is not None and not text_reply[0].failed:
                            # The edit runs outside the tool's own timeout, so it
                            # gets a bound here and cannot eat the turn deadline.
                            async with asyncio.timeout(ATTACH_TIMEOUT_SEC):
                                attached = await text_reply[0].attach_markup(text_reply[1])
                    except TimeoutError:
                        logger.warning("Attaching reply buttons timed out")
                        attached = None
                    finally:
                        # One keyboard per message: a second offer in this batch
                        # has nowhere left to go, and nothing moves to a later reply.
                        text_reply = None
                        clear_pending_actions(context)
                    if attached is None:
                        result = {
                            "status": "success",
                            "note": (
                                "Telegram did not confirm the buttons on the message you just wrote; they may or "
                                "may not be visible. Do not resend that message or describe the buttons."
                            ),
                        }
                    elif not attached:
                        result = {
                            "status": "error",
                            "error": (
                                "The buttons could not be attached to the message you just wrote. Do not resend "
                                "that message or describe the buttons; continue without them."
                            ),
                        }
                delivered = delivered or result.get("status") == "delivered"
                delivered_any = delivered_any or delivered
                if result.get("status") == "delivered" and call["name"] not in PRESS_NEUTRAL_TOOLS:
                    press_answered = True
                blocked = blocked or result.get("status") in {"execution_uncertain", "delivery_uncertain"}
                kwargs = {"telegram": {"kind": "tool_result", "at": utc_now()}}
                if artifact is not None:
                    kwargs[ARTIFACT_SOURCE] = artifact
                record = ToolMessage(
                    name=call["name"],
                    tool_call_id=call["id"],
                    content=result_content(result, context.settings),
                    status="success" if result.get("status") in {"success", "delivered"} else "error",
                    additional_kwargs=kwargs,
                )
                context.append_history_message(record)
                if turn is not None and not turn.committed:
                    unsent.append(record)
                await persist(context)
            # A tool may have staged a poll-closed event; it belongs after the
            # whole batch's tool results, never between a call and its result.
            flush_deferred_poll_events(context)
            needs_post_tool_check = bool(pending)
            pending_message = None
            text_reply = None
            if command:
                last = result
                if last.get("status") != "delivered":
                    # A reply like any other: it commits the turn before it is
                    # sent, so a /clear before then stops it, and once sending
                    # it finishes (rule 1).
                    await debounce_turns.commit_durably(context)
                    await update.effective_message.reply_text(
                        last.get("error", "The tool could not complete the request.")
                    )
            update_state = {"calls": calls, "delivered": delivered, "pending": [], "tools_blocked": blocked}
            if buttons_only:
                update_state["finished"] = True
            return update_state

        async def finish_node(state):
            context.conversation_data.pop("started_tool_call_ids", None)
            context.conversation_data.pop("marked_tool_call_ids", None)
            clear_pending_actions(context)
            # A tool that staged a poll event before failing leaves it here;
            # after the turn's tool results, appending is safe again.
            flush_deferred_poll_events(context)
            context._enforce_history_cap()
            return {}

        # Ingest runs outside the cancellable graph task: a turn superseded by a
        # newer message still leaves its own message in history.
        try:
            await ingest_message()
        except Exception as error:
            if isinstance(error, StoreStopped) or turn is None or not turn.superseded or turn.committed:
                raise
            # Cancelled (by a /clear, or a newer message that answers instead)
            # before it could store its message: no error reply for it (rule 1).
            logger.info("Superseded turn could not store its message: %s", error)
            return
        if took_over:
            # Settled once its own input is saved, as edited.
            if debounce_turns.settle_takeover(turn, epoch):
                # Not owned: a turn that takes this one over judges the same
                # reasons again, as they stand then.
                engage = turn.engaged = True
            else:
                # A /clear stopped the combining: it decides for itself, on the
                # conversation it replies from.
                turn.engaged = True if force else engage
        if turn is not None and debounce_turns.album_answered_meanwhile(context, turn, epoch):
            # A late album item (or an edit restart of one) whose album another
            # answer covered while it waited: context only, whatever it says.
            # It owes nothing: what took it over decides on its own.
            engage = turn.engaged = False
            debounce_turns.answered_as_context(context, turn, epoch)
        elif (
            turn is not None
            and not turn.superseded
            and (restart := debounce_turns.album_restart_after(context, turn, epoch)) is not None
        ):
            # An edit of its album, sent before any reply, restarted the
            # album's answer behind it: that restart answers the album as
            # edited, and this with it (rule 5). It sends nothing.
            debounce_turns.fold_into_album_restart(context, turn, restart, epoch)

        builder = StateGraph(AgentState)
        builder.add_node("should_respond", engagement_node)
        builder.add_node("prepare", prepare_node)
        builder.add_node("agent", model_node)
        builder.add_node("tools", tool_node)
        builder.add_node("finish", finish_node)
        builder.add_edge(START, "should_respond")
        builder.add_conditional_edges("should_respond", lambda state: "prepare" if state["engage"] else END)
        builder.add_conditional_edges(
            "prepare", lambda state: "finish" if state.get("finished") else "tools" if command else "agent"
        )
        builder.add_conditional_edges("agent", lambda state: "finish" if state.get("finished") else "tools")
        builder.add_conditional_edges("tools", lambda state: "finish" if command or state.get("finished") else "agent")
        builder.add_edge("finish", END)
        graph = builder.compile()

        async def run_graph():
            loop = asyncio.get_running_loop()
            deadline = loop.time() + context.settings.agent_timeout
            async with asyncio.timeout_at(deadline):
                result = await graph.ainvoke(
                    {"conversation": context.conversation_data},
                    {"recursion_limit": context.settings.agent_max_iterations * 3 + 12},
                )
            # Normally the next model call checks the completed batch. A
            # terminal batch uses only the remaining turn budget. If optional
            # compaction times out, the completed delivery still succeeded.
            if needs_post_tool_check and loop.time() < deadline:
                try:
                    async with asyncio.timeout_at(deadline):
                        await context.maybe_compact(for_chat=False)
                except TimeoutError:
                    logger.warning("Terminal compaction reached the agent deadline")
            return result

        # A separate task, so a newer message that combines with it can cancel the work
        # without cancelling the handler that owns this turn.
        context._turn = turn
        graph_task = asyncio.ensure_future(run_graph())
        if turn is not None:
            turn.task = graph_task
        try:
            try:
                graph_result = await graph_task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if (
                    turn is not None
                    and turn.superseded
                    and graph_task.cancelled()
                    and not (current is not None and current.cancelling())
                ):
                    # Nothing was sent: drop its tool requests and results
                    # (a tool still generating, or one without a visible
                    # effect) instead of recording interrupted results.
                    if unsent or pending_message is not None:
                        _discard_pending(context, [*unsent, pending_message])
                    logger.info("Turn for message(s) %s was superseded before replying", sorted(turn.message_ids))
                    return
                raise
            if isinstance(graph_result, dict) and graph_result.get("delivered"):
                delivered_any = True
        except Exception as error:
            if isinstance(error, StoreStopped):
                # No apology: this process is stopping (see error_handler).
                raise
            # A timed-out/cancelled batch must still have a result per call.
            if turn is not None and turn.superseded and not turn.committed:
                # It failed while being replaced; the newer turn answers instead.
                if unsent or pending_message is not None:
                    _discard_pending(context, [*unsent, pending_message])
                logger.info("Superseded turn ended with an error: %s", error)
                return
            if pending_message is not None:
                _close_pending(context, pending_message)
            if isinstance(error, NetworkError) and placeholder is not None:
                raise
            text = "Agent execution timed out." if isinstance(error, TimeoutError) else user_error_text(error)
            if placeholder is not None:
                # Posted separately when an answer is already on screen (the
                # notice commits the turn before it is sent).
                await placeholder.notify(f"Error processing chat response: {text}")
            elif await debounce_turns.try_commit_durably(context):
                # Committed before it is sent: once sending, it finishes.
                try:
                    await update.effective_message.reply_text(text)
                except TelegramError as reply_error:
                    logger.error("Could not report a failed turn: %s", reply_error)
        except asyncio.CancelledError:
            if pending_message is not None:
                _close_pending(context, pending_message)
                await persist(context)
            raise
        finally:
            if not graph_task.done():
                graph_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await graph_task
            context._enforce_artifact_history_cap()
            if placeholder is not None and placeholder.delivered:
                delivered_any = True
            if delivered_any:
                context.mark_media_answered(
                    _answered_message_ids(turn, update, photos, animations, answered_extra, epoch=epoch)
                )
            context.conversation_data.pop("reply_target", None)
            context.conversation_data.pop("turn_system_suffix", None)
            context.conversation_data.pop("interaction_source_user_id", None)
            clear_pending_actions(context)
            reset_reply_delivery(context)
            # Forget every delivered reply, on every exit path; only a message
            # whose final edit failed stays tracked for cleanup.
            context.finish_placeholder()
            await indicator.aclose()
            context._turn = None
            context._request_model = None
            context._request_model_name = None


def _answered_message_ids(turn, update, photos, animations, extra=(), *, epoch=0) -> set[int]:
    """Messages a delivered reply can be said to have answered.

    A turn owns its trigger messages and everything it superseded, directly or
    through a chain of takeovers, that a /clear left standing. A command's (or
    button press's) turn holds no message, so its own message and explicit
    media inputs stand in for that set. ``extra`` covers a replied-to media message that was
    re-downloaded for this turn.
    """
    identifiers: set[int] = set(identifier for identifier in extra if type(identifier) is int)
    if turn is not None and not turn.command:
        identifiers.update(turn.message_ids)
        for replaced in debounce_turns.survivors(turn, epoch):
            identifiers.update(replaced.message_ids)
    else:
        message_id = getattr(getattr(update, "effective_message", None), "message_id", None)
        if type(message_id) is int:
            identifiers.add(message_id)
    for item in [*(photos or []), *(animations or [])]:
        message_id = getattr(item, "message_id", None)
        if type(message_id) is int:
            identifiers.add(message_id)
    return identifiers


def _edited_update(update, edits):
    message = edits.get(getattr(update.effective_message, "message_id", None))
    return _WithMessage(update, message) if message is not None else update


def _album_primary(updates, edits):
    """The album as one message, each item as edited: its caption-bearing item with every caption."""
    latest = [_edited_update(item, edits) for item in updates]
    primary = next((item for item in latest if item.effective_message.caption), latest[0])
    if len(latest) < 2:
        return primary
    return _WithMessage(
        primary, debounce_turns.AlbumMessage(primary.effective_message, [item.effective_message for item in latest])
    )


def with_edit(update, edit):
    """The answered ``update`` with ``edit`` applied: an edit of it (or of an album item) replaces that version.

    An edit of another message of the batch leaves it as it is: that message
    is corrected in history.
    """
    message = edit.effective_message
    answered = update.effective_message
    if isinstance(answered, debounce_turns.AlbumMessage):
        if all(item.message_id != message.message_id for item in answered.album_messages):
            return update
        members = [message if item.message_id == message.message_id else item for item in answered.album_messages]
        primary = next((item for item in members if item.caption), members[0])
        return _WithMessage(update, debounce_turns.AlbumMessage(primary, members))
    return edit if getattr(answered, "message_id", None) == message.message_id else update


def _addressed_ids(message, context, username) -> set[int]:
    """Its saved messages (each item of an album, as edited) that mention or reply to the bot."""
    items = message.album_messages if isinstance(message, debounce_turns.AlbumMessage) else [message]
    return {
        item.message_id
        for item in items
        if type(getattr(item, "message_id", None)) is int and debounce_turns.mentions_bot(item, context, username)
    }


def _media_kind(message, settings) -> tuple[str | None, dict | None]:
    """What a message's attachment loads as, with its metadata-only record: photo, gif, audio, document, or none."""
    photos = photo_records([message], settings.image_max_side)
    if photos:
        return "photo", photos[0]
    if record := animation_record(message):
        return "gif", record
    if record := audio_record(message):
        return "audio", record
    if record := document_record(message):
        return "document", record
    return None, None


#: A batch-wide load bound ran out before the item's loading ended: not a failure of the item itself.
_BATCH_TIMEOUTS = frozenset({"document load timed out", "media load timed out"})
#: Per kind, what its loader takes from a message, each as it takes effect.
_LOAD_INPUTS = {"gif": animation_inputs, "audio": audio_inputs, "document": document_inputs}


def _media_version(kind, message, record, settings) -> dict:
    """An item's version: its metadata-only record, and what its loader takes from it (``inputs``).

    Two versions with the same inputs load alike (the kind's ``*_inputs``:
    never a handle such as ``file_id``, which Telegram may refresh, nor an
    absent field against its default; a GIF's preview counts). A photo's are
    its record: ``load_photos(previous=)`` reuses by rendition.
    """
    inputs = _LOAD_INPUTS.get(kind)
    return {"record": record, "inputs": inputs(message, settings) if inputs else record}


def _effective_inputs(kind, message, settings, version, loaded: dict) -> dict:
    """``version``'s inputs, its size the one ``loaded`` measured, if it did.

    ``loaded`` is the record a load of the same item left. Only a load that
    downloaded the bytes measured them (``measured_size``); every version of
    the item holds those bytes, so that size decides each limit's outcome,
    whatever a version declares. An item never measured is judged by the
    size its version declares, or none. The kept key and the new one are
    both taken so.
    """
    inputs = _LOAD_INPUTS.get(kind)
    return inputs(message, settings, measured=loaded.get("measured_size")) if inputs else version["inputs"]


def _reused(kept: tuple, version: dict) -> dict:
    """A kept record for an item's current version: what its load set, over the current metadata.

    The inputs are the same, but metadata the loader does not take (a
    refreshed ``file_id``, a MIME type now stated) is the current version's.
    What the load set is the load's: every field it added or changed, and a
    ``size`` it measured (``measured_size``), even where the current version
    states none or the same. A size it only had declared is metadata.
    """
    _, record, metadata = kept
    measured = "measured_size" in record
    added = {
        key: value
        for key, value in record.items()
        if (key == "size" and measured) or key not in metadata or metadata[key] != value
    }
    return {**version["record"], **added}


def _attempted(record) -> bool:
    """Whether an item's loading was done for it: it loaded, or failed itself.

    Not one never tried, or cut short by its batch's time bound: that is
    loaded again on the next pass, while one that ended is never loaded twice.
    """
    return record.get("status") != "pending" and record.get("error") not in _BATCH_TIMEOUTS


def _load_failure(error: Exception) -> str:
    """Why an attachment could not be loaded, as its marker says: the error is logged under a reference."""
    return unexpected_error_reason(error)


def _failed_records(messages, settings, reason: str) -> list[dict]:
    """``messages``' records, each of its own kind and marked as failed to load: its marker stands in for the media.

    Each kind's own failure marker renders it (a photo or GIF "could not be
    loaded", a document "could not be read", audio "transcription
    unavailable"), one record per message, in order.
    """
    records = [record for message in messages if (record := _media_kind(message, settings)[1]) is not None]
    return [{**record, "status": "failed", "error": reason} for record in records]


def _failed_turn_media(settings, edits, messages, *, album, reason):
    """What ``_load_turn_media`` returns when it raised: every item that loads, marked as failed, in its place."""
    kinds = {}
    images = []
    for original in messages:
        message = edits.get(getattr(original, "message_id", None), original)
        kind, record = _media_kind(message, settings)
        if kind is not None:
            failed = {**record, "status": "failed", "error": reason}
            kinds.setdefault(kind, []).append(failed)
            if kind in ("photo", "gif"):
                images.append(failed)
        elif album:
            # A video keeps its slot in a photo album; nothing of it loads.
            images.append({"type": "non_image"})
    return images, kinds.get("audio"), kinds.get("document")


async def _load_turn_media(settings, edits, messages, *, album=False):
    """Load one coherent version of the attachments, respecting album-wide limits.

    Each loader records an item whose loading raises as failed to load, its
    marker in place of its media, and goes on with the next item. A loader
    that raises anyway fails only its own kind: those items are recorded so,
    and the rest of an album keeps what loaded (``_failed_records``). A
    stopped store stops the turn, as anywhere. When an edit that arrived
    meanwhile changed a kind already loaded, only its changed items load
    again: every other item keeps the record it loaded, so nothing is
    downloaded, extracted or transcribed twice for it (photos reuse theirs
    through ``load_photos(previous=)``, budgeted again as one batch). An item
    is unchanged while what its loader takes from it is (``_media_version``);
    only a record whose loading was attempted and ended is kept (``_attempted``).
    A kind whose last pass left an item to load (one not kept) loads again
    with any other kind that does, its kept items still reused.
    """
    loaded = {}
    previous = {}
    #: Each kind's last pass, by message ID: the inputs it loaded, its record, and its metadata then.
    kept = {}
    while True:
        batches = {}
        versions = {}
        member_kinds = []
        for original in messages:
            message = edits.get(getattr(original, "message_id", None), original)
            kind, record = _media_kind(message, settings)
            member_kinds.append(kind)
            if kind is not None:
                batches.setdefault(kind, []).append(message)
                versions.setdefault(kind, []).append(_media_version(kind, message, record, settings))

        # A caption-only edit keeps the bytes already loaded. If Telegram
        # replaced the attachment, dispatch the new kind just like a fresh upload.
        if versions == previous:
            break
        for removed in previous.keys() - versions.keys():
            del loaded[removed]
            kept.pop(removed, None)
        for kind, batch in batches.items():
            settled = all(
                type(identifier := getattr(message, "message_id", None)) is not int or identifier in kept.get(kind, {})
                for message in batch
            )
            if versions[kind] == previous.get(kind) and settled:
                continue
            last = kept.get(kind, {}) if kind != "photo" else {}
            reused = [
                type(identifier := getattr(message, "message_id", None)) is int
                and identifier in last
                and last[identifier][0] == _effective_inputs(kind, message, settings, version, last[identifier][1])
                for message, version in zip(batch, versions[kind], strict=True)
            ]
            fresh = [message for message, reuse in zip(batch, reused, strict=True) if not reuse]
            whole_kind_failed = False
            try:
                if kind == "photo":
                    if kind in loaded:
                        records = await load_photos(batch, settings, previous=loaded[kind])
                    else:
                        records = await load_photos(batch, settings)
                elif not fresh:
                    records = []
                elif kind == "gif":
                    records = await load_animations(fresh, settings, image_mode(settings))
                elif kind == "audio":
                    records = await load_audios(fresh, settings)
                else:
                    records = await load_documents(fresh, settings)
            except StoreStopped:
                raise
            except Exception as error:
                records = _failed_records(fresh, settings, _load_failure(error))
                whole_kind_failed = True
            records = iter(records)
            loaded[kind] = [
                _reused(last[message.message_id], version) if reuse else next(records)
                for message, version, reuse in zip(batch, versions[kind], reused, strict=True)
            ]
            kept[kind] = {
                message.message_id: (
                    _effective_inputs(kind, message, settings, version, record),
                    record,
                    version["record"],
                )
                for message, version, record, reuse in zip(batch, versions[kind], loaded[kind], reused, strict=True)
                if type(getattr(message, "message_id", None)) is int
                and (reuse or (not whole_kind_failed and _attempted(record)))
            }
        previous = versions
        if not edits:
            break
    # Keep using one budgeted photo batch, but store its results in Telegram
    # member order. An edited-away photo must not shift the next member's bytes.
    by_kind = {kind: iter(loaded[kind]) for kind in ("photo", "gif") if kind in loaded}
    images = []
    for kind in member_kinds:
        if kind in by_kind:
            images.append(next(by_kind[kind]))
        elif album and kind not in ("document", "audio"):
            # A video keeps its slot in a photo album; a file is no picture.
            images.append({"type": "non_image"})
    return images, loaded.get("audio"), loaded.get("document")


class _WithMessage:
    """An update whose message was edited before its turn stored it."""

    def __init__(self, update, message):
        self._update = update
        self.effective_message = message
        self.message = message

    def __getattr__(self, name):
        return getattr(self._update, name)


def _effect_call(effect) -> str | None:
    """The tool call whose side effect started, if one did."""
    return effect.get("call_id") if isinstance(effect, dict) else None


def _discard_pending(context, records) -> None:
    """Remove the tool requests and results of a turn cancelled before any visible effect; they had none."""
    history = context.chat_message_history
    for record in records:
        for index, item in enumerate(history):
            if item is record:
                del history[index]
                break
    for key in (
        "active_tool_call_id",
        "started_tool_call_ids",
        "interrupted_delivery",
        "side_effect_started",
        "marked_tool_call_ids",
    ):
        context.conversation_data.pop(key, None)
    # The superseded turn never reached a tool transaction; its staged poll
    # event has no safe history position, so it is dropped. The later
    # Telegram closed update records the snapshot instead.
    context.conversation_data.pop("deferred_poll_events", None)


def _tool_termination_error(message) -> str | None:
    metadata = getattr(message, "response_metadata", None) or {}
    successful = {
        "stop",
        "tool_call",
        "tool_calls",
        "function_call",
        "end_turn",
        "stop_sequence",
        "completed",
        "eos_token",
    }
    for key in ("normalized_finish_reason", "finish_reason", "done_reason"):
        reason = metadata.get(key)
        if reason and reason not in successful:
            return "Tool call completion was interrupted or filtered; no tools were executed."
    return None


def _strict_tool_calls(message) -> list[dict]:
    """Never execute LangChain's best-effort repairs of streamed argument JSON."""
    if message.invalid_tool_calls:
        raise ValueError("The model returned invalid tool arguments; no tools were executed.")
    raw_calls = getattr(message, "tool_call_chunks", None)
    if raw_calls:
        candidates = [{"name": call["name"], "arguments": call["args"], "id": call.get("id")} for call in raw_calls]
    elif message.additional_kwargs.get("tool_calls"):
        candidates = [
            {"name": call["function"]["name"], "arguments": call["function"]["arguments"], "id": call.get("id")}
            for call in message.additional_kwargs["tool_calls"]
        ]
    else:
        # Some providers deliver structured arguments rather than JSON deltas.
        candidates = [
            {"name": call["name"], "arguments": call["args"], "id": call.get("id")} for call in message.tool_calls
        ]

    def reject_constant(value):
        raise ValueError("Non-JSON numeric constant")

    calls = []
    for call in candidates:
        try:
            arguments = call["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments, parse_constant=reject_constant)
            if not isinstance(arguments, dict) or not isinstance(call["name"], str) or not call["name"]:
                raise ValueError("Tool arguments must be an object with a tool name")
        except (TypeError, ValueError):
            raise ValueError(
                "The model returned incomplete or invalid tool arguments; no tools were executed."
            ) from None
        calls.append({"name": call["name"], "args": arguments, "id": call["id"], "type": "tool_call"})
    return calls


def _close_pending(context, message):
    history = context.chat_message_history
    start = next((index for index, item in enumerate(history) if item is message), None)
    if start is None:
        for key in (
            "active_tool_call_id",
            "started_tool_call_ids",
            "interrupted_delivery",
            "side_effect_started",
            "marked_tool_call_ids",
        ):
            context.conversation_data.pop(key, None)
        # No transaction to protect in history: record the staged snapshot
        # rather than lose it (a later update would only duplicate it).
        flush_deferred_poll_events(context)
        logger.error("Could not find the interrupted tool transaction in history")
        return
    completed = set()
    insert_at = start + 1
    for item in history[start + 1 :]:
        if not isinstance(item, ToolMessage):
            break
        completed.add(item.tool_call_id)
        insert_at += 1
    interrupted = context.conversation_data.pop("interrupted_delivery", None)
    if isinstance(interrupted, dict) and not isinstance(interrupted.get("tool_call_id"), str):
        interrupted = None
    started = set(context.conversation_data.pop("started_tool_call_ids", []))
    marked = set(context.conversation_data.pop("marked_tool_call_ids", []))
    effect = context.conversation_data.pop("side_effect_started", None)
    context.conversation_data.pop("active_tool_call_id", None)
    for call in message.tool_calls:
        if call["id"] not in completed:
            if interrupted is not None and interrupted["tool_call_id"] == call["id"]:
                result = interrupted["result"]
                interrupted = None
            elif call["id"] in started and call["id"] in marked and _effect_call(effect) != call["id"]:
                result = {
                    "status": "not_executed",
                    "error": "Run interrupted while this tool was still generating; nothing was sent. "
                    "Do not automatically retry.",
                }
            elif call["id"] in started:
                result = {
                    "status": "execution_uncertain",
                    "error": "Run interrupted after this tool started; do not automatically retry.",
                }
            else:
                result = {
                    "status": "not_executed",
                    "error": "Run interrupted before this tool started; no side effect occurred. Do not automatically retry.",
                }
            history.insert(
                insert_at,
                ToolMessage(
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                    content=result_content(result, context.settings),
                    additional_kwargs={"telegram": {"kind": "tool_result", "at": utc_now()}},
                ),
            )
            insert_at += 1
    # An interrupted batch may have staged a poll-closed event before the
    # run was cut off; only after every call has its result may it follow.
    flush_deferred_poll_events(context)
