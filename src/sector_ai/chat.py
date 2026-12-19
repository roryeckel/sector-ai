import asyncio
import logging

from telegram import Update
from telegram.error import NetworkError

from .agent import (
    PROPOSAL_OMITTED_REPLY,
    _chunk_has_call_data,
    _malformed_tool_finish_reason,
    _reconcile_proposal_seen,
    _register_proposal_messages,
    _response_could_be_proposal,
    _response_has_tool_call,
    run_agent,
)
from .artifacts import reply_artifact
from .errors import ModelResponseError, StoreStopped, UserFacingError, is_model_parse_error
from .generation import closing_stream
from .history import usage_reply
from .images import describe_pending_images
from .logging_utils import log_prompt, quiet_serialization_warnings, user_error_text
from .sector_context import SectorContext
from .storage.hooks import persist
from .streaming_handler import LazyReply, handle_streaming_response
from .typing_indicator import typing

logger = logging.getLogger(__name__)


async def stream_chat(
    update: Update,
    context: SectorContext,
    system_prompt: str = None,
    save_ai_message=True,
    *,
    response_message=None,
    allow_empty=False,
) -> bool:
    """Stream a plain reply into ``response_message``; report visible delivery.

    Without one, the reply is posted when the first text arrives and the chat
    shows "typing" until then (and while it streams).
    """
    if response_message is None:
        await context.remove_pending_placeholder()
        async with typing(update.effective_message):
            return await stream_chat(
                update,
                context,
                system_prompt,
                save_ai_message,
                response_message=LazyReply(context, update.effective_message, allow_buttons=system_prompt is None),
            )

    delivered = False
    artifact = reply_artifact(context.chat_message_history, update.effective_message)
    try:
        for attempt in range(3):
            try:
                # This path is also used after tools exhaust their budget or
                # have an uncertain side effect. Their new results must be
                # compacted and checked before sending another model request.
                await context.maybe_compact()
                await context.ensure_reply_target()
                await describe_pending_images(context)
                await persist(context)
                messages = context.get_templated_messages(system_prompt=system_prompt).format_messages(
                    **await context.get_system_template_dict()
                )
                break
            except NetworkError as e:
                # Preparation only (get_me and friends); nothing was sent yet.
                if attempt == 2:
                    raise
                logger.warning("Telegram network error while preparing a reply (%s); retrying", e)
                await asyncio.sleep(5.0 * (attempt + 1))
        budget = await context.get_context_budget()
        if await context.chat_prompt_exceeds(messages, budget):
            # Restored reply media or pending image descriptions can push the
            # final prompt over after the earlier compaction check. Try safe
            # history trimming once before refusing a prompt that can fit.
            await context._trim_to_budget(context.chat_input_limit(budget))
            messages = context.get_templated_messages(system_prompt=system_prompt).format_messages(
                **await context.get_system_template_dict()
            )
        if await context.chat_prompt_exceeds(messages, budget):
            raise UserFacingError("Conversation exceeds the model's context window. Compact or clear context.")
        messages = context.add_reply_artifact(messages, artifact, "chat", limit=context.chat_input_limit(budget))
        log_prompt(logger, context.settings, "Respond", messages)
        stream_generator = context.generation_request(context.bot_llm, "chat").astream(messages)
        aggregate = None
        proposal_seen = False
        proposal_provisional = False
        stream_uncertain = False

        async def observed_stream():
            nonlocal aggregate, proposal_seen, proposal_provisional, stream_uncertain
            try:
                with quiet_serialization_warnings():
                    async with closing_stream(stream_generator) as chunks:
                        async for chunk in chunks:
                            if not proposal_seen:
                                if _response_has_tool_call(chunk, "propose_skill_change"):
                                    proposal_seen = True
                                elif _response_could_be_proposal(chunk, "propose_skill_change"):
                                    proposal_provisional = True
                            aggregate = chunk if aggregate is None else aggregate + chunk
                            if not stream_uncertain and (
                                _malformed_tool_finish_reason(chunk) or _malformed_tool_finish_reason(aggregate)
                            ):
                                stream_uncertain = True
                            if not proposal_seen and _chunk_has_call_data(chunk):
                                if _response_has_tool_call(aggregate, "propose_skill_change"):
                                    proposal_seen = True
                                elif not proposal_provisional and _response_could_be_proposal(
                                    aggregate, "propose_skill_change"
                                ):
                                    proposal_provisional = True
                            yield chunk
                    proposal_seen = _reconcile_proposal_seen(aggregate, proposal_seen or proposal_provisional)
                    proposal_provisional = False
            except Exception as error:
                if isinstance(error, (TimeoutError, NetworkError, StoreStopped, UserFacingError)):
                    raise
                uncertain = is_model_parse_error(error)
                if uncertain:
                    stream_uncertain = True
                raise ModelResponseError(uncertain=uncertain) from None

        def proposal_detected() -> bool:
            return (
                stream_uncertain
                or proposal_seen
                or proposal_provisional
                or (aggregate is not None and _response_has_tool_call(aggregate, "propose_skill_change"))
            )

        def result_log_text(visible_text: str) -> str:
            if proposal_detected():
                return "[skill proposal response omitted from log]"
            return visible_text

        proposal_response = False
        try:
            # Delivery failures are handled inside and never re-run the model.
            response = await handle_streaming_response(
                context,
                response_message,
                observed_stream(),
                "Chat",
                allow_empty=allow_empty,
                result_log_filter=result_log_text,
                allow_markup=lambda: not proposal_detected(),
            )
        finally:
            proposal_response = _register_proposal_messages(
                context,
                response_message,
                update,
                aggregate,
                proposal_detected=proposal_seen or proposal_provisional or stream_uncertain,
            )
            if proposal_response:
                await persist(context)

        if response.startswith("AI:"):
            logger.warning("Removing AI Prefix from response")
            response = response[3:].strip()

        if save_ai_message and response:
            saved = PROPOSAL_OMITTED_REPLY if proposal_response else response
            context.save_assistant_message(saved, response_message.message)
            await persist(context)
        delivered = bool(response) or bool(getattr(response_message, "delivered", False))
    except (NetworkError, StoreStopped):
        # A stopped store says nothing more in Telegram (see error_handler).
        raise
    except Exception as e:
        await response_message.notify(f"Error processing chat response: {user_error_text(e)}")
        delivered = getattr(response_message, "delivered", False)
    finally:
        context.finish_placeholder()
    return delivered


async def chat_cmd(update: Update, context: SectorContext) -> None:
    if len((update.effective_message.text or "").split(maxsplit=1)) <= 1:
        # Its usage reply keeps its place in line, as an answer would (rule 1).
        await usage_reply(update, context, "Please enter your message to me.")
        return

    await run_agent(update, context, force=True)


async def handle_chat(update: Update, context: SectorContext, system_prompt: str = None, save_ai_message=True) -> None:
    await run_agent(
        update, context, force=True, ingest=False, system_prompt=system_prompt, save_ai_message=save_ai_message
    )
