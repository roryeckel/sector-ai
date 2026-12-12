import asyncio
import logging

from telegram import Update
from telegram.error import NetworkError

from .agent import run_agent
from .artifacts import reply_artifact
from .errors import StoreStopped, UserFacingError
from .history import usage_reply
from .images import describe_pending_images
from .logging_utils import log_prompt, user_error_text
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
            raise UserFacingError("Conversation exceeds the model's context window. Compact or clear context.")
        messages = context.add_reply_artifact(messages, artifact, "chat", limit=context.chat_input_limit(budget))
        log_prompt(logger, context.settings, "Respond", messages)
        stream_generator = context.generation_request(context.bot_llm, "chat").astream(messages)
        # Delivery failures are handled inside and never re-run the model.
        response = await handle_streaming_response(
            context, response_message, stream_generator, "Chat", allow_empty=allow_empty
        )

        if response.startswith("AI:"):
            logger.warning("Removing AI Prefix from response")
            response = response[3:].strip()

        if save_ai_message and response:
            context.save_assistant_message(response, response_message.message)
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
