import logging
from io import BytesIO

from langchain_core.prompts import PromptTemplate
from telegram import Update

from .admin import admin_only
from .chat_metadata import instruction_messages, strip_internal_envelope
from .history import resetting_control
from .logging_utils import log_prompt
from .message_text import message_refused, message_text
from .sector_context import SectorContext
from .storage.hooks import persist
from .telegram_format import MESSAGE_LIMIT, utf16_len
from .typing_indicator import typing
from .usage import record_usage

logger = logging.getLogger(__name__)

#: Telegram counts UTF-16 units and rejects a message over MESSAGE_LIMIT of
#: them. The cutoff leaves room for the reply's framing line plus slack, in the
#: same unit, so a prompt that would be rejected goes out as a file instead.
CHARACTERIZATION_TEXT_LIMIT = (
    MESSAGE_LIMIT - utf16_len("Update the system prompt to generated characterization:\n") - 40
)


async def _send_characterization(update: Update, characterization: str) -> None:
    """Show the generated characterization, as a file when a message cannot hold it."""
    if utf16_len(characterization) <= CHARACTERIZATION_TEXT_LIMIT:
        await update.message.reply_text(f"Update the system prompt to generated characterization:\n{characterization}")
        return
    # The framing line is chat scaffolding; the file holds only the prompt.
    await update.message.reply_document(
        filename="characterization.txt",
        caption="Generated characterization (too long for a message); the system prompt was updated. See the attached file.",
        document=BytesIO(characterization.encode("utf-8")),
    )


@admin_only
@resetting_control
async def characterize_cmd(update: Update, context: SectorContext, *, pending_before_clear) -> None:
    """Replace this conversation's system prompt. Admin-only: it rewrites the bot's behaviour."""
    if context.is_processed(update):
        return
    # Labels and route now, as for any accepted update. The key is marked only
    # with the new prompt: a run that changes nothing (cancelled, failed,
    # refused or without a prompt) leaves none for a later save to commit, so
    # a redelivery after a restart runs it again.
    context.observe_update(update)
    system_template_dict = await context.get_system_template_dict()
    template = PromptTemplate(
        template=context.settings.system_prompts.characterizer, input_variables=["input", *system_template_dict.keys()]
    )
    characterization_prompt = update.message.text.split(maxsplit=1)
    if len(characterization_prompt) <= 1:
        await update.message.reply_text("No prompt provided.")
        return
    characterization_prompt = characterization_prompt[-1]
    log_prompt(logger, context.settings, "Characterization", characterization_prompt)
    # No chat context here. The task is "write a system prompt", and a model
    # shown the internal trust note and the chat snapshot copies them into the
    # prompt it writes.
    messages = instruction_messages(
        template,
        {"input": characterization_prompt, **system_template_dict},
        input_key="input",
        input_text=characterization_prompt,
    )
    async with typing(update.message):
        message = await context.bind_cache(context.bot_llm, "characterize").ainvoke(messages)
        record_usage(context, "characterize", message)
        if message_refused(message):
            await update.message.reply_text(message_text(message) or "The model refused the request.")
            return
        characterization = strip_internal_envelope(message_text(message))
        if not characterization.strip():
            await update.message.reply_text("The model returned an empty response; the system prompt was not changed.")
            return
        if "SECTOR_AI_INPUT" in characterization:
            # It echoed the internal placeholder instead of writing a prompt.
            await update.message.reply_text(
                "The model echoed an internal placeholder; the system prompt was not changed. Try again."
            )
            return
        log_prompt(logger, context.settings, "Generated system", characterization)
        durable = context.bot_data.get("chat_store") is not None
        if not durable:
            await _send_characterization(update, characterization)
        # The key commits with the new prompt and the cleared history.
        context.mark_processed(update)
        context.clear_history(pending_before_clear=pending_before_clear)
        if durable:
            from .skills import discard_topic_drafts

            await discard_topic_drafts(context)
        context.chat_system_prompt = characterization
        if durable:
            await persist(context)
            await _send_characterization(update, characterization)
