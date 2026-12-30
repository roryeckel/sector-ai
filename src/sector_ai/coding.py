import logging
from io import BytesIO

from langchain_core.prompts import PromptTemplate
from telegram import MessageEntity, Update
from telegram.error import BadRequest, NetworkError

from .artifacts import (
    code_filename,
    reply_artifact,
    retain_artifact,
    source_excerpt,
    split_filename_header,
    unfence_code,
)
from .capabilities import edit_and_deliver_image, generate_and_deliver_image
from .chat_metadata import CODE_ARTIFACT_KIND, instruction_messages, with_context
from .errors import UserFacingError
from .history import record_content_command
from .image_generation import image_generator
from .logging_utils import log_prompt
from .message_text import message_refused, message_text, output_was_truncated
from .sector_context import SectorContext
from .storage.hooks import persist
from .telegram_format import MESSAGE_LIMIT, utf16_len
from .typing_indicator import typing
from .usage import record_usage

logger = logging.getLogger(__name__)


@record_content_command
async def code_cmd(update: Update, context: SectorContext) -> None:
    system_template_dict = {
        **await context.get_system_template_dict(),
        "MAX_LEN": context.settings.code_max_source_chars,
    }
    template = PromptTemplate(
        template=context.settings.system_prompts.code, input_variables=["input", *system_template_dict.keys()]
    )
    code_prompt = update.message.text.split(maxsplit=1)
    if len(code_prompt) <= 1:
        await update.message.reply_text("No prompt provided.")
        return
    code_prompt = code_prompt[-1]
    log_prompt(logger, context.settings, "Code", code_prompt)
    messages = with_context(
        instruction_messages(
            template,
            {"input": code_prompt, **system_template_dict},
            input_key="input",
            input_text=code_prompt,
        ),
        context,
    )
    async with typing(update.message):
        await _reply_with_code(update, context, messages)


async def _reply_with_code(update: Update, context: SectorContext, messages) -> None:
    request = context.generation_request(context.bot_llm, "code")
    artifact = reply_artifact(context.chat_message_history, update.effective_message)
    if request.controls.max_output_tokens or artifact is not None:
        window = await context.get_context_budget()
        try:
            budget = context.generation_input_budget("code", window)
        except UserFacingError as error:
            await update.message.reply_text(str(error))
            return
        limit = min(window * 0.9, budget)
        if context.generation_prompt_tokens("code", messages) > limit:
            await update.message.reply_text("The code request is too large for the model's context window.")
            return
        messages = context.add_reply_artifact(messages, artifact, "code", limit=limit)
    for _ in range(3):
        try:
            message = await request.ainvoke(messages)
        except TimeoutError:
            await update.message.reply_text("Code generation timed out.")
            return
        record_usage(context, "code", message)
        if message_refused(message):
            await update.message.reply_text(message_text(message) or "The model refused the request.")
            return
        if output_was_truncated(message):
            await update.message.reply_text("The generated code hit its output limit. Try a smaller request.")
            return
        suggestion, code = split_filename_header(message_text(message))
        source, language = unfence_code(code)
        filename = code_filename(suggestion, language)
        if not source.strip():
            await update.message.reply_text("The model returned no code.")
            return
        limit = context.settings.code_max_source_chars
        if len(source) > limit:
            await update.message.reply_text(f"Generated code exceeds the configured {limit:,}-character source limit.")
            return
        logger.info("Generated code source_chars=%d", len(source))
        if utf16_len(source) > MESSAGE_LIMIT:
            await _send_code_file(update, context, source, filename)
            return
        try:
            entity = MessageEntity(MessageEntity.PRE, 0, utf16_len(source), language=language or None)
            sent = await update.message.reply_text(source, parse_mode=None, entities=[entity])
        except BadRequest as e:
            if "message is too long" in str(e).lower():
                await _send_code_file(update, context, source, filename)
                return
            logger.warning("Telegram rejected inline code; retrying", exc_info=True)
            continue
        await _remember_code(context, sent, source)
        return
    await update.message.reply_text("Failed to generate valid code snippet.")


async def _remember_code(context: SectorContext, sent, source: str, *, filename: str | None = None) -> None:
    artifact = retain_artifact("code", source, context.settings, sent)
    excerpt, truncated = source_excerpt(source, context.settings)
    notes = [f"Delivered as {filename}."] if filename else []
    if artifact is None and not notes:
        notes.append("Code was delivered in this chat.")
    if artifact is not None and truncated:
        notes.append(f"Source excerpt ({len(source):,} characters in the full source).")
    if notes:
        excerpt = "\n\n".join(filter(None, [" ".join(notes), excerpt]))
    context.save_assistant_message(
        excerpt, sent, artifact=artifact, kind=CODE_ARTIFACT_KIND, filename=filename, source_truncated=truncated
    )
    await persist(context)
    await context.maybe_compact(for_chat=False)


async def _send_code_file(update: Update, context: SectorContext, source: str, filename: str) -> None:
    try:
        sent = await update.message.reply_document(document=BytesIO(source.encode("utf-8")), filename=filename)
    except BadRequest:
        logger.warning("Telegram rejected the generated code file", exc_info=True)
        await update.message.reply_text("Telegram rejected the generated code file.")
    except NetworkError:
        logger.warning("Telegram did not confirm code file delivery", exc_info=True)
        await update.message.reply_text("Telegram did not confirm code file delivery. Check the chat before retrying.")
    else:
        context.remember_sent(sent)
        await _remember_code(context, sent, source, filename=filename)


async def html_cmd(update: Update, context: SectorContext) -> None:
    await artifact_command(update, context, "html")


async def svg_cmd(update: Update, context: SectorContext) -> None:
    await artifact_command(update, context, "svg")


@record_content_command
async def image_cmd(update: Update, context: SectorContext) -> None:
    """Send a literal text prompt to the image provider without calling the chat model."""
    message = update.effective_message
    if not context.settings.image_generation_provider:
        await message.reply_text(
            "Image generation is disabled. Configure SECTOR_AI_IMAGE_GENERATION_PROVIDER with comfyui or openai."
        )
        return
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2:
        await message.reply_text("Usage: /image <description>")
        return
    async with typing(message):
        result = await generate_and_deliver_image(parts[1].strip(), update, context, command=True)
    if result["status"] != "delivered":
        await message.reply_text(result["error"])


@record_content_command
async def edit_image_cmd(update: Update, context: SectorContext) -> None:
    """Edit one image directly, with the same ordering and redelivery rules as /image."""
    message = update.effective_message
    if not context.settings.image_edit_enabled:
        await message.reply_text("Image editing is disabled. Configure an edit workflow or enable OpenAI image edits.")
        return
    parts = (message.text or "").split(maxsplit=1)
    option = "[--strength 0.05–0.95] " if image_generator(context.bot_data).supports_strength else ""
    usage = f"Usage: /edit-image {option}<description>. Reply to an image or use the last one."
    if len(parts) < 2:
        await message.reply_text(usage)
        return
    prompt = parts[1].strip()
    strength = None
    if prompt.split(maxsplit=1)[0] == "--strength":
        try:
            _, value, prompt = prompt.split(maxsplit=2)
            strength = float(value)
        except ValueError:
            await message.reply_text(usage)
            return
    async with typing(message):
        result = await edit_and_deliver_image(prompt, update, context, command=True, strength=strength)
    if result["status"] != "delivered":
        await message.reply_text(result["error"])


async def artifact_command(update, context, command: str) -> None:
    parts = (update.effective_message.text or "").split(maxsplit=1)
    if len(parts) < 2:
        from .history import usage_reply

        # Its usage reply keeps its place in line, as an answer would (rule 1).
        await usage_reply(update, context, "No prompt provided.")
        return
    from .agent import run_agent

    await run_agent(update, context, command=command, prompt=parts[1])
