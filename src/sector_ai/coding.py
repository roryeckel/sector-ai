import logging
import math
from io import BytesIO

import pypdfium2 as pdfium
from langchain_core.prompts import PromptTemplate
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg
from telegram import Update
from telegram.error import BadRequest, NetworkError

from .artifacts import code_filename, source_excerpt, split_filename_header, unfence_code
from .chat_metadata import instruction_messages, with_context
from .documents import PDFIUM_LOCK
from .errors import UserFacingError
from .history import record_content_command
from .logging_utils import redact_for_user
from .message_text import message_refused, message_text, output_was_truncated
from .sector_context import SectorContext
from .telegram_format import MESSAGE_LIMIT, utf16_len
from .typing_indicator import typing
from .usage import record_usage

logger = logging.getLogger(__name__)


def render_svg_png(svg: str, size: int, *, transparent: bool = False) -> BytesIO:
    """Rasterise SVG markup into a PNG buffer, scaled to roughly ``size`` pixels."""
    drawing = svg2rlg(BytesIO(svg.encode("utf-8")))
    if not drawing:
        raise ValueError("Unable to parse SVG")
    if any(not math.isfinite(value) or value <= 0 or value > 100000 for value in (drawing.width, drawing.height)):
        raise ValueError("Invalid SVG dimensions")

    scale_factor = size / max(drawing.width, drawing.height)
    drawing.scale(scale_factor, scale_factor)
    drawing.width = size
    drawing.height = size

    # reportlab 5 dropped its built-in bitmap backend, and svglib's gradient support
    # relies on the PDF canvas, so render to PDF and rasterise that instead.
    pdf_buffer = BytesIO()
    renderPDF.drawToFile(drawing, pdf_buffer)
    pdf_buffer.seek(0)

    png_buffer = BytesIO()
    # PDFium is not thread-safe; document extraction may run in another
    # thread right now, so rasterising takes the shared lock.
    with PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(pdf_buffer)
        try:
            fill = (0, 0, 0, 0) if transparent else (255, 255, 255, 255)
            pdf[0].render(scale=2, fill_color=fill).to_pil().save(png_buffer, format="PNG")
        finally:
            pdf.close()

    png_buffer.seek(0)
    return png_buffer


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
    logger.info(f"Code Prompt: {code_prompt}")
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
    if request.controls.max_output_tokens:
        window = await context.get_context_budget()
        try:
            budget = context.generation_input_budget("code", window)
        except UserFacingError as error:
            await update.message.reply_text(str(error))
            return
        if context.generation_prompt_tokens("code", messages) > min(window * 0.9, budget):
            await update.message.reply_text("The code request is too large for the model's context window.")
            return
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
            sent = await update.message.reply_markdown_v2(code)
            _remember_code(context, sent, code)
            return
        except BadRequest as e:
            if "message is too long" in str(e).lower():
                await _send_code_file(update, context, source, filename)
                return
            logger.warning("Telegram rejected inline code; retrying", exc_info=True)
            continue
    await update.message.reply_text("Failed to generate valid code snippet.")


def _remember_code(context: SectorContext, sent, source: str, *, filename: str | None = None) -> None:
    excerpt, truncated = source_excerpt(source, context.settings)
    notes = [f"Delivered as {redact_for_user(filename, context.settings)}."] if filename else []
    if truncated:
        notes.append(f"Only a source excerpt was retained ({len(source):,} characters before truncation).")
    if notes:
        excerpt = "\n\n".join(filter(None, [" ".join(notes), excerpt]))
    context.save_assistant_message(excerpt, sent)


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
        _remember_code(context, sent, source, filename=filename)


async def html_cmd(update: Update, context: SectorContext) -> None:
    await artifact_command(update, context, "html")


async def svg_cmd(update: Update, context: SectorContext) -> None:
    await artifact_command(update, context, "svg")


async def artifact_command(update, context, command: str) -> None:
    parts = (update.effective_message.text or "").split(maxsplit=1)
    if len(parts) < 2:
        await update.effective_message.reply_text("No prompt provided.")
        return
    from .agent import run_agent

    await run_agent(update, context, command=command, prompt=parts[1])
