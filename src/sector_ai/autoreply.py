import logging

from telegram import Update

from .audio import message_voice
from .decision import make_decision
from .gifs import message_animation
from .history import settings_control
from .retry import retry_on_network_error
from .sector_context import SectorContext
from .stickers import message_sticker
from .storage.hooks import persist

logger = logging.getLogger(__name__)


async def should_respond(update: Update, context: SectorContext) -> bool | str:
    """Engagement only: ingestion belongs to the graph, not this decision."""
    message = update.effective_message
    text = message.text or getattr(message, "caption", None) or ""
    if not isinstance(text, str):
        text = ""
    photos = getattr(message, "photo", None)
    has_photo = isinstance(photos, (list, tuple)) and bool(photos)
    has_animation = message_animation(message) is not None
    has_sticker = message_sticker(message) is not None
    has_voice = message_voice(message)[0] is not None
    # Only a text message can be a command; a caption never is.
    command = isinstance(message.text, str) and message.text.startswith("/")
    if context.chat_autoreply_mode and (text or has_photo or has_animation or has_sticker or has_voice) and not command:
        # The autoreply prompt has no {input} placeholder: the incoming text
        # only satisfies the template's input list, and the message itself
        # (with its photo/GIF/sticker/voice markers) reaches the model as the
        # latest entry instead. Do not invent a placeholder here that would
        # never be shown and, for a voice note, would contradict its transcript.
        incoming = text
        try:
            context.bind_update(update)
            should_respond = await retry_on_network_error(
                lambda: make_decision(
                    context.settings.system_prompts.decide_autoreply,
                    context,
                    partial_variables={"input": incoming},
                    update=update,
                ),
                what="Autoreply decision",
            )
        except Exception as e:
            logger.exception("Decision Error", exc_info=e)
            should_respond = False
        if should_respond is None:
            return False
        if isinstance(should_respond, str):
            logger.error("Autorespond Decision Error: model did not return a boolean decision")
            return False
        return should_respond


@settings_control
async def autoreply_cmd(update: Update, context: SectorContext) -> None:
    """Toggle autoreply for this conversation (this forum topic only)."""
    if not context.accept_update(update):
        return
    current_mode = context.chat_autoreply_mode
    context.chat_autoreply_mode = not current_mode
    await persist(context)
    await update.message.reply_text(
        f"Autoreply mode is now {'enabled' if context.chat_autoreply_mode else 'disabled'}."
    )
