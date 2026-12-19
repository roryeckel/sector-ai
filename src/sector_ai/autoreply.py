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


def _decidable(message) -> bool:
    """Whether a message has something the decision can judge: text, a photo, a GIF, a sticker or a voice note, and is no command.

    An album is one message (rule 6): any of its items counts, a photo after
    a captionless video included, not only the item it is read through.
    """
    from .debounce import AlbumMessage

    if isinstance(message, AlbumMessage):
        return bool(message.caption) or any(_decidable(item) for item in message.album_messages)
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
    return bool(text or has_photo or has_animation or has_sticker or has_voice) and not command


async def should_respond(update: Update, context: SectorContext) -> bool | str:
    """Engagement only: ingestion belongs to the graph, not this decision.

    A combined batch is judged as one input (rule 3): it can be decided if any
    of its messages can, not only the newest (a captionless document after a
    question about it). A late album item, or a batch holding one, can be if
    its album can, as history holds it (rule 6: a captionless late video is
    judged with its album's captions). Never by an item of an album whose
    answer has started, the album's own turn included
    (``debounce.album_mention_spent``): it is context only, its own caption or
    attachment included.
    """
    message = update.effective_message
    from .chat_metadata import DRAFT_TEXT_OMITTED, is_unapproved_skill_draft
    from .debounce import AlbumMessage, album_mention_spent, batch_members
    from .engagement import album_decidable

    turn = getattr(context, "_turn", None)
    own = [] if turn is not None and album_mention_spent(context, turn) else [message]
    batch = [
        item.filed_update.effective_message
        for item in batch_members(context)
        if item.filed_update is not None and not album_mention_spent(context, item)
    ]
    text = message.text or getattr(message, "caption", None) or ""
    if not isinstance(text, str):
        text = ""
    excluded_ids = context.draft_message_ids()
    if isinstance(message, AlbumMessage):
        captions = []
        for item in message.album_messages:
            if is_unapproved_skill_draft(item, excluded_ids):
                captions.append(DRAFT_TEXT_OMITTED)
            else:
                caption = item.text or getattr(item, "caption", None) or ""
                captions.append(caption if isinstance(caption, str) else "")
        text = "\n".join(caption for caption in captions if caption.strip())
    elif is_unapproved_skill_draft(message, excluded_ids):
        text = DRAFT_TEXT_OMITTED
    if context.chat_autoreply_mode and (
        any(_decidable(item) for item in (*own, *batch)) or album_decidable(context, message)
    ):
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
