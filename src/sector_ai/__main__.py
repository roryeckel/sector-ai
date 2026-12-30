import argparse
import asyncio
import logging
import os
import re
import warnings
from functools import partial
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import ValidationError
from pydantic_settings import SettingsError
from telegram import MessageEntity, Update
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    MessageReactionHandler,
    PollAnswerHandler,
    PollHandler,
    TypeHandler,
    filters,
)

from . import __version__
from .admin import (
    clear_cmd,
    compact_cmd,
    is_admin,
    model_callback,
    models_cmd,
    system_prompt_cmd,
    temperature_cmd,
    usage_cmd,
)
from .agent import run_agent
from .audio import handle_audio, transcription_enabled
from .autoreply import autoreply_cmd
from .bot_profile import (
    ADMIN_MENU_REFRESHED_KEY,
    ADMIN_MENU_REFRESHING_KEY,
    help_text,
    refresh_admin_menu,
    schedule_bot_profile,
)
from .characterize import characterize_cmd
from .chat import chat_cmd
from .chat_events import (
    CHAT_EVENT_FILTER,
    MESSAGE_EDIT_FILTER,
    handle_bot_membership,
    handle_chat_event,
    handle_edited_message,
    handle_message_reaction,
    handle_poll_answer,
    handle_poll_result,
)
from .chat_metadata import is_unsupported_conversation
from .coding import code_cmd, edit_image_cmd, html_cmd, image_cmd, svg_cmd
from .decision import decide_cmd
from .documents import handle_document
from .emoji import emoji_cmd
from .errors import StoreStopped
from .gifs import find_ffmpeg, handle_animation
from .history import scoped_control
from .image_generation import image_generator
from .images import handle_photo, handle_video, has_visual_media, image_mode
from .interactions import handle_interaction_callback
from .logging_utils import configure_logging, user_error_text
from .mcp_tools import MCPRegistry
from .poll import poll_cmd, quiz_cmd, stop_poll_cmd
from .rate_limit import OutboundRateLimiter
from .sector_context import SectorContext
from .settings import LLM_PROVIDERS, LOG_LEVELS, Settings
from .skills import handle_skill_callback, skill_cmd
from .source import source_root
from .speech import speak_cmd, speech_enabled
from .stickers import handle_sticker
from .summarize import summarize_cmd
from .tokens import tokens_cmd
from .topic import topic_poll_cmd

logger = logging.getLogger(__name__)

ALLOWED_UPDATES = [
    "message",
    "edited_message",
    "channel_post",
    "edited_channel_post",
    "callback_query",
    "poll",
    "poll_answer",
    "my_chat_member",
    "message_reaction",
    "message_reaction_count",
]

#: Reaction delivery depends on the bot being an administrator in the chat.
REACTION_UPDATES = ("message_reaction", "message_reaction_count")


def allowed_updates(settings: Settings) -> list[str]:
    """Subscribe only to reaction kinds whose observation is enabled."""
    updates = [update for update in ALLOWED_UPDATES if update not in REACTION_UPDATES]
    if settings.observe_reactions:
        updates.append("message_reaction")
    if settings.observe_reaction_counts:
        updates.append("message_reaction_count")
    return updates


# Onboarding commands: /start and /help
async def _send_help(update: Update, context: SectorContext) -> None:
    """Show the command list, adding the admin section for a private admin."""
    private = getattr(getattr(update, "effective_chat", None), "type", None) == "private"
    admin = private and is_admin(update, context.settings)
    await update.message.reply_text(help_text(admin=admin, skills_enabled=context.settings.skills_enabled))
    if admin:
        # Reply first: repairing the menu is useful, but it must not delay the
        # user-visible answer when Telegram is slow.
        await _refresh_admin_menu_once(update, context)


async def _refresh_admin_menu_once(update: Update, context: SectorContext) -> None:
    """Give an admin their full menu once per process, even after a failed startup sync."""
    user_id = getattr(getattr(update, "effective_user", None), "id", None)
    if not isinstance(user_id, int):
        return
    refreshed = context.bot_data.setdefault(ADMIN_MENU_REFRESHED_KEY, set())
    refreshing = context.bot_data.setdefault(ADMIN_MENU_REFRESHING_KEY, set())
    if user_id in refreshed or user_id in refreshing:
        return
    # Mark the call in flight so two concurrent handlers for the same admin do
    # not both hit setMyCommands. A failure is removed and retried next time.
    refreshing.add(user_id)
    try:
        if await refresh_admin_menu(context.bot, user_id, settings=context.settings):
            refreshed.add(user_id)
    finally:
        refreshing.discard(user_id)


# Each answers in its place in line, like any report command: after a /clear
# sent before it, before anything sent after it.
@scoped_control
async def start_cmd(update: Update, context: SectorContext) -> None:
    await _send_help(update, context)


@scoped_control
async def help_cmd(update: Update, context: SectorContext) -> None:
    await _send_help(update, context)


async def drop_unsupported_conversation(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Stop business/guest updates before any handler binds or ingests them."""
    logger.info("Ignoring unsupported business or guest update %s", getattr(update, "update_id", None))
    raise ApplicationHandlerStop


class UnsupportedConversationGate(TypeHandler):
    """Matches only business/guest updates, so ordinary updates pay no extra callback."""

    def check_update(self, update: object) -> bool:
        return isinstance(update, Update) and is_unsupported_conversation(update)


IMAGE_COMMAND = re.compile(r"^/(image|edit[-_]image)(?:@([a-z0-9_]+))?(?=\s|$)", re.IGNORECASE | re.ASCII)
CHAT_TEXT = filters.TEXT & ~filters.COMMAND & ~filters.Regex(re.compile(r"^/(?:edit[-_]image|image)\b", re.IGNORECASE))
QUOTED_COMMAND = {MessageEntity.CODE, MessageEntity.PRE, MessageEntity.BLOCKQUOTE, MessageEntity.EXPANDABLE_BLOCKQUOTE}


class ImageCommandHandler(CommandHandler):
    """Match the whole command token. Telegram can end a command entity at a hyphen."""

    def __init__(self, command, callback, *, block=True):
        super().__init__(
            command, callback, filters=filters.UpdateType.MESSAGE | filters.UpdateType.CHANNEL_POST, block=block
        )

    def check_update(self, update: object):
        if not isinstance(update, Update) or not (message := update.message or update.channel_post):
            return None
        # A channel command belongs only to its original conversation. Its
        # discussion-group copy can have an unrelated preceding photo.
        if message.is_automatic_forward or message.forward_origin:
            return None
        # Captions always belong to the ordinary media/album turn.
        text = message.text or ""
        match = IMAGE_COMMAND.match(text)
        if not match or match[1].lower().replace("-", "_") not in self.commands:
            return None
        if match[2] and match[2].lower() != message.get_bot().username.lower():
            return None
        if any(entity.offset < match.end() and entity.type in QUOTED_COMMAND for entity in message.entities):
            return None
        if match[1].lower() == "image":
            # Preserve the normal command-entity requirement for generation.
            return super().check_update(update)
        return text.split()[1:], True


# Message handler for non-command messages
async def handle_message(update: Update, context: SectorContext) -> None:
    await run_agent(update, context, debounce=True)


def _authored(message) -> bool:
    """A message someone wrote, not a service message such as a member join."""
    return any(
        getattr(message, attribute, None)
        for attribute in ("text", "caption", "photo", "animation", "document", "sticker", "voice", "audio")
    )


# Error handler
async def error_handler(update: Update, context: SectorContext) -> None:
    if isinstance(context.error, StoreStopped):
        # The store logged why. This process is stopping and another one may
        # own the chat, so it says nothing more in Telegram about this update.
        logger.error("Dropped an update after chat persistence stopped: %s", context.error)
        return
    logger.exception("An error occurred", exc_info=context.error)
    # Details stay in the log: an exception can name internal hosts, URLs or
    # paths. The chat sees a deliberate refusal's text, or a reference.
    error_str = user_error_text(context.error, log_traceback=False)
    message = getattr(update, "message", None) if update else None
    try:
        if message is not None and _authored(message):
            await message.reply_text(error_str)
        elif update and update.callback_query:
            await update.callback_query.answer(error_str[:200])
    except TelegramError:
        # The original error is already logged. A failed error reply, often
        # flood control, must not raise another uncaught error.
        pass


def build_parser() -> argparse.ArgumentParser:
    """The CLI is deliberately small: only settings you would want to change per run.

    Secrets are excluded on purpose. A bot token on the command line ends up in
    ``ps`` output and shell history, so it is env-only.
    """
    parser = argparse.ArgumentParser(prog="sector-ai", description="Sector AI Telegram Bot")
    parser.add_argument("--version", action="version", version=f"sector-ai {__version__}")
    parser.add_argument("--model", dest="default_model", help="Default model (SECTOR_AI_DEFAULT_MODEL)")
    parser.add_argument(
        "--vision-model",
        dest="vision_model",
        help="Model that describes photos when the default model cannot read images (SECTOR_AI_VISION_MODEL)",
    )
    parser.add_argument(
        "--provider",
        dest="llm_provider",
        type=str.lower,
        choices=LLM_PROVIDERS,
        help="Backend: Ollama's native API or an OpenAI-compatible endpoint (SECTOR_AI_LLM_PROVIDER)",
    )
    parser.add_argument("--ollama-url", dest="ollama_url", help="Ollama base URL (OLLAMA_URL)")
    parser.add_argument(
        "--openai-url",
        dest="openai_base_url",
        help="OpenAI-compatible base URL including /v1 (SECTOR_AI_OPENAI_BASE_URL)",
    )
    parser.add_argument(
        "--admin",
        dest="admin_usernames",
        action="append",
        metavar="USERNAME",
        help="Admin username without @, repeatable; replaces SECTOR_AI_ADMIN_USERNAMES when given",
    )
    parser.add_argument(
        "--admin-id",
        dest="admin_user_ids",
        action="append",
        type=int,
        metavar="ID",
        help="Admin Telegram user ID, repeatable; replaces SECTOR_AI_ADMIN_USER_IDS when given",
    )
    parser.add_argument(
        "--log-level", dest="log_level", type=str.upper, choices=LOG_LEVELS, help="Logging level (SECTOR_AI_LOG_LEVEL)"
    )
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    """Build settings with the CLI values taking precedence over the environment."""
    overrides = {key: value for key, value in vars(args).items() if value is not None}
    return Settings(**overrides)


STORAGE_STOPPED = "chat_store_stopped"


class PollingApplication(Application):
    """Drain update handlers and the album tasks they create before PTB stops tracking new tasks."""

    __slots__ = ()

    def create_task(self, coroutine, update=None, *, name=None):
        task = super().create_task(coroutine, update=update, name=name)
        if update is not None:
            self.bot_data.setdefault("update_tasks", set()).add(task)
            task.add_done_callback(partial(self._update_finished, update))
        return task

    def _update_finished(self, update, task):
        self.bot_data["update_tasks"].discard(task)
        if not task.cancelled() and task.exception() is None:
            return
        # A failed command reply or poll update cannot hide a newer photo.
        # An edit can remove the attachment, so also count text-only edits.
        message = update.message or update.channel_post
        if (
            update.my_chat_member
            or update.edited_message
            or update.edited_channel_post
            or (message and (has_visual_media(message) or message.media_group_id))
        ):
            store = self.bot_data.get("chat_store")
            if store is None or not store.has_saved_update(
                update.effective_chat.id, SectorContext.update_topic(update), update.update_id
            ):
                self.bot_data["incomplete_media_updates"] = True

    async def stop(self):
        # run_polling has stopped the updater. PTB's stop() flips running
        # to false before draining the queue, so handlers created during
        # that drain, and any album flushes they spawn, would be untracked.
        if self.running:
            await self.update_queue.join()
            while pending := self.bot_data.get("update_tasks"):
                # wait schedules completion callbacks even for finished tasks.
                # gather can return synchronously, starving _update_finished.
                await asyncio.wait(pending)
        await super().stop()


async def start_storage(application):
    from .storage.migrate import SchemaMismatch
    from .storage.store import ChatStore

    url = application.bot_data["settings"].database_url.get_secret_value()
    try:
        store = ChatStore(url, application.bot.id)
        try:
            await store.start(
                application.bot_data,
                can_read_all_group_messages=getattr(application.bot, "can_read_all_group_messages", None),
            )
        except BaseException:
            await store.engine.dispose()
            raise
    except SchemaMismatch:
        raise
    except Exception as error:
        raise RuntimeError(
            f"Could not open the chat database ({type(error).__name__}). Check SECTOR_AI_DATABASE_URL."
        ) from None
    application.bot_data["chat_store"] = store
    await schedule_bot_profile(application)


async def polling_stopped(application):
    if application.bot_data.get("incomplete_media_updates") or application.bot_data.get("pending_albums"):
        return
    await application.bot_data["chat_store"].mark_polling_stopped()


async def stop_storage(application):
    store = application.bot_data.pop("chat_store", None)
    if store is not None:
        if store.failed:
            # Polling returns normally after the store stops it; main() turns
            # this marker into a failure exit so any supervisor restarts it.
            application.bot_data[STORAGE_STOPPED] = True
        await store.engine.dispose()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        settings = settings_from_args(args)
    except ValidationError as error:
        # A container should log the reason, not a traceback.
        messages = "; ".join(entry["msg"] for entry in error.errors())
        parser.exit(2, f"{parser.prog}: {messages}\n")
    except SettingsError as error:
        parser.exit(2, f"{parser.prog}: {error}\n")

    warnings.filterwarnings("ignore", category=FutureWarning)
    configure_logging(settings)
    try:
        registry = MCPRegistry.from_file(settings.mcp_config) if settings.mcp_config else None
    except ValueError as error:
        parser.exit(2, f"{parser.prog}: {error}\n")

    if "SECTOR_AI_OLLAMA_CONTEXT_LENGTH" in os.environ or "SECTOR_AI_OLLAMA_CONTEXT_LENGTH" in dotenv_values(".env"):
        logger.warning(
            "SECTOR_AI_OLLAMA_CONTEXT_LENGTH is ignored; configure context length on the model server "
            "(OLLAMA_CONTEXT_LENGTH or a Modelfile)."
        )

    # Create the application with custom context type
    context_types = ContextTypes(context=SectorContext)
    builder = (
        Application.builder()
        .token(settings.telegram_bot_token.get_secret_value())
        .context_types(context_types)
        # Apply the command menus, descriptions and menu button alongside
        # polling, so a slow Telegram call does not delay the first update.
        # Photo/document uploads ignore write_timeout and use media_write_timeout,
        # whose library default of 20 seconds can expire while Telegram still posts.
        .connect_timeout(15.0)
        .read_timeout(30.0)
        .write_timeout(60.0)
        .media_write_timeout(60.0)
        .pool_timeout(10.0)
        # Every handler runs concurrently and a streaming reply repaints as
        # tokens arrive. Throttle sends and edits per chat and group, keep live
        # drafts and typing on their own action budget, and leave headroom in
        # the group's new-message quota for actual replies.
        .rate_limiter(OutboundRateLimiter())
    )
    if settings.database_url.get_secret_value():
        if settings.image_edit_enabled:
            builder.application_class(PollingApplication)
        builder.post_init(start_storage).post_stop(polling_stopped).post_shutdown(stop_storage)
    else:
        builder.post_init(schedule_bot_profile)
    application = builder.build()
    application.bot_data["settings"] = settings
    if settings.image_generation_provider:
        try:
            image_generator(application.bot_data)
        except ValueError as error:
            parser.exit(2, f"{parser.prog}: {error}\n")
        logger.info("Image generation: /image and generate_image use %s", settings.image_generation_provider)
        if settings.image_edit_enabled:
            logger.info("Image editing: /edit-image and edit_image use %s", settings.image_generation_provider)
    else:
        logger.info("Image generation: disabled")
    if registry is not None:
        application.bot_data["mcp_registry"] = registry

    endpoint = settings.openai_base_url if settings.llm_provider == "openai" else settings.ollama_url
    logger.info(
        "LLM backend: provider=%s model=%s host=%s prompt_cache=%s",
        settings.llm_provider,
        settings.default_model,
        urlsplit(endpoint).hostname or endpoint,
        settings.prompt_cache_mode,
    )
    for warning in SectorContext(application).cache_setting_warnings():
        logger.warning(warning)
    mode = image_mode(settings)
    logger.info(
        "Photos: %s",
        {
            "native": "sent inline to the default model",
            "describe": f"described by {settings.vision_model}",
            "off": "recorded as placeholders (no image-capable model configured)",
        }[mode],
    )
    if mode == "native" and settings.vision_model.strip():
        logger.warning("SECTOR_AI_VISION_MODEL is ignored while SECTOR_AI_DEFAULT_MODEL_VISION is true")
    if mode == "off":
        logger.info("GIFs: recorded as placeholders (no image-capable model configured)")
    elif settings.gif_max_frames <= 0:
        logger.info("GIFs: still previews only (SECTOR_AI_GIF_MAX_FRAMES=0)")
    elif find_ffmpeg(settings) is None:
        logger.warning("GIFs: still previews only; ffmpeg not found (set SECTOR_AI_FFMPEG_PATH to its path)")
    else:
        logger.info(
            "GIFs: up to %s frames at %s px via ffmpeg",
            settings.gif_max_frames,
            settings.gif_frame_side,
        )
    if not transcription_enabled(settings):
        logger.info("Voice/audio: recorded as placeholders (no transcription endpoint configured)")
    elif not settings.transcription_model.strip():
        logger.warning(
            "Voice/audio: SECTOR_AI_TRANSCRIPTION_MODEL is empty; messages record a transcription-unavailable marker"
        )
    else:
        logger.info(
            "Voice/audio: transcribed by %s via a separate transcription endpoint", settings.transcription_model.strip()
        )
    if not speech_enabled(settings):
        logger.info("Voice replies: disabled (no speech endpoint configured)")
    else:
        logger.info(
            "Voice replies: /speak and send_voice use %s (%s voice, %s) via a separate speech endpoint",
            settings.speech_model.strip(),
            settings.speech_voice,
            settings.speech_format,
        )
    if settings.disabled_tools:
        logger.info(
            "Disabled tools (SECTOR_AI_DISABLED_TOOLS): %s; a name that matches no tool disables nothing",
            ", ".join(settings.disabled_tools),
        )
    if settings.skills_enabled:
        logger.info("Agent skills: enabled")
    else:
        logger.info("Agent skills: disabled (SECTOR_AI_SKILLS_ENABLED is false)")
    if not settings.agent_tools_enabled:
        logger.info("Source inspection: off (SECTOR_AI_AGENT_TOOLS_ENABLED is false)")
    elif "inspect_source" in settings.disabled_tools:
        logger.info("Source inspection: disabled")
    elif source_root() is None:
        logger.info("Source inspection: unavailable (this installation carries no Python source files)")
    else:
        logger.info("Source inspection: inspect_source reads %s, read-only", source_root())
    if settings.observe_reactions or settings.observe_reaction_counts:
        kinds = []
        if settings.observe_reactions:
            kinds.append("user changes")
        if settings.observe_reaction_counts:
            kinds.append("anonymous counts")
        logger.info(
            "Reactions: observing %s; Telegram delivers these only where the bot is an administrator and never for "
            "reactions set by bots",
            " and ".join(kinds),
        )
    else:
        logger.info(
            "Reactions: not observed (SECTOR_AI_OBSERVE_REACTIONS and SECTOR_AI_OBSERVE_REACTION_COUNTS are false)"
        )

    # Add command handlers
    # The first matching handler wins within this group. Edits must be captured
    # before every command (including admin controls) and before photo handling.
    # Every handler runs concurrently (block=False). A newer message can then
    # supersede a turn that has not replied yet, and a handler waiting on one
    # conversation's lock never stalls update fetching for every other chat.
    # Each turn still holds the per-conversation lock; controls, commands and
    # events take it too.
    application.add_handler(UnsupportedConversationGate(Update, drop_unsupported_conversation, block=True))
    application.add_handler(MessageHandler(MESSAGE_EDIT_FILTER, handle_edited_message, block=False))
    application.add_handler(CommandHandler("start", start_cmd, block=False))
    application.add_handler(CommandHandler("help", help_cmd, block=False))
    application.add_handler(CommandHandler("chat", chat_cmd, block=False))
    application.add_handler(CommandHandler("skill", skill_cmd, block=False))
    application.add_handler(CommandHandler("summarize", summarize_cmd, block=False))
    application.add_handler(CommandHandler("poll", poll_cmd, block=False))
    application.add_handler(CommandHandler("quiz", quiz_cmd, block=False))
    application.add_handler(CommandHandler("topic", topic_poll_cmd, block=False))
    application.add_handler(CommandHandler("stoppoll", stop_poll_cmd, block=False))
    application.add_handler(CommandHandler("emoji", emoji_cmd, block=False))
    application.add_handler(CommandHandler("code", code_cmd, block=False))
    application.add_handler(CommandHandler("svg", svg_cmd, block=False))
    application.add_handler(ImageCommandHandler("image", image_cmd, block=False))
    application.add_handler(ImageCommandHandler("edit_image", edit_image_cmd, block=False))
    application.add_handler(CommandHandler("html", html_cmd, block=False))
    application.add_handler(CommandHandler("speak", speak_cmd, block=False))
    application.add_handler(CommandHandler("decide", decide_cmd, block=False))
    application.add_handler(CommandHandler("clear", clear_cmd, block=False))
    application.add_handler(CommandHandler("system", system_prompt_cmd, block=False))
    application.add_handler(CommandHandler("characterize", characterize_cmd, block=False))
    application.add_handler(CommandHandler("temperature", temperature_cmd, block=False))
    application.add_handler(CommandHandler("models", models_cmd, block=False))
    # Interaction callbacks are claimed by their own prefix; the /models picker
    # keeps every other callback. Order matters: PTB stops at the first match.
    application.add_handler(CallbackQueryHandler(handle_interaction_callback, pattern=r"^sector:", block=False))
    application.add_handler(CallbackQueryHandler(handle_skill_callback, pattern=r"^skill:", block=False))
    application.add_handler(CallbackQueryHandler(model_callback, block=False))
    application.add_handler(CommandHandler("tokens", tokens_cmd, block=False))
    application.add_handler(CommandHandler("usage", usage_cmd, block=False))
    application.add_handler(CommandHandler("compact", compact_cmd, block=False))
    application.add_handler(CommandHandler("autoreply", autoreply_cmd, block=False))

    # Add message handler
    application.add_handler(MessageHandler(CHAT_TEXT, handle_message, block=False))
    # A video has no pipeline of its own, but an album's video item is part of
    # the album (its caption may be the only one): it joins the collector.
    video = filters.VIDEO
    if settings.image_edit_enabled:
        # Live photos also match PHOTO through Telegram's compatibility preview.
        video |= filters.VIDEO_NOTE | filters.STORY | filters.PAID_MEDIA | filters.LIVE_PHOTO
    application.add_handler(MessageHandler(video, handle_video, block=False))
    # Photos join the same agent turn as text; albums become one turn.
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo, block=False))
    application.add_handler(MessageHandler(filters.ANIMATION, handle_animation, block=False))
    # Documents (PDF, DOCX and text-like files) join the same agent turn as
    # text; a GIF document is routed to the animation handler inside
    # handle_document. Unsupported file types are recorded with a marker.
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document, block=False))
    # Voice notes and audio files are transcribed by a separate
    # OpenAI-compatible endpoint and join the same agent turn as text.
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_audio, block=False))
    # Stickers join the same agent turn as metadata-only markers; their
    # artwork is never downloaded.
    application.add_handler(MessageHandler(filters.Sticker.ALL, handle_sticker, block=False))
    application.add_handler(MessageHandler(CHAT_EVENT_FILTER, handle_chat_event, block=False))
    application.add_handler(PollHandler(handle_poll_result, block=False))
    application.add_handler(PollAnswerHandler(handle_poll_answer, block=False))
    application.add_handler(ChatMemberHandler(handle_bot_membership, ChatMemberHandler.MY_CHAT_MEMBER, block=False))
    if settings.observe_reactions or settings.observe_reaction_counts:
        application.add_handler(MessageReactionHandler(handle_message_reaction, block=False))

    application.add_error_handler(error_handler)

    # Start the bot
    # Retry bootstrapping forever: a network blip during get_me() must not
    # kill the process before polling even starts.
    application.run_polling(bootstrap_retries=-1, allowed_updates=allowed_updates(settings))
    if application.bot_data.get(STORAGE_STOPPED):
        # A database error or a takeover (another process, sector-ai-erase-chat)
        # stopped the bot: exit non-zero so restart-on-failure policies apply.
        raise SystemExit("Stopped by the chat database (database error or takeover); see the log above.")


if __name__ == "__main__":
    main()
