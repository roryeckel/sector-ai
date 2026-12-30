"""Telegram bot profile: command menus, descriptions and the menu button.

Telegram stores this metadata on its side; the Bot API only exposes setters.
Applying it at startup makes the command menu and profile copy visible without
editing BotFather by hand.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

from telegram import (
    Bot,
    BotCommand,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    MenuButtonCommands,
)
from telegram.error import TelegramError
from telegram.ext import Application

from .retry import retry_on_network_error
from .settings import Settings

logger = logging.getLogger(__name__)

# Shown in every private and group chat. Admin commands stay out so ordinary
# members never see controls they cannot use.
USER_COMMANDS = (
    BotCommand("start", "Show what I can do"),
    BotCommand("help", "Show commands and usage"),
    BotCommand("chat", "Chat with the model"),
    BotCommand("skill", "Use or manage skills here"),
    BotCommand("summarize", "Summarize this conversation"),
    BotCommand("poll", "Create a poll from a question"),
    BotCommand("quiz", "Create a quiz with an answer key"),
    BotCommand("topic", "Create a poll from recent chat topics"),
    BotCommand("stoppoll", "Close the newest poll here"),
    BotCommand("emoji", "Make emoji from a prompt or this conversation"),
    BotCommand("code", "Generate code from a specification"),
    BotCommand("svg", "Draw an SVG from a description"),
    BotCommand("image", "Generate an image from a description"),
    BotCommand("edit_image", "Edit an existing image (also /edit-image)"),
    BotCommand("html", "Generate an HTML page from a specification"),
    BotCommand("speak", "Speak a reply as a voice note"),
    BotCommand("decide", "Decide a yes/no question"),
    BotCommand("clear", "Clear this conversation's context"),
    BotCommand("autoreply", "Toggle automatic replies here"),
)

# Appended only to a numeric admin's private-chat scope.
ADMIN_COMMANDS = (
    BotCommand("models", "Choose the model"),
    BotCommand("tokens", "Show the context token count"),
    BotCommand("usage", "Show token and cache usage"),
    BotCommand("compact", "Compact this conversation now"),
    BotCommand("system", "Set this chat's system prompt"),
    BotCommand("characterize", "Replace this chat's prompt from a persona"),
    BotCommand("temperature", "Set the global model temperature"),
)

COMMAND_NAMES = frozenset(command.command for command in (*USER_COMMANDS, *ADMIN_COMMANDS))


def _public_commands(skills_enabled: bool) -> tuple[BotCommand, ...]:
    if skills_enabled:
        return USER_COMMANDS
    return tuple(command for command in USER_COMMANDS if command.command != "skill")


def user_commands(settings=None) -> tuple[BotCommand, ...]:
    """The public command menu, hiding ``/skill`` while the feature is disabled."""
    enabled = True if settings is None else bool(getattr(settings, "skills_enabled", True))
    return _public_commands(enabled)


# Process-wide bookkeeping for the per-admin private menus. Kept here so the
# startup sync and the on-demand repair use the same keys.
ADMIN_MENU_REFRESHED_KEY = "admin_menu_refreshed"
ADMIN_MENU_REFRESHING_KEY = "admin_menu_refreshing"
BOT_PROFILE_TASK_KEY = "bot_profile_task"

# Telegram limits: short description 120 characters, description 512.
BOT_SHORT_DESCRIPTION = "Chat, code, draw, poll, quiz and decide with your own local or OpenAI-compatible LLM."
BOT_DESCRIPTION = (
    "Sector AI brings a chat model into your Telegram conversations, backed by Ollama or any "
    "OpenAI-compatible endpoint. Chat naturally or use commands to summarize a thread, generate "
    "code, SVG, HTML, polls and quizzes, and decide questions. Admins can switch models, tune "
    "prompts and compact context."
)

# Usage hints for the help text. Keeping them here means the menu and /help
# describe the same commands.
_COMMAND_USAGE = {
    "chat": "<message>",
    "skill": "<name> | list | show | new | edit | delete",
    "poll": "<question>",
    "quiz": "<question>",
    "stoppoll": "[message_id]",
    "emoji": "[prompt]",
    "code": "<specification>",
    "svg": "<description>",
    "image": "<description>",
    "edit_image": "<description>",
    "html": "<specification>",
    "speak": "<text>",
    "decide": "<question>",
    "models": "[page]",
    "system": "<prompt>",
    "characterize": "<persona>",
    "temperature": "[value]",
}


def help_text(*, admin: bool, skills_enabled: bool = True) -> str:
    """The /start and /help reply, listing only commands the sender can use."""
    lines = [
        "I'm Sector AI, a chat bot backed by a local or OpenAI-compatible model.",
        "",
        "Chat naturally, or use a command:",
    ]
    lines.extend(_command_line(command) for command in _public_commands(skills_enabled))
    if admin:
        lines.extend(("", "Admin commands:"))
        lines.extend(_command_line(command) for command in ADMIN_COMMANDS)
    return "\n".join(lines)


def _command_line(command: BotCommand) -> str:
    usage = _COMMAND_USAGE.get(command.command)
    invocation = f"/{command.command} {usage}" if usage else f"/{command.command}"
    return f"{invocation} — {command.description}"


async def _attempt(label: str, call: Callable[[], Awaitable[object]]) -> bool:
    """Run one profile update, keeping a failure from stopping the rest."""
    try:
        # A short network blip should not leave the menu stale until restart.
        # BadRequest is re-raised by the helper: retrying it cannot help.
        result = await retry_on_network_error(call, what=label, attempts=2, delays=(1.0,))
    except TelegramError as error:
        logger.warning("Could not update %s: %s", label, error)
        return False
    return bool(result)


async def refresh_admin_menu(bot: Bot, user_id: int, *, settings=None) -> bool:
    """Grant one admin the full menu in their private chat.

    Telegram has no list of configured scopes, so this is also how an admin who
    had not started the bot at deploy time gets the menu later.
    """
    return await _attempt(
        f"the admin command menu for {user_id}",
        lambda: bot.set_my_commands(
            [*user_commands(settings), *ADMIN_COMMANDS],
            scope=BotCommandScopeChat(chat_id=user_id),
        ),
    )


async def apply_bot_profile(bot: Bot, settings: Settings) -> set[int]:
    """Set the public menu, per-admin menus, descriptions and menu button.

    Returns the admin IDs whose private menu was set successfully.
    """
    commands = user_commands(settings)
    await _attempt(
        "the default command menu",
        lambda: bot.set_my_commands([*commands], scope=BotCommandScopeDefault()),
    )

    admins: set[int] = set()
    for admin_id in dict.fromkeys(settings.admin_user_ids):
        if await refresh_admin_menu(bot, admin_id, settings=settings):
            admins.add(admin_id)

    await _attempt("the bot description", lambda: bot.set_my_description(BOT_DESCRIPTION))
    await _attempt(
        "the bot short description",
        lambda: bot.set_my_short_description(BOT_SHORT_DESCRIPTION),
    )
    await _attempt(
        "the menu button",
        lambda: bot.set_chat_menu_button(menu_button=MenuButtonCommands()),
    )
    logger.info(
        "Bot profile: %s public commands, %s admin commands, %s admin menu(s)",
        len(commands),
        len(ADMIN_COMMANDS),
        len(admins),
    )
    return admins


async def configure_bot_profile(application: Application) -> None:
    """Apply the profile and record the admin menus that succeeded."""
    settings = application.bot_data.get("settings")
    if settings is None:
        logger.warning("Bot profile not applied: settings are missing")
        return
    try:
        admins = await apply_bot_profile(application.bot, settings)
    except Exception:
        # A bug here must not affect polling or the rest of the bot.
        logger.exception("Bot profile setup failed; continuing without it")
        return
    # Admins configured at startup do not need the first /start to repeat the
    # same call. A failed scope stays out of the set and is retried on use.
    application.bot_data.setdefault(ADMIN_MENU_REFRESHED_KEY, set()).update(admins)


async def schedule_bot_profile(application: Application) -> None:
    """``post_init`` hook: sync the profile alongside polling, not before it.

    Telegram retains updates while the bot is starting, but polling must not
    wait on a slow metadata call for every configured admin.
    """
    # Application.create_task warns here because post_init runs before the
    # application is marked running. The task is deliberately fire-and-forget;
    # keep a reference so it cannot be garbage-collected mid-sync.
    task = asyncio.create_task(configure_bot_profile(application), name="bot-profile")
    application.bot_data[BOT_PROFILE_TASK_KEY] = task
