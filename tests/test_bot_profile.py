"""Tests for the Telegram command menus, descriptions and menu button."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

from telegram import BotCommandScopeChat, BotCommandScopeDefault, MenuButtonCommands
from telegram.error import BadRequest

from sector_ai.bot_profile import (
    ADMIN_COMMANDS,
    BOT_DESCRIPTION,
    BOT_PROFILE_TASK_KEY,
    BOT_SHORT_DESCRIPTION,
    USER_COMMANDS,
    apply_bot_profile,
    configure_bot_profile,
    help_text,
    refresh_admin_menu,
    schedule_bot_profile,
)


def _names(commands):
    return [command.command for command in commands]


async def test_default_scope_gets_only_public_commands(make_settings):
    bot = AsyncMock()

    await apply_bot_profile(bot, make_settings())

    default_call = bot.set_my_commands.await_args_list[0]
    assert _names(default_call.args[0]) == _names(USER_COMMANDS)
    assert isinstance(default_call.kwargs["scope"], BotCommandScopeDefault)
    assert not set(_names(default_call.args[0])) & set(_names(ADMIN_COMMANDS))


async def test_disabled_skills_are_hidden_from_menus(make_settings):
    bot = AsyncMock()

    await apply_bot_profile(bot, make_settings(admin_user_ids=[111], skills_enabled=False))

    default_call = bot.set_my_commands.await_args_list[0]
    admin_call = bot.set_my_commands.await_args_list[1]
    assert "skill" not in _names(default_call.args[0])
    assert "skill" not in _names(admin_call.args[0])
    assert set(_names(admin_call.args[0])) == (set(_names(USER_COMMANDS)) - {"skill"}) | set(_names(ADMIN_COMMANDS))


def test_help_text_hides_disabled_skills():
    shown = help_text(admin=True, skills_enabled=False)

    assert "/skill" not in shown
    assert "/chat" in shown
    assert "/models" in shown


async def test_each_numeric_admin_gets_the_full_menu(make_settings):
    bot = AsyncMock()

    await apply_bot_profile(bot, make_settings(admin_user_ids=[111, 222, 111]))

    admin_calls = bot.set_my_commands.await_args_list[1:]
    assert [call.kwargs["scope"].chat_id for call in admin_calls] == [111, 222]
    for call in admin_calls:
        assert isinstance(call.kwargs["scope"], BotCommandScopeChat)
        assert _names(call.args[0]) == _names(USER_COMMANDS) + _names(ADMIN_COMMANDS)


async def test_descriptions_and_menu_button_are_set(make_settings):
    bot = AsyncMock()

    await apply_bot_profile(bot, make_settings(admin_user_ids=[111]))

    bot.set_my_description.assert_awaited_once_with(BOT_DESCRIPTION)
    bot.set_my_short_description.assert_awaited_once_with(BOT_SHORT_DESCRIPTION)
    bot.set_chat_menu_button.assert_awaited_once_with(menu_button=MenuButtonCommands())


async def test_one_bad_admin_scope_does_not_stop_the_rest(make_settings):
    bot = AsyncMock()

    async def set_commands(commands, scope):
        if isinstance(scope, BotCommandScopeChat) and scope.chat_id == 111:
            raise BadRequest("chat not found")
        return True

    bot.set_my_commands.side_effect = set_commands

    admins = await apply_bot_profile(bot, make_settings(admin_user_ids=[111, 222]))

    assert admins == {222}
    scopes = [call.kwargs["scope"] for call in bot.set_my_commands.await_args_list]
    assert [scope.chat_id for scope in scopes if isinstance(scope, BotCommandScopeChat)] == [111, 222]
    # Everything after the failed scope still ran.
    bot.set_my_description.assert_awaited_once_with(BOT_DESCRIPTION)
    bot.set_chat_menu_button.assert_awaited_once()


async def test_refresh_admin_menu_reports_success(make_settings):
    bot = AsyncMock()

    assert await refresh_admin_menu(bot, 111) is True

    bot.set_my_commands.assert_awaited_once()
    assert bot.set_my_commands.await_args.kwargs["scope"].chat_id == 111


async def test_refresh_admin_menu_swallows_telegram_errors():
    bot = AsyncMock()
    bot.set_my_commands.side_effect = BadRequest("chat not found")

    assert await refresh_admin_menu(bot, 111) is False


async def test_default_menu_failure_does_not_stop_descriptions(make_settings):
    bot = AsyncMock()
    bot.set_my_commands.side_effect = BadRequest("bad menu")

    await apply_bot_profile(bot, make_settings())

    bot.set_my_description.assert_awaited_once_with(BOT_DESCRIPTION)
    bot.set_my_short_description.assert_awaited_once_with(BOT_SHORT_DESCRIPTION)
    bot.set_chat_menu_button.assert_awaited_once()


async def test_description_failure_does_not_stop_the_menu_button(make_settings):
    bot = AsyncMock()
    bot.set_my_description.side_effect = BadRequest("bad description")

    await apply_bot_profile(bot, make_settings())

    bot.set_my_short_description.assert_awaited_once_with(BOT_SHORT_DESCRIPTION)
    bot.set_chat_menu_button.assert_awaited_once_with(menu_button=MenuButtonCommands())


async def test_configure_seeds_successful_admin_menus(make_settings):
    bot = AsyncMock()
    bot_data = {"settings": make_settings(admin_user_ids=[111])}

    await configure_bot_profile(SimpleNamespace(bot=bot, bot_data=bot_data))

    assert bot_data["admin_menu_refreshed"] == {111}


async def test_configure_does_not_seed_failed_admin_menus(make_settings):
    bot = AsyncMock()

    async def set_commands(commands, scope):
        if isinstance(scope, BotCommandScopeChat) and scope.chat_id == 111:
            raise BadRequest("chat not found")
        return True

    bot.set_my_commands.side_effect = set_commands
    bot_data = {"settings": make_settings(admin_user_ids=[111, 222])}

    await configure_bot_profile(SimpleNamespace(bot=bot, bot_data=bot_data))

    assert bot_data["admin_menu_refreshed"] == {222}


async def test_false_api_result_is_not_treated_as_success(make_settings):
    bot = AsyncMock()
    bot.set_my_commands.return_value = False

    admins = await apply_bot_profile(bot, make_settings(admin_user_ids=[111]))

    assert admins == set()


async def test_configure_survives_an_unexpected_error(make_settings, monkeypatch):
    async def fail(bot, settings):
        raise RuntimeError("boom")

    monkeypatch.setattr("sector_ai.bot_profile.apply_bot_profile", fail)
    application = SimpleNamespace(bot=AsyncMock(), bot_data={"settings": make_settings()})

    await configure_bot_profile(application)  # must not stop polling


async def test_configure_without_settings_does_nothing():
    bot = AsyncMock()

    await configure_bot_profile(SimpleNamespace(bot=bot, bot_data={}))

    bot.set_my_commands.assert_not_awaited()
    bot.set_my_description.assert_not_awaited()


async def test_schedule_bot_profile_starts_a_background_sync(make_settings):
    bot = AsyncMock()
    application = SimpleNamespace(bot=bot, bot_data={"settings": make_settings()})

    await schedule_bot_profile(application)

    task = application.bot_data[BOT_PROFILE_TASK_KEY]
    await task
    assert bot.set_my_commands.await_count == 1
    assert bot.set_my_description.await_count == 1


def test_command_metadata_stays_within_telegram_limits():
    commands = [*USER_COMMANDS, *ADMIN_COMMANDS]
    assert len(commands) <= 100
    assert len({command.command for command in commands}) == len(commands)
    for command in commands:
        assert re.fullmatch(r"[a-z0-9_]{1,32}", command.command)
        assert 3 <= len(command.description) <= 256
    assert len(BOT_SHORT_DESCRIPTION) <= 120
    assert len(BOT_DESCRIPTION) <= 512


def test_help_text_hides_admin_commands_from_regular_users():
    shown = help_text(admin=False)

    assert "/chat <message> — Chat with the model" in shown
    assert "/autoreply" in shown
    assert "Admin commands:" not in shown
    assert "/models" not in shown


def test_help_text_adds_admin_commands_for_admins():
    shown = help_text(admin=True)

    assert "Admin commands:" in shown
    assert "/models [page] — Choose the model" in shown
    assert "/system <prompt> — Set this chat's system prompt" in shown
    assert "/temperature [value] — Set the global model temperature" in shown
    assert "/characterize <persona> — Replace this chat's prompt from a persona" in shown


def test_help_text_fits_in_one_telegram_message():
    assert len(help_text(admin=True)) <= 4096
