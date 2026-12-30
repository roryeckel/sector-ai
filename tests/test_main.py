"""Tests for message routing, settings wiring and handler registration in __main__."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from telegram.error import BadRequest
from telegram.ext import (
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    MessageHandler,
    MessageReactionHandler,
    PollAnswerHandler,
    PollHandler,
)

from sector_ai import __main__ as entrypoint
from sector_ai.__main__ import error_handler, handle_message, help_cmd, start_cmd
from sector_ai.bot_profile import ADMIN_COMMANDS, COMMAND_NAMES, USER_COMMANDS, help_text
from sector_ai.rate_limit import OutboundRateLimiter

EXPECTED_COMMANDS = {
    "start",
    "help",
    "chat",
    "skill",
    "summarize",
    "poll",
    "quiz",
    "topic",
    "stoppoll",
    "emoji",
    "code",
    "svg",
    "image",
    "edit_image",
    "html",
    "speak",
    "decide",
    "clear",
    "system",
    "characterize",
    "temperature",
    "models",
    "tokens",
    "usage",
    "compact",
    "autoreply",
}


async def test_start_shows_public_commands(make_context, make_update):
    context = make_context("unused")
    update = make_update(text="/start")

    await start_cmd(update, context)

    assert update.message.texts("reply_text") == [help_text(admin=False)]


async def test_username_only_admin_gets_the_menu_on_first_private_help(make_context, make_update, make_settings):
    settings = make_settings(admin_usernames=["testuser"], admin_user_ids=[])
    context = make_context("unused", settings=settings)
    update = make_update(text="/help")

    await help_cmd(update, context)

    assert "Admin commands:" in update.message.last_text()
    assert context.bot.set_my_commands.await_count == 1
    assert context.bot.set_my_commands.await_args.kwargs["scope"].chat_id == 99


async def test_group_help_does_not_expose_admin_commands(make_context, make_update, make_settings):
    settings = make_settings(admin_user_ids=[99])
    context = make_context("unused", settings=settings)
    update = make_update(text="/help")
    update.effective_chat.type = "supergroup"

    await help_cmd(update, context)

    shown = update.message.last_text()
    assert "Admin commands:" not in shown
    assert "/models" not in shown
    context.bot.set_my_commands.assert_not_awaited()


async def test_failed_admin_menu_refresh_is_retried(make_context, make_update, make_settings):
    settings = make_settings(admin_user_ids=[99])
    context = make_context("unused", settings=settings)
    context.bot.set_my_commands.side_effect = [BadRequest("temporary"), True]
    update = make_update(text="/help")

    await help_cmd(update, context)
    await help_cmd(update, context)

    assert context.bot.set_my_commands.await_count == 2
    assert 99 in context.bot_data["admin_menu_refreshed"]


async def test_admin_without_a_numeric_id_does_not_scope_a_menu(make_context, make_update, make_settings):
    settings = make_settings(admin_usernames=["testuser"], admin_user_ids=[])
    context = make_context("unused", settings=settings)
    update = make_update(text="/help")
    update.effective_user = SimpleNamespace(username="testuser", id=None)

    await help_cmd(update, context)

    assert "Admin commands:" in update.message.last_text()
    context.bot.set_my_commands.assert_not_awaited()


async def test_help_hides_disabled_skills_and_refreshes_admin_menu(make_context, make_update, make_settings):
    settings = make_settings(skills_enabled=False, admin_user_ids=[99])
    context = make_context("unused", settings=settings)
    update = make_update(text="/help")

    await help_cmd(update, context)

    shown = update.message.last_text()
    assert "/skill" not in shown
    assert context.bot.set_my_commands.await_count == 1
    commands = context.bot.set_my_commands.await_args.args[0]
    assert "skill" not in [command.command for command in commands]


async def test_help_shows_admin_commands_and_refreshes_menu_once(make_context, make_update, make_settings):
    settings = make_settings(admin_user_ids=[99])
    context = make_context("unused", settings=settings)
    update = make_update(text="/help")

    await help_cmd(update, context)
    await help_cmd(update, context)

    shown = update.message.last_text()
    assert "Admin commands:" in shown
    assert "/models [page] — Choose the model" in shown
    # The first call repairs a menu that could not be set at startup; the
    # second must not spend another API call.
    assert context.bot.set_my_commands.await_count == 1
    assert context.bot.set_my_commands.await_args.kwargs["scope"].chat_id == 99


async def test_handle_message_records_bounded_reply_metadata_without_restoring_bot_text(
    make_context, make_update, monkeypatch
):
    handled = AsyncMock()
    monkeypatch.setattr("sector_ai.chat.stream_chat", handled)
    context = make_context("unused")
    reply_to_bot = SimpleNamespace(from_user=SimpleNamespace(id=context.bot.id), text="earlier bot reply " * 100)
    update = make_update(text="hello again", reply_to_message=reply_to_bot)

    await handle_message(update, context)

    (entry,) = context.chat_message_history
    assert isinstance(entry, HumanMessage)
    excerpt = entry.additional_kwargs["telegram"]["reply_to"]["excerpt"]
    assert len(excerpt) <= 600
    assert excerpt.startswith("earlier bot reply ")
    handled.assert_awaited_once()


async def test_handle_message_does_not_duplicate_known_bot_reply(make_context, make_update, monkeypatch):
    monkeypatch.setattr("sector_ai.chat.stream_chat", AsyncMock())
    context = make_context("unused")
    context.chat_message_history.append(AIMessage(content="already here"))
    reply_to_bot = SimpleNamespace(from_user=SimpleNamespace(id=context.bot.id), text="already here")
    update = make_update(text="hello", reply_to_message=reply_to_bot)

    await handle_message(update, context)

    assert [m.content for m in context.chat_message_history].count("already here") == 1


async def test_handle_message_ignores_replies_to_other_users(make_context, make_update, monkeypatch):
    responded = AsyncMock(return_value=False)
    monkeypatch.setattr("sector_ai.agent.should_respond", responded)
    monkeypatch.setattr("sector_ai.chat.stream_chat", AsyncMock())
    context = make_context("unused")
    reply_to_other = SimpleNamespace(from_user=SimpleNamespace(id=999), text="someone else")
    update = make_update(text="hello", reply_to_message=reply_to_other)

    await handle_message(update, context)

    assert update.message.calls_to("reply_text") == []


async def test_handle_message_answers_fresh_messages(make_context, make_update, monkeypatch):
    monkeypatch.setattr("sector_ai.agent.should_respond", AsyncMock(return_value=True))
    handled = AsyncMock()
    monkeypatch.setattr("sector_ai.chat.stream_chat", handled)
    context = make_context("unused")
    update = make_update(text="hello")

    await handle_message(update, context)

    handled.assert_awaited_once()


async def test_handle_message_ignores_stale_messages(make_context, make_update, monkeypatch):
    decision = AsyncMock(return_value=True)
    handled = AsyncMock()
    monkeypatch.setattr("sector_ai.agent.should_respond", decision)
    monkeypatch.setattr("sector_ai.chat.stream_chat", handled)
    context = make_context("unused")
    update = make_update(text="hello", date=datetime.now(UTC) - timedelta(minutes=5))

    await handle_message(update, context)

    handled.assert_not_awaited()
    decision.assert_not_awaited()


async def test_handle_message_respects_autoreply_decision(make_context, make_update, monkeypatch):
    monkeypatch.setattr("sector_ai.agent.should_respond", AsyncMock(return_value=False))
    handled = AsyncMock()
    monkeypatch.setattr("sector_ai.chat.stream_chat", handled)
    context = make_context("unused")
    update = make_update(text="hello")

    await handle_message(update, context)

    handled.assert_not_awaited()


async def test_error_handler_reports_to_message(make_context, make_update):
    context = make_context("unused")
    context.error = RuntimeError("connect failed for http://10.0.0.5:11434/v1")
    update = make_update(text="hello")

    await error_handler(update, context)

    shown = update.message.texts("reply_text")[0]
    assert shown.startswith("Something went wrong (reference ")
    assert "10.0.0.5" not in shown
    assert list(context.chat_message_history) == []


async def test_error_handler_survives_a_missing_update(make_context):
    context = make_context("unused")
    context.error = ValueError("boom")
    context.bot.answer_callback_query = AsyncMock()

    await error_handler(None, context)  # must not raise

    assert list(context.chat_message_history) == []


async def test_error_handler_reports_to_callback_query(make_context):
    context = make_context("unused")
    context.error = ValueError("boom")
    query = SimpleNamespace(answer=AsyncMock())
    update = SimpleNamespace(message=None, callback_query=query)

    await error_handler(update, context)

    shown = query.answer.await_args.args[0]
    assert shown.startswith("Something went wrong (reference ")


async def test_error_handler_swallows_bad_request(make_context, make_update):
    context = make_context("unused")
    context.error = ValueError("boom")
    update = make_update(text="hello", fail_times=1)

    await error_handler(update, context)  # must not raise

    assert list(context.chat_message_history) == []


class FakeApplication:
    def __init__(self):
        self.handlers = []
        self.error_handler = None
        self.bot_data = {}
        self.polling = False
        self.rate_limiter = None
        self.timeouts = {}

    def add_handler(self, handler):
        self.handlers.append(handler)

    def add_error_handler(self, handler):
        self.error_handler = handler

    def run_polling(self, bootstrap_retries=0, allowed_updates=None):
        self.polling = True
        self.allowed_updates = allowed_updates


class FakeBuilder:
    def __init__(self, application):
        self.application = application

    def token(self, token):
        self.token_value = token
        return self

    def context_types(self, context_types):
        return self

    def _timeout(self, name, timeout):
        self.application.timeouts[name] = timeout
        return self

    def connect_timeout(self, timeout):
        return self._timeout("connect_timeout", timeout)

    def read_timeout(self, timeout):
        return self._timeout("read_timeout", timeout)

    def write_timeout(self, timeout):
        return self._timeout("write_timeout", timeout)

    def media_write_timeout(self, timeout):
        return self._timeout("media_write_timeout", timeout)

    def pool_timeout(self, timeout):
        return self._timeout("pool_timeout", timeout)

    def rate_limiter(self, rate_limiter):
        self.application.rate_limiter = rate_limiter
        return self

    def application_class(self, cls):
        self.application.application_class = cls
        return self

    def post_init(self, callback):
        self.application.post_init_callback = callback
        return self

    def post_stop(self, callback):
        self.application.post_stop_callback = callback
        return self

    def post_shutdown(self, callback):
        self.application.post_shutdown_callback = callback
        return self

    def build(self):
        return self.application


def test_main_exits_non_zero_after_the_chat_store_stops_polling(tmp_path, monkeypatch):
    application = FakeApplication()

    def stopped_by_store(bootstrap_retries=0, allowed_updates=None):
        # What stop_storage leaves behind when a write failed or another process took over.
        application.bot_data[entrypoint.STORAGE_STOPPED] = True

    application.run_polling = stopped_by_store
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("SECTOR_AI_DATABASE_URL", "sqlite:///chat.db")
    with pytest.raises(SystemExit) as stopped:
        entrypoint.main([])
    assert stopped.value.code not in (0, None)
    assert application.post_stop_callback is entrypoint.polling_stopped
    assert application.post_shutdown_callback is entrypoint.stop_storage


@pytest.mark.parametrize(
    ("media", "callback"),
    [("photo", "handle_photo"), ("video", "handle_video"), ("document", "handle_document"), ("audio", "handle_audio")],
)
def test_every_kind_of_album_item_reaches_a_handler(tmp_path, monkeypatch, media, callback):
    """Every kind of item a Telegram album can hold is routed to a handler, so its caption counts (rule 6).

    A video has no pipeline of its own, but an album's video may carry the
    album's only caption, here its only mention of the bot.
    """
    from telegram import Update

    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)  # keep a developer's .env out of the test
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    entrypoint.main([])
    items = {
        "photo": [{"file_id": "p", "file_unique_id": "p", "width": 32, "height": 32}],
        "video": {"file_id": "v", "file_unique_id": "v", "width": 32, "height": 32, "duration": 4},
        "document": {"file_id": "d", "file_unique_id": "d", "file_name": "notes.txt"},
        "audio": {"file_id": "a", "file_unique_id": "a", "duration": 4},
    }
    message = {
        "message_id": 10,
        "media_group_id": "album",
        "caption": "@testbot compare these",
        "date": 1600000000,
        "chat": {"type": "supergroup", "id": -123},
        media: items[media],
    }
    update = Update.de_json({"update_id": 10, "message": message}, None)

    matches = [
        handler.callback.__name__
        for handler in application.handlers
        if isinstance(handler, MessageHandler) and handler.check_update(update)
    ]
    assert matches[:1] == [callback]


def test_entityless_image_commands_do_not_fall_through_to_chat(tmp_path, monkeypatch):
    from telegram import Update

    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    entrypoint.main([])
    for text, expected in (
        ("/edit-image@OtherBot red", []),
        ("/edit_image@OtherBot red", []),
        ("/edit-image@TestBot red", [entrypoint.edit_image_cmd]),
        ("/image-to-text@OtherBot example", []),
        ("/image@OtherBot red", []),
        ("discuss /edit-image", [entrypoint.handle_message]),
    ):
        message = {"message_id": 1, "chat": {"id": 1, "type": "group"}, "date": 1234, "text": text}
        update = Update.de_json({"update_id": 1, "message": message}, SimpleNamespace(username="TestBot"))
        assert [handler.callback for handler in application.handlers if handler.check_update(update)] == expected
    for token, entity, expected in (
        ("/image", "/image", [entrypoint.image_cmd]),
        ("/image@TestBot", "/image@TestBot", [entrypoint.image_cmd]),
        ("/image@OtherBot", "/image@OtherBot", []),
        ("/image-gen", "/image", []),
        ("/image-to-text@OtherBot", "/image", []),
        ("/image@TestBot-extra", "/image@TestBot", []),
    ):
        message["text"] = token + " example"
        message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(entity)}]
        update = Update.de_json({"update_id": 1, "message": message}, SimpleNamespace(username="TestBot"))
        assert [handler.callback for handler in application.handlers if handler.check_update(update)] == expected


def test_main_registers_every_command(tmp_path, monkeypatch):
    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)  # keep a developer's .env out of the test
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")

    entrypoint.main([])

    commands = set()
    for handler in application.handlers:
        if isinstance(handler, CommandHandler):
            commands |= set(handler.commands)

    assert commands == EXPECTED_COMMANDS
    # The command menu is maintained in bot_profile; it must not drift from
    # the handlers registered here, and an admin-only handler must never land
    # in the public scope.
    assert COMMAND_NAMES == EXPECTED_COMMANDS
    admin_commands = set()
    public_commands = set()
    for handler in application.handlers:
        if isinstance(handler, CommandHandler):
            target = admin_commands if getattr(handler.callback, "is_admin_only", False) else public_commands
            target.update(handler.commands)
    assert admin_commands == {command.command for command in ADMIN_COMMANDS}
    assert public_commands == {command.command for command in USER_COMMANDS}
    assert any(isinstance(handler, CallbackQueryHandler) for handler in application.handlers)
    callback_handlers = [handler for handler in application.handlers if isinstance(handler, CallbackQueryHandler)]
    # Interaction and skill callbacks are claimed by their prefixes; the /models
    # picker must remain the fallback for every other callback.
    assert callback_handlers[0].callback is entrypoint.handle_interaction_callback
    assert callback_handlers[1].callback is entrypoint.handle_skill_callback
    assert callback_handlers[2].callback is entrypoint.model_callback
    # Edits, text, photos, videos (album items only), animations, documents
    # (GIF documents route through the document handler), chat events,
    # voice/audio, stickers.
    assert len([handler for handler in application.handlers if isinstance(handler, MessageHandler)]) == 9
    assert any(handler.callback is entrypoint.handle_video for handler in application.handlers)
    assert any(handler.callback is entrypoint.handle_chat_event for handler in application.handlers)
    assert any(handler.callback is entrypoint.handle_animation for handler in application.handlers)
    assert any(handler.callback is entrypoint.handle_document for handler in application.handlers)
    assert any(handler.callback is entrypoint.handle_audio for handler in application.handlers)
    assert any(handler.callback is entrypoint.handle_sticker for handler in application.handlers)
    assert isinstance(application.handlers[0], entrypoint.UnsupportedConversationGate)
    assert application.handlers[0].callback is entrypoint.drop_unsupported_conversation
    assert application.handlers[1].callback is entrypoint.handle_edited_message
    # Every handler runs concurrently: a newer message can supersede an
    # unanswered turn, and one waiting on a conversation lock (a command, an
    # event, a poll vote) never stalls update fetching for every other chat.
    assert application.handlers[0].block is True
    assert [handler for handler in application.handlers[1:] if handler.block] == []
    assert any(isinstance(handler, PollHandler) for handler in application.handlers)
    assert any(
        isinstance(handler, PollAnswerHandler) and handler.callback is entrypoint.handle_poll_answer
        for handler in application.handlers
    )
    assert any(isinstance(handler, ChatMemberHandler) for handler in application.handlers)
    assert {
        "edited_message",
        "edited_channel_post",
        "my_chat_member",
        "poll",
        "poll_answer",
        "message_reaction",
        "message_reaction_count",
    } <= set(application.allowed_updates)
    assert "chat_member" not in application.allowed_updates
    assert any(
        isinstance(handler, MessageReactionHandler) and handler.callback is entrypoint.handle_message_reaction
        for handler in application.handlers
    )
    assert application.error_handler is error_handler
    assert application.post_init_callback is entrypoint.schedule_bot_profile
    # Concurrent handlers and streaming edits share one throttled Bot API.
    assert isinstance(application.rate_limiter, OutboundRateLimiter)
    assert application.polling is True
    settings = application.bot_data["settings"]
    assert settings.telegram_bot_token.get_secret_value() == "123:abc"


def _run_main(tmp_path, monkeypatch):
    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    entrypoint.main([])
    return application


def test_main_gives_media_uploads_the_same_upload_window(tmp_path, monkeypatch):
    application = _run_main(tmp_path, monkeypatch)

    # PTB uses media_write_timeout (default 20s) instead of write_timeout for
    # photo/document uploads; a timed-out send can still have been delivered.
    assert application.timeouts == {
        "connect_timeout": 15.0,
        "read_timeout": 30.0,
        "write_timeout": 60.0,
        "media_write_timeout": 60.0,
        "pool_timeout": 10.0,
    }


def test_interaction_callbacks_are_claimed_before_the_models_picker(tmp_path, monkeypatch):
    from telegram import Update

    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    entrypoint.main([])

    def callback(data, message_id):
        return Update.de_json(
            {
                "update_id": message_id,
                "callback_query": {
                    "id": f"cb-{message_id}",
                    "from": {"id": 99, "is_bot": False, "first_name": "Alice"},
                    "chat_instance": "1",
                    "data": data,
                    "message": {
                        "message_id": message_id,
                        "date": 1795348800,
                        "chat": {"id": 1, "type": "private"},
                    },
                },
            },
            None,
        )

    first = next(handler for handler in application.handlers if handler.check_update(callback("sector:abcdefgh:0", 10)))
    assert first.callback is entrypoint.handle_interaction_callback
    first_models = next(handler for handler in application.handlers if handler.check_update(callback("page:1", 11)))
    assert first_models.callback is entrypoint.model_callback


def test_reaction_observation_uses_only_enabled_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("SECTOR_AI_OBSERVE_REACTIONS", "false")
    monkeypatch.setenv("SECTOR_AI_OBSERVE_REACTION_COUNTS", "false")
    application = _run_main(tmp_path, monkeypatch)
    assert not {"message_reaction", "message_reaction_count"} & set(application.allowed_updates)
    assert not any(isinstance(handler, MessageReactionHandler) for handler in application.handlers)


def test_anonymous_counts_can_be_observed_without_direct_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("SECTOR_AI_OBSERVE_REACTIONS", "false")
    monkeypatch.setenv("SECTOR_AI_OBSERVE_REACTION_COUNTS", "true")
    application = _run_main(tmp_path, monkeypatch)
    assert "message_reaction_count" in application.allowed_updates
    assert "message_reaction" not in application.allowed_updates
    assert any(
        isinstance(handler, MessageReactionHandler) and handler.callback is entrypoint.handle_message_reaction
        for handler in application.handlers
    )


def test_registered_reaction_handler_accepts_both_update_kinds(tmp_path, monkeypatch):
    from telegram import Update

    application = _run_main(tmp_path, monkeypatch)
    handler = next(handler for handler in application.handlers if isinstance(handler, MessageReactionHandler))
    chat = {"id": 1, "type": "supergroup"}
    reaction = Update.de_json(
        {
            "update_id": 1,
            "message_reaction": {
                "chat": chat,
                "message_id": 2,
                "date": 100,
                "old_reaction": [],
                "new_reaction": [{"type": "emoji", "emoji": "👍"}],
            },
        },
        None,
    )
    counts = Update.de_json(
        {
            "update_id": 2,
            "message_reaction_count": {
                "chat": chat,
                "message_id": 2,
                "date": 100,
                "reactions": [{"type": {"type": "emoji", "emoji": "👍"}, "total_count": 3}],
            },
        },
        None,
    )

    assert handler.check_update(reaction)
    assert handler.check_update(counts)


async def test_edited_admin_command_is_intercepted_before_command_dispatch(tmp_path, monkeypatch, make_context):
    from langchain_core.messages import HumanMessage
    from telegram import Update

    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    entrypoint.main([])
    update = Update.de_json(
        {
            "update_id": 123,
            "edited_message": {
                "message_id": 7,
                "date": 1795348800,
                "edit_date": 1795348900,
                "text": "/clear",
                "entities": [{"type": "bot_command", "offset": 0, "length": 6}],
                "chat": {"id": 1, "type": "private"},
                "from": {"id": 99, "is_bot": False, "first_name": "Alice"},
            },
        },
        None,
    )
    context = make_context("must not run")
    context.chat_message_history.append(HumanMessage(content="retain this history"))
    context.chat_system_prompt = "retain this prompt"
    first = next(handler for handler in application.handlers if handler.check_update(update))
    assert first.callback is entrypoint.handle_edited_message
    await first.callback(update, context)
    assert context.chat_message_history[0].content == "retain this history"
    assert context.chat_system_prompt == "retain this prompt"
    assert context.bot_llm.call_count == 0


def test_main_reports_missing_token_without_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SECTOR_AI_TELEGRAM_BOT_TOKEN", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        entrypoint.main([])

    assert exit_info.value.code == 2
    assert "TELEGRAM_BOT_TOKEN" in capsys.readouterr().err


def test_main_reports_malformed_environment_without_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("SECTOR_AI_LLM_HEADERS", "not-json")

    with pytest.raises(SystemExit) as exit_info:
        entrypoint.main([])

    assert exit_info.value.code == 2
    assert "llm_headers" in capsys.readouterr().err


def test_main_cli_overrides_environment(tmp_path, monkeypatch):
    application = FakeApplication()
    monkeypatch.setattr(entrypoint, "Application", SimpleNamespace(builder=lambda: FakeBuilder(application)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("SECTOR_AI_DEFAULT_MODEL", "env-model")
    monkeypatch.setenv("SECTOR_AI_ADMIN_USERNAMES", "envadmin,someone")
    monkeypatch.setenv("SECTOR_AI_ADMIN_USER_IDS", "111,222")
    monkeypatch.setenv("SECTOR_AI_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("SECTOR_AI_OPENAI_BASE_URL", "http://env:1234/v1")

    entrypoint.main(
        [
            "--model",
            "cli-model",
            "--admin",
            "cliadmin",
            "--admin",
            "other",
            "--admin-id",
            "333",
            "--admin-id",
            "444",
            "--log-level",
            "debug",
            "--provider",
            "OpenAI",
            "--openai-url",
            "http://lmstudio:1234/v1",
        ]
    )

    settings = application.bot_data["settings"]
    assert settings.default_model == "cli-model"
    assert settings.admin_usernames == ["cliadmin", "other"]
    assert settings.admin_user_ids == [333, 444]
    assert settings.log_level == "DEBUG"
    assert settings.llm_provider == "openai"
    assert settings.openai_base_url == "http://lmstudio:1234/v1"


def test_main_validates_comfyui_workflow_before_polling(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SECTOR_AI_IMAGE_GENERATION_PROVIDER", "comfyui")
    monkeypatch.setenv("SECTOR_AI_IMAGE_GENERATION_BASE_URL", "http://desktop:8188")
    monkeypatch.setenv("SECTOR_AI_IMAGE_GENERATION_WORKFLOW", "workflow.json")
    with pytest.raises(SystemExit) as stopped:
        _run_main(tmp_path, monkeypatch)
    assert stopped.value.code == 2
    assert "SECTOR_AI_IMAGE_GENERATION_WORKFLOW" in capsys.readouterr().err
    (tmp_path / "workflow.json").write_text('{"1":{"class_type":"Custom","inputs":{"text":"%prompt%"}}}')
    application = _run_main(tmp_path, monkeypatch)
    assert "image_generator" in application.bot_data


async def test_image_editing_observes_unsupported_visual_media(tmp_path, monkeypatch, make_context, make_update):
    from telegram import Update

    from sector_ai.image_editing import resolve_image
    from sector_ai.image_generation import ImageGenerationError
    from sector_ai.images import photo_records
    from sector_ai.media import media_version
    from sector_ai.storage.codec import decode_message, encode_message

    monkeypatch.setenv("SECTOR_AI_IMAGE_GENERATION_PROVIDER", "openai")
    monkeypatch.setenv("SECTOR_AI_IMAGE_GENERATION_BASE_URL", "http://desktop:8000")
    monkeypatch.setenv("SECTOR_AI_IMAGE_GENERATION_MODEL", "local")
    monkeypatch.setenv("SECTOR_AI_IMAGE_EDIT_OPENAI_ENABLED", "true")
    monkeypatch.setenv("SECTOR_AI_DATABASE_URL", "sqlite:///bot.db")
    application = _run_main(tmp_path, monkeypatch)
    assert application.application_class is entrypoint.PollingApplication
    message = {
        "message_id": 5,
        "date": 1234,
        "chat": {"type": "group", "id": -1},
        "video_note": {"file_id": "v", "file_unique_id": "v", "length": 40, "duration": 3},
    }
    update = Update.de_json({"update_id": 3, "message": message}, None)
    assert [h.callback for h in application.handlers if h.check_update(update)] == [entrypoint.handle_video]
    # For backward compatibility Telegram includes a top-level photo, too.
    still = [{"file_id": "preview", "file_unique_id": "frame", "width": 320, "height": 240}]
    message.pop("video_note")
    message.update(
        photo=still,
        live_photo={
            "file_id": "clip",
            "file_unique_id": "movie",
            "width": 320,
            "height": 240,
            "duration": 3,
            "photo": still,
        },
        caption="private live photo",
    )
    update = Update.de_json({"update_id": 4, "message": message}, None)
    matches = [h.callback for h in application.handlers if h.check_update(update)]
    assert matches[0] == entrypoint.handle_video
    context = make_context(settings=application.bot_data["settings"], chat_id=-1)
    await matches[0](update, context)
    assert not context.chat_message_history
    assert context.conversation_data["unhandled_media_id"] == 5
    assert media_version(update.message, context.settings) is None
    assert not photo_records([update.message], context.settings)
    context.conversation_data["reply_target"] = update.message
    assert not await context.ensure_reply_target()
    assert not context.chat_message_history
    followup = make_update(message_id=6)
    with pytest.raises(ImageGenerationError):
        resolve_image(context, followup)
    followup.message.reply_to_message = update.message
    with pytest.raises(ImageGenerationError, match="still PNG"):
        resolve_image(context, followup)
    # Vision can still use the preview when editing is off, but its record
    # must not become an editable still if the operator enables editing later.
    before = make_context(chat_id=-1)
    before.save_user_message(update.message)
    assert before.chat_message_history[0].additional_kwargs["images"][0]["file_id"] == "preview"
    context.clear_history()
    context.chat_message_history = [decode_message(encode_message(before.chat_message_history[0]))]
    with pytest.raises(ImageGenerationError):
        resolve_image(context, make_update(message_id=7), 5)


def test_main_wires_the_speech_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SECTOR_AI_SPEECH_BASE_URL", "https://speak.example/v1")
    monkeypatch.setenv("SECTOR_AI_SPEECH_MODEL", "tts-1")
    monkeypatch.setenv("SECTOR_AI_SPEECH_VOICE", "nova")
    monkeypatch.setenv("SECTOR_AI_SPEECH_FORMAT", "mp3")

    application = _run_main(tmp_path, monkeypatch)

    settings = application.bot_data["settings"]
    assert settings.speech_model == "tts-1"
    assert settings.speech_voice == "nova"
    assert settings.speech_format == "mp3"


def test_version_flag_prints_version(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        entrypoint.main(["--version"])

    assert exit_info.value.code == 0
    assert entrypoint.__version__ in capsys.readouterr().out


def test_parser_rejects_unknown_log_level():
    parser = entrypoint.build_parser()

    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--log-level", "LOUD"])

    assert exit_info.value.code == 2


async def test_error_handler_hides_internal_details(make_context, make_update):
    context = make_context()
    context.error = RuntimeError("connect failed for url 'http://10.0.0.5:11434/api/chat'")
    update = make_update(text="hello")

    await entrypoint.error_handler(update, context)

    shown = update.message.last_text()
    assert "10.0.0.5" not in shown
    assert shown.startswith("Something went wrong (reference ")


async def test_error_handler_does_not_reply_under_service_messages(make_context, make_update):
    context = make_context()
    context.error = RuntimeError("boom")
    update = make_update(text=None)
    update.message.new_chat_members = [object()]

    await entrypoint.error_handler(update, context)

    assert update.message.shown() == []


async def test_unsupported_conversation_gate_blocks_later_handler_groups():
    from telegram import Update
    from telegram.ext import Application, MessageHandler, filters

    application = Application.builder().token("123:abc").build()
    application._initialized = True  # Dispatch only; no Bot API calls are needed.
    sentinel = AsyncMock()
    application.add_handler(
        entrypoint.UnsupportedConversationGate(Update, entrypoint.drop_unsupported_conversation, block=True)
    )
    application.add_handler(MessageHandler(filters.ALL, sentinel), group=1)

    business = Update.de_json(
        {
            "update_id": 1,
            "business_message": {
                "message_id": 5,
                "date": 1795348800,
                "text": "hello",
                "business_connection_id": "bc1",
                "chat": {"id": 99, "type": "private"},
                "from": {"id": 99, "is_bot": False, "first_name": "Alice"},
            },
        },
        application.bot,
    )
    await application.process_update(business)
    sentinel.assert_not_awaited()

    direct_messages = Update.de_json(
        {
            "update_id": 3,
            "message": {
                "message_id": 7,
                "date": 1795348800,
                "text": "hello from a channel inbox",
                "chat": {"id": -100777, "type": "supergroup", "is_direct_messages": True},
                "from": {"id": 42, "is_bot": False, "first_name": "Alice"},
                "direct_messages_topic": {
                    "topic_id": 77,
                    "user": {"id": 42, "is_bot": False, "first_name": "Alice"},
                },
            },
        },
        application.bot,
    )
    await application.process_update(direct_messages)
    sentinel.assert_not_awaited()

    normal = Update.de_json(
        {
            "update_id": 2,
            "message": {
                "message_id": 6,
                "date": 1795348800,
                "text": "hello",
                "chat": {"id": 99, "type": "private"},
                "from": {"id": 99, "is_bot": False, "first_name": "Alice"},
            },
        },
        application.bot,
    )
    await application.process_update(normal)
    sentinel.assert_awaited_once()
