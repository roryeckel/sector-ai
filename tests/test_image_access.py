"""Image authorization through PTB's nonblocking handlers, with both HTTP boundaries local."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from telegram import Update
from telegram.ext import Application, ChatMemberHandler, ContextTypes, MessageHandler
from telegram.request import HTTPXRequest

from sector_ai.__main__ import CHAT_TEXT, ImageCommandHandler, PollingApplication, handle_message
from sector_ai.chat_events import handle_bot_membership
from sector_ai.coding import edit_image_cmd, image_cmd
from sector_ai.sector_context import SectorContext
from sector_ai.storage.hooks import load_topic, persist
from sector_ai.storage.migrate import upgrade
from sector_ai.storage.store import ChatStore
from tests.conftest import TEST_TOKEN
from tests.test_additional_events import BOT, CHAT, member, membership_update, text_update
from tests.test_agent import ToolModel, tool_call
from tests.test_image_generation import OPENAI, openai_response, png, simulate

FIXTURES = (simulate,)


@pytest.mark.parametrize("command", ["/image", "/edit-image", "/edit_image"])
@pytest.mark.parametrize("mirror", [False, True])
async def test_image_commands_only_run_in_the_originating_channel(
    command, mirror, make_settings, monkeypatch, tmp_path, simulate
):
    application = Application.builder().token(TEST_TOKEN).context_types(ContextTypes(context=SectorContext)).build()
    application.bot_data["settings"] = make_settings(**OPENAI, image_edit_openai_enabled=True)
    application.add_handler(ImageCommandHandler("image", image_cmd))
    application.add_handler(ImageCommandHandler("edit_image", edit_image_cmd))
    application.add_handler(MessageHandler(CHAT_TEXT, handle_message))
    errors = AsyncMock()
    application.add_error_handler(errors)
    channel = {"id": -1001, "type": "channel", "title": "News"}
    chat = CHAT if mirror else channel
    path = tmp_path / "source.png"
    path.write_bytes(png())
    download = AsyncMock(return_value=SimpleNamespace(file_path=str(path)))
    calls = []

    async def api(self, url, *args, **kwargs):
        method = url.rsplit("/", 1)[1]
        calls.append(method)
        result = True
        if method == "getMe":
            result = {**BOT, "can_read_all_group_messages": True}
        elif method == "getChatMember":
            result = member("administrator", can_post_messages=True)
        elif method == "getChat":
            result = {**chat, "accent_color_id": 1, "max_reaction_count": 3}
        elif method == "sendPhoto":
            result = {
                "message_id": 12,
                "date": int(time.time()),
                "chat": chat,
                "photo": [{"file_id": "sent", "file_unique_id": "sent", "width": 32, "height": 24}],
            }
        return 200, json.dumps({"ok": True, "result": result}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", api)
    monkeypatch.setattr(type(application.bot), "get_file", download)
    requests = simulate(openai_response())
    async with application:
        topic = SectorContext(application, chat_id=chat["id"])
        photo = text_update(None, chat=chat).to_dict()
        photo["message"]["date"] = int(time.time()) - 1
        photo["message"]["photo"] = [{"file_id": "source", "file_unique_id": "photo", "width": 32, "height": 24}]
        topic.save_user_message(Update.de_json(photo, application.bot).message)
        post = text_update(f"{command} blue", message_id=11, chat=chat).to_dict()["message"]
        post.update(date=int(time.time()), sender_chat=channel)
        post.pop("from")
        if mirror:
            post["is_automatic_forward"] = True
        envelope = {"update_id": 502, "message" if mirror else "channel_post": post}
        await application.process_update(Update.de_json(envelope, application.bot))
        errors.assert_not_awaited()
        assert len(requests) == calls.count("sendPhoto") == int(not mirror)
        assert download.await_count == int(not mirror and command != "/image")


@pytest.mark.parametrize("agent", [False, True])
@pytest.mark.parametrize("change", ["removal", "protected", "privacy", "left", "other_bot", "unchanged"])
async def test_permissions_at_upload(agent, change, monkeypatch, make_settings, tmp_path, simulate):
    application = (
        Application.builder()
        .application_class(PollingApplication)
        .token(TEST_TOKEN)
        .context_types(ContextTypes(context=SectorContext))
        .build()
    )
    application.add_handler(ImageCommandHandler("edit_image", edit_image_cmd, block=False))
    application.add_handler(MessageHandler(CHAT_TEXT, handle_message, block=False))
    application.add_handler(ChatMemberHandler(handle_bot_membership, ChatMemberHandler.MY_CHAT_MEMBER, block=False))
    errors = AsyncMock()
    application.add_error_handler(errors)
    settings = make_settings(
        **OPENAI, image_edit_openai_enabled=True, context_length=8192, default_model_vision=False, skills_enabled=False
    )
    call = tool_call("edit_image", "red")
    if change == "other_bot":
        call.tool_calls[0]["args"]["message_id"] = 10
    model = ToolModel(responses=[call, AIMessage(content="Please select an image.")])
    application.bot_data.update(settings=settings, llm=model, model_name="fake")
    path = tmp_path / "source.png"
    path.write_bytes(png())
    url = f"sqlite:///{tmp_path / 'access.db'}"
    await upgrade(url)
    store = ChatStore(url, BOT["id"])
    loading, release = asyncio.Event(), asyncio.Event()
    load = store.load
    calls = []

    async def gated_load(context, topic, **kwargs):
        if topic == 0:
            # The forum topic is hot, but the membership event needs the cold root.
            loading.set()
            await release.wait()
        await load(context, topic, **kwargs)

    async def api(self, url, *args, **kwargs):
        method = url.rsplit("/", 1)[1]
        calls.append(method)
        result = True
        if method == "getMe":
            result = {**BOT, "can_read_all_group_messages": change != "privacy" or calls.count(method) == 1}
        elif method == "getChatMember":
            assert kwargs["request_data"].parameters["user_id"] == BOT["id"]
            result = member("left" if change == "left" and calls.count(method) == 2 else "member")
        elif method == "getChat":
            result = {
                **CHAT,
                "accent_color_id": 1,
                "max_reaction_count": 3,
                "has_protected_content": change == "protected",
            }
        elif method in {"sendMessage", "sendPhoto"}:
            result = {"message_id": 12, "date": 1795348801, "chat": CHAT}
            if method == "sendPhoto":
                result["photo"] = [{"file_id": "sent", "file_unique_id": "sent", "width": 32, "height": 24}]
        return 200, json.dumps({"ok": True, "result": result}).encode()

    async def download(self, file_id, **kwargs):
        assert file_id == "source"
        if change == "removal":
            await application.process_update(membership_update(member("member"), member("left")))
            await asyncio.wait_for(loading.wait(), 5)
        return SimpleNamespace(file_path=str(path))

    monkeypatch.setattr(store, "load", gated_load)
    monkeypatch.setattr(HTTPXRequest, "do_request", api)
    monkeypatch.setattr(type(application.bot), "get_file", download)
    requests = simulate(openai_response())
    async with application:
        try:
            await store.start(application.bot_data, can_read_all_group_messages=True)
            application.bot_data["chat_store"] = store
            topic = SectorContext(application, chat_id=CHAT["id"])
            await load_topic(topic, 7)
            topic.bind_topic(7)
            photo = text_update(None, thread=7).to_dict()
            photo["message"]["date"] = int(time.time()) - 10
            photo["message"]["photo"] = [{"file_id": "source", "file_unique_id": "photo", "width": 32, "height": 24}]
            topic.save_user_message(Update.de_json(photo, application.bot).message)
            await persist(topic)
            await application.start()
            prompt = "@testbot make it red" if agent else "/edit_image red"
            if change == "other_bot":
                command = text_update("/image@OtherBot a cat", thread=7, message_id=11, update_id=502)
                await application.process_update(Update.de_json(command.to_dict(), application.bot))
                # Telegram did not send us OtherBot's photo #12.
            request = text_update(
                prompt, thread=7, message_id=13 if change == "other_bot" else 11, update_id=503
            ).to_dict()
            request["message"]["date"] = int(time.time())
            await application.process_update(Update.de_json(request, application.bot))
            [job] = application.bot_data["update_tasks"]
            await asyncio.wait_for(job, 10)
            assert loading.is_set() == (change == "removal")
            assert len(requests) == int(change == "unchanged")
            if change in {"unchanged", "left"}:
                assert calls.count("getChatMember") == 2
            assert "sendMessage" in calls or "sendPhoto" in calls
        finally:
            release.set()
            if application.running:
                await application.stop()
            await store.engine.dispose()
    errors.assert_not_awaited()
