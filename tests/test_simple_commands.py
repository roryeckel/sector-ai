"""Tests for the thin commands that delegate to handle_chat or the model."""

from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from sector_ai.characterize import CHARACTERIZATION_TEXT_LIMIT, characterize_cmd
from sector_ai.summarize import summarize_cmd
from sector_ai.telegram_format import MESSAGE_LIMIT, utf16_len
from sector_ai.tokens import tokens_cmd


@pytest.fixture
def admin_context(make_context, make_settings):
    """A context whose test user is an admin, as /characterize now requires."""

    def make(*contents, **kwargs):
        return make_context(*contents, settings=make_settings(admin_usernames=["testuser"]), **kwargs)

    return make


async def test_summarize_uses_summarization_prompt(make_context, make_update):
    context = make_context("a short summary")
    update = make_update(text="/summarize")

    await summarize_cmd(update, context)

    sent = context.bot_llm.received[0]
    expected = context.settings.system_prompts.summarization.format(MAX_LEN=4096, USERNAME="testbot")
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == expected
    assert update.message.shown()[-1] == "a short summary"


async def test_tokens_reports_the_current_context(make_context, make_update, monkeypatch):
    context = make_context("unused")

    async def count():
        context.chat_data["token_count"] = {"tokens": 162, "exact": True}
        return 162

    monkeypatch.setattr(context, "count_context_tokens", count)
    monkeypatch.setattr(context, "get_context_length", AsyncMock(return_value=1000))
    update = make_update(text="/tokens", username="ex0dus")

    await tokens_cmd(update, context)

    assert update.message.texts("reply_text") == ["The current context is 162 tokens of 1000 (16.2%)."]


async def test_tokens_labels_estimates(make_context, make_update, monkeypatch):
    context = make_context("unused")

    async def count():
        context.chat_data["token_count"] = {"tokens": 40, "exact": False}
        return 40

    monkeypatch.setattr(context, "count_context_tokens", count)
    monkeypatch.setattr(context, "get_context_length", AsyncMock(return_value=1000))
    update = make_update(text="/tokens", username="ex0dus")

    await tokens_cmd(update, context)

    assert update.message.texts("reply_text") == ["The current context is 40 tokens (estimated) of 1000 (4.0%)."]


async def test_tokens_omits_the_budget_when_the_server_does_not_report_one(make_context, make_update, monkeypatch):
    context = make_context("unused")

    async def count():
        context.chat_data["token_count"] = {"tokens": 40, "exact": True}
        return 40

    monkeypatch.setattr(context, "count_context_tokens", count)
    monkeypatch.setattr(context, "get_context_length", AsyncMock(return_value=None))
    update = make_update(text="/tokens", username="ex0dus")

    await tokens_cmd(update, context)

    assert update.message.texts("reply_text") == ["The current context is 40 tokens."]


async def test_tokens_is_admin_only(make_context, make_update):
    context = make_context("unused")
    update = make_update(text="/tokens", username="random")

    await tokens_cmd(update, context)

    assert update.message.texts("reply_text") == ["You are not authorized to use this command."]


async def test_tokens_reports_count_failures(make_context, make_update, monkeypatch):
    context = make_context("unused")

    async def count():
        raise RuntimeError("server down")

    monkeypatch.setattr(context, "count_context_tokens", count)
    update = make_update(text="/tokens", username="ex0dus")

    await tokens_cmd(update, context)

    assert update.message.texts("reply_text") == ["Could not count tokens. Check the logs for details."]


async def test_characterize_replaces_system_prompt(admin_context, make_update):
    context = admin_context("You are a pirate.")
    context.chat_message_history.append(HumanMessage(content="old"))
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert "You are a pirate." in update.message.texts("reply_text")[0]
    assert list(context.chat_message_history) == []
    assert context.chat_system_prompt == "You are a pirate."


async def test_characterize_handles_content_blocks(admin_context, make_update):
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    model = GenericFakeChatModel(messages=iter([AIMessage(content=[{"type": "text", "text": "You are a pirate."}])]))
    context = admin_context(model=model)
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert context.chat_system_prompt == "You are a pirate."


async def test_characterize_rejects_a_refusal(admin_context, make_update):
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    model = GenericFakeChatModel(
        messages=iter([AIMessage(content=[{"type": "refusal", "refusal": "I cannot do that."}])])
    )
    context = admin_context(model=model)
    context.chat_system_prompt = "original"
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert context.chat_system_prompt == "original"
    assert "I cannot do that." in update.message.texts("reply_text")[0]


async def test_characterize_rejects_an_empty_response(admin_context, make_update):
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    model = GenericFakeChatModel(messages=iter([AIMessage(content="")]))
    context = admin_context(model=model)
    context.chat_system_prompt = "original"
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert context.chat_system_prompt == "original"
    assert "empty" in update.message.texts("reply_text")[0]


async def test_characterize_without_prompt(admin_context, make_update):
    context = admin_context("unused")
    update = make_update(text="/characterize")

    await characterize_cmd(update, context)

    assert update.message.texts("reply_text") == ["No prompt provided."]
    assert context.bot_llm.call_count == 0


async def test_characterize_is_admin_only(make_context, make_update):
    context = make_context("You are a pirate.")
    context.chat_system_prompt = "original prompt"
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert "not authorized" in update.message.last_text().lower()
    assert context.chat_system_prompt == "original prompt"


async def test_characterize_rejects_an_echoed_placeholder(admin_context, make_update):
    context = admin_context("You are SECTOR_AI_INPUT, a fictionalized pirate.")
    context.chat_system_prompt = "original prompt"
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert context.chat_system_prompt == "original prompt"
    assert "placeholder" in update.message.last_text()


async def test_characterize_does_not_copy_the_chat_snapshot_into_the_prompt(admin_context, make_update):
    context = admin_context("You are a pirate.")
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    sent = "\n".join(message.content for message in context.bot_llm.received[0])
    assert "Current Telegram snapshot" not in sent
    assert "[telegram " not in sent
    assert context.chat_system_prompt == "You are a pirate."


async def test_characterize_sends_an_oversized_characterization_as_a_file(admin_context, make_update):

    # Astral characters count twice in Telegram's UTF-16 limit.
    characterization = "🦜" * 2100
    context = admin_context(characterization)
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert update.message.texts("reply_text") == []
    assert len(update.message.calls_to("reply_document")) == 1
    _, kwargs = update.message.calls_to("reply_document")[0]
    assert kwargs["filename"] == "characterization.txt"
    assert kwargs["document"].getvalue().decode("utf-8") == characterization
    assert "attached file" in kwargs["caption"]
    assert "the system prompt was updated" in kwargs["caption"]
    assert context.chat_system_prompt == characterization


async def test_characterize_sends_a_characterization_at_the_cutoff_as_a_message(admin_context, make_update):
    context = admin_context("a" * CHARACTERIZATION_TEXT_LIMIT)
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert update.message.calls_to("reply_document") == []
    assert update.message.texts("reply_text") == [
        f"Update the system prompt to generated characterization:\n{'a' * CHARACTERIZATION_TEXT_LIMIT}"
    ]
    assert utf16_len(update.message.texts("reply_text")[0]) <= MESSAGE_LIMIT


async def test_characterize_sends_a_characterization_over_the_cutoff_as_a_file(admin_context, make_update):

    characterization = "a" * (CHARACTERIZATION_TEXT_LIMIT + 1)
    context = admin_context(characterization)
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    _, kwargs = update.message.calls_to("reply_document")[0]
    assert kwargs["document"].getvalue().decode("utf-8") == characterization
    assert update.message.texts("reply_text") == []


async def test_characterize_sends_an_astral_characterization_at_the_cutoff_as_a_message(admin_context, make_update):
    # The comparison must be in UTF-16 units: 2000 parrots are exactly 4000
    # units despite 2000 code points.
    context = admin_context("🦜" * 2000)
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert update.message.calls_to("reply_document") == []
    assert "🦜" in update.message.texts("reply_text")[0]


async def test_characterize_sends_an_astral_characterization_over_the_cutoff_as_a_file(admin_context, make_update):
    context = admin_context("🦜" * 2001)
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert len(update.message.calls_to("reply_document")) == 1
    assert update.message.texts("reply_text") == []
    assert context.chat_system_prompt == "🦜" * 2001


async def test_characterize_sends_a_fitting_characterization_as_a_message(admin_context, make_update):
    context = admin_context("You are a pirate.")
    update = make_update(text="/characterize a pirate")

    await characterize_cmd(update, context)

    assert update.message.calls_to("reply_document") == []
    assert "You are a pirate." in update.message.texts("reply_text")[0]
