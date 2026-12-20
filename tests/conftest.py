"""Shared fixtures and fakes for the sector_ai test suite.

Two styles are supported:

* ``mock_context`` / ``mock_update`` - fast ``MagicMock`` stand-ins, used by the
  pure logic tests that only need to verify branching.
* ``make_context`` / ``make_update`` - a real ``SectorContext`` over in-memory
  application stores plus a ``FakeChatModel``, used by the integration tests
  that assert on the prompt going in and the payloads going out.
"""

from collections import defaultdict
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import httpx
import httpx2
import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from telegram.error import BadRequest

from sector_ai.sector_context import SectorContext
from sector_ai.settings import Settings

TEST_TOKEN = "123:test-token"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Refuse real HTTP connections instantly.

    Context-length and model lookups otherwise dial the default local server,
    and a refused connection still costs seconds on some platforms. Raising
    ``ConnectError`` is exactly what a refusal looks like to the code under
    test. Tests that need responses use ``httpx.MockTransport``, which this
    does not touch.
    """

    def refuse(self, request):
        raise httpx.ConnectError("network disabled in tests", request=request)

    async def refuse_async(self, request):
        refuse(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_async)

    # The OpenAI SDK uses httpx2, a separate package, so one guard is not enough.
    def refuse2(self, request):
        raise httpx2.ConnectError("network disabled in tests", request=request)

    async def refuse_async2(self, request):
        refuse2(self, request)

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", refuse2)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", refuse_async2)


@pytest.fixture
def without_reset_barrier(monkeypatch):
    """Let input sent while a reset is queued register at once, as it could before the reset barrier.

    For tests of the arrival-boundary safety net (``docs/agent.md``, "The reset
    barrier"): with the barrier, those paths are unreachable in normal
    operation, so these tests open the barrier to reach them. Input gets no
    barrier ticket, so only the arrival boundary places it.
    """

    async def go_on(self, update, *, edit_version=None, queues_on_lock=False, answers=False):
        return True

    monkeypatch.setattr(SectorContext, "wait_for_resets", go_on)


@pytest.fixture
def make_settings():
    """Build settings with test defaults.

    ``_env_file=None`` keeps a developer's local ``.env`` out of the suite; the
    precedence tests supply their own file explicitly.
    """

    def _make(**overrides) -> Settings:
        # Streaming tests need deterministic cadence and the edit transport by
        # default; tests that exercise drafts or the safety floors opt in.
        defaults = {
            "streaming_drafts": False,
            "streaming_private_min_interval_sec": 0,
            "streaming_group_min_interval_sec": 0,
            "streaming_draft_interval_sec": 0,
        }
        defaults.update(overrides)
        return Settings(telegram_bot_token=TEST_TOKEN, _env_file=None, **defaults)

    return _make


@pytest.fixture
def sample_settings(make_settings):
    return make_settings()


@pytest.fixture
def mock_context(sample_settings):
    ctx = MagicMock(spec=SectorContext)

    # bot_data / chat_data backing stores
    ctx.bot_data = {"settings": sample_settings}
    ctx.settings = sample_settings
    chat_data = {"message_history": [], "autoreply_mode": True}
    ctx.chat_data = chat_data

    # Chat properties backed by chat_data
    type(ctx).chat_message_history = PropertyMock(return_value=chat_data["message_history"])
    type(ctx).chat_autoreply_mode = PropertyMock(return_value=True)
    # Don't use PropertyMock for chat_system_prompt - let MagicMock handle
    # attribute assignment naturally so tests can verify setter calls
    ctx.chat_system_prompt = sample_settings.system_prompts.default

    # Async methods
    ctx.get_system_template_dict = AsyncMock(return_value={"MAX_LEN": 4096, "USERNAME": "testbot"})

    # bot_llm
    ctx.bot_llm = MagicMock(model="test-model")

    return ctx


@pytest.fixture
def mock_update():
    def _factory(text="/cmd", username="testuser"):
        update = MagicMock()
        update.effective_message = update.message
        update.message.text = text
        update.effective_message.text = text
        update.message.from_user.username = username
        update.effective_user.username = username
        update.message.reply_text = AsyncMock()
        update.message.reply_poll = AsyncMock()
        update.message.reply_chat_action = AsyncMock(return_value=True)
        return update

    return _factory


# --- Fake LLM -------------------------------------------------------------


class FakeChatModel(GenericFakeChatModel):
    """``GenericFakeChatModel`` with the fields the bot reads or assigns.

    ``GenericFakeChatModel`` streams by splitting each message on whitespace,
    which is exactly what the streaming tests need. The extra fields mirror the
    part of the chat integrations that ``SectorContext`` and the commands read
    (``model`` and ``temperature``).
    """

    model: str = "fake-model"
    temperature: float | None = None
    received: list[list[Any]] = []
    received_kwargs: list[dict] = []
    call_count: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        self.received_kwargs.append(dict(kwargs))
        self.call_count += 1
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        self.received_kwargs.append(dict(kwargs))
        self.call_count += 1
        yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)

    def get_num_tokens(self, text: str) -> int:
        # Deterministic, and avoids langchain's GPT-2 fallback tokenizer.
        return len(text.split())


@pytest.fixture
def fake_model():
    """Build a fake model that answers with the given contents, in order."""

    def _make(*contents: str, usage_metadata=None, **kwargs) -> FakeChatModel:
        messages = [AIMessage(content=c, usage_metadata=usage_metadata) for c in (contents or ("",))]
        return FakeChatModel(messages=iter(messages), **kwargs)

    return _make


# --- Fake Telegram side ---------------------------------------------------


class RecordingMessage:
    """Stands in for ``telegram.Message`` in both directions.

    Incoming attributes (``text``, ``caption``, ``photo`` ...) model a received
    update; ``reply_*`` / ``edit_text`` record what the bot sends so tests can
    assert on the exact payload instead of just "something was awaited".

    ``fail_times`` makes the first N outbound calls raise ``BadRequest``, which
    is how the retry loops are exercised.
    """

    def __init__(
        self,
        text=None,
        caption=None,
        username="testuser",
        user_id=99,
        date=None,
        photos=None,
        animation=None,
        document=None,
        sticker=None,
        reply_to_message=None,
        fail_times=0,
    ):
        self.text = text
        self.caption = caption
        self.date = date or datetime.now(UTC)
        self.photo = photos or []
        self.animation = animation
        self.document = document
        self.sticker = sticker
        self.reply_to_message = reply_to_message
        self.from_user = SimpleNamespace(username=username, id=user_id)
        self.chat = SimpleNamespace(id=1)
        self.chat_id = self.chat.id
        self.calls: list[tuple[str, tuple, dict]] = []
        self._fail_times = fail_times

    def _record(self, name: str, args: tuple, kwargs: dict) -> None:
        self.calls.append((name, args, kwargs))
        if self._fail_times:
            self._fail_times -= 1
            raise BadRequest(f"{name} failed")

    _is_topic_message = None

    @property
    def is_topic_message(self):
        """A thread ID means a forum topic unless a test sets this explicitly
        (``False`` models a reply chain in an ordinary supergroup)."""
        if self._is_topic_message is not None:
            return self._is_topic_message
        return getattr(self, "message_thread_id", None) is not None

    @is_topic_message.setter
    def is_topic_message(self, value):
        self._is_topic_message = value

    async def reply_text(self, text, **kwargs):
        self._record("reply_text", (text,), kwargs)
        return self

    async def reply_markdown_v2(self, text, **kwargs):
        self._record("reply_markdown_v2", (text,), kwargs)
        return self

    async def reply_photo(self, photo=None, **kwargs):
        self._record("reply_photo", (), {"photo": photo, **kwargs})
        return self

    async def reply_document(self, document=None, **kwargs):
        self._record("reply_document", (), {"document": document, **kwargs})
        return self

    async def reply_voice(self, voice=None, **kwargs):
        self._record("reply_voice", (), {"voice": voice, **kwargs})
        return self

    async def reply_audio(self, audio=None, **kwargs):
        self._record("reply_audio", (), {"audio": audio, **kwargs})
        return self

    async def reply_poll(self, question, options, **kwargs):
        self._record("reply_poll", (question, options), kwargs)
        return self

    async def reply_sticker(self, sticker=None, **kwargs):
        self._record("reply_sticker", (), {"sticker": sticker, **kwargs})
        return self

    async def edit_text(self, text, **kwargs):
        self._record("edit_text", (text,), kwargs)
        return self

    async def edit_reply_markup(self, reply_markup=None, **kwargs):
        self._record("edit_reply_markup", (), {"reply_markup": reply_markup, **kwargs})
        return self

    async def delete(self):
        self._record("delete", (), {})

    async def reply_chat_action(self, action, **kwargs):
        # Cosmetic and never retried, so it is recorded but never made to fail.
        self.calls.append(("reply_chat_action", (action,), kwargs))
        return True

    # Assertion helpers

    def calls_to(self, name: str) -> list[tuple[tuple, dict]]:
        return [(args, kwargs) for method, args, kwargs in self.calls if method == name]

    def shown(self) -> list[str]:
        """Every text the bot posted or edited in, in order."""
        return [args[0] for method, args, _ in self.calls if method in {"reply_text", "edit_text"}]

    def typing_count(self) -> int:
        return len(self.calls_to("reply_chat_action"))

    def last_text(self) -> str:
        return self.calls_to("reply_text")[-1][0][0]

    def texts(self, name: str = "reply_text") -> list[str]:
        return [args[0] for args, _ in self.calls_to(name)]


@pytest.fixture
def recording_message():
    def _make(**kwargs) -> RecordingMessage:
        return RecordingMessage(**kwargs)

    return _make


@pytest.fixture
def make_update(recording_message):
    def _make(
        text="/cmd",
        username="testuser",
        *,
        caption=None,
        photos=None,
        animation=None,
        document=None,
        voice=None,
        audio=None,
        sticker=None,
        reply_to_message=None,
        date=None,
        callback_data=None,
        fail_times=0,
        message_id=None,
        thread_id=None,
    ):
        message = recording_message(
            text=text,
            caption=caption,
            username=username,
            photos=photos,
            animation=animation,
            document=document,
            sticker=sticker,
            reply_to_message=reply_to_message,
            date=date,
            fail_times=fail_times,
        )
        message.voice = voice
        message.audio = audio
        if message_id is not None:
            message.message_id = message_id
        if thread_id is not None:
            message.message_thread_id = thread_id
        update = SimpleNamespace(
            message=message,
            effective_message=message,
            effective_user=SimpleNamespace(username=username, id=99),
            effective_chat=SimpleNamespace(id=1, type="private"),
            callback_query=None,
        )
        if callback_data is not None:
            update.callback_query = SimpleNamespace(
                data=callback_data,
                answer=AsyncMock(),
                edit_message_text=AsyncMock(),
            )
        return update

    return _make


@pytest.fixture
def make_animation():
    """A Telegram Animation/GIF document with a still thumbnail."""

    def _make(
        file_size=1024,
        data=b"mp4-bytes",
        width=480,
        height=270,
        duration=2,
        file_unique_id="anim-1",
        fail=False,
        thumbnail=True,
        thumbnail_data=b"thumb-bytes",
        thumbnail_fail=False,
        mime_type="video/mp4",
    ):
        downloads = []

        async def get_file(read_timeout=None, connect_timeout=None):
            async def download_as_bytearray():
                downloads.append(file_unique_id)
                if fail:
                    raise RuntimeError("download broke")
                return bytearray(data)

            return SimpleNamespace(download_as_bytearray=download_as_bytearray)

        thumb_downloads = []
        thumbnail_object = None
        if thumbnail:

            async def get_thumbnail(read_timeout=None, connect_timeout=None):
                async def download_as_bytearray():
                    thumb_downloads.append("thumb-1")
                    if thumbnail_fail:
                        raise RuntimeError("thumbnail broke")
                    return bytearray(thumbnail_data)

                return SimpleNamespace(download_as_bytearray=download_as_bytearray)

            thumbnail_object = SimpleNamespace(
                file_size=len(thumbnail_data),
                get_file=get_thumbnail,
                width=320,
                height=180,
                file_unique_id="thumb-1",
                downloads=thumb_downloads,
            )

        return SimpleNamespace(
            file_size=file_size,
            get_file=get_file,
            width=width,
            height=height,
            duration=duration,
            file_unique_id=file_unique_id,
            mime_type=mime_type,
            thumbnail=thumbnail_object,
            downloads=downloads,
        )

    return _make


@pytest.fixture
def make_photo():
    def _make(file_size=1024, data=b"image-bytes", width=1280, height=960, file_unique_id="photo-1", fail=False):
        downloads = []

        async def get_file(read_timeout=None, connect_timeout=None):
            async def download_as_bytearray():
                downloads.append(file_unique_id)
                if fail:
                    raise RuntimeError("download broke")
                return bytearray(data)

            return SimpleNamespace(download_as_bytearray=download_as_bytearray)

        return SimpleNamespace(
            file_size=file_size,
            get_file=get_file,
            width=width,
            height=height,
            file_unique_id=file_unique_id,
            downloads=downloads,
        )

    return _make


@pytest.fixture
def make_sticker():
    """A Telegram Sticker object; no download is ever expected."""

    def _make(
        file_unique_id="sticker-1",
        file_id="file-sticker-1",
        emoji="😹",
        set_name="CatPack",
        width=512,
        height=512,
        is_animated=False,
        is_video=False,
        thumbnail_file_id=None,
    ):
        thumbnail = (
            SimpleNamespace(file_id=thumbnail_file_id, width=width, height=height)
            if thumbnail_file_id is not None
            else None
        )
        return SimpleNamespace(
            file_unique_id=file_unique_id,
            file_id=file_id,
            emoji=emoji,
            set_name=set_name,
            width=width,
            height=height,
            is_animated=is_animated,
            is_video=is_video,
            thumbnail=thumbnail,
        )

    return _make


@pytest.fixture
def make_voice():
    """A Telegram Voice note (OGG/Opus) or audio file, with recorded downloads."""

    def _make(
        kind="voice",
        file_size=1024,
        data=b"ogg-bytes",
        duration=4.0,
        file_unique_id="voice-1",
        mime_type=None,
        file_name=None,
        fail=False,
    ):
        downloads = []

        async def get_file(read_timeout=None, connect_timeout=None):
            async def download_as_bytearray():
                downloads.append(file_unique_id)
                if fail:
                    raise RuntimeError("download broke")
                return bytearray(data)

            return SimpleNamespace(download_as_bytearray=download_as_bytearray)

        return SimpleNamespace(
            file_size=file_size,
            get_file=get_file,
            duration=duration,
            file_unique_id=file_unique_id,
            file_id=f"file-{file_unique_id}",
            mime_type=mime_type,
            file_name=file_name,
            downloads=downloads,
        )

    return _make


@pytest.fixture
def make_document():
    """A Telegram Document with a recorded download."""

    def _make(
        file_size=1024,
        data=b"text-bytes",
        file_name="notes.txt",
        mime_type="text/plain",
        file_unique_id="doc-1",
        fail=False,
    ):
        downloads = []
        declared_size = file_size
        payload = data
        fail_download = fail
        file_url = f"https://api.telegram.org/file/bot-test/{file_unique_id}"

        class _Response:
            def __init__(self):
                self.headers = {"content-length": str(len(payload))}

            def raise_for_status(self):
                pass

            async def aiter_raw(self):
                if payload:
                    yield payload

        class _Stream:
            async def __aenter__(self):
                downloads.append(file_unique_id)
                if fail_download:
                    raise RuntimeError("download broke")
                return _Response()

            async def __aexit__(self, *args):
                return False

        class _Client:
            def stream(self, method, url, **kwargs):
                return _Stream()

        class _File:
            file_size = declared_size
            file_path = file_url
            _credentials = None

            def _get_encoded_url(self):
                return file_url

            def get_bot(self):
                return SimpleNamespace(request=SimpleNamespace(_client=_Client(), USER_AGENT="test-agent"))

            async def download_as_bytearray(self):
                downloads.append(file_unique_id)
                if fail_download:
                    raise RuntimeError("download broke")
                return bytearray(payload)

        async def get_file(read_timeout=None, connect_timeout=None):
            return _File()

        return SimpleNamespace(
            file_size=file_size,
            get_file=get_file,
            file_unique_id=file_unique_id,
            file_id=f"file-{file_unique_id}",
            file_name=file_name,
            mime_type=mime_type,
            downloads=downloads,
        )

    return _make


# --- Real context over fake application -----------------------------------


def make_application(settings, model=None, bot_id: int = 42, username: str = "testbot"):
    async def get_me():
        return SimpleNamespace(username=username)

    bot_data = {"settings": settings}
    if model is not None:
        bot_data["llm"] = model
        name = getattr(model, "model", None) or getattr(model, "model_name", None)
        if isinstance(name, str):
            bot_data["model_name"] = name

    # telegram.ext.Application keeps these as defaultdict(dict); a plain dict
    # raises KeyError from CallbackContext.chat_data before the bot sees it.
    return SimpleNamespace(
        bot_data=bot_data,
        chat_data=defaultdict(dict),
        user_data=defaultdict(dict),
        bot=SimpleNamespace(
            id=bot_id,
            get_me=get_me,
            send_message=AsyncMock(return_value=SimpleNamespace(message_id=0)),
            send_message_draft=AsyncMock(return_value=True),
            edit_message_reply_markup=AsyncMock(),
            delete_message=AsyncMock(),
            set_message_reaction=AsyncMock(return_value=True),
            set_my_commands=AsyncMock(return_value=True),
            stop_poll=AsyncMock(
                return_value=SimpleNamespace(
                    id="stopped-poll",
                    question="Which color?",
                    type="regular",
                    options=[],
                    total_voter_count=0,
                    is_closed=True,
                    is_anonymous=False,
                    allows_multiple_answers=False,
                    correct_option_ids=None,
                    correct_option_id=None,
                    explanation=None,
                    description=None,
                    open_period=None,
                    close_date=None,
                )
            ),
        ),
    )


@pytest.fixture
def make_context(fake_model, sample_settings):
    def _make(*contents: str, model=None, settings=None, chat_id=1, user_id=2, **kwargs) -> SectorContext:
        if settings is None:
            settings = sample_settings
        if model is None:
            model = fake_model(*contents, **kwargs)
        application = make_application(settings, model=model)
        return SectorContext(application, chat_id=chat_id, user_id=user_id)

    return _make
