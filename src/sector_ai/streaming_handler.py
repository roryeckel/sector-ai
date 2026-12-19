import asyncio
import contextlib
import itertools
import logging
from collections.abc import AsyncIterator
from time import monotonic

from telegram import Message, MessageEntity
from telegram.error import BadRequest, Forbidden, InvalidToken, NetworkError, RetryAfter, TelegramError

from .chat_metadata import strip_internal_envelope, strip_leaked_tool_calls
from .debounce import commit_durably
from .errors import StoreStopped
from .generation import closing_stream
from .interactions import (
    PENDING_ACTIONS_KEY,
    mark_reply_delivered,
    prepare_markup,
    take_pending_actions,
)
from .logging_utils import user_error_text
from .message_text import message_text
from .retry import MAX_FINAL_RETRY_AFTER, MAX_RETRY_AFTER, retry_after_seconds, retry_on_network_error
from .sector_context import SectorContext
from .storage.hooks import persist
from .telegram_format import render_chunks, render_preview, telegram_entities
from .usage import record_usage, trace_finish_reason, usage_details

logger = logging.getLogger(__name__)

#: Draft IDs only need to be unique within a chat while a draft exists. A
#: process-wide counter is simpler than deriving one from the incoming message,
#: which an edit can reuse.
_DRAFT_IDS = itertools.count(1)


def _is_private_source(source) -> bool:
    """Whether a message came from a private chat, without requiring a Chat type."""
    chat = getattr(source, "chat", None)
    chat_type = getattr(chat, "type", None)
    if chat_type is not None:
        return str(chat_type) == "private"
    chat_id = getattr(source, "chat_id", None)
    return type(chat_id) is int and chat_id > 0


def _is_group_chat(chat_id) -> bool:
    """Groups, supergroups and channels all use negative or @username IDs."""
    return (type(chat_id) is int and chat_id < 0) or isinstance(chat_id, str)


def _preview_interval(settings, *, draft: bool, group: bool) -> float:
    """The effective minimum time between preview updates.

    Telegram shares edit and send limits, so a preview cannot be faster than
    the chat's content budget. Groups get a slower floor because their budget
    is 20 per minute and a stream should not spend all of it on previews.
    """
    if draft:
        floor = settings.streaming_draft_interval_sec
    elif group:
        floor = settings.streaming_group_min_interval_sec
    else:
        floor = settings.streaming_private_min_interval_sec
    return max(settings.streaming_interval_sec, floor)


def _clean_model_text(text: str) -> str:
    """Remove observed-data markers and any copied tool-call projection."""
    return strip_leaked_tool_calls(strip_internal_envelope(text))


class LazyReply:
    """The bot's reply to ``source``, posted only once there is text to show.

    The first write sends a reply; later writes edit it. A turn that never
    produces visible text, such as one that only sends a poll, leaves nothing
    behind in the chat.

    In a private chat it can use Telegram's live drafts instead: previews are
    ephemeral and the final delivery sends a normal message, which replaces
    the draft. If drafts are unavailable, it falls back to editing a sent
    message for the rest of the turn.
    """

    def __init__(
        self,
        context: SectorContext,
        source=None,
        *,
        message=None,
        markup_factory=None,
        allow_buttons: bool = True,
    ):
        self.context = context
        self.source = source
        self.message = message
        #: Whether the default/model-requested keyboard may attach at all.
        self.allow_buttons = allow_buttons
        #: Builds the keyboard after delivery, so its state exists only then.
        self.markup_factory = markup_factory
        self.prepared_markup = None
        #: Every real message this reply posted, first part through last.
        self.part_messages: list = []
        #: A visible answer reached the chat, as opposed to a status notice.
        self.delivered = message is not None and bool(getattr(message, "text", None))
        #: The last streamed response was not fully delivered. Its text must not
        #: be replaced by a fallback such as "empty response".
        self.failed = False
        #: Preview through ``sendMessageDraft`` instead of editing a message.
        self.draft = False
        self.draft_id = next(_DRAFT_IDS)

    @classmethod
    def wrap(cls, context: SectorContext, target) -> "LazyReply":
        """Accept a ``LazyReply`` or an already posted message."""
        return target if isinstance(target, LazyReply) else cls(context, message=target)

    @property
    def chat_id(self):
        return getattr(self.message or self.source, "chat_id", None)

    @property
    def message_thread_id(self):
        """The forum topic to post into; ``None`` outside topics.

        Replies in ordinary supergroups also carry a thread ID, but it names a
        reply chain, not a topic, and must not be sent back (as PTB does).
        """
        for message in (self.message, self.source):
            if message is not None:
                if getattr(message, "is_topic_message", False) is True:
                    thread = getattr(message, "message_thread_id", None)
                    return thread if type(thread) is int else None
        return None

    def can_use_drafts(self) -> bool:
        """Whether this turn should preview through native live drafts."""
        return (
            self.message is None
            and self.source is not None
            and self.context.settings.streaming_drafts
            and hasattr(self.context.bot, "send_message_draft")
            and _is_private_source(self.source)
        )

    def _draft_kwargs(self, text: str, entities: list[MessageEntity] | None) -> dict:
        kwargs = {
            "chat_id": self.chat_id,
            "draft_id": self.draft_id,
            "text": text,
            "entities": entities or None,
        }
        thread_id = self.message_thread_id
        if type(thread_id) is int:
            kwargs["message_thread_id"] = thread_id
        return kwargs

    def _draft_unavailable(self, error: TelegramError) -> bool:
        logger.warning("Draft streaming is unavailable (%s); falling back to message edits", error)
        self.draft = False
        return False

    async def _write_draft(self, text: str, entities: list[MessageEntity] | None) -> bool:
        try:
            await self.context.bot.send_message_draft(**self._draft_kwargs(text, entities))
        except BadRequest as error:
            if "not modified" in str(error).lower():
                return True
            if entities:
                # Let the caller retry the same text without formatting.
                raise
            return self._draft_unavailable(error)
        except (Forbidden, InvalidToken) as error:
            # A local Bot API server older than the draft method answers 404,
            # which PTB reports as InvalidToken. The chat can still be edited.
            return self._draft_unavailable(error)
        return True

    async def _reply(self, text: str, entities: list[MessageEntity] | None = None):
        kwargs = {"entities": entities}
        try:
            return await self.source.reply_text(text, **kwargs)
        except BadRequest as error:
            if "replied not found" not in str(error).lower() and "reply message not found" not in str(error).lower():
                raise
            logger.warning("Reply target was deleted; sending the answer without a reply")
            # PTB's shortcut carries direct-message and business routing fields
            # that a raw bot.send_message would drop.
            kwargs["do_quote"] = False
            return await self.source.reply_text(text, **kwargs)

    def _discard_markup(self) -> None:
        """Drop keyboard state whose message or markup edit never reached Telegram."""
        if self.prepared_markup is not None:
            self.prepared_markup.discard()
            self.prepared_markup = None

    async def attach_markup(self, text: str) -> bool | None:
        """Attach the keyboard to the last delivered part, after streaming ends.

        Returns True when Telegram accepted the keyboard, None when the edit's
        outcome is unknown (a network failure: it may have been applied, so its
        state is kept), and False otherwise, including "no buttons were staged"
        and "buttons are not allowed here".
        """
        if not self.allow_buttons or self.markup_factory is None:
            return False
        prepared = self.markup_factory()
        if prepared is None:
            return False
        self.prepared_markup = prepared
        target = self.part_messages[-1] if self.part_messages else self.message
        if target is None or type(getattr(target, "message_id", None)) is not int:
            self._discard_markup()
            return False
        prepared.record_messages(self.part_messages or [target])
        prepared.record_reply_text(text)
        # Keep the binding even if Telegram accepts the edit but the process
        # never gets its response. No draft is committed here.
        await persist(self.context, buttons_only=True)
        try:
            await self.context.bot.edit_message_reply_markup(
                chat_id=self.chat_id,
                message_id=target.message_id,
                reply_markup=prepared.markup,
            )
        except BadRequest as error:
            # A definite rejection (PTB derives BadRequest from NetworkError).
            logger.warning("Could not attach reply buttons: %s", error)
            self._discard_markup()
            await persist(self.context, buttons_only=True)
            return False
        except NetworkError as error:
            # Telegram may have applied the edit before the connection failed.
            # Keep the state so visible buttons still work; it expires anyway.
            logger.warning("Attaching reply buttons was uncertain: %s", error)
            self.prepared_markup = None
            return None
        except TelegramError as error:
            # Buttons are optional; a failed markup edit must not turn a
            # delivered reply into a failed one.
            logger.warning("Could not attach reply buttons: %s", error)
            self._discard_markup()
            await persist(self.context, buttons_only=True)
            return False
        return True

    async def _write_real(self, text: str, entities: list[MessageEntity] | None, *, delivered: bool = True):
        if self.message is not None:
            result = await self.message.edit_text(text, entities=entities)
            if delivered:
                self.delivered = True
            return result
        sent = await self._reply(text, entities)
        if sent is None:
            return sent
        self.message = sent
        self.part_messages.append(sent)
        if delivered:
            self.delivered = True
        self.context.remember_sent(sent)
        # Tracked so a cursor left behind by a failed edit can be removed.
        self.context.remember_placeholder(sent)
        return sent

    async def write(
        self,
        text: str,
        entities: list[MessageEntity] | None = None,
        *,
        delivered: bool = True,
        preview_cursor: str = "",
    ):
        # Claimed before the request goes out: a newer message can never cancel a
        # turn while its first send is in flight, and a write queued by a turn
        # that was just superseded never goes out.
        await commit_durably(self.context)
        if not text.strip():
            return None
        if self.draft and self.message is None:
            # Telegram animates drafts itself. Keep the appended cursor on the
            # original payload so it is ready if we fall back to message edits.
            if await self._write_draft(text.removesuffix(preview_cursor), entities):
                return True
        return await self._write_real(text, entities, delivered=delivered)

    async def send_real(self, text: str, entities: list[MessageEntity] | None = None, *, delivered: bool = True):
        """Post a normal message; used for the final delivery of a draft stream."""
        await commit_durably(self.context)
        self.draft = False
        return await self._write_real(text, entities, delivered=delivered)

    async def notify(self, text: str) -> bool:
        """Best-effort status or error text; never raises a Telegram error.

        If this reply already shows text, the notice is posted as a new message
        instead of replacing what the user is reading.
        """
        if self.message is None and self.source is None:
            # No chat to post into (a reply built without a source).
            return False
        try:
            if self.source is not None:
                await commit_durably(self.context)
                if self.message is not None:
                    sent = await self._reply(text)
                    self.context.remember_sent(sent)
                else:
                    await self.send_real(text, delivered=False)
            else:
                await self.write(text, delivered=False)
            return True
        except TelegramError as error:
            logger.error("Could not post a notice to the chat: %s", error)
            return False


def _payload_key(text: str, entities: list[MessageEntity] | None) -> tuple:
    """What Telegram would show. A formatting-only change still needs an edit."""
    return (
        text,
        tuple(
            (entity.type, entity.offset, entity.length, entity.url, entity.language, entity.custom_emoji_id)
            for entity in entities or ()
        ),
    )


async def handle_streaming_response(
    context: SectorContext,
    response_message: "LazyReply | Message",
    stream_generator: AsyncIterator,
    log_prefix: str,
    *,
    allow_empty: bool = False,
    defer_markup: bool = False,
    result_log_filter=None,
    allow_markup=None,
) -> str:
    reply = LazyReply.wrap(context, response_message)
    if reply.markup_factory is None and reply.allow_buttons:

        def markup_factory():
            custom = take_pending_actions(context)
            if custom is None or not context.settings.reply_buttons:
                # No automatic row: the model asks for buttons with offer_actions
                # only when a specific follow-up would help this reply.
                return None
            source_user = getattr(reply.source, "from_user", None)
            source_user_id = context.conversation_data.get("interaction_source_user_id")
            if type(source_user_id) is not int:
                source_user_id = getattr(source_user, "id", None)
            prepared = prepare_markup(
                context,
                chat_id=reply.chat_id,
                message_thread_id=reply.message_thread_id,
                actions=custom,
                source_user_id=source_user_id,
                restore_pending=True,
            )
            if prepared is None:
                context.conversation_data[PENDING_ACTIONS_KEY] = custom
            return prepared

        reply.markup_factory = markup_factory
    reply.draft = reply.can_use_drafts()
    response = ""
    buffer = ""
    last_sent = None
    last_update = asyncio.get_running_loop().time()
    preview_paused_until = 0.0
    update_task = None
    saw_chunk = False
    saw_preview = False
    ended_with_falsy = False
    finish_reason = None
    paused = False
    # The last preview did not reach Telegram because of a flood window. It is
    # not a failed stream: the next due tick should try again after the pause.
    preview_skipped = False
    entities_ok = True
    usage_chunk = None
    markdown_enabled = context.settings.markdown
    cursor = context.settings.streaming_cursor or ""
    buffer_lock = asyncio.Lock()
    # The final edit of reply.message succeeded, so no cursor is left in it.
    final_edit_ok = False
    # Texts of the messages the final delivery got onto the screen.
    delivered_parts: list[str] = []
    reply.failed = False
    group_chat = _is_group_chat(reply.chat_id)
    preview_interval = _preview_interval(context.settings, draft=reply.draft, group=group_chat)

    async def edit(text: str, entities: list[MessageEntity] | None, *, final: bool = False) -> bool:
        nonlocal last_sent, last_update, entities_ok, preview_paused_until, preview_skipped
        key = _payload_key(text, entities)
        if not text.strip() or key == last_sent:
            return True
        try:
            delivered = await retry_on_network_error(
                lambda: reply.write(text, entities or None, preview_cursor="" if final else cursor),
                what="Telegram edit",
                delays=(2.0, 5.0),
                retry_after_waits=final,
                max_retry_after=MAX_FINAL_RETRY_AFTER if final else MAX_RETRY_AFTER,
            )
        except RetryAfter as error:
            delay = retry_after_seconds(error)
            preview_paused_until = asyncio.get_running_loop().time() + delay + 0.1
            preview_skipped = True
            logger.warning("Telegram preview hit flood control; pausing updates for %.0fs", delay)
            return False
        except BadRequest as error:
            if "not modified" in str(error).lower():
                last_sent = key
                return True
            if entities:
                # The server refused the formatting, not the text. Deliver the
                # same text plainly and stop attaching entities to this reply.
                entities_ok = False
                logger.warning("Telegram rejected formatted text (%s); falling back to plain", error)
                return await edit(text, None, final=final)
            logger.error("Error updating message: %s", error)
            return False
        except Exception as error:
            logger.error("Error updating message: %s", error)
            return False
        if delivered is None:
            return False
        last_sent = key
        last_update = asyncio.get_running_loop().time()
        return True

    async def update_message() -> bool:
        nonlocal buffer, response
        async with buffer_lock:
            if buffer:
                response += buffer
            buffer = ""
        text, entities = render_preview(_clean_model_text(response), enabled=markdown_enabled, cursor=cursor)
        return await edit(text, telegram_entities(entities) if entities_ok else None)

    async def send_first(text: str, entities) -> bool:
        """Post the first real message when the preview was only a draft."""
        nonlocal entities_ok
        try:
            sent = await retry_on_network_error(
                lambda: reply.send_real(text, entities or None),
                what="Telegram message",
                delays=(2.0, 5.0),
                retry_after_waits=True,
                max_retry_after=MAX_FINAL_RETRY_AFTER,
            )
        except BadRequest as error:
            if not entities:
                logger.error("%s message was rejected: %s", log_prefix, error)
                return False
            entities_ok = False
            logger.warning("Telegram rejected formatted text (%s); falling back to plain", error)
            return await send_first(text, None)
        if sent is None:
            return False
        return True

    async def send_part(text: str, entities):
        """Send one continuation message; formatting is dropped if Telegram rejects it."""
        kwargs = {"chat_id": reply.chat_id, "text": text, "entities": entities}
        thread_id = reply.message_thread_id
        if type(thread_id) is int:
            kwargs["message_thread_id"] = thread_id
        try:
            sent = await retry_on_network_error(
                lambda: context.bot.send_message(**kwargs),
                what="Telegram message",
                delays=(2.0, 5.0),
                retry_after_waits=True,
                max_retry_after=MAX_FINAL_RETRY_AFTER,
            )
        except BadRequest as error:
            if not entities:
                logger.error("%s message part was rejected: %s", log_prefix, error)
                return False
            logger.warning("Telegram rejected formatted text (%s); falling back to plain", error)
            return await send_part(text, None)
        if sent is None:
            return None
        context.remember_sent(sent)
        reply.part_messages.append(sent)
        return sent

    async def deliver_final(attach: bool = True) -> bool:
        """Post or edit the reply with the first message, then send the rest."""
        nonlocal buffer, response, final_edit_ok
        async with buffer_lock:
            if buffer:
                response += buffer
            buffer = ""

        chunks = render_chunks(_clean_model_text(response), enabled=markdown_enabled)
        if not chunks:
            final_edit_ok = True
            return True

        text, entities = chunks[0]
        rendered_entities = telegram_entities(entities) if entities_ok else None
        if reply.draft and reply.message is None:
            if not await send_first(text, rendered_entities):
                return False
        elif not await edit(text, rendered_entities, final=True):
            return False
        # The cursor is gone from the first message; a later part failing does
        # not put it back.
        final_edit_ok = True
        delivered_parts.append(text)
        mark_reply_delivered(context)

        for text, entities in chunks[1:]:
            sent = await send_part(text, telegram_entities(entities) if entities_ok else None)
            if not sent:
                logger.error("%s could not deliver every message part", log_prefix)
                return False
            delivered_parts.append(text)
        if attach and (allow_markup is None or allow_markup()):
            await reply.attach_markup(_clean_model_text(response))
        return True

    settled = False

    def settle() -> None:
        """Track a cursor only on the message whose final edit failed."""
        nonlocal settled
        settled = True
        if reply.message is None:
            return
        if final_edit_ok:
            context.settle_placeholder(reply.message)
        else:
            context.mark_placeholder_unsettled(reply.message)

    async def strip_cursor() -> None:
        """Take the cursor out of the preview with the text received so far."""
        nonlocal final_edit_ok
        if reply.message is None or final_edit_ok:
            return
        chunks = render_chunks(_clean_model_text(response + buffer), enabled=markdown_enabled)
        if not chunks:
            return
        text, entities = chunks[0]
        if await edit(text, telegram_entities(entities) if entities_ok else None, final=True):
            final_edit_ok = True

    stream_started = monotonic()
    first_chunk_ms = first_text_ms = None
    output_chars = 0
    stream_usage = {}
    try:
        async with closing_stream(stream_generator) as chunks:
            async for chunk in chunks:
                if not chunk:
                    ended_with_falsy = True
                    break

                saw_chunk = True
                if first_chunk_ms is None:
                    first_chunk_ms = round((monotonic() - stream_started) * 1000)
                metadata = getattr(chunk, "response_metadata", None) or {}
                finish_reason = (
                    metadata.get("normalized_finish_reason") or metadata.get("finish_reason") or finish_reason
                )
                if details := usage_details(chunk):
                    usage_chunk = chunk
                    stream_usage = details
                text = message_text(chunk)
                if first_text_ms is None and text.strip():
                    first_text_ms = round((monotonic() - stream_started) * 1000)
                output_chars += len(text)
                async with buffer_lock:
                    buffer += text

                current_time = asyncio.get_running_loop().time()
                first_preview = (
                    not saw_preview
                    and context.settings.streaming_chunk_size
                    and len(buffer) >= context.settings.streaming_chunk_size
                )
                due = current_time - last_update >= preview_interval
                if not paused and current_time >= preview_paused_until and (due or first_preview):
                    if update_task and not await update_task:
                        if preview_skipped:
                            # A flood pause is not a failed stream. Drop the stale
                            # task and try again when the window expires.
                            preview_skipped = False
                            update_task = None
                        else:
                            # Keep consuming the model stream so the final flush can
                            # still deliver the whole answer.
                            paused = True
                    if not paused and asyncio.get_running_loop().time() >= preview_paused_until:
                        preview_skipped = False
                        saw_preview = True
                        update_task = asyncio.create_task(update_message())

        logger.debug(
            "%s stream finished: elapsed_ms=%.0f first_chunk_ms=%s first_text_ms=%s "
            "finish_reason=%s visible_chars=%d usage=%s",
            log_prefix,
            (monotonic() - stream_started) * 1000,
            first_chunk_ms,
            first_text_ms,
            trace_finish_reason(finish_reason),
            output_chars,
            stream_usage,
        )
        if update_task:
            await update_task

        delivered = await deliver_final(attach=not defer_markup)
        visible = _clean_model_text(response)
        settle()

        if usage_chunk is not None:
            record_usage(context, log_prefix, usage_chunk)

        if not delivered and visible.strip():
            reply.failed = True
            if delivered_parts:
                # Record what the user actually sees, so the next turn neither
                # repeats it nor claims the parts that never arrived.
                shown = "\n".join(delivered_parts)
                logger.error("%s was only partly delivered; saving the delivered part", log_prefix)
                return shown
            logger.error("%s could not be delivered; not saving it", log_prefix)
            return ""

        if not allow_empty and not visible.strip() and (saw_chunk or not ended_with_falsy):
            if finish_reason == "refusal":
                await reply.notify("The model refused the request.")
            else:
                await reply.notify("The model returned an empty response.")
            logger.warning("%s returned no text", log_prefix)

        logged_visible = result_log_filter(visible) if result_log_filter is not None else visible
        logger.info(f"{log_prefix} Result: {logged_visible}")
        return visible

    except NetworkError as e:
        # A delivery failure must not turn into another model call.
        reply.failed = True
        settle()
        logger.error("%s delivery failed: %s", log_prefix, e)
        return "\n".join(delivered_parts)
    except StoreStopped:
        # Saving the buttons of a delivered reply: no error notice (see error_handler).
        raise
    except Exception as e:
        reply.failed = True
        logger.debug(
            "%s response failed: elapsed_ms=%.0f first_chunk_ms=%s first_text_ms=%s error_type=%s",
            log_prefix,
            (monotonic() - stream_started) * 1000,
            first_chunk_ms,
            first_text_ms,
            type(e).__name__,
        )
        error_message = f"Error processing {log_prefix.lower()}: {user_error_text(e)}"
        logger.error(error_message)
        if update_task and not update_task.done():
            # A stale preview edit must not land after the final text.
            update_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await update_task
        if reply.source is not None and (reply.message is not None or reply.draft):
            if not final_edit_ok:
                # Nothing complete is on screen yet: finish the partial text.
                # A reply that was already delivered must never be sent again.
                await deliver_final(attach=False)
            # Keep what the user was reading; the error follows as its own message.
            await reply.notify(error_message)
        elif await reply.notify(error_message) and reply.message is not None:
            # An already posted message: the notice replaced its preview.
            final_edit_ok = True
        settle()
        # Save what is on screen, so the next turn neither repeats it nor
        # claims the parts that never arrived.
        return "\n".join(delivered_parts)

    finally:
        # A pending task here means the generator failed mid-stream; awaiting it
        # would paint stale text over the error message, so cancel it instead.
        if update_task and not update_task.done():
            update_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await update_task
        if not settled:
            # Cancelled or interrupted before the final delivery (a run
            # timeout lands here). Without this the preview keeps its cursor
            # and is never cleaned up.
            try:
                await asyncio.wait_for(strip_cursor(), timeout=5)
            except asyncio.CancelledError:
                settle()
                raise
            except Exception:
                logger.warning("%s could not remove the cursor from its preview", log_prefix)
            settle()
