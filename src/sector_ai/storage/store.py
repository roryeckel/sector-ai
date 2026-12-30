"""Async SQL store for one polling bot. Transactions never span a model or Telegram call."""

import asyncio
import logging
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from ..chat_events import flush_deferred_poll_events
from ..errors import StoreStopped
from ..history import history_groups
from ..interactions import (
    INTERACTION_REGISTRY_KEY,
    InteractionAction,
    InteractionRegistry,
    InteractionState,
    record_delete_receipt,
)
from ..settings import MIN_INTERACTION_TTL_SEC
from . import schema
from .codec import (
    decode_chat,
    decode_message,
    decode_topic,
    encode_chat,
    encode_message,
    encode_topic,
    pack,
    remove_artifact_source,
    unpack,
)
from .migrate import check_schema, engine_for

logger = logging.getLogger(__name__)

# A live owner is a random hex string. Only a poller that drained all its
# updates can leave this value for the next owner to consume.
POLLING_STOPPED = "polling-stopped"


class OwnershipLost(RuntimeError):
    """A newer process claimed this bot's database; this one must not write again."""


@dataclass
class TopicSnapshot:
    body: str | None = None
    # JSON-shaped fields, not encoded strings: unchanged image/source strings
    # are shared with history and need not be encoded or written again.
    entries: dict = field(default_factory=dict)
    addresses: set = field(default_factory=set)


def _binding_snapshot(bot_data, scope=None, buttons_only=False):
    """Snapshot before yielding: another topic may clear or evict records during SQL."""
    present = set()
    owned = {}
    for identifier, receipt in bot_data["delete_receipts"].items():
        key = ("deletion", identifier)
        present.add(key)
        if scope is None or scope == (receipt["chat_id"], receipt["thread_id"]):
            owned[key] = pack(receipt)
    if not buttons_only:
        for identifier, value in bot_data["tracked_polls"].items():
            key = ("poll", identifier)
            present.add(key)
            if scope is None or scope == (value["chat_id"], value["thread_id"]):
                owned[key] = pack(value)
    for state in bot_data[INTERACTION_REGISTRY_KEY].delivered_states():
        key = ("button", state.token)
        present.add(key)
        if scope is None or scope == (state.chat_id, state.message_thread_id or 0):
            owned[key] = pack(asdict(state))
    return present, owned


def _claim(dialect, bot_id, owner):
    insert = {"sqlite": sqlite_insert, "postgresql": postgresql_insert}[dialect]
    statement = insert(schema.owners).values(bot_id=bot_id, owner=owner)
    return statement.on_conflict_do_update(index_elements=["bot_id"], set_={"owner": statement.excluded.owner})


def _where(table, keys):
    return sa.and_(*(table.c[key] == value for key, value in keys.items()))


async def _save_body(conn, table, keys, before, after):
    if before == after:
        return
    if before is None:
        await conn.execute(table.insert().values(**keys, body=after))
    else:
        await conn.execute(table.update().where(_where(table, keys)).values(body=after))


def _addresses(history):
    ids = set()
    for message in history:
        extra = message.additional_kwargs
        identifier = extra.get("telegram", {}).get("message_id")
        if type(identifier) is int:
            ids.add(identifier)
        ids.update(extra.get("album_message_ids", ()))
    return ids


class ChatStore:
    def __init__(self, url, bot_id):
        self.engine = engine_for(url)
        self.bot_id = bot_id
        self.owner = uuid4().hex
        # Serializes all database I/O for this bot: simple to reason about,
        # at the cost of one slow commit or cold load delaying every chat.
        self.lock = asyncio.Lock()
        self.chat_admission = defaultdict(asyncio.Lock)
        self.chats = {}
        self.topics = {}
        self.binding_rows = {}
        self.failed = False

    async def start(self, bot_data, *, can_read_all_group_messages=False):
        settings = bot_data["settings"]
        # Absolute timestamps: TTL includes time spent offline.
        registry = InteractionRegistry(
            ttl_sec=settings.interaction_ttl_sec, max_entries=settings.interaction_max, clock=time.time
        )
        polls = {}
        receipts = {}
        buttons = []
        async with self.engine.connect() as conn:
            await conn.run_sync(check_schema)
        async with self.engine.begin() as conn:
            # Claim before reading: an older writer's commit either lands first
            # (and is read below) or fails its fence after this one commits.
            # Writing first also lets SQLite wait for a running writer instead of
            # refusing a read lock's upgrade with SQLITE_BUSY, and the upsert
            # lets two simultaneous first starts both succeed (the later wins).
            drained = await self._claim_owner(conn)
            await self._reset_image_history_starts(
                conn, editing=settings.image_edit_enabled and drained, full_visibility=can_read_all_group_messages
            )
            rows = await conn.execute(
                sa.select(schema.bindings).where(schema.bindings.c.bot_id == self.bot_id).order_by(schema.bindings.c.id)
            )
            for row in rows:
                value = unpack(row.body)
                if row.kind == "poll":
                    polls[row.identifier] = value
                elif row.kind == "deletion":
                    receipts[row.identifier] = value
                elif settings.reply_buttons:
                    value["actions"] = tuple(InteractionAction(**action) for action in value["actions"])
                    buttons.append(InteractionState(**value))
                self.binding_rows[row.kind, row.identifier] = row.body
            # Cross-topic deliveries can be confirmed in a different order
            # from keyboard creation. For rows predating the insertion ordinal,
            # use their creation timestamp (SQL row order breaks legacy ties).
            for state in sorted(buttons, key=lambda state: (state.creation_order, state.created_at)):
                if state.expires_at is None:
                    # Legacy rows did not record which TTL was in effect at creation.
                    state.expires_at = state.created_at + MIN_INTERACTION_TTL_SEC
                registry.add(state)
            bot_data[INTERACTION_REGISTRY_KEY] = registry
            bot_data["tracked_polls"] = polls
            bot_data["delete_receipts"] = receipts
            self.binding_rows = await self._save_bindings(conn, _binding_snapshot(bot_data))

    async def _reset_image_history_starts(self, conn, editing, full_visibility):
        """Invalidate affected ranges before polling, even in topics with no visible updates this run."""
        if editing and full_visibility is True:
            return
        keys = ["group_image_history_start"]
        if not editing:
            keys.append("image_history_start")
        # Read only topic metadata with a marker, never the message history.
        topics = schema.topics
        rows = await conn.execute(
            sa.select(topics).where(
                topics.c.bot_id == self.bot_id,
                sa.or_(*(topics.c.body.contains(f'"{key}":', autoescape=True) for key in keys)),
            )
        )
        for row in rows:
            data = unpack(row.body)
            for key in keys:
                data.pop(key, None)
            scope = dict(bot_id=self.bot_id, chat_id=row.chat_id, topic_id=row.topic_id)
            await _save_body(conn, topics, scope, row.body, pack(data))

    def check(self):
        if self.failed:
            raise StoreStopped("Chat persistence stopped after a database error; restart the bot.")

    def has_saved_update(self, chat, topic, update_id) -> bool:
        """Check the last committed snapshot, even if a handler raised after ingestion."""
        snapshot = self.topics.get((chat, topic))
        if snapshot is None or snapshot.body is None:
            return False
        return ["update", update_id] in unpack(snapshot.body).get("processed_updates", ())

    async def load(self, context, topic, *, admitted=False):
        """Hydrate before binding update metadata or registering a debounced turn.

        ``admitted``: the caller already holds this chat's admission (``hooks.chat_admission``).
        """
        chat = context._chat_id
        key = chat, topic
        # A reaction names only the chat and message. Its root-topic load must
        # not overtake a cold message handler before that handler can register
        # the message's pending route, and a later handler must not load its
        # topic between the reaction's root and routed loads, which share one
        # admission. Only hydration and that route lookup use this per-chat gate.
        if admitted and not self.chat_admission[chat].locked():
            raise RuntimeError("admitted=True requires holding the chat's admission")
        async with nullcontext() if admitted else self.chat_admission[chat]:
            self.check()
            if key in self.topics:
                return
            async with self.lock:
                self.check()
                with self.guard_ingestion_read(context):
                    await self._load(context, chat, topic)

    @contextmanager
    def guard_ingestion_read(self, context):
        """A failed pre-ingestion read may lose a photo that Telegram already considers delivered."""
        try:
            yield
        except StoreStopped:
            raise
        except Exception as error:
            if not context.settings.image_edit_enabled:
                raise
            self.failed = True
            logger.error("Chat database read failed before ingestion (%s). Restart the bot.", type(error).__name__)
            if getattr(context.application, "running", False):
                context.application.stop_running()
            raise StoreStopped("Chat database read failed before ingestion; restart the bot.") from None

    async def _load(self, context, chat, topic):
        key = chat, topic
        scope = dict(bot_id=self.bot_id, chat_id=chat)
        topic_scope = {**scope, "topic_id": topic}
        sources_removed = False
        async with self.engine.connect() as conn:
            if chat not in self.chats:
                body = await conn.scalar(sa.select(schema.chats.c.body).where(_where(schema.chats, scope)))
                if body is not None:
                    context.chat_data.update(decode_chat(body))
                self.chats[chat] = body
            body = await conn.scalar(sa.select(schema.topics.c.body).where(_where(schema.topics, topic_scope)))
            data = context.chat_data if not topic else context.chat_data.setdefault("topics", {}).setdefault(topic, {})
            snapshot = TopicSnapshot(body=body)
            if body is not None:
                restored = decode_topic(body, context.bot_data["tracked_polls"])
                history = []
                rows = await conn.execute(
                    sa.select(schema.messages)
                    .where(_where(schema.messages, topic_scope))
                    .order_by(schema.messages.c.position)
                )
                for row in rows:
                    message = decode_message(unpack(row.body))
                    object.__setattr__(message, "_sector_entry_id", row.entry_id)
                    snapshot.entries[row.entry_id] = (row.position, encode_message(message))
                    if not context.settings.artifact_history_max_chars and remove_artifact_source(message):
                        sources_removed = True
                    history.append(message)
                snapshot.addresses = _addresses(history)
                data.update(restored, message_history=history)
        unfinished = []
        for request, *results in history_groups(data.get("message_history", [])):
            completed = {result.tool_call_id for result in results}
            if any(call["id"] not in completed for call in getattr(request, "tool_calls", ())):
                unfinished.append(request)
        receipts = [
            identifier
            for identifier, receipt in context.bot_data["delete_receipts"].items()
            if (receipt["chat_id"], receipt["thread_id"]) == key
        ]
        if (
            sources_removed
            or receipts
            or unfinished
            or data.get("started_tool_call_ids")
            or data.get("deferred_poll_events")
        ):
            from ..agent import _close_pending
            from ..sector_context import SectorContext

            target = SectorContext(context.application, chat_id=chat)
            target.bind_topic(topic)
            # Only the newest request can own the write-ahead markers.
            with self._guard_write(context):
                for message in reversed(unfinished):
                    _close_pending(target, message)
                data.pop("started_tool_call_ids", None)
                flush_deferred_poll_events(target)
                for identifier in receipts:
                    record_delete_receipt(target, identifier)
                await self._save(
                    target, snapshot, encode_chat(context.chat_data), _binding_snapshot(context.bot_data, key)
                )
        else:
            self.topics[key] = snapshot

    async def route(self, chat, message):
        """Fallback for an evicted route when its history is in a cold topic."""
        keys = dict(bot_id=self.bot_id, chat_id=chat, message_id=message)
        async with self.engine.connect() as conn:
            return await conn.scalar(sa.select(schema.addresses.c.topic_id).where(_where(schema.addresses, keys)))

    async def save(self, context, *, buttons_only=False):
        # Cancellation while committing must not release the conversation lock
        # before this transaction finishes (e.g. superseding a debounced turn).
        self.check()
        scope = context._chat_id, context._message_thread_id
        bindings = _binding_snapshot(context.bot_data, scope, buttons_only)
        chat_body = None if buttons_only else encode_chat(context.chat_data)
        # No await between the snapshots and creating the task: tasks start in
        # creation order and asyncio.Lock wakes waiters first-come, first-served,
        # so a chat body snapshotted earlier can never commit after a later one.
        task = asyncio.create_task(self._write(context, chat_body, bindings))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def _write(self, context, chat_body, bindings):
        async with self.lock:
            self.check()
            key = context._chat_id, context._message_thread_id
            with self._guard_write(context):
                if chat_body is None:
                    async with self.engine.begin() as conn:
                        await self._fence(conn)
                        rows = await self._save_bindings(conn, bindings, buttons_only=True)
                    self.binding_rows = rows
                else:
                    await self._save(context, self.topics[key], chat_body, bindings)

    @contextmanager
    def _guard_write(self, context):
        # Both ordinary writes and recovery may have already mutated live state
        # (including shared poll origins). Only a fresh boot may retry either.
        try:
            yield
        except (Exception, asyncio.CancelledError) as error:
            self.failed = True
            if isinstance(error, OwnershipLost):
                logger.error(
                    "Another process (a newer sector-ai, or sector-ai-erase-chat) claimed this bot's chat database; "
                    "this process is stopping. Run one bot process per token."
                )
            else:
                logger.error(
                    "Chat database write failed (%s). Restore connectivity and restart the bot.", type(error).__name__
                )
            if getattr(context.application, "running", False):
                context.application.stop_running()
            if isinstance(error, asyncio.CancelledError):
                raise
            if isinstance(error, OwnershipLost):
                raise StoreStopped("Chat database write refused: another process now owns it.") from None
            raise StoreStopped("Chat database write failed; restart the bot.") from None

    async def _claim_owner(self, conn) -> bool:
        # Claim a cleanly stopped poller in one write. A live owner, a
        # takeover, or a crash may have acknowledged unprocessed updates.
        owners = schema.owners
        result = await conn.execute(
            owners.update()
            .where(owners.c.bot_id == self.bot_id, owners.c.owner == POLLING_STOPPED)
            .values(owner=self.owner)
        )
        if result.rowcount == 1:
            return True
        await conn.execute(_claim(conn.dialect.name, self.bot_id, self.owner))
        return False

    async def mark_polling_stopped(self):
        """Release our claim only after PTB has drained the update queue and handlers."""
        async with self.lock:
            if self.failed:
                return
            owners = schema.owners
            async with self.engine.begin() as conn:
                await conn.execute(
                    owners.update()
                    .where(owners.c.bot_id == self.bot_id, owners.c.owner == self.owner)
                    .values(owner=POLLING_STOPPED)
                )

    async def _fence(self, conn):
        """Lock this bot's owner row for the transaction and confirm it still names this process."""
        owners = schema.owners
        result = await conn.execute(
            owners.update()
            .where(sa.and_(owners.c.bot_id == self.bot_id, owners.c.owner == self.owner))
            .values(owner=self.owner)
        )
        if result.rowcount != 1:
            raise OwnershipLost

    async def _save(self, context, previous, chat_body, bindings):
        chat, topic = context._chat_id, context._message_thread_id
        scope = dict(bot_id=self.bot_id, chat_id=chat)
        topic_scope = {**scope, "topic_id": topic}
        data = context.conversation_data
        history = data.get("message_history", ())
        current = TopicSnapshot(body=encode_topic(data), addresses=_addresses(history))
        inserts, updates, moves = [], [], []
        for position, message in enumerate(history):
            entry = getattr(message, "_sector_entry_id", None)
            if entry is None:
                entry = uuid4().hex
                object.__setattr__(message, "_sector_entry_id", entry)
            record = encode_message(message)
            current.entries[entry] = (position, record)
            old = previous.entries.get(entry)
            if old is None:
                inserts.append(dict(**topic_scope, entry_id=entry, position=position, body=pack(record)))
            elif old[1] != record:
                updates.append(dict(entry=entry, position=position, body=pack(record)))
            elif old[0] != position:
                moves.append(dict(entry=entry, position=position))

        async with self.engine.begin() as conn:
            await self._fence(conn)
            await _save_body(conn, schema.chats, scope, self.chats[chat], chat_body)
            await _save_body(conn, schema.topics, topic_scope, previous.body, current.body)
            entry_where = _where(schema.messages, {**topic_scope, "entry_id": sa.bindparam("entry")})
            removed = previous.entries.keys() - current.entries.keys()
            if removed:
                await conn.execute(schema.messages.delete().where(entry_where), [{"entry": entry} for entry in removed])
            if inserts:
                await conn.execute(schema.messages.insert(), inserts)
            for batch in (updates, moves):
                if batch:
                    await conn.execute(schema.messages.update().where(entry_where), batch)
            removed_ids = previous.addresses - current.addresses
            if removed_ids:
                where = _where(schema.addresses, {**topic_scope, "message_id": sa.bindparam("identifier")})
                await conn.execute(
                    schema.addresses.delete().where(where), [{"identifier": ident} for ident in removed_ids]
                )
            added = current.addresses - previous.addresses
            if added:
                await conn.execute(
                    schema.addresses.insert(), [{**topic_scope, "message_id": identifier} for identifier in added]
                )
            rows = await self._save_bindings(conn, bindings, scope=(chat, topic))
        self.binding_rows = rows
        self.chats[chat] = chat_body
        self.topics[chat, topic] = current

    async def _save_bindings(self, conn, snapshot, *, buttons_only=False, scope=None):
        """Write the owning topic's changes and actual bot-wide evictions/expiries."""
        present, owned = snapshot
        rows = self.binding_rows.copy()
        for key in rows.keys() - present:
            if buttons_only and key[0] != "button":
                continue
            if key[0] == "deletion" and scope is not None:
                # Remove a confirmation only in the transaction that saves its topic's history.
                receipt = unpack(rows[key])
                if (receipt["chat_id"], receipt["thread_id"]) != scope:
                    continue
            selector = dict(bot_id=self.bot_id, kind=key[0], identifier=key[1])
            await conn.execute(schema.bindings.delete().where(_where(schema.bindings, selector)))
            del rows[key]
        for key, body in owned.items():
            selector = dict(bot_id=self.bot_id, kind=key[0], identifier=key[1])
            await _save_body(conn, schema.bindings, selector, rows.get(key), body)
            rows[key] = body
        return rows
