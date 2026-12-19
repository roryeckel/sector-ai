"""SQL persistence for user and group skills.

Skills are deliberately separate from the chat/topic payloads. A skill outlives
``/clear``, is shared by every forum topic in its group, and is changed by its
own compare-and-set transaction rather than by rewriting a conversation snapshot.
"""

from dataclasses import dataclass
from uuid import uuid4

import sqlalchemy as sa

from ..chat_metadata import utc_now
from . import schema

SCOPE_USER = "user"
SCOPE_GROUP = "group"
SCOPES = frozenset({SCOPE_USER, SCOPE_GROUP})


class SkillStoreError(RuntimeError):
    pass


class SkillExists(SkillStoreError):
    pass


class SkillLimitReached(SkillStoreError):
    pass


class SkillNotFound(SkillStoreError):
    pass


class SkillConflict(SkillStoreError):
    pass


@dataclass(frozen=True)
class SkillDraftRecord:
    token: str
    chat_id: int
    message_thread_id: int
    generation: int
    scope_kind: str
    scope_id: int
    action: str
    name: str
    description: str
    body: str | None
    base_revision: int | None
    base_incarnation: str | None
    proposer_user_id: int | None
    message_id: int | None
    source: str
    created_at: str
    expires_at: float


@dataclass(frozen=True)
class SkillRecord:
    scope_kind: str
    scope_id: int
    name: str
    incarnation: str
    description: str
    body: str
    revision: int
    created_by: int
    updated_by: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class DraftConfirmation:
    """Outcome of atomically claiming and applying a pending skill draft."""

    draft: SkillDraftRecord | None
    record: SkillRecord | None = None
    #: None when applied; "expired", "baseline", "exists", "limit", "conflict" or "invalid".
    error: str | None = None


def _scope(scope_kind, scope_id):
    return (schema.skills.c.scope_kind == scope_kind) & (schema.skills.c.scope_id == scope_id)


def _record(row) -> SkillRecord:
    return SkillRecord(
        scope_kind=row.scope_kind,
        scope_id=row.scope_id,
        name=row.name,
        incarnation=row.incarnation,
        description=row.description,
        body=row.body,
        revision=row.revision,
        created_by=row.created_by,
        updated_by=row.updated_by,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _draft_record(row) -> SkillDraftRecord:
    return SkillDraftRecord(
        token=row.token,
        chat_id=row.chat_id,
        message_thread_id=row.message_thread_id,
        generation=row.generation,
        scope_kind=row.scope_kind,
        scope_id=row.scope_id,
        action=row.action,
        name=row.name,
        description=row.description,
        body=row.body,
        base_revision=row.base_revision,
        base_incarnation=row.base_incarnation,
        proposer_user_id=row.proposer_user_id,
        message_id=row.message_id,
        source=row.source,
        created_at=row.created_at,
        expires_at=row.expires_at,
    )


class SkillStore:
    """Skill reads and writes over the bot's owned chat-store connection.

    Reads see committed rows immediately (no process-local cache). Writes take
    the same lock and ownership fence as conversation saves, so a process that
    lost the database to a newer bot cannot mutate skills.
    """

    def __init__(self, chat_store):
        self.store = chat_store
        self.bot_id = chat_store.bot_id

    def _table(self):
        return schema.skills

    async def list(self, scope_kind: str, scope_id: int) -> list[SkillRecord]:
        if scope_kind not in SCOPES:
            raise ValueError("Unknown skill scope")
        store = self.store
        store.check()
        async with store.lock:
            store.check()
            table = self._table()
            async with store.engine.connect() as conn:
                rows = await conn.execute(
                    sa.select(table)
                    .where(table.c.bot_id == self.bot_id, _scope(scope_kind, scope_id))
                    .order_by(table.c.name)
                )
                return [_record(row) for row in rows]

    async def get(self, scope_kind: str, scope_id: int, name: str) -> SkillRecord | None:
        if scope_kind not in SCOPES:
            raise ValueError("Unknown skill scope")
        store = self.store
        store.check()
        async with store.lock:
            store.check()
            table = self._table()
            async with store.engine.connect() as conn:
                row = (
                    (
                        await conn.execute(
                            sa.select(table).where(
                                table.c.bot_id == self.bot_id,
                                _scope(scope_kind, scope_id),
                                table.c.name == name,
                            )
                        )
                    )
                    .mappings()
                    .first()
                )
                return _record(row) if row is not None else None

    async def _write(self, context, operation):
        store = self.store
        store.check()
        async with store.lock:
            store.check()
            result = None
            failure = None
            with store._guard_write(context):
                try:
                    async with store.engine.begin() as conn:
                        await store._fence(conn)
                        result = await operation(conn)
                except SkillStoreError as error:
                    # An expected not-found/exists/conflict/limit is a business
                    # outcome, not a database failure; let the caller report it
                    # without stopping the store.
                    failure = error
            if failure is not None:
                raise failure
            return result

    async def _create_record(
        self,
        conn,
        scope_kind: str,
        scope_id: int,
        name: str,
        description: str,
        body: str,
        *,
        actor_id: int,
        max_count: int,
        now: str,
        incarnation: str,
    ) -> SkillRecord:
        table = self._table()
        scope = (table.c.bot_id == self.bot_id, _scope(scope_kind, scope_id))
        count = await conn.scalar(sa.select(sa.func.count()).select_from(table).where(*scope))
        if count >= max_count:
            raise SkillLimitReached
        existing = await conn.scalar(sa.select(table.c.name).where(*scope, table.c.name == name))
        if existing is not None:
            raise SkillExists
        values = {
            "bot_id": self.bot_id,
            "scope_kind": scope_kind,
            "scope_id": scope_id,
            "name": name,
            "incarnation": incarnation,
            "description": description,
            "body": body,
            "revision": 1,
            "created_by": actor_id,
            "updated_by": actor_id,
            "created_at": now,
            "updated_at": now,
        }
        await conn.execute(table.insert().values(**values))
        return SkillRecord(
            scope_kind=scope_kind,
            scope_id=scope_id,
            name=name,
            incarnation=incarnation,
            description=description,
            body=body,
            revision=1,
            created_by=actor_id,
            updated_by=actor_id,
            created_at=now,
            updated_at=now,
        )

    async def create(
        self,
        context,
        scope_kind: str,
        scope_id: int,
        name: str,
        description: str,
        body: str,
        *,
        actor_id: int,
        max_count: int,
    ) -> SkillRecord:
        if scope_kind not in SCOPES:
            raise ValueError("Unknown skill scope")
        now = utc_now()
        incarnation = uuid4().hex

        async def operation(conn):
            return await self._create_record(
                conn,
                scope_kind,
                scope_id,
                name,
                description,
                body,
                actor_id=actor_id,
                max_count=max_count,
                now=now,
                incarnation=incarnation,
            )

        return await self._write(context, operation)

    async def _update_record(
        self,
        conn,
        scope_kind: str,
        scope_id: int,
        name: str,
        description: str,
        body: str,
        *,
        actor_id: int,
        expected_revision: int | None,
        expected_incarnation: str | None,
        now: str,
    ) -> SkillRecord:
        table = self._table()
        selector = (
            table.c.bot_id == self.bot_id,
            _scope(scope_kind, scope_id),
            table.c.name == name,
        )
        row = (await conn.execute(sa.select(table).where(*selector))).mappings().first()
        if row is None:
            raise SkillNotFound
        if (expected_revision is not None and row.revision != expected_revision) or (
            expected_incarnation is not None and row.incarnation != expected_incarnation
        ):
            raise SkillConflict
        revision = row.revision + 1
        result = await conn.execute(
            table.update()
            .where(*selector, table.c.incarnation == row.incarnation, table.c.revision == row.revision)
            .values(
                description=description,
                body=body,
                revision=revision,
                updated_by=actor_id,
                updated_at=now,
            )
        )
        if result.rowcount != 1:
            raise SkillConflict
        return SkillRecord(
            scope_kind=scope_kind,
            scope_id=scope_id,
            name=name,
            incarnation=row.incarnation,
            description=description,
            body=body,
            revision=revision,
            created_by=row.created_by,
            updated_by=actor_id,
            created_at=row.created_at,
            updated_at=now,
        )

    async def update(
        self,
        context,
        scope_kind: str,
        scope_id: int,
        name: str,
        description: str,
        body: str,
        *,
        actor_id: int,
        expected_revision: int | None = None,
        expected_incarnation: str | None = None,
    ) -> SkillRecord:
        if scope_kind not in SCOPES:
            raise ValueError("Unknown skill scope")
        now = utc_now()

        async def operation(conn):
            return await self._update_record(
                conn,
                scope_kind,
                scope_id,
                name,
                description,
                body,
                actor_id=actor_id,
                expected_revision=expected_revision,
                expected_incarnation=expected_incarnation,
                now=now,
            )

        return await self._write(context, operation)

    async def _delete_record(
        self,
        conn,
        scope_kind: str,
        scope_id: int,
        name: str,
        *,
        expected_revision: int | None,
        expected_incarnation: str | None,
    ) -> SkillRecord:
        table = self._table()
        selector = (
            table.c.bot_id == self.bot_id,
            _scope(scope_kind, scope_id),
            table.c.name == name,
        )
        row = (await conn.execute(sa.select(table).where(*selector))).mappings().first()
        if row is None:
            raise SkillNotFound
        if (expected_revision is not None and row.revision != expected_revision) or (
            expected_incarnation is not None and row.incarnation != expected_incarnation
        ):
            raise SkillConflict
        result = await conn.execute(
            table.delete().where(*selector, table.c.incarnation == row.incarnation, table.c.revision == row.revision)
        )
        if result.rowcount != 1:
            raise SkillConflict
        return _record(row)

    async def delete(
        self,
        context,
        scope_kind: str,
        scope_id: int,
        name: str,
        *,
        expected_revision: int | None = None,
        expected_incarnation: str | None = None,
    ) -> SkillRecord:
        if scope_kind not in SCOPES:
            raise ValueError("Unknown skill scope")

        async def operation(conn):
            return await self._delete_record(
                conn,
                scope_kind,
                scope_id,
                name,
                expected_revision=expected_revision,
                expected_incarnation=expected_incarnation,
            )

        return await self._write(context, operation)

    def _drafts(self):
        return schema.skill_drafts

    async def save_draft(self, context, draft: SkillDraftRecord, *, max_entries: int, now: float) -> None:
        async def operation(conn):
            table = self._drafts()
            await conn.execute(table.delete().where(table.c.bot_id == self.bot_id, table.c.expires_at <= now))
            rows = await conn.execute(
                sa.select(table.c.token, table.c.chat_id, table.c.message_thread_id)
                .where(table.c.bot_id == self.bot_id)
                .order_by(table.c.created_at, table.c.token)
            )
            records = list(rows)
            limit = max(1, int(max_entries))
            excess = len(records) - limit + 1
            if excess > 0:
                # Prefer evicting the same conversation's oldest drafts so one
                # chat cannot invalidate another chat's pending approvals; only
                # fall back to other conversations if the global cap still
                # needs room.
                same_topic = [
                    row.token
                    for row in records
                    if row.chat_id == draft.chat_id and row.message_thread_id == draft.message_thread_id
                ]
                same_chat = [row.token for row in records if row.chat_id == draft.chat_id]
                evicted: list[str] = []
                for candidates in (same_topic, same_chat, [row.token for row in records]):
                    for token in candidates:
                        if len(evicted) >= excess:
                            break
                        if token not in evicted:
                            evicted.append(token)
                    if len(evicted) >= excess:
                        break
                if evicted:
                    await conn.execute(table.delete().where(table.c.bot_id == self.bot_id, table.c.token.in_(evicted)))
            await conn.execute(
                table.insert().values(
                    bot_id=self.bot_id,
                    token=draft.token,
                    chat_id=draft.chat_id,
                    message_thread_id=draft.message_thread_id,
                    generation=draft.generation,
                    scope_kind=draft.scope_kind,
                    scope_id=draft.scope_id,
                    action=draft.action,
                    name=draft.name,
                    description=draft.description,
                    body=draft.body,
                    base_revision=draft.base_revision,
                    base_incarnation=draft.base_incarnation,
                    proposer_user_id=draft.proposer_user_id,
                    message_id=draft.message_id,
                    source=draft.source,
                    created_at=draft.created_at,
                    expires_at=draft.expires_at,
                )
            )

        await self._write(context, operation)

    async def get_draft(self, token: str) -> SkillDraftRecord | None:
        store = self.store
        store.check()
        async with store.lock:
            store.check()
            table = self._drafts()
            async with store.engine.connect() as conn:
                row = (
                    (await conn.execute(sa.select(table).where(table.c.bot_id == self.bot_id, table.c.token == token)))
                    .mappings()
                    .first()
                )
            if row is None:
                return None
            return _draft_record(row)

    async def claim_draft(self, context, token: str, *, now: float) -> SkillDraftRecord | None:
        async def operation(conn):
            table = self._drafts()
            row = (
                (await conn.execute(sa.select(table).where(table.c.bot_id == self.bot_id, table.c.token == token)))
                .mappings()
                .first()
            )
            if row is None:
                return None
            result = await conn.execute(table.delete().where(table.c.bot_id == self.bot_id, table.c.token == token))
            if result.rowcount != 1:
                return None
            if row.expires_at <= now:
                return None
            return _draft_record(row)

        return await self._write(context, operation)

    async def confirm_draft(
        self,
        context,
        token: str,
        *,
        now: float,
        actor_id: int,
        max_count: int,
    ) -> DraftConfirmation:
        """Claim a draft and apply its active-skill change in one transaction.

        A business refusal (expired, missing baseline, exists, limit, conflict)
        still deletes the spent draft, while an unexpected database failure
        rolls the whole transaction back so the draft survives.
        """

        async def operation(conn):
            table = self._drafts()
            row = (
                (await conn.execute(sa.select(table).where(table.c.bot_id == self.bot_id, table.c.token == token)))
                .mappings()
                .first()
            )
            if row is None:
                return DraftConfirmation(draft=None)
            draft = _draft_record(row)
            result = await conn.execute(table.delete().where(table.c.bot_id == self.bot_id, table.c.token == token))
            if result.rowcount != 1:
                return DraftConfirmation(draft=None)
            if row.expires_at <= now:
                return DraftConfirmation(draft=draft, error="expired")
            if draft.scope_kind not in SCOPES or draft.action not in {"create", "update", "delete"}:
                return DraftConfirmation(draft=draft, error="invalid")
            if draft.action in {"update", "delete"} and (draft.base_revision is None or draft.base_incarnation is None):
                return DraftConfirmation(draft=draft, error="baseline")
            try:
                if draft.action == "create":
                    record = await self._create_record(
                        conn,
                        draft.scope_kind,
                        draft.scope_id,
                        draft.name,
                        draft.description,
                        draft.body or "",
                        actor_id=actor_id,
                        max_count=max_count,
                        now=utc_now(),
                        incarnation=uuid4().hex,
                    )
                elif draft.action == "update":
                    record = await self._update_record(
                        conn,
                        draft.scope_kind,
                        draft.scope_id,
                        draft.name,
                        draft.description,
                        draft.body or "",
                        actor_id=actor_id,
                        expected_revision=draft.base_revision,
                        expected_incarnation=draft.base_incarnation,
                        now=utc_now(),
                    )
                else:
                    record = await self._delete_record(
                        conn,
                        draft.scope_kind,
                        draft.scope_id,
                        draft.name,
                        expected_revision=draft.base_revision,
                        expected_incarnation=draft.base_incarnation,
                    )
            except SkillExists:
                return DraftConfirmation(draft=draft, error="exists")
            except SkillLimitReached:
                return DraftConfirmation(draft=draft, error="limit")
            except (SkillConflict, SkillNotFound):
                return DraftConfirmation(draft=draft, error="conflict")
            return DraftConfirmation(draft=draft, record=record)

        return await self._write(context, operation)

    async def delete_draft(self, context, token: str) -> None:
        async def operation(conn):
            table = self._drafts()
            await conn.execute(table.delete().where(table.c.bot_id == self.bot_id, table.c.token == token))

        await self._write(context, operation)

    async def clear_topic_drafts(self, context, chat_id: int, topic_id: int) -> int:
        async def operation(conn):
            table = self._drafts()
            result = await conn.execute(
                table.delete().where(
                    table.c.bot_id == self.bot_id,
                    table.c.chat_id == chat_id,
                    table.c.message_thread_id == (topic_id or 0),
                )
            )
            return result.rowcount

        return await self._write(context, operation)
