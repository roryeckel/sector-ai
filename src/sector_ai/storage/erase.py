"""Erase everything the database holds about one Telegram chat: ``sector-ai-erase-chat CHAT_ID``."""

import argparse
import asyncio
from uuid import uuid4

import sqlalchemy as sa

from . import schema
from .codec import unpack
from .migrate import SchemaMismatch, check_schema, configured_url, engine_for


async def erase_chat(url, chat_id, bot_id=None):
    """Delete the chat's rows for every bot (or one) and fence those bots' running processes.

    Binding bodies are decoded in Python: they can hold escaped NULs and lone
    surrogates that PostgreSQL's JSON operators reject.
    """
    engine = engine_for(url)
    try:
        async with engine.connect() as conn:
            await conn.run_sync(check_schema)
        async with engine.begin() as conn:
            # First, as a write: wait for any running bot's write in flight, then
            # make it stop at its next one, since its memory still holds the chat.
            # A restarted bot reloads from the database without it.
            owners = schema.owners
            if conn.dialect.name == "postgresql":
                # Under READ COMMITTED the fence below misses an owner row a
                # bot's first claim commits after it starts, while the DELETEs
                # would still remove what that unfenced bot writes next. This
                # mode conflicts with every INSERT and UPDATE of the table:
                # claims and writes in flight commit first, and new ones wait
                # for this transaction. SQLite already admits one writer at a time.
                await conn.exec_driver_sql(f"LOCK TABLE {owners.name} IN SHARE ROW EXCLUSIVE MODE")
            fence = owners.update().values(owner=uuid4().hex)
            if bot_id is not None:
                fence = fence.where(owners.c.bot_id == bot_id)
            await conn.execute(fence)
            counts = {}
            for table in (schema.messages, schema.addresses, schema.topics, schema.chats):
                where = table.c.chat_id == chat_id
                if bot_id is not None:
                    where = sa.and_(where, table.c.bot_id == bot_id)
                counts[table.name] = (await conn.execute(table.delete().where(where))).rowcount
            # A private chat's ID is its user's ID and a group's is negative, so
            # scope_id selects either that person's personal skills or that group's.
            skill_where = sa.and_(
                schema.skills.c.scope_id == chat_id,
                schema.skills.c.scope_kind.in_(("user", "group")),
            )
            if bot_id is not None:
                skill_where = sa.and_(skill_where, schema.skills.c.bot_id == bot_id)
            counts[schema.skills.name] = (await conn.execute(schema.skills.delete().where(skill_where))).rowcount
            draft_where = sa.or_(
                schema.skill_drafts.c.chat_id == chat_id,
                sa.and_(
                    schema.skill_drafts.c.scope_id == chat_id,
                    schema.skill_drafts.c.scope_kind.in_(("user", "group")),
                ),
            )
            if bot_id is not None:
                draft_where = sa.and_(draft_where, schema.skill_drafts.c.bot_id == bot_id)
            counts[schema.skill_drafts.name] = (
                await conn.execute(schema.skill_drafts.delete().where(draft_where))
            ).rowcount
            bindings = schema.bindings
            query = sa.select(bindings.c.id, bindings.c.body)
            if bot_id is not None:
                query = query.where(bindings.c.bot_id == bot_id)
            matched = [row.id for row in await conn.execute(query) if unpack(row.body).get("chat_id") == chat_id]
            if matched:
                await conn.execute(bindings.delete().where(bindings.c.id.in_(matched)))
            counts[bindings.name] = len(matched)
        return counts
    finally:
        await engine.dispose()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="sector-ai-erase-chat",
        description="Erase everything stored about one Telegram chat. Running bots on the database stop at their "
        "next write and reload without the chat when restarted.",
    )
    parser.add_argument("chat_id", type=int, help="Telegram chat ID, e.g. -1001234567890")
    parser.add_argument("--bot-id", type=int, help="only this bot's records (the bot token's part before ':')")
    args = parser.parse_args(argv)
    url = configured_url()
    try:
        counts = asyncio.run(erase_chat(url, args.chat_id, args.bot_id))
    except SchemaMismatch as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        raise SystemExit(f"Erasing the chat failed ({type(error).__name__}); check the URL and database.") from None
    summary = ", ".join(f"{count} {table}" for table, count in counts.items())
    print(f"Erased chat {args.chat_id}: {summary} rows. Restart any bot that was using this database.")
