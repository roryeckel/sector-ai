"""Installed migration command; shares the bot's URL, without requiring a Telegram token."""

import argparse
import asyncio
import logging
import os

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from dotenv import dotenv_values
from sqlalchemy import event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine


class SchemaMismatch(RuntimeError):
    pass


BEGIN_IMMEDIATE = "sector_begin_immediate"


def config():
    cfg = Config()
    cfg.set_main_option("script_location", "sector_ai.storage:migrations")
    return cfg


def engine_for(value):
    url = make_url(value)
    if url.drivername in {"sqlite", "postgresql"}:
        url = url.set(drivername={"sqlite": "sqlite+aiosqlite", "postgresql": "postgresql+asyncpg"}[url.drivername])
    if url.drivername not in {"sqlite+aiosqlite", "postgresql+asyncpg"}:
        raise ValueError("Use a SQLite or PostgreSQL URL in SECTOR_AI_DATABASE_URL.")
    if url.drivername == "postgresql+asyncpg" and "sslmode" in url.query:
        # PostgreSQL providers supply libpq-style URLs; asyncpg names this
        # keyword "ssl" when SQLAlchemy passes connection options separately.
        mode = url.query["sslmode"]
        url = url.difference_update_query(["sslmode"]).update_query_dict({"ssl": mode})
    # Even with hidden bind parameters, SQLAlchemy DEBUG logs fetched rows
    # and aiosqlite DEBUG logs the worker calls including their arguments.
    loggers = ["sqlalchemy.engine.Engine.sector_chat"]
    if url.get_backend_name() == "sqlite":
        loggers.append("aiosqlite")
    for name in loggers:
        logger = logging.getLogger(name)
        logger.setLevel(max(logger.level, logging.WARNING))
    engine = create_async_engine(url, logging_name="sector_chat", hide_parameters=True, pool_pre_ping=True)
    if url.get_backend_name() == "sqlite":
        # sqlite3's legacy mode autocommits DDL and does not begin on SELECT.
        # Let SQLAlchemy own BEGIN so a partially applied migration rolls back.
        @event.listens_for(engine.sync_engine, "connect")
        def disable_legacy_begin(connection, _):
            connection.isolation_level = None

        @event.listens_for(engine.sync_engine, "begin")
        def begin(connection):
            # A transaction that reads before it writes (a migration) takes the
            # write lock up front, so a concurrent one waits instead of failing.
            immediate = connection.get_execution_options().get(BEGIN_IMMEDIATE)
            connection.exec_driver_sql("BEGIN IMMEDIATE" if immediate else "BEGIN")

    return engine


def check_schema(connection):
    heads = MigrationContext.configure(connection).get_current_heads()
    if set(heads) != set(ScriptDirectory.from_config(config()).get_heads()):
        raise SchemaMismatch("Chat database schema mismatch. Run sector-ai-migrate with the configured database URL.")


async def upgrade(url):
    engine = engine_for(url)
    try:
        async with engine.connect() as conn:
            # Two deployments sharing a database may migrate at once: on SQLite
            # the second waits for the first, then finds the schema at head.
            await conn.execution_options(**{BEGIN_IMMEDIATE: True})
            async with conn.begin():

                def migrate(connection):
                    cfg = config()
                    cfg.attributes["connection"] = connection
                    command.upgrade(cfg, "head")

                await conn.run_sync(migrate)
    finally:
        await engine.dispose()


def _database_url(values):
    # Like the bot's settings, accept the variable name in any case; the last
    # spelling wins, as it does when pydantic lowercases the keys.
    matches = [value for key, value in values.items() if key.upper() == "SECTOR_AI_DATABASE_URL"]
    return matches[-1] if matches else None


def configured_url(*, required=True):
    url = _database_url(os.environ)
    if url is None:
        url = _database_url(dotenv_values(".env"))
    if not url and required:
        raise SystemExit("Set SECTOR_AI_DATABASE_URL before running sector-ai-migrate.")
    return url or None


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="sector-ai-migrate", description="Upgrade the chat database to the schema this version expects."
    )
    parser.add_argument(
        "--if-configured",
        action="store_true",
        help="exit successfully when SECTOR_AI_DATABASE_URL is empty (memory-only), e.g. as a container start step",
    )
    args = parser.parse_args(argv)
    url = configured_url(required=not args.if_configured)
    if url is None:
        print("SECTOR_AI_DATABASE_URL is empty; chat history stays in memory. Nothing to migrate.")
        return
    try:
        asyncio.run(upgrade(url))
    except Exception as error:
        raise SystemExit(
            f"Chat database migration failed ({type(error).__name__}); check the URL and database."
        ) from None
