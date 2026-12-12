import asyncio

from alembic import context

from sector_ai.storage.migrate import configured_url, engine_for
from sector_ai.storage.schema import metadata


def migrate(connection):
    context.configure(
        connection=connection, target_metadata=metadata, render_as_batch=connection.dialect.name == "sqlite"
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_cli():
    engine = engine_for(configured_url())
    try:
        async with engine.begin() as conn:
            await conn.run_sync(migrate)
    finally:
        await engine.dispose()


connection = context.config.attributes.get("connection")
if connection is None:
    asyncio.run(run_cli())
else:
    migrate(connection)
