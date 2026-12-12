"""Durability boundaries shared by updates with and without a LangGraph turn."""

from contextlib import asynccontextmanager, nullcontext


async def load_topic(context, topic):
    store = context.bot_data.get("chat_store")
    if store is not None:
        await store.load(context, topic)


async def bind_update(context, update):
    topic = context.update_topic(update)
    await load_topic(context, topic)
    context.bind_topic(topic)


async def persist(context, *, buttons_only=False):
    store = context.bot_data.get("chat_store")
    if store is not None:
        await store.save(context, buttons_only=buttons_only)


@asynccontextmanager
async def changing(context, *, incoming=None):
    with context.pending_message_routes([incoming]) if incoming is not None else nullcontext():
        async with context.conversation_lock:
            store = context.bot_data.get("chat_store")
            if store is not None:
                store.check()
            yield
            await persist(context)
