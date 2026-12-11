"""Durability boundaries shared by updates with and without a LangGraph turn."""

from contextlib import asynccontextmanager, nullcontext


async def load_topic(context, topic, *, admitted=False):
    store = context.bot_data.get("chat_store")
    if store is not None:
        await store.load(context, topic, admitted=admitted)


@asynccontextmanager
async def chat_admission(context):
    """Keep several loads in one place in the chat's arrival order (pass ``admitted=True`` to them)."""
    store = context.bot_data.get("chat_store")
    async with nullcontext() if store is None else store.chat_admission[context._chat_id]:
        yield


async def bind_update(context, update):
    topic = context.update_topic(update)
    await load_topic(context, topic)
    context.bind_topic(topic)


async def persist(context, *, buttons_only=False):
    store = context.bot_data.get("chat_store")
    if store is not None:
        await store.save(context, buttons_only=buttons_only)


@asynccontextmanager
async def changing(context, *, incoming=None, command=False):
    # ``incoming``: a control's, content command's or chat event's own update.
    # ``command``: a settings or report control's, which no reset forgets.
    with context.pending_message_routes([incoming], command=command) if incoming is not None else nullcontext():
        async with context.conversation_lock:
            store = context.bot_data.get("chat_store")
            if store is not None:
                store.check()
            yield
            await persist(context)
