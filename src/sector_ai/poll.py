from telegram import Update

from .coding import artifact_command
from .history import scoped_control
from .sector_context import SectorContext
from .storage.hooks import persist


async def poll_cmd(update: Update, context: SectorContext) -> None:
    await artifact_command(update, context, "poll")


async def quiz_cmd(update: Update, context: SectorContext) -> None:
    await artifact_command(update, context, "quiz")


@scoped_control
async def stop_poll_cmd(update: Update, context: SectorContext) -> None:
    """Close the newest open poll here, or the one named by message ID."""
    from .capabilities import stop_tracked_poll

    # Dedupe first: a redelivered update must not act twice, whatever the
    # arguments say.
    if not context.accept_update(update):
        return
    parts = (update.effective_message.text or "").split(maxsplit=1)
    message_id = None
    if len(parts) > 1:
        argument = parts[1].strip()
        try:
            message_id = int(argument)
        except ValueError:
            message_id = None
        # A malformed argument must not silently close the newest poll.
        if message_id is None or message_id < 1:
            await update.effective_message.reply_text("Usage: /stoppoll [message_id]")
            return
    await persist(context)
    result = await stop_tracked_poll(context, message_id)
    await persist(context)
    if result.get("status") == "delivered":
        question = result.get("question") or "the poll"
        total = result.get("total_voter_count") or 0
        suffix = " recorded." if result.get("snapshot_recorded") else "."
        await update.effective_message.reply_text(f"Closed {question} — {total} vote(s){suffix}")
    else:
        await update.effective_message.reply_text(result.get("error") or "The poll could not be closed.")
