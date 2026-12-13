"""Native Telegram reactions, with explicit targets and honest delivery status."""

import asyncio
import logging

from langchain_core.messages import AIMessage
from telegram import ReactionTypeEmoji
from telegram.constants import ReactionEmoji
from telegram.error import BadRequest, Forbidden, NetworkError

from .chat_metadata import actor_metadata, message_excerpt, transcript_excerpt
from .debounce import commit_durably
from .tools import TELEGRAM, AgentTool

logger = logging.getLogger(__name__)

#: Telegram's fixed set of non-custom reaction emoji. Sorted so the tool schema
#: and the cached tool prefix stay stable across processes.
ALLOWED_REACTIONS = tuple(sorted(item.value for item in ReactionEmoji))

#: How many of its own reactions one conversation remembers, oldest dropped first.
MAX_OWN_REACTIONS = 512


def _reaction_aliases() -> dict[str, str]:
    """Accept the variation-selector forms clients and models commonly emit."""
    aliases = {}
    for emoji in ALLOWED_REACTIONS:
        aliases[emoji] = emoji
        aliases.setdefault(emoji.replace("\ufe0f", ""), emoji)
        aliases.setdefault(emoji + "\ufe0f", emoji)
    return aliases


_CANONICAL_REACTIONS = _reaction_aliases()


def _schema_reactions() -> tuple[str, ...]:
    """The canonical emoji plus the variation-selector spellings models really use.

    Arguments are validated against the schema before the tool runs, so an
    alias missing here could never reach :func:`canonical_reaction`. Only the
    spellings that occur are added (U+FE0F on a single text-presentation symbol
    such as ❤, and its absence inside a ZWJ sequence such as ❤️‍🔥), not one
    variant for every emoji, to keep the cached tool prefix small.
    """
    variants = set(ALLOWED_REACTIONS)
    for emoji in ALLOWED_REACTIONS:
        if "️" in emoji:
            variants.add(emoji.replace("️", ""))
        elif len(emoji) == 1 and ord(emoji) < 0x1F000:
            variants.add(emoji + "️")
    return tuple(sorted(variants))


#: Every spelling the tool schema accepts; each maps to one canonical emoji.
SCHEMA_REACTIONS = _schema_reactions()


def canonical_reaction(value) -> str | None:
    """Return Telegram's canonical emoji string, or None when it is unsupported."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    return _CANONICAL_REACTIONS.get(candidate) or _CANONICAL_REACTIONS.get(candidate.replace("\ufe0f", ""))


def own_message_ids(context) -> set[int]:
    """Message IDs the bot itself sent: every recorded send, plus bot messages in history."""
    identifiers = {item for item in context.conversation_data.get("sent_message_ids", []) if type(item) is int}
    for item in context.chat_message_history:
        if not isinstance(item, AIMessage):
            continue
        metadata = item.additional_kwargs.get("telegram") or {}
        if not (metadata.get("sender") or {}).get("is_bot"):
            continue
        identifier = metadata.get("message_id")
        if type(identifier) is int:
            identifiers.add(identifier)
    return identifiers


def target_details(context, update, message_id: int) -> dict:
    """Who wrote the message and what it says, so a receipt is self-describing."""
    message = getattr(update, "effective_message", None)
    candidates = (message, getattr(message, "reply_to_message", None))
    for candidate in candidates:
        if candidate is None or getattr(candidate, "message_id", None) != message_id:
            continue
        sender = actor_metadata(getattr(candidate, "from_user", None))
        if not sender:
            sender = actor_metadata(getattr(candidate, "sender_chat", None))
        return _target(sender, message_excerpt(candidate, 200))
    for item in reversed(context.chat_message_history):
        metadata = item.additional_kwargs.get("telegram") or {}
        if metadata.get("message_id") != message_id:
            continue
        return _target(metadata.get("sender") or {}, transcript_excerpt(item, 200))
    return {}


def _target(sender, excerpt) -> dict:
    result = {}
    if sender:
        result["sender"] = sender
    if excerpt:
        result["excerpt"] = excerpt
    return result


def is_own_message(context, update, message_id: int) -> bool:
    """Whether the target is a message the bot sent, so its receipt can say so."""
    if message_id in own_message_ids(context):
        return True
    # By ID, never by is_bot: another bot's message is not this bot's own.
    sender = target_details(context, update, message_id).get("sender") or {}
    return sender.get("id") is not None and sender.get("id") == getattr(context.bot, "id", None)


def resolve_target(context, update, arguments) -> int:
    """Map the tool's target selector to a message ID in this conversation."""
    message = getattr(update, "effective_message", None)
    explicit = arguments.get("message_id")
    target = arguments.get("target") or "current"
    if explicit is not None and arguments.get("target") is not None:
        raise ValueError("Provide either message_id or target, not both.")
    if explicit is not None:
        if type(explicit) is not int or explicit < 1:
            raise ValueError("message_id must be a positive integer.")
        return explicit
    if target == "current":
        identifier = getattr(message, "message_id", None)
        if type(identifier) is not int:
            raise ValueError("The current message has no Telegram message ID.")
        return identifier
    if target == "reply_to":
        reply = getattr(message, "reply_to_message", None)
        identifier = getattr(reply, "message_id", None)
        if type(identifier) is not int:
            raise ValueError("The current message is not a reply, so there is no reply target to react to.")
        return identifier
    raise ValueError("Unknown reaction target. Use current, reply_to, or a specific message_id.")


def _receipt(status: str, reaction: dict, target: dict, *, note: str | None = None, action: str = "set") -> dict:
    result = {"status": status, "reaction": reaction, "target": target or {}}
    if action != "set":
        # A set receipt keeps its earlier shape; only a clear names its action.
        result["action"] = action
    if note:
        result["note"] = note
    return result


def _target_label(target: dict) -> str:
    sender = target.get("sender") or {}
    return sender.get("username") or sender.get("display_name") or "that user"


def _message_label(target: dict, message_id: int) -> str:
    """The target as a receipt note names it: whose message, and what it says."""
    if target.get("own_message") is True:
        label = f"your own message {message_id}"
    elif target.get("sender"):
        label = f"{_target_label(target)}'s message {message_id}"
    else:
        label = f"message {message_id}"
    excerpt = target.get("excerpt")
    return label + (f' ("{excerpt[:120]}")' if excerpt else "")


def own_reaction(context, message_id: int) -> str | None:
    """The reaction this bot last confirmed on a message, while it is still remembered.

    Telegram never reports a bot's own reactions, so this record is the only
    way to know one. It is absent for reactions set before it was kept, evicted
    from it, or left uncertain: absent means unknown, never "no reaction".
    """
    records = context.conversation_data.get("own_reactions")
    emoji = records.get(message_id) if isinstance(records, dict) else None
    return emoji if isinstance(emoji, str) else None


def _remember_own_reaction(context, message_id: int, emoji: str | None) -> None:
    """Record the bot's reaction on a message, or forget it (None: cleared or unknown)."""
    records = context.conversation_data.get("own_reactions")
    if not isinstance(records, dict):
        if emoji is None:
            return
        records = context.conversation_data["own_reactions"] = {}
    records.pop(message_id, None)
    if emoji is None:
        return
    records[message_id] = emoji
    while len(records) > MAX_OWN_REACTIONS:
        del records[next(iter(records))]


def _nothing_to_clear(error: BadRequest) -> bool:
    """Whether Telegram refused a removal only because no reaction was there."""
    text = str(error).casefold()
    return "not modified" in text or "not_modified" in text or "reaction_empty" in text


def _rejection_reason(error: Exception, action: str) -> str:
    """Why Telegram refused, in words the model can act on.

    Telegram's own short reason is passed on (bounded) when it is not one of
    the known cases, so an unfamiliar refusal is still explained.
    """
    doing = "removing the reaction" if action == "clear" else "the reaction"
    if isinstance(error, Forbidden):
        return (
            f"Telegram does not let this bot act in this chat, so {doing} was refused; "
            "the bot may have been removed or blocked."
        )
    text = str(error).casefold()
    if "reactions are disabled" in text:
        return "Telegram says reactions are disabled."
    if "reaction_invalid" in text:
        return "Telegram says this reaction is not allowed in this chat; the chat may restrict which emoji can be used."
    if "not found" in text or "message_id_invalid" in text:
        return "Telegram could not find that message; it may have been deleted, or the message_id is wrong."
    if "not enough rights" in text or "admin_required" in text or "write_forbidden" in text:
        return "Telegram says this bot does not have permission to react in this chat."
    detail = " ".join(str(error).split())[:160]
    return f"Telegram rejected {doing}: {detail}" if detail else f"Telegram rejected {doing}."


async def deliver_reaction(
    context, message_id: int, emoji: str | None, target: dict | None = None, *, action: str = "set"
) -> dict:
    """Set one reaction, or clear the bot's reaction (``action="clear"``).

    Both are idempotent (re-setting the same reaction, or removing one already
    gone, changes nothing), so one retry after a network failure is safe. A
    bot holds at most one reaction per message, so a clear removes whatever it
    has there. ``emoji`` on a clear is only what the receipt names as removed.
    """
    target = target or {}
    clear = action == "clear"
    reaction = {"message_id": message_id}
    if emoji is not None:
        reaction = {"emoji": emoji, "message_id": message_id}
    chat_id = context._chat_id
    if type(chat_id) is not int:
        return {"status": "error", "error": "No Telegram chat is bound to this reaction.", "target": target}
    previous = own_reaction(context, message_id)
    # A visible effect: from here the turn is no longer cancelled (a /clear or a
    # newer message before it stops it here).
    await commit_durably(context)
    # Until Telegram answers, what the bot has on this message is unknown. A
    # definite refusal below restores the record; an uncertain outcome leaves it
    # forgotten rather than wrong.
    _remember_own_reaction(context, message_id, None)
    payload = [] if clear else [ReactionTypeEmoji(emoji)]
    failed = "delivery_failed"
    retried = False
    try:
        try:
            confirmed = await context.bot.set_message_reaction(chat_id=chat_id, message_id=message_id, reaction=payload)
        except BadRequest:
            # A definite rejection is not a transport failure and must not be retried.
            raise
        except NetworkError:
            # Unlike a message send, a repeated reaction cannot duplicate anything.
            retried = True
            await asyncio.sleep(0.5)
            confirmed = await context.bot.set_message_reaction(chat_id=chat_id, message_id=message_id, reaction=payload)
        if confirmed is False:
            error = (
                "Telegram did not confirm removing the reaction." if clear else "Telegram did not confirm the reaction."
            )
            return _receipt(failed, {**reaction, "status": failed, "error": error}, target, action=action)
        label = _message_label(target, message_id)
        own = target.get("own_message") is True
        logger.info(
            "Reaction %s on message %s (%s)",
            "cleared" if clear else f"{emoji} delivered",
            message_id,
            "own message" if own else (target.get("sender") or {}).get("username") or "unknown sender",
        )
        if clear:
            removed = emoji or previous
            if removed:
                reaction = {"emoji": removed, "message_id": message_id}
                what = f"Your {removed} reaction was removed from {label}."
            else:
                what = (
                    f"Any reaction of yours was removed from {label}. Telegram does not say whether one was there, "
                    "so do not name an emoji you cannot see in an earlier receipt."
                )
            return _receipt(
                "delivered",
                {**reaction, "status": "cleared"},
                target,
                note=f"{what} Do not claim it is still there. You may finish without another message.",
                action=action,
            )
        _remember_own_reaction(context, message_id, emoji)
        replaced = ""
        if previous and previous != emoji:
            reaction = {**reaction, "replaced": previous}
            replaced = f" It replaced your earlier {previous} reaction there."
        return _receipt(
            "delivered",
            {**reaction, "status": "delivered"},
            target,
            note=(
                f"Reaction set on {label}.{replaced} Do not deny it or claim a different target. "
                "You may finish without another message."
            ),
        )
    except asyncio.CancelledError:
        uncertain = "delivery_uncertain"
        error = (
            "Removing the reaction was interrupted; do not automatically retry."
            if clear
            else "Reaction delivery was interrupted; do not automatically resend."
        )
        result = _receipt(uncertain, {**reaction, "status": uncertain, "error": error}, target, action=action)
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except BadRequest as error:
        if clear and _nothing_to_clear(error):
            if retried and previous:
                # The first attempt reached Telegram after all: its answer was
                # lost, and the retry found the reaction already gone.
                return _receipt(
                    "delivered",
                    {"emoji": previous, "message_id": message_id, "status": "cleared"},
                    target,
                    note=(
                        f"Your {previous} reaction was removed from {_message_label(target, message_id)}. "
                        "Do not claim it is still there. You may finish without another message."
                    ),
                    action=action,
                )
            # Not a failure and not a delivery: the chat looks as it did.
            return _receipt(
                "success",
                {"message_id": message_id, "status": "not_set"},
                target,
                note=(
                    f"You had no reaction on {_message_label(target, message_id)}, so nothing changed in the chat. "
                    "Say so if the user asked you to remove one; do not claim you removed a reaction."
                ),
                action=action,
            )
        logger.warning("Telegram reaction failed: %s", error)
        if not retried:
            # After a lost first attempt, this refusal says nothing about it.
            _remember_own_reaction(context, message_id, previous)
        reason = _rejection_reason(error, action)
        return _receipt(failed, {**reaction, "status": failed, "error": reason}, target, action=action)
    except NetworkError as error:
        logger.warning("Telegram reaction delivery was uncertain: %s", error)
        uncertain = "delivery_uncertain"
        reason = (
            "Removing the reaction is uncertain; do not automatically retry."
            if clear
            else "Reaction delivery is uncertain; do not automatically resend."
        )
        return _receipt(uncertain, {**reaction, "status": uncertain, "error": reason}, target, action=action)
    except Forbidden as error:
        logger.warning("Telegram reaction failed: %s", error)
        if not retried:
            # After a lost first attempt, this refusal says nothing about it.
            _remember_own_reaction(context, message_id, previous)
        reason = _rejection_reason(error, action)
        return _receipt(failed, {**reaction, "status": failed, "error": reason}, target, action=action)
    except Exception as error:
        # Not known to be a refusal, so the record stays forgotten.
        logger.warning("Telegram reaction failed: %s", error)
        reason = "Could not remove the reaction." if clear else "Could not set the reaction."
        return _receipt(failed, {**reaction, "status": failed, "error": reason}, target, action=action)


def reaction_tool(update, context) -> AgentTool:
    """The reaction-only native tool; speaking remains the normal text path."""

    async def invoke(arguments):
        action = arguments.get("action") or "set"
        if action not in ("set", "clear"):
            return {"status": "error", "error": "Unknown action. Use set to react or clear to remove your reaction."}
        given = arguments.get("emoji")
        emoji = canonical_reaction(given)
        if emoji is None and (action == "set" or given is not None):
            error = (
                "Unsupported reaction emoji. Use one of Telegram's standard reaction emoji, "
                "such as 👍, ❤, 🔥, 🎉, or 😂."
            )
            if given is None:
                error = "emoji is required to set a reaction. To remove your reaction instead, use action clear."
            elif action == "clear":
                error += " Or omit emoji to remove whichever reaction you have on the message."
            return {"status": "error", "error": error}
        try:
            message_id = resolve_target(context, update, arguments)
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        target = target_details(context, update, message_id)
        if is_own_message(context, update, message_id):
            # Allowed when meant, but never ambiguous: the receipt says so.
            target["own_message"] = True
        if action == "clear" and emoji is not None:
            # A bot has one reaction per message and Telegram cannot be asked
            # which, so a named emoji is checked against the bot's own record:
            # removing "the 👍" must never silently remove a different one.
            known = own_reaction(context, message_id)
            if known != emoji:
                found = (
                    f"Your recorded reaction on message {message_id} is {known}, not {emoji}."
                    if known
                    else f"There is no record of a {emoji} reaction of yours on message {message_id}."
                )
                return {
                    "status": "error",
                    "action": "clear",
                    "error": (
                        f"{found} Nothing was removed. To remove whichever reaction you have on that message, "
                        "call again with action clear and no emoji."
                    ),
                    "target": target,
                }
        return await deliver_reaction(context, message_id, emoji, target, action=action)

    return AgentTool(
        name="react_to_message",
        description=(
            "Set or clear your reaction on the current message, the message this turn replies to, "
            "or a specific past message in this conversation. "
            "action set (the default) sets one standard Telegram reaction and needs emoji. Bots can set one "
            "reaction per message, so setting another emoji replaces your earlier one; there is no need to clear first. "
            "action clear removes your own reaction from the message; it cannot remove anyone else's. Omit emoji to "
            "remove whichever reaction you have there, or pass emoji to remove it only if that is the one you set. "
            "Clearing when you have no reaction there changes nothing and the receipt says so. "
            "Reacting to your own message is allowed when you mean to; check the target first so it is deliberate. "
            "This tool only changes the reaction; if you also want to say "
            "something, include that text in the same response as this tool call. "
            "The receipt names the target's sender and excerpt, and says when the target was your own message. "
            "Do not claim a reaction the receipt does not set, do not deny one it confirms, and do not claim a "
            "removal the receipt does not confirm."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["set", "clear"],
                    "default": "set",
                    "description": (
                        "set adds or replaces your reaction (emoji required). "
                        "clear removes your reaction from the message."
                    ),
                },
                "emoji": {
                    "type": "string",
                    "enum": list(SCHEMA_REACTIONS),
                    "description": (
                        "One standard Telegram reaction emoji. Required for set. With clear it is optional: "
                        "when given, your reaction is removed only if it is this emoji."
                    ),
                },
                "target": {
                    "type": "string",
                    "enum": ["current", "reply_to"],
                    "default": "current",
                    "description": (
                        "Which message to react to or clear. current is the message that triggered this turn; "
                        "reply_to is the message this turn replies to, which may be your own."
                    ),
                },
                "message_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "A specific past message ID in this conversation. Do not combine with target.",
                },
            },
            "additionalProperties": False,
        },
        invoke=invoke,
        timeout=context.settings.tool_timeout,
        effects=TELEGRAM,
    )
