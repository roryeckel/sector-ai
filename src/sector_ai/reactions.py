"""Native Telegram reactions, with explicit targets and honest delivery status."""

import asyncio
import logging
import math

from langchain_core.messages import AIMessage
from telegram import ReactionTypeEmoji
from telegram.constants import ReactionEmoji
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter

from .chat_metadata import actor_metadata, message_excerpt, transcript_excerpt
from .debounce import commit_durably
from .retry import retry_after_seconds
from .storage.hooks import persist
from .tools import TELEGRAM, AgentTool

logger = logging.getLogger(__name__)

#: Telegram's fixed set of non-custom reaction emoji. Sorted so the tool schema
#: and the cached tool prefix stay stable across processes.
ALLOWED_REACTIONS = tuple(sorted(item.value for item in ReactionEmoji))
_ALLOWED_REACTION_SET = frozenset(ALLOWED_REACTIONS)

#: How many of its own reactions one chat remembers, oldest dropped first.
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


def _conversations(context) -> list[dict]:
    """The loaded data of every conversation in this chat: the root's, then each topic's."""
    topics = context.chat_data.get("topics")
    conversations = [context.chat_data]
    if isinstance(topics, dict):
        conversations.extend(data for data in topics.values() if isinstance(data, dict))
    return conversations


def _sent_in_chat(context, message_id: int) -> bool:
    """Whether the bot sent this message in any loaded topic: a message ID names one message in the chat."""
    return any(message_id in (data.get("sent_message_ids") or ()) for data in _conversations(context))


def is_own_message(context, update, message_id: int) -> bool:
    """Whether the target is a message the bot sent, so its receipt can say so."""
    if message_id in own_message_ids(context) or _sent_in_chat(context, message_id):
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


def clean_own_reactions(value) -> dict[int, str]:
    """The bot's recorded reactions from stored or in-memory data, with anything malformed dropped.

    Accepts the live mapping or the stored list of pairs. Only positive message
    IDs and Telegram's standard reaction emoji are kept, newest last and at
    most ``MAX_OWN_REACTIONS``: a stored body is never trusted to put other
    text into a receipt, or to grow without bound.
    """
    try:
        pairs = list(value.items()) if isinstance(value, dict) else list(value)
    except TypeError:
        return {}
    records = {}
    for pair in pairs:
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            continue
        message_id, emoji = pair
        if type(message_id) is not int or message_id < 1 or not isinstance(emoji, str):
            continue
        if emoji not in _ALLOWED_REACTION_SET:
            continue
        records.pop(message_id, None)
        records[message_id] = emoji
    for message_id in list(records)[:-MAX_OWN_REACTIONS]:
        del records[message_id]
    return records


def tracks_reaction(context, update, message_id: int) -> bool:
    """Whether the bot's own record can be trusted for a reaction on this message.

    Telegram puts a reaction on any item of an album onto the album's first
    message, so two of its items never hold two reactions, and which message
    holds the one is not something the bot can know. A record is therefore
    kept only for a message known not to be part of an album: the message in
    hand, one in a loaded history, or one the bot sent itself (it sends no
    albums). An album item, and a message the bot cannot place, gets none, so
    its reaction is always "unknown" rather than possibly another item's.
    """
    message = getattr(update, "effective_message", None)
    for candidate in (message, getattr(message, "reply_to_message", None)):
        if candidate is not None and getattr(candidate, "message_id", None) == message_id:
            return not isinstance(getattr(candidate, "media_group_id", None), str)
    for data in _conversations(context):
        for item in data.get("message_history") or ():
            extra = item.additional_kwargs
            album = extra.get("album_message_ids") or ()
            if message_id in album:
                return False
            metadata = extra.get("telegram") or {}
            if metadata.get("kind") == "chat_event":
                # An edit or reaction event names a message without saying
                # whether it is an album item, so it proves nothing here.
                continue
            if metadata.get("message_id") == message_id:
                return not (album or extra.get("album_item"))
    return _sent_in_chat(context, message_id)


def own_reaction(context, message_id: int) -> str | None:
    """The reaction this bot last confirmed on a message, while it is still remembered.

    Telegram never reports a bot's own reactions, so this record is the only
    way to know one. It is absent for reactions set before it was kept, evicted
    from it, or left uncertain: absent means unknown, never "no reaction". It is
    kept per chat, not per topic: a message ID names one message in the chat,
    whichever topic's turn reacts to it. Callers consult it only for a message
    :func:`tracks_reaction` accepts.
    """
    records = context.chat_data.get("own_reactions")
    emoji = records.get(message_id) if isinstance(records, dict) else None
    return emoji if isinstance(emoji, str) and emoji in _ALLOWED_REACTION_SET else None


def _remember_own_reaction(context, message_id: int, emoji: str | None) -> None:
    """Record the bot's reaction on a message, or forget it (None: cleared or unknown)."""
    _mark_reaction_change(context, message_id)
    records = context.chat_data.get("own_reactions")
    if not isinstance(records, dict):
        if emoji is None:
            return
        records = context.chat_data["own_reactions"] = {}
    records.pop(message_id, None)
    if emoji is None:
        return
    records[message_id] = emoji
    while len(records) > MAX_OWN_REACTIONS:
        del records[next(iter(records))]


def _mark_reaction_change(context, message_id: int) -> int:
    """Note that the record for a message was written or forgotten, and return that change's number.

    Topics take turns separately, so two calls can work on one message at
    once. A call that wants to put an earlier record back does so only while
    its own forgetting is still the latest change (:func:`_latest_reaction_change`):
    otherwise another call has since learned something newer. In memory only.
    """
    marks = context.chat_data.setdefault("own_reaction_changes", {})
    number = context.chat_data["own_reaction_change_count"] = context.chat_data.get("own_reaction_change_count", 0) + 1
    key = _reaction_holder(context, message_id)
    marks.pop(key, None)
    marks[key] = number
    while len(marks) > MAX_OWN_REACTIONS:
        del marks[next(iter(marks))]
    return number


def _latest_reaction_change(context, message_id: int) -> int | None:
    return context.chat_data.get("own_reaction_changes", {}).get(_reaction_holder(context, message_id))


def _reaction_holder(context, message_id: int) -> int:
    """One ID for every message known to share a reaction with this one.

    The items of an album share one reaction, so a change through any of them
    is a change for all. No emoji is recorded for them, but two calls on one
    album must still notice each other. Known only while the album's entry is
    in a loaded history; otherwise the message stands for itself.
    """
    for data in _conversations(context):
        for item in data.get("message_history") or ():
            album = [member for member in item.additional_kwargs.get("album_message_ids") or () if type(member) is int]
            if message_id in album:
                return min(album)
    return message_id


def _nothing_to_clear(error: Exception) -> bool:
    """Whether Telegram refused a removal only because no reaction was there."""
    if not isinstance(error, BadRequest):
        return False
    text = str(error).casefold()
    return "not modified" in text or "not_modified" in text or "reaction_empty" in text


def _rejection_reason(error: Exception, action: str) -> str:
    """Why Telegram refused, in words the model can act on.

    Telegram's own short reason is passed on (bounded) when it is not one of
    the known cases, so an unfamiliar refusal is still explained.
    """
    doing = "removing the reaction" if action == "clear" else "the reaction"
    if isinstance(error, RetryAfter):
        return (
            f"Telegram is rate limiting this bot and refused {doing}; "
            f"it asks to wait about {max(math.ceil(retry_after_seconds(error)), 1)} seconds before trying again."
        )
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
    if "chat not found" in text:
        return "Telegram could not find this chat; the bot may no longer have access to it."
    if "message to react not found" in text or "message not found" in text or "message_id_invalid" in text:
        return "Telegram could not find that message; it may have been deleted, or the message_id is wrong."
    if "not enough rights" in text or "admin_required" in text or "write_forbidden" in text:
        return "Telegram says this bot does not have permission to react in this chat."
    detail = " ".join(str(error).split())[:160]
    return f"Telegram rejected {doing}: {detail}" if detail else f"Telegram rejected {doing}."


async def _commit_with_record_forgotten(context, message_id: int, stored: str | None) -> int:
    """Commit the turn for a reaction change, with the old record durably forgotten first.

    Until Telegram answers, what the bot has on the message is unknown, and a
    crash during the call must not leave a saved record naming a reaction that
    was replaced or removed. So any stored record is dropped and saved before
    the call, also one the caller does not trust (an untracked message). A
    turn stopped before its commit never calls Telegram, so the record comes
    back, unless another call changed it meanwhile. Returns the number of this
    call's own change (:func:`_mark_reaction_change`).
    """
    if stored is None:
        # Numbered before the commit, which may wait on a save: a record another
        # call writes meanwhile then shows as a newer change.
        mark = _mark_reaction_change(context, message_id)
        await commit_durably(context)
        return mark
    _remember_own_reaction(context, message_id, None)
    mark = _latest_reaction_change(context, message_id)
    try:
        await persist(context)
        # A visible effect: from here the turn is no longer cancelled (a /clear
        # or a newer message before it stops it here).
        await commit_durably(context)
    except BaseException:
        if _latest_reaction_change(context, message_id) == mark:
            _remember_own_reaction(context, message_id, stored)
        raise
    return mark


async def deliver_reaction(
    context,
    message_id: int,
    emoji: str | None,
    target: dict | None = None,
    *,
    action: str = "set",
    tracked: bool = True,
) -> dict:
    """Set one reaction, or clear the bot's reaction (``action="clear"``).

    Both are idempotent (re-setting the same reaction, or removing one already
    gone, changes nothing), so one retry after a network failure is safe. A
    bot holds at most one reaction per message, so a clear removes whatever it
    has there. ``emoji`` on a clear is only what the receipt names as removed.
    ``tracked`` is :func:`tracks_reaction`'s answer: without it no record is
    read or written for the message.
    """
    target = target or {}
    chat_id = context._chat_id
    if type(chat_id) is not int:
        return {"status": "error", "error": "No Telegram chat is bound to this reaction.", "target": target}
    stored = own_reaction(context, message_id)
    # A record for an untracked message is not trusted, only forgotten.
    previous = stored if tracked else None
    mark = await _commit_with_record_forgotten(context, message_id, stored)
    while _latest_reaction_change(context, message_id) != mark:
        # Another topic's turn changed this message's reaction while the old
        # record was being saved, so what this call read is out of date.
        if action == "clear" and emoji is not None:
            return {
                "status": "error",
                "action": "clear",
                "error": (
                    f"Your reaction on message {message_id} changed while this was being prepared, so it may no "
                    f"longer be {emoji}. Nothing was removed."
                ),
                "target": target,
            }
        # This call still goes ahead, but names no earlier emoji, and whatever
        # was recorded meanwhile is forgotten and saved first, like the record
        # it started with. Nothing is awaited between the last check and the call.
        previous = None
        stored = own_reaction(context, message_id)
        _remember_own_reaction(context, message_id, None)
        mark = _latest_reaction_change(context, message_id)
        if stored is not None:
            await persist(context)
    # From here a timeout may mean Telegram already changed the reaction;
    # before, nothing was sent.
    context.conversation_data["side_effect_started"] = {"call_id": context.conversation_data.get("active_tool_call_id")}
    result = await _change_reaction(
        context, chat_id, message_id, emoji, target, action, previous, tracked, mark, stored
    )
    # The outcome is known now (a cancellation skips this on purpose).
    context.conversation_data.pop("side_effect_started", None)
    return result


async def _change_reaction(
    context,
    chat_id: int,
    message_id: int,
    emoji: str | None,
    target: dict,
    action: str,
    previous: str | None,
    tracked: bool,
    mark: int,
    stored: str | None,
) -> dict:
    """Make the Telegram call for :func:`deliver_reaction` and keep the bot's record true to its outcome.

    Only a confirmed set on a tracked message writes the record. Every other outcome leaves it
    forgotten, also when another topic's turn recorded a reaction on the same
    message while this call was in flight: this call's answer is the later
    one. A definite refusal of the only attempt changed nothing, so it puts
    the stored record back (``stored``, also one not trusted for this call),
    unless another call changed the record since this one forgot it
    (``mark``). The same check runs before any retry: what another call
    learned meanwhile is newer than what this one was asked to do.
    """
    clear = action == "clear"
    reaction = {"message_id": message_id}
    if emoji is not None:
        reaction = {"emoji": emoji, "message_id": message_id}
    payload = [] if clear else [ReactionTypeEmoji(emoji)]
    failed, uncertain = "delivery_failed", "delivery_uncertain"
    again = "retry" if clear else "resend"
    # Set once the first attempt's answer is lost: it may have taken effect,
    # so nothing the retry says afterwards can be a definite failure.
    retried = False

    def unknown(error: str) -> dict:
        _remember_own_reaction(context, message_id, None)
        return _receipt(uncertain, {**reaction, "status": uncertain, "error": error}, target, action=action)

    def unknown_after(reason: str) -> dict:
        return unknown(
            f"The first attempt got no answer and the retry failed ({reason}), so it is not known whether "
            f"your reaction on this message changed; do not automatically {again}."
        )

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
            if _latest_reaction_change(context, message_id) != mark:
                # Another call changed this message's reaction during the
                # wait: repeating this one could undo it.
                return unknown(
                    "The first attempt got no answer, and your reaction on this message was changed by another "
                    f"conversation before a retry, so it is not known what is there now; do not automatically {again}."
                )
            confirmed = await context.bot.set_message_reaction(chat_id=chat_id, message_id=message_id, reaction=payload)
        if confirmed is not True:
            reason = (
                "Telegram did not confirm removing the reaction." if clear else "Telegram did not confirm the reaction."
            )
            if retried:
                return unknown_after(reason)
            if confirmed is not False:
                # Neither a confirmation nor a refusal: the call may have taken effect.
                return unknown(f"{reason} It is not known whether it changed; do not automatically {again}.")
            _remember_own_reaction(context, message_id, None)
            return _receipt(failed, {**reaction, "status": failed, "error": reason}, target, action=action)
        label = _message_label(target, message_id)
        own = target.get("own_message") is True
        logger.info(
            "Reaction %s on message %s (%s)",
            "cleared" if clear else f"{emoji} delivered",
            message_id,
            "own message" if own else (target.get("sender") or {}).get("username") or "unknown sender",
        )
        if clear:
            _remember_own_reaction(context, message_id, None)
            removed = emoji or previous
            if removed and not retried:
                reaction = {"emoji": removed, "message_id": message_id}
                what = f"Your {removed} reaction was removed from {label}."
            elif removed:
                # The lost first attempt may be what removed it; either way it is gone.
                reaction = {"emoji": removed, "message_id": message_id}
                what = f"Your {removed} reaction is no longer on {label}."
            else:
                what = (
                    f"You have no reaction on {label} now. Telegram does not say whether one was there or which, "
                    "so do not say which emoji was removed, or that one was."
                )
            return _receipt(
                "delivered",
                {**reaction, "status": "cleared"},
                target,
                note=f"{what} Do not claim it is still there. You may finish without another message.",
                action=action,
            )
        _remember_own_reaction(context, message_id, emoji if tracked else None)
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
        error = (
            "Removing the reaction was interrupted; do not automatically retry."
            if clear
            else "Reaction delivery was interrupted; do not automatically resend."
        )
        result = unknown(error)
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except (BadRequest, Forbidden, RetryAfter) as error:
        label = _message_label(target, message_id)
        if clear and _nothing_to_clear(error):
            _remember_own_reaction(context, message_id, None)
        if clear and _nothing_to_clear(error) and retried:
            # Telegram confirms the end state, not what led to it: the lost
            # first attempt may have removed a reaction, or none was there.
            return _receipt(
                "delivered",
                {"message_id": message_id, "status": "not_set"},
                target,
                note=(
                    f"You have no reaction on {label} now. The first attempt got no answer, so it is not known "
                    "whether this call removed one: do not say which emoji was removed or that nothing was. "
                    "Do not claim a reaction of yours is still there. You may finish without another message."
                ),
                action=action,
            )
        if clear and _nothing_to_clear(error):
            # Not a failure and not a delivery: the chat looks as it did.
            return _receipt(
                "success",
                {"message_id": message_id, "status": "not_set"},
                target,
                note=(
                    f"You had no reaction on {label}, so nothing changed in the chat. "
                    "Say so if the user asked you to remove one; do not claim you removed a reaction."
                ),
                action=action,
            )
        logger.warning("Telegram reaction failed: %s", error)
        reason = _rejection_reason(error, action)
        if retried:
            return unknown_after(reason)
        # A definite refusal of the only attempt changed nothing.
        if stored is not None and _latest_reaction_change(context, message_id) == mark:
            _remember_own_reaction(context, message_id, stored)
        return _receipt(failed, {**reaction, "status": failed, "error": reason}, target, action=action)
    except NetworkError as error:
        logger.warning("Telegram reaction delivery was uncertain: %s", error)
        return unknown(
            "Removing the reaction is uncertain; do not automatically retry."
            if clear
            else "Reaction delivery is uncertain; do not automatically resend."
        )
    except Exception as error:
        # Not known to be a refusal: the request may have reached Telegram
        # before this was raised, so it is not a definite failure either.
        logger.warning("Telegram reaction failed: %s", error)
        reason = "Could not remove the reaction." if clear else "Could not set the reaction."
        if retried:
            return unknown_after(reason)
        return unknown(f"{reason} It is not known whether it changed; do not automatically {again}.")


def reaction_tool(update, context) -> AgentTool:
    """The reaction-only native tool; speaking remains the normal text path."""

    async def invoke(arguments):
        # Only a missing key takes a default: an explicit null is not "set",
        # and not "any emoji" on a clear.
        action = arguments.get("action", "set")
        if action not in ("set", "clear"):
            return {"status": "error", "error": "Unknown action. Use set to react or clear to remove your reaction."}
        named = "emoji" in arguments
        emoji = canonical_reaction(arguments.get("emoji"))
        if emoji is None and (action == "set" or named):
            error = (
                "Unsupported reaction emoji. Use one of Telegram's standard reaction emoji, "
                "such as 👍, ❤, 🔥, 🎉, or 😂."
            )
            if not named:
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
        tracked = tracks_reaction(context, update, message_id)
        if action == "clear" and emoji is not None:
            # A bot has one reaction per message and Telegram cannot be asked
            # which, so a named emoji is checked against the bot's own record:
            # removing "the 👍" must never silently remove a different one.
            known = own_reaction(context, message_id) if tracked else None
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
        return await deliver_reaction(context, message_id, emoji, target, action=action, tracked=tracked)

    return AgentTool(
        name="react_to_message",
        description=(
            "Set or clear your reaction on the current message, the message this turn replies to, "
            "or a specific past message in this conversation. "
            "action set (the default) sets one standard Telegram reaction and needs emoji; "
            "a new emoji replaces your earlier one. "
            "action clear removes your own reaction, never anyone else's: omit emoji to remove whichever you have, "
            "or pass emoji to remove it only if it is that one. "
            "Reacting to your own message is allowed when you mean to. This tool sends no text; to also say "
            "something, put that text in the same response as this call. "
            "Do not claim a reaction or removal the receipt does not confirm, and do not deny one it confirms."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["set", "clear"],
                    "default": "set",
                },
                "emoji": {
                    "type": "string",
                    "enum": list(SCHEMA_REACTIONS),
                    "description": "One standard Telegram reaction emoji; optional for clear.",
                },
                "target": {
                    "type": "string",
                    "enum": ["current", "reply_to"],
                    "default": "current",
                    "description": (
                        "Which message to react to. current is the message that triggered this turn; "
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
        # A timeout while the old record is being saved sent nothing.
        marks_side_effects=True,
        # Each call changes what the next one finds: a second identical set
        # after a clear must reach Telegram, not replay the first receipt.
        cacheable=False,
    )
