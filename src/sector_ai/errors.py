"""Errors this bot raises on purpose to explain a refusal to the user."""


class UserFacingError(ValueError):
    """A refusal written for the chat participant, safe to show as is.

    Anything else that fails a turn is logged and shown as a reference, so a
    backend URL, hostname or file path in a library's error stays out of chat.
    """


class StoreStopped(RuntimeError):
    """Chat persistence stopped (another process took over, or a write failed).

    Nothing more is said in Telegram for the update that hit it: the process is
    stopping, and another one may already own the chat. Handlers that turn
    other failures into a reply or a tool result re-raise this one.
    """
