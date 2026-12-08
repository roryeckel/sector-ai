"""Portable SQL tables. Payloads are versioned JSON text (including literal NUL escapes)."""

import sqlalchemy as sa

metadata = sa.MetaData()


def _scope(topic=False):
    names = ("bot_id", "chat_id", "topic_id") if topic else ("bot_id", "chat_id")
    return [sa.Column(name, sa.BigInteger, primary_key=True) for name in names]


chats = sa.Table("sector_chats", metadata, *_scope(), sa.Column("body", sa.Text, nullable=False))
topics = sa.Table("sector_topics", metadata, *_scope(True), sa.Column("body", sa.Text, nullable=False))
messages = sa.Table(
    "sector_messages",
    metadata,
    *_scope(True),
    sa.Column("entry_id", sa.String(32), primary_key=True),
    sa.Column("position", sa.Integer, nullable=False),
    sa.Column("body", sa.Text, nullable=False),
)
# Includes album members. Only retained entries are indexed; the separate
# bounded recent route map also knows about sent/observed messages outside history.
addresses = sa.Table(
    "sector_message_topics",
    metadata,
    *_scope(),
    sa.Column("message_id", sa.BigInteger, primary_key=True),
    sa.Column("topic_id", sa.BigInteger, nullable=False),
)
bindings = sa.Table(
    "sector_bindings",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("bot_id", sa.BigInteger, nullable=False),
    sa.Column("kind", sa.String(10), nullable=False),
    sa.Column("identifier", sa.String(255), nullable=False),
    sa.Column("body", sa.Text, nullable=False),
    sa.UniqueConstraint("bot_id", "kind", "identifier"),
)
