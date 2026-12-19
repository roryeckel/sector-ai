"""Portable SQL tables. Payloads are versioned, ASCII-only JSON text (see codec.pack)."""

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
# The process allowed to write for a bot. Starting a store claims the row; every
# write transaction locks and checks it first, so an older process that is still
# running stops instead of overwriting the newer process's state.
owners = sa.Table(
    "sector_owners",
    metadata,
    sa.Column("bot_id", sa.BigInteger, primary_key=True),
    sa.Column("owner", sa.String(32), nullable=False),
)
# User and group skills live outside the chat/topic payloads: /clear must not
# remove them, forum topics in one group share them, and edits are atomic.
skills = sa.Table(
    "sector_skills",
    metadata,
    sa.Column("bot_id", sa.BigInteger, primary_key=True),
    sa.Column("scope_kind", sa.String(8), primary_key=True),
    sa.Column("scope_id", sa.BigInteger, primary_key=True),
    sa.Column("name", sa.String(64), primary_key=True),
    # A new random value on every create: a stale draft from a deleted skill
    # cannot match a later recreation that happens to start at revision 1.
    sa.Column("incarnation", sa.String(32), nullable=False),
    sa.Column("description", sa.String(500), nullable=False),
    sa.Column("body", sa.Text, nullable=False),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("created_by", sa.BigInteger, nullable=False),
    sa.Column("updated_by", sa.BigInteger, nullable=False),
    sa.Column("created_at", sa.String(32), nullable=False),
    sa.Column("updated_at", sa.String(32), nullable=False),
)

# Pending approval drafts live apart from active skills; only an authorized
# confirmation moves a draft into sector_skills.
skill_drafts = sa.Table(
    "sector_skill_drafts",
    metadata,
    sa.Column("bot_id", sa.BigInteger, primary_key=True),
    sa.Column("token", sa.String(32), primary_key=True),
    sa.Column("chat_id", sa.BigInteger, nullable=False),
    sa.Column("message_thread_id", sa.BigInteger, nullable=False),
    sa.Column("generation", sa.Integer, nullable=False),
    sa.Column("scope_kind", sa.String(8), nullable=False),
    sa.Column("scope_id", sa.BigInteger, nullable=False),
    sa.Column("action", sa.String(8), nullable=False),
    sa.Column("name", sa.String(64), nullable=False),
    sa.Column("description", sa.String(500), nullable=False),
    sa.Column("body", sa.Text, nullable=True),
    sa.Column("base_revision", sa.Integer, nullable=True),
    sa.Column("base_incarnation", sa.String(32), nullable=True),
    sa.Column("proposer_user_id", sa.BigInteger, nullable=True),
    sa.Column("message_id", sa.BigInteger, nullable=True),
    sa.Column("source", sa.String(16), nullable=False),
    sa.Column("created_at", sa.String(40), nullable=False),
    sa.Column("expires_at", sa.Float, nullable=False),
)
