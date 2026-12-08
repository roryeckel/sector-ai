"""Retained Telegram conversation state."""

import sqlalchemy as sa
from alembic import op

revision = "0001_chat"
down_revision = None
branch_labels = None
depends_on = None


def scope(*names):
    return [sa.Column(key, sa.BigInteger, primary_key=True) for key in ("bot_id", "chat_id", *names)]


def body():
    return sa.Column("body", sa.Text, nullable=False)


def upgrade():
    op.create_table("sector_chats", *scope(), body())
    op.create_table("sector_topics", *scope("topic_id"), body())
    op.create_table(
        "sector_messages",
        *scope("topic_id"),
        sa.Column("entry_id", sa.String(32), primary_key=True),
        sa.Column("position", sa.Integer, nullable=False),
        body(),
    )
    op.create_table(
        "sector_message_topics",
        *scope("message_id"),
        sa.Column("topic_id", sa.BigInteger, nullable=False),
    )
    op.create_table(
        "sector_bindings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("bot_id", sa.BigInteger, nullable=False),
        sa.Column("kind", sa.String(10), nullable=False),
        sa.Column("identifier", sa.String(255), nullable=False),
        body(),
        sa.UniqueConstraint("bot_id", "kind", "identifier"),
    )


def downgrade():
    for name in ("sector_bindings", "sector_message_topics", "sector_messages", "sector_topics", "sector_chats"):
        op.drop_table(name)
