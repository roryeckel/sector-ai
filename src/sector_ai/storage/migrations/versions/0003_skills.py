"""User and group agent skills and pending approval drafts, stored outside conversation payloads."""

import sqlalchemy as sa
from alembic import op

revision = "0003_skills"
down_revision = "0002_owner"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "sector_skills",
        sa.Column("bot_id", sa.BigInteger, primary_key=True),
        sa.Column("scope_kind", sa.String(8), primary_key=True),
        sa.Column("scope_id", sa.BigInteger, primary_key=True),
        sa.Column("name", sa.String(64), primary_key=True),
        sa.Column("incarnation", sa.String(32), nullable=False),
        sa.Column("description", sa.String(500), nullable=False),
        sa.Column("body", sa.Text, nullable=False),
        sa.Column("revision", sa.Integer, nullable=False),
        sa.Column("created_by", sa.BigInteger, nullable=False),
        sa.Column("updated_by", sa.BigInteger, nullable=False),
        sa.Column("created_at", sa.String(32), nullable=False),
        sa.Column("updated_at", sa.String(32), nullable=False),
    )
    op.create_table(
        "sector_skill_drafts",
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


def downgrade():
    op.drop_table("sector_skill_drafts")
    op.drop_table("sector_skills")
