"""Single writer per bot: a newer process fences out an older one."""

import sqlalchemy as sa
from alembic import op

revision = "0002_owner"
down_revision = "0001_chat"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "sector_owners",
        sa.Column("bot_id", sa.BigInteger, primary_key=True),
        sa.Column("owner", sa.String(32), nullable=False),
    )


def downgrade():
    op.drop_table("sector_owners")
