"""Cria a tabela user_feedback para notas positivo/negativo sobre respostas do RAG.

Revision ID: 0006_user_feedback
Revises: 0005_hnsw_cosine_index
Create Date: 2026-12-07
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006_user_feedback"
down_revision: str | None = "0005_hnsw_cosine_index"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """CREATE TABLE user_feedback (
            id text PRIMARY KEY,
            tenant_id text NOT NULL DEFAULT 'default',
            collection_id text NOT NULL DEFAULT 'default',
            query text NOT NULL CHECK (length(query) > 0),
            answer text NOT NULL DEFAULT '',
            rating smallint NOT NULL CHECK (rating IN (-1, 1)),
            comment text,
            chunk_ids jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(chunk_ids) = 'array'),
            metadata jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(metadata) = 'object'),
            created_at timestamptz NOT NULL DEFAULT now()
        )"""
    )
    op.execute(
        "CREATE INDEX ix_user_feedback_tenant_col ON user_feedback "
        "(tenant_id, collection_id, created_at DESC)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX ix_user_feedback_tenant_col")
    op.execute("DROP TABLE user_feedback")
