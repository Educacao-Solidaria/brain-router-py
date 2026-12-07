"""Índice HNSW (cosine) em `chunks.embedding` para busca vetorial aproximada.

Revision ID: 0005_hnsw_cosine_index
Revises: 0004_report_indexes
Create Date: 2026-12-07
"""

from collections.abc import Sequence

from alembic import op

from app.storage.hnsw import HnswBuildParams
from app.storage.pgvector import DEFAULT_HNSW_INDEX

revision: str = "0005_hnsw_cosine_index"
down_revision: str | None = "0004_report_indexes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    clause = HnswBuildParams.for_recall("balanced").with_clause()
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {DEFAULT_HNSW_INDEX}")
        op.execute(
            f"CREATE INDEX CONCURRENTLY {DEFAULT_HNSW_INDEX} ON chunks "
            f"USING hnsw (embedding vector_cosine_ops) {clause}"
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {DEFAULT_HNSW_INDEX}")
