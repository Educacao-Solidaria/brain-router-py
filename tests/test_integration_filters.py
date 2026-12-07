"""Testes de integração da filtragem dinâmica SQL em Postgres real (pgvector + fulltext)."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.clients.interfaces import BaseEmbeddingClient
from app.db import Database
from app.schemas import Chunk
from app.schemas.mcp import HybridSearchInput
from app.search import HybridSearchPipeline
from app.settings import get_settings
from app.storage import PgFullTextSearch, PgVectorStore

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


class _AxisEmbedder(BaseEmbeddingClient):
    @property
    def dimension(self) -> int:
        return 1536

    async def embed_query(self, text: str) -> list[float]:
        v = [0.0] * 1536
        v[0] = 1.0
        return v

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_query(t) for t in texts]


@pytest.fixture(scope="module", autouse=True)
def _at_head() -> None:
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")


@pytest.fixture
async def pg_db() -> AsyncIterator[Database]:
    get_settings.cache_clear()
    db = Database.from_settings(get_settings())
    try:
        yield db
    finally:
        await db.dispose()


async def test_hybrid_pipeline_pushes_tenant_date_category_and_tags_to_postgres(
    pg_db: Database,
) -> None:
    store, fts = PgVectorStore(pg_db), PgFullTextSearch(pg_db)
    col = f"flt-{uuid.uuid4().hex[:8]}"
    now = datetime.now(UTC)
    vec = [1.0] + [0.0] * 1535
    rows = [
        ("match", "d1", "Edital bolsa integral graduação.", "escola-a", "bolsas", ["grad", "int"]),
        ("other-tenant", "d2", "Edital bolsa integral graduação.", "escola-b", "bolsas", ["grad"]),
        ("old-doc", "d3", "Edital bolsa integral antigo.", "escola-a", "bolsas", ["grad"]),
        ("other-cat", "d4", "Edital bolsa transporte.", "escola-a", "transporte", ["grad"]),
    ]
    chunks = [
        Chunk(
            id=f"{col}:{cid}",
            document_id=f"{col}-{did}",
            content=txt,
            embedding=vec,
            metadata={"title": f"Doc {cid}", "tenant_id": ten, "category": cat, "tags": tags},
        )
        for cid, did, txt, ten, cat, tags in rows
    ]
    try:
        await store.add_chunks(col, chunks)
        async with pg_db.session() as session:
            await (await session.connection()).execute(
                text("UPDATE documents SET created_at = :ts WHERE id = :id"),
                {"ts": now - timedelta(days=30), "id": f"{col}-d3"},
            )
        pipe = HybridSearchPipeline(
            vector_store=store, text_search=fts, embedder=_AxisEmbedder(), collection=col
        )
        out = await pipe(
            HybridSearchInput(
                query="bolsa integral",
                top_k=10,
                tenant_id="escola-a",
                filter_metadata={
                    "category": "bolsas",
                    "tags": ["int"],
                    "created_after": (now - timedelta(days=7)).isoformat(),
                },
            )
        )
        assert [r.chunk.id for r in out.results] == [f"{col}:match"] and out.total_found == 1
    finally:
        await store.delete_collection(col)
