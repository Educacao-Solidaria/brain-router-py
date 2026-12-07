"""Testes unitários para filtragem dinâmica de busca (`app.storage.filters`)."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlmodel.ext.asyncio.session import AsyncSession

from app.clients.interfaces import BaseEmbeddingClient
from app.db import Database
from app.errors.exceptions import BrainRouterError
from app.schemas import Chunk, ChunkFilter
from app.schemas.mcp import HybridSearchInput
from app.search import HybridSearchPipeline
from app.storage import PgFullTextSearch, PgVectorStore, SearchFilters, build_where
from app.storage.interfaces import InMemoryVectorStore


def test_search_filters_validation_build_where_and_conversions() -> None:
    assert SearchFilters().is_empty and build_where(SearchFilters()) == ("", {})
    assert build_where(None) == ("", {})
    after = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    flt = SearchFilters(
        tenant_id=" escola-1 ",
        category=" bolsas ",
        tags=["graduacao", "edital"],
        created_after=after,
        created_before=datetime(2026, 12, 31, 23, 59),
        metadata={"ano": 2026},
    )
    where_sql, params = build_where(flt)
    tokens = ("d.tenant_id =", "d.created_at >=", "d.created_at <=", "category", "c.metadata @>")
    for tok in tokens:
        assert tok in where_sql
    assert params["filter_tenant_id"] == "escola-1"
    assert params["filter_created_before"].tzinfo == UTC
    assert '"tags": ["graduacao", "edital"]' in params["filter_metadata"]
    assert SearchFilters.from_chunk_filter(ChunkFilter(tags=["fies"]), tenant_id="t1").tags == [
        "fies"
    ]

    bad_cases: list[dict[str, Any]] = [
        {"tenant_id": "  "},
        {"category": "a\x00b"},
        {"tags": [""]},
        {"metadata": {"k": "a\x00b"}},
        {"created_after": datetime(2026, 2, 1, tzinfo=UTC), "created_before": after},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            SearchFilters(**bad)
    with pytest.raises(BrainRouterError, match="filtro"):
        SearchFilters.from_search_input(
            HybridSearchInput(query="x", filter_metadata={"created_after": "invalido"})
        )


async def test_pgvector_and_pgfulltext_emit_dynamic_where_clauses() -> None:
    proxy, conn = MagicMock(), MagicMock()
    proxy.all.return_value = []
    conn.execute = AsyncMock(return_value=proxy)
    session = MagicMock(spec=AsyncSession)
    session.connection = AsyncMock(return_value=conn)

    async def read(work: Any, attempts: int = 3) -> Any:
        return await work(session)

    db = MagicMock(spec=Database)
    db.read = AsyncMock(side_effect=read)

    flt = SearchFilters(tenant_id="t-a", category="editais")
    await PgVectorStore(db, dimension=3).search_vector("c1", [1.0, 0.0, 0.0], filters=flt)
    vec_stmt, vec_params = conn.execute.await_args_list[1].args
    assert "d.tenant_id = :filter_tenant_id" in str(vec_stmt)
    assert "d.created_at" not in str(vec_stmt)
    assert vec_params["filter_tenant_id"] == "t-a" and vec_params["filter_category"] == "editais"

    conn.execute.reset_mock()
    await PgFullTextSearch(db).search_text("c1", "bolsa", filters=flt)
    ft_stmt, ft_params = conn.execute.await_args.args
    assert "d.tenant_id = :filter_tenant_id" in str(ft_stmt)
    assert ft_params["filter_category"] == "editais"


async def test_hybrid_pipeline_applies_filters_in_memory_store() -> None:
    class _Emb(BaseEmbeddingClient):
        @property
        def dimension(self) -> int:
            return 2

        async def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    def item(cid: str, doc: str, **meta: Any) -> Chunk:
        return Chunk(
            id=cid, document_id=doc, content="bolsa estudo", embedding=[1.0, 0.0], metadata=meta
        )

    store = InMemoryVectorStore()
    await store.add_chunks(
        "default",
        [
            item(
                "ok",
                "d1",
                tenant_id="t1",
                categoria="bolsas",
                tags=["graduacao", "2026"],
                created_at="2026-06-01T10:00:00Z",
            ),
            item("wrong-tenant", "d2", tenant_id="t2", categoria="bolsas"),
            item("old", "d3", tenant_id="t1", categoria="bolsas", created_at="2025-01-01T00:00:00"),
        ],
    )
    pipe = HybridSearchPipeline(vector_store=store, text_search=store, embedder=_Emb())
    fmeta = {"category": "bolsas", "tags": ["graduacao"], "created_after": "2026-01-01T00:00:00Z"}
    out = await pipe(HybridSearchInput(query="bolsa", tenant_id="t1", filter_metadata=fmeta))
    assert [r.chunk.id for r in out.results] == ["ok"]
