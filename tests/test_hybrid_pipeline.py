"""Testes unitários do `HybridSearchPipeline` (`app.search.pipeline`)."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from app.api import create_app
from app.clients.interfaces import BaseEmbeddingClient, MockRerankerClient
from app.errors.exceptions import EmbeddingServiceError
from app.perf import get_stats
from app.schemas import Chunk
from app.schemas.mcp import HybridSearchInput
from app.search import HybridSearchPipeline
from app.search.fallback import DEGRADED, DEGRADED_HEADER, LexicalFallback, text_search_handler
from app.storage.interfaces import InMemoryVectorStore


class _FakeEmbedder(BaseEmbeddingClient):
    def __init__(
        self, vectors: dict[str, list[float]] | None = None, *, fail: bool = False
    ) -> None:
        self.vectors = vectors or {}
        self.fail = fail
        self.calls: list[str] = []

    @property
    def dimension(self) -> int:
        return 3

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.fail:
            raise EmbeddingServiceError("HTTP 503")
        return self.vectors.get(text, [1.0, 0.0, 0.0])

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors.get(t, [1.0, 0.0, 0.0]) for t in texts]


async def _seed_store() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    await store.add_chunks(
        "col-1",
        [
            Chunk(id="c1", document_id="d1", content="matrícula escola", embedding=[1.0, 0.0, 0.0]),
            Chunk(id="c2", document_id="d1", content="matrícula bolsa", embedding=[0.8, 0.6, 0.0]),
            Chunk(
                id="c3", document_id="d2", content="biblioteca livros", embedding=[0.0, 1.0, 0.0]
            ),
        ],
    )
    return store


def test_init_validates_configuration() -> None:
    store = InMemoryVectorStore()
    embedder = _FakeEmbedder()
    for bad in (
        {"collection": ""},
        {"collection": "a\x00b"},
        {"candidate_multiplier": 0},
        {"min_vector_score": float("nan")},
        {"rerank_candidates": 0},
    ):
        with pytest.raises(ValueError):
            HybridSearchPipeline(
                vector_store=store,
                text_search=store,
                embedder=embedder,
                **bad,
            )


async def test_runs_dense_and_sparse_in_parallel_sanitizes_and_short_circuits() -> None:
    store = await _seed_store()
    embedder = _FakeEmbedder()
    vec_mock = AsyncMock(side_effect=store.search_vector)
    txt_mock = AsyncMock(side_effect=store.search_text)

    # Verifica paralelismo real com Barreira entre busca vetorial e textual
    entered = 0
    both_entered = asyncio.Event()

    async def gated_vector(col: str, vec: list[float], **kw: Any) -> Any:
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return await vec_mock(col, vec, **kw)

    async def gated_text(col: str, q: str, **kw: Any) -> Any:
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return await txt_mock(col, q, **kw)

    vec_gate = AsyncMock(side_effect=gated_vector)
    txt_gate = AsyncMock(side_effect=gated_text)
    store.search_vector = vec_gate  # type: ignore[method-assign]
    store.search_text = txt_gate  # type: ignore[method-assign]

    pipeline = HybridSearchPipeline(
        vector_store=store, text_search=store, embedder=embedder, collection="col-1"
    )
    calls_before = get_stats("search.hybrid").calls

    # Consulta invisível retorna vazio sem chamar embedder nem bancos
    empty = await pipeline(HybridSearchInput(query="\u200b  \x00"))
    assert empty.results == [] and empty.total_found == 0 and embedder.calls == []

    # Consulta híbrida sanitizada roda dense + sparse em paralelo
    out = await pipeline(HybridSearchInput(query="ma\u200btrícula e\u0301", top_k=2, alpha=0.5))
    assert embedder.calls == ["matrícula é"]
    assert [r.chunk.id for r in out.results] == ["c1", "c2"]
    assert out.total_found == 3 and out.execution_time_ms >= 0.0
    assert get_stats("search.hybrid").calls == calls_before + 2

    with pytest.raises(ValueError, match="collection"):
        await pipeline.search(HybridSearchInput(query="matrícula"), collection=" ")

    # alpha=0.0 pula embedder/vetorial; alpha=1.0 pula textual
    embedder.calls.clear()
    txt_gate.reset_mock()
    vec_gate.reset_mock()
    sparse_only = await pipeline(HybridSearchInput(query="biblioteca", top_k=2, alpha=0.0))
    assert embedder.calls == [] and vec_gate.await_count == 0 and txt_gate.await_count == 1
    assert [r.chunk.id for r in sparse_only.results] == ["c3"]

    dense_only = await pipeline(HybridSearchInput(query="biblioteca", top_k=2, alpha=1.0))
    assert txt_gate.await_count == 1 and vec_gate.await_count == 1 and len(dense_only.results) == 2


async def test_rerank_preserves_dense_and_sparse_scores_and_fallback_integration() -> None:
    store = await _seed_store()
    embedder = _FakeEmbedder()
    reranker = MockRerankerClient()

    pipeline = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=embedder,
        reranker=reranker,
        collection="col-1",
    )
    out = await pipeline(HybridSearchInput(query="matrícula bolsa", top_k=2, alpha=0.5))
    assert len(out.results) == 2
    assert all(r.dense_score is not None and r.sparse_score is not None for r in out.results)

    # Modo fallback embutido quando embedding falha (mantém busca textual paralela e marca DEGRADED)
    failing_embedder = _FakeEmbedder(fail=True)
    degraded_pipe = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=failing_embedder,
        collection="col-1",
        fallback_on_embedding_error=True,
    )
    mark = DEGRADED.set(None)
    try:
        deg = await degraded_pipe(HybridSearchInput(query="biblioteca", top_k=2, alpha=0.5))
        assert [r.chunk.id for r in deg.results] == ["c3"] and DEGRADED.get() == "lexical"
    finally:
        DEGRADED.reset(mark)

    # Modo padrão propaga EmbeddingServiceError para o LexicalFallback + header na API
    strict_pipe = HybridSearchPipeline(
        vector_store=store, text_search=store, embedder=failing_embedder, collection="col-1"
    )
    app = create_app(search=LexicalFallback(strict_pipe, text_search_handler(store, "col-1")))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as http:
        resp = await http.post("/api/v1/search", json={"query": "biblioteca", "top_k": 2})
    assert resp.status_code == 200 and resp.headers[DEGRADED_HEADER] == "lexical"
    assert [r["chunk"]["id"] for r in resp.json()["results"]] == ["c3"]
