"""Testes unitários do pipeline de reranking pós-RRF (`app.search.rerank`)."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from prometheus_client import REGISTRY
from pydantic import SecretStr

from app.clients.interfaces import BaseEmbeddingClient, BaseRerankerClient, MockRerankerClient
from app.clients.rerank import OpenRouterRerankerClient
from app.errors.exceptions import RerankServiceError
from app.schemas.domain import Chunk, SearchResult
from app.schemas.mcp import HybridSearchInput
from app.search import (
    HybridSearchPipeline,
    RerankConfig,
    RerankPipeline,
    WindowConfig,
    WindowContextExpander,
    rerank_rrf_results,
)
from app.storage.interfaces import InMemoryVectorStore


def _res(
    cid: str, doc: str, txt: str, *, rrf: float, rank: int, dense: float = 0.8, sparse: float = 0.4
) -> SearchResult:
    ch = Chunk(id=cid, document_id=doc, content=txt, embedding=[1.0, 0.0])
    return SearchResult(chunk=ch, dense_score=dense, sparse_score=sparse, rrf_score=rrf, rank=rank)


class _StubReranker(BaseRerankerClient):
    def __init__(
        self, scores: dict[str, float] | None = None, *, fail: bool = False, delay: float = 0.0
    ) -> None:
        self.scores = scores or {}
        self.fail = fail
        self.delay = delay
        self.calls: list[list[str]] = []

    async def rerank(self, query: str, chunks: list[Chunk], top_n: int = 5) -> list[SearchResult]:
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RerankServiceError("reranker fora do ar")
        self.calls.append([c.id for c in chunks])
        ranked = sorted(chunks, key=lambda c: -self.scores.get(c.id, 0.0))[:top_n]
        return [
            SearchResult(chunk=c, rrf_score=self.scores.get(c.id, 0.0), rank=i)
            for i, c in enumerate(ranked, start=1)
        ]


def test_config_and_constructor_validation() -> None:
    bad: list[dict[str, Any]] = [
        {"candidates": 0},
        {"candidates": True},
        {"rerank_weight": -0.1},
        {"rerank_weight": 1.1},
        {"min_score": float("nan")},
        {"min_keep": -1},
        {"max_per_document": 0},
        {"timeout_seconds": 0.0},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            RerankConfig(**kw)
    with pytest.raises(TypeError, match="BaseRerankerClient"):
        RerankPipeline("nao-reranker")  # type: ignore[arg-type]


async def test_blending_threshold_diversification_and_candidate_window() -> None:
    items = [
        _res("d1:0", "d1", "bolsa integral", rrf=0.032, rank=1, dense=0.9, sparse=0.7),
        _res("d1:1", "d1", "bolsa edital", rrf=0.025, rank=2, dense=0.8, sparse=0.5),
        _res("d2:0", "d2", "financiamento", rrf=0.016, rank=3, dense=0.6, sparse=0.3),
        _res("d3:0", "d3", "irrelevante", rrf=0.010, rank=4, dense=0.2, sparse=0.1),
    ]
    stub = _StubReranker({"d1:0": 0.4, "d1:1": 0.95, "d2:0": 0.70, "d3:0": 0.10})

    # Blend 50/50 + max_per_document=1 mantém o melhor de d1 (0.75625 > 0.7) e promove d2
    cfg = RerankConfig(candidates=3, rerank_weight=0.5, min_score=0.3, max_per_document=1)
    out = await rerank_rrf_results("bolsa", items, stub, top_k=3, config=cfg)
    assert stub.calls == [["d1:0", "d1:1", "d2:0"]]  # candidates=3 cortou d3 antes da chamada
    assert [r.chunk.id for r in out] == ["d1:1", "d2:0"]
    assert [r.rank for r in out] == [1, 2]
    assert out[0].dense_score == 0.8 and out[0].sparse_score == 0.5

    # Logits fora de [0, 1] são normalizados e min_keep garante ao menos 1 resultado abaixo do corte
    logits = _StubReranker({"d1:0": -2.0, "d1:1": 4.0})
    kept = await RerankPipeline(
        logits, RerankConfig(rerank_weight=0.8, min_score=0.99, min_keep=1)
    )("q", items[:2])
    assert [r.chunk.id for r in kept] == ["d1:1"]

    # Query vazia ou rerank_weight=0.0 evita chamar o reranker e respeita diversidade
    stub.calls.clear()
    no_call = await RerankPipeline(
        stub, RerankConfig(rerank_weight=0.0, max_per_document=1)
    ).rerank_results("bolsa", items, top_k=2)
    assert stub.calls == [] and [r.chunk.id for r in no_call] == ["d1:0", "d2:0"]
    assert [r.chunk.id for r in await RerankPipeline(stub)("   ", items[:1])] == ["d1:0"]
    assert await RerankPipeline(stub).rerank_results("q", []) == []


async def test_fallback_timeout_openrouter_and_metrics() -> None:
    items = [
        _res("c1", "d1", "texto A", rrf=0.032, rank=1),
        _res("c2", "d2", "texto B", rrf=0.020, rank=2),
    ]

    # Falha e timeout caem graciosamente na ordem e nos scores do RRF
    for bad_rr in (_StubReranker(fail=True), _StubReranker({"c1": 0.9}, delay=0.2)):
        fb = await RerankPipeline(bad_rr, RerankConfig(timeout_seconds=0.02)).rerank_results(
            "q", items, top_k=2
        )
        assert [(r.chunk.id, r.rrf_score, r.rank) for r in fb] == [
            ("c1", 0.032, 1),
            ("c2", 0.020, 2),
        ]

    with pytest.raises(RerankServiceError):
        await RerankPipeline(
            _StubReranker(fail=True), RerankConfig(fallback_on_error=False)
        ).rerank_results("q", items)

    # OpenRouterRerankerClient: .rank() grava métricas no 200 e cai no RRF no 503 sem poluir score
    dur_before = REGISTRY.get_sample_value("brain_router_rerank_duration_seconds_count") or 0.0
    sc_before = REGISTRY.get_sample_value("brain_router_result_score_count") or 0.0
    ok_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.92},
                    {"index": 0, "relevance_score": 0.30},
                ]
            },
        )
    )
    async with OpenRouterRerankerClient(
        SecretStr("sk-or-v1-test"), transport=ok_transport
    ) as or_ok:
        ok_res = await RerankPipeline(or_ok).rerank_results("q", items, top_k=2)
    assert [(r.chunk.id, r.rrf_score) for r in ok_res] == [("c2", 0.92), ("c1", 0.30)]

    fail_transport = httpx.MockTransport(
        lambda req: httpx.Response(503, json={"error": {"message": "down"}})
    )
    async with OpenRouterRerankerClient(
        SecretStr("sk-or-v1-test"), transport=fail_transport
    ) as or_fail:
        fb_or = await RerankPipeline(or_fail).rerank_results("q", items, top_k=2)
    assert [(r.chunk.id, r.rrf_score) for r in fb_or] == [("c1", 0.032), ("c2", 0.020)]
    assert (
        REGISTRY.get_sample_value("brain_router_rerank_duration_seconds_count") or 0.0
    ) == dur_before + 2
    assert (REGISTRY.get_sample_value("brain_router_result_score_count") or 0.0) == sc_before + 2

    # Stub customizado com observe_metrics=True registra duração e scores válidos
    await RerankPipeline(
        _StubReranker({"c1": 0.8, "c2": 0.4}), RerankConfig(observe_metrics=True)
    ).rerank_results("q", items, top_k=2)
    assert (
        REGISTRY.get_sample_value("brain_router_rerank_duration_seconds_count") or 0.0
    ) == dur_before + 3
    assert (REGISTRY.get_sample_value("brain_router_result_score_count") or 0.0) == sc_before + 4


async def test_hybrid_pipeline_with_rerank_config_and_window_expander() -> None:
    class _UnitEmbedder(BaseEmbeddingClient):
        dimension = 2

        async def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    store = InMemoryVectorStore()
    chunks = [
        Chunk(
            id="d1:0",
            document_id="d1",
            content="Introdução geral.",
            embedding=[1.0, 0.0],
            token_count=2,
        ),
        Chunk(
            id="d1:1",
            document_id="d1",
            content="Prazo matrícula março.",
            embedding=[1.0, 0.0],
            token_count=3,
        ),
        Chunk(
            id="d1:2",
            document_id="d1",
            content="Documentos na secretaria.",
            embedding=[1.0, 0.0],
            token_count=3,
        ),
        Chunk(
            id="d2:0",
            document_id="d2",
            content="Matrícula segunda chamada.",
            embedding=[0.9, 0.4],
            token_count=3,
        ),
    ]
    await store.add_chunks("default", chunks)

    pipe = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=_UnitEmbedder(),
        reranker=MockRerankerClient(),
        rerank_config=RerankConfig(candidates=4, rerank_weight=0.7, max_per_document=1),
        window_expander=WindowContextExpander(store, WindowConfig(before=1, after=1)),
    )
    out = await pipe(HybridSearchInput(query="matrícula março", top_k=2, alpha=0.5))
    assert [r.chunk.document_id for r in out.results] == ["d1", "d2"]
    assert (
        "Introdução geral." in out.results[0].chunk.content
        and "secretaria" in out.results[0].chunk.content
    )
    assert json.loads(out.model_dump_json())["results"][0]["rank"] == 1
