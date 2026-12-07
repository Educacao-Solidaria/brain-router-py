"""Testes unitários do filtro de corte mínimo por score (`app.search.threshold`)."""

from typing import Any

import pytest
from pydantic import ValidationError

from app.clients.interfaces import BaseEmbeddingClient, BaseRerankerClient, MockRerankerClient
from app.schemas import Chunk, SearchResult
from app.schemas.mcp import HybridSearchInput
from app.search import (
    HybridSearchPipeline,
    QueryExpander,
    RerankConfig,
    RerankPipeline,
    RRFEngine,
    ScoreThresholdConfig,
    ScoreThresholdFilter,
    filter_by_score,
    fuse_results,
)
from app.settings import Settings
from app.storage.interfaces import InMemoryVectorStore


def _ch(cid: str, txt: str, emb: list[float] | None = None) -> Chunk:
    return Chunk(id=cid, document_id=cid.split(":")[0], content=txt, embedding=emb or [1.0, 0.0])


def _sr(
    cid: str,
    txt: str,
    *,
    rrf: float = 0.0,
    dense: float | None = None,
    sparse: float | None = None,
    rank: int = 1,
) -> SearchResult:
    return SearchResult(
        chunk=_ch(cid, txt), dense_score=dense, sparse_score=sparse, rrf_score=rrf, rank=rank
    )


class _AxisEmb(BaseEmbeddingClient):
    dimension = 2

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def test_threshold_config_settings_and_filter_validation() -> None:
    bad_cfgs: tuple[dict[str, Any], ...] = (
        {"min_vector_score": -0.1},
        {"min_vector_score": float("inf")},
        {"min_sparse_score": float("nan")},
        {"min_rrf_score": True},
        {"min_rerank_score": 1.1},
        {"min_rerank_score": -0.01},
        {"min_keep": -1},
        {"min_keep": True},
    )
    for kw in bad_cfgs:
        with pytest.raises(ValueError):
            ScoreThresholdConfig(**kw)

    for bad_call in (
        {"min_score": -0.1},
        {"min_score": 0.5, "min_keep": -1},
        {"min_score": 0.5, "score_attr": "bad"},
        {"min_score": 0.5, "stage": "bad"},
    ):
        with pytest.raises(ValueError):
            filter_by_score([], **bad_call)

    with pytest.raises(ValueError, match="min_score"):
        ScoreThresholdFilter().filter_rerank([], min_score=1.2)
    base: dict[str, Any] = {
        "database_url": "postgresql+asyncpg://u:p@localhost/db",
        "openrouter_api_key": "sk-or-v1-test",
    }
    with pytest.raises(ValidationError):
        Settings(**base, min_vector_score=float("inf"))

    settings = Settings(
        **base,
        min_vector_score=0.35,
        min_sparse_score=0.25,
        min_rrf_score=0.015,
        min_rerank_score=0.5,
    )
    cfg = ScoreThresholdConfig.from_settings(settings)
    got = (cfg.min_vector_score, cfg.min_sparse_score, cfg.min_rrf_score, cfg.min_rerank_score)
    assert got == (0.35, 0.25, 0.015, 0.5)


def test_filter_by_score_stages_min_keep_nonfinite_and_rrf_engine_cutoff() -> None:
    flt = ScoreThresholdFilter(ScoreThresholdConfig(0.6, 0.4, 0.02, 0.5, 1))
    empty = filter_by_score([], 0.5, stage="dense")
    assert empty.kept == [] and empty.dropped_count == 0 and empty.stage == "dense"

    d_rows = [
        _sr("d1:0", "a", dense=0.85, rrf=0.85, rank=1),
        _sr("d2:0", "b", dense=0.25, rrf=0.25, rank=2),
        _sr("d3:0", "c", dense=None, rrf=0.90, rank=3),
    ]
    assert filter_by_score(d_rows[:2], 0.0, score_attr="dense_score").dropped_count == 0
    d_rep = flt.filter_dense(d_rows)
    assert [r.chunk.id for r in d_rep.kept] == ["d1:0"]
    assert d_rep.dropped_ids == ("d2:0", "d3:0") and d_rep.dropped_count == 2

    # min_score=0.0 remove None/NaN/negativos e renumera ranks fora de ordem
    z_rows = [
        _sr("ok:0", "a", dense=0.4, rank=3),
        _sr("neg:0", "b", dense=-0.2, rank=4),
        _sr("nan:0", "c", dense=float("nan"), rank=5),
    ]
    zero_rep = filter_by_score(z_rows, 0.0, score_attr="dense_score", stage="dense")
    assert [(r.chunk.id, r.rank) for r in zero_rep.kept] == [("ok:0", 1)]
    assert zero_rep.dropped_ids == ("neg:0", "nan:0")

    s_rows = [_sr("s1:0", "a", sparse=0.5, rrf=0.5), _sr("s2:0", "b", sparse=0.1, rrf=0.1, rank=2)]
    assert [r.chunk.id for r in flt.filter_sparse(s_rows).kept] == ["s1:0"]

    # min_keep=1 retém o melhor candidato finito e nunca ressuscita None/NaN
    low_rr = [
        _sr("r0:0", "nan", rrf=float("nan")),
        _sr("r1:0", "a", rrf=0.2, rank=2),
        _sr("r2:0", "b", rrf=0.4, rank=3),
    ]
    kept_rr = flt.filter_rerank(low_rr)
    assert [(r.chunk.id, r.rank) for r in kept_rr.kept] == [("r2:0", 1)]
    assert kept_rr.dropped_ids == ("r0:0", "r1:0")
    assert ScoreThresholdFilter().filter_rerank(low_rr).dropped_count == 0

    for bad_rrf in (
        lambda: RRFEngine(min_rrf_score=-0.1),
        lambda: RRFEngine().fuse([], [], min_rrf_score=float("nan")),
        lambda: RRFEngine().fuse_many({}, min_rrf_score=-0.1),
    ):
        with pytest.raises(ValueError, match="min_rrf_score"):
            bad_rrf()

    fused = fuse_results(d_rows[:2], s_rows, normalize_rrf=True, min_rrf_score=0.5)
    assert all(r.rrf_score >= 0.5 for r in fused)


async def test_hybrid_pipeline_discards_low_correlation_and_preserves_min_keep() -> None:
    store = InMemoryVectorStore()
    await store.add_chunks(
        "default",
        [_ch("good:0", "matrícula bolsa", [1.0, 0.0]), _ch("noise:0", "ruído texto", [0.1, 0.99])],
    )
    pipe = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=_AxisEmb(),
        reranker=MockRerankerClient(),
        threshold_config=ScoreThresholdConfig(
            min_vector_score=0.5, min_sparse_score=0.3, min_rrf_score=0.005, min_rerank_score=0.5
        ),
    )
    out = await pipe(HybridSearchInput(query="matrícula bolsa", top_k=5, alpha=0.5))
    assert [r.chunk.id for r in out.results] == ["good:0"] and out.total_found == 1

    # Expansão de query + RRFEngine.min_rrf_score + min_keep preserva candidato na etapa esparsa
    kept_pipe = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=_AxisEmb(),
        rrf=RRFEngine(min_rrf_score=0.9),
        expander=QueryExpander(),
        threshold_config=ScoreThresholdConfig(min_keep=1),
    )
    kept_out = await kept_pipe(HybridSearchInput(query="matrícula", top_k=5, alpha=0.5))
    assert [r.chunk.id for r in kept_out.results] == ["good:0"] and kept_out.total_found == 1


async def test_hybrid_pipeline_dense_defense_and_rerank_threshold_updates_total_found() -> None:
    class _UnfilteredStore(InMemoryVectorStore):
        async def search_vector(
            self, col: str, qvec: list[float], limit: int = 10, min_score: float = 0.0
        ) -> list[SearchResult]:
            return await super().search_vector(col, qvec, limit, 0.0)

    class _ScoreReranker(BaseRerankerClient):
        async def rerank(self, q: str, chunks: list[Chunk], top_n: int = 5) -> list[SearchResult]:
            scores = {"good:0": 0.9, "weak:0": 0.2}
            ordered = sorted(chunks, key=lambda x: -scores[x.id])[:top_n]
            return [
                SearchResult(chunk=c, rrf_score=scores[c.id], rank=i)
                for i, c in enumerate(ordered, 1)
            ]

    store = _UnfilteredStore()
    await store.add_chunks(
        "default",
        [
            _ch("good:0", "matrícula bolsa", [1.0, 0.0]),
            _ch("weak:0", "matrícula edital", [0.8, 0.6]),
            _ch("low:0", "matrícula outros", [0.2, 0.98]),
        ],
    )
    pipe = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=_AxisEmb(),
        reranker=RerankPipeline(_ScoreReranker(), RerankConfig(candidates=5)),
        threshold_config=ScoreThresholdConfig(min_vector_score=0.5, min_rerank_score=0.6),
    )
    # alpha=1.0: _UnfilteredStore retorna low:0; defesa em profundidade descarta antes do reranker
    out = await pipe(HybridSearchInput(query="matrícula", top_k=5, alpha=1.0))
    assert [r.chunk.id for r in out.results] == ["good:0"] and out.total_found == 1
