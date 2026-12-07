"""Testes unitários do motor completo RRF (`app.search.engine`)."""

from typing import Any

import pytest

from app.schemas import Chunk, ChunkPosition, SearchResult
from app.search import RRFEngine, fuse_results


def _sr(
    cid: str,
    content: str = "",
    *,
    doc: str = "doc-1",
    dense: float | None = None,
    sparse: float | None = None,
    rrf: float = 0.0,
    rank: int = 1,
    span: tuple[int, int] | None = None,
) -> SearchResult:
    meta: dict[str, Any] = {}
    if span is not None:
        meta["position"] = ChunkPosition(start_char=span[0], end_char=span[1]).model_dump()
    chunk = Chunk(id=cid, document_id=doc, content=content or f"trecho {cid}", metadata=meta)
    return SearchResult(
        chunk=chunk, dense_score=dense, sparse_score=sparse, rrf_score=rrf, rank=rank
    )


def test_validates_parameters_and_handles_empty_runs() -> None:
    bad_init: list[dict[str, Any]] = [
        {"k": 0},
        {"k": True},
        {"min_overlap": -0.1},
        {"min_overlap": float("nan")},
    ]
    for bad in bad_init:
        with pytest.raises(ValueError):
            RRFEngine(**bad)

    engine = RRFEngine()
    assert engine.fuse([], []) == []
    assert engine.fuse_many({}) == []
    assert engine.fuse_many({"dense": []}, weights={"dense": 0.0}) == []
    with pytest.raises(ValueError):
        engine.fuse([], [], alpha=1.2)
    with pytest.raises(ValueError):
        engine.fuse([], [], alpha=float("inf"))
    with pytest.raises(ValueError):
        engine.fuse([], [], top_k=0)
    with pytest.raises(ValueError):
        engine.fuse_many({"dense": []}, weights={"dense": -1.0})


def test_combines_dense_and_sparse_preserving_scores_and_alpha_weights() -> None:
    # c-both aparece em #2 nos dois motores; c-dense só em #1 no denso; c-sparse só em #1 no esparso
    dense = [_sr("c-dense", "denso", dense=0.92), _sr("c-both", "ambos", dense=0.81)]
    sparse = [_sr("c-sparse", "esparso", sparse=0.77), _sr("c-both", "ambos", sparse=0.63)]

    merged = fuse_results(dense, sparse, alpha=0.5, k=60)
    assert [r.chunk.id for r in merged] == ["c-both", "c-dense", "c-sparse"]
    assert [r.rank for r in merged] == [1, 2, 3]
    assert (merged[0].dense_score, merged[0].sparse_score) == (0.81, 0.63)
    assert (merged[1].dense_score, merged[1].sparse_score) == (0.92, None)
    assert (merged[2].dense_score, merged[2].sparse_score) == (None, 0.77)
    assert merged[0].rrf_score == pytest.approx(round(0.5 / 62 + 0.5 / 62, 6))

    # alpha=0.9: c-dense (#1 denso) supera c-sparse (#1 esparso); c-both (#2 em ambos) soma ambos
    dense_biased = fuse_results(dense, sparse, alpha=0.9, k=60)
    assert [r.chunk.id for r in dense_biased] == ["c-both", "c-dense", "c-sparse"]
    assert dense_biased[1].rrf_score > dense_biased[2].rrf_score

    # alpha=1.0 e alpha=0.0 isolam apenas o motor com peso > 0
    only_dense = fuse_results(dense, sparse, alpha=1.0)
    assert [r.chunk.id for r in only_dense] == ["c-dense", "c-both"]
    only_sparse = fuse_results(dense, sparse, alpha=0.0)
    assert [r.chunk.id for r in only_sparse] == ["c-sparse", "c-both"]


def test_deduplicates_within_and_across_runs_and_respects_top_k() -> None:
    dense = [
        _sr("c1", "A matrícula abre em fevereiro.", doc="d1", dense=0.9, span=(0, 30)),
        _sr("c1", "A matrícula abre em fevereiro.", doc="d1", dense=0.8, span=(0, 30)),
        _sr("c3", "Outro texto.", doc="d2", dense=0.5),
    ]
    sparse = [
        _sr("c2", "  a MATRÍCULA abre em   fevereiro. ", doc="d1", sparse=0.7, span=(0, 30)),
        _sr("c4", "Texto quatro.", doc="d3", sparse=0.4),
    ]

    deduped = fuse_results(dense, sparse, alpha=0.5, k=60, top_k=2)
    assert len(deduped) == 2
    assert deduped[0].chunk.id == "c1"
    assert [r.rank for r in deduped] == [1, 2]

    # Com deduplicate_results=False, c1 e c2 ficam separados
    raw = fuse_results(dense, sparse, alpha=0.5, k=60, deduplicate_results=False)
    assert {"c1", "c2", "c3", "c4"} == {r.chunk.id for r in raw}


def test_normalize_rrf_scales_scores_to_unit_interval_and_fuse_many_works() -> None:
    runs = {
        "dense": [_sr("a", "A", dense=0.9), _sr("b", "B", dense=0.7)],
        "sparse": [_sr("b", "B", sparse=0.8), _sr("c", "C", sparse=0.5)],
        "title": [_sr("a", "A", rrf=1.0)],
    }
    engine = RRFEngine(k=60, normalize_rrf=True)
    out = engine.fuse_many(runs, weights={"dense": 1.0, "sparse": 0.8, "title": 1.0})
    assert [r.chunk.id for r in out] == ["a", "b", "c"]
    assert out[0].rrf_score == 1.0 and out[-1].rrf_score == 0.0
    assert (out[0].dense_score, out[1].dense_score, out[1].sparse_score) == (0.9, 0.7, 0.8)
