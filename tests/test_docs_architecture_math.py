"""Guarda de drift de `docs/architecture-math.md`: constantes, perfis e exemplos batem com o código.

As tabelas marcadas "verificada em CI" no artigo são lidas aqui e comparadas com o valor real
(constante importada ou função executada). Mudou o código sem atualizar o texto: o teste quebra.
"""

import inspect
import math
import re
from pathlib import Path

import pytest

from app.schemas.domain import Chunk, SearchResult
from app.search import engine, pipeline
from app.search.dedup import min_max_normalize
from app.search.engine import fuse_results
from app.search.fallback import CircuitBreaker
from app.search.rrf import RankedCandidate, RRFConfig, compute_rrf
from app.storage import fulltext, hnsw
from app.storage.hnsw import ef_search_for

DOC = Path(__file__).resolve().parents[1] / "docs" / "architecture-math.md"
_ROW = re.compile(r"^\|\s*(.+?)\s*\|\s*(.+?)\s*\|(.*)$")


def _rows(after: str) -> list[list[str]]:
    """Linhas da 1ª tabela depois do marcador `after`, sem cabeçalho nem separador."""
    lines = DOC.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if after in line)
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not set("".join(cells)) <= set("-: "):
            rows.append(cells)
    return rows[1:]  # o cabeçalho


def _make(ident: str, score: float, *, dense: bool, rank: int) -> SearchResult:
    chunk = Chunk(id=ident, document_id=f"doc-{ident}", content=f"texto {ident}", token_count=2)
    kw = {"dense_score": score} if dense else {"sparse_score": score}
    return SearchResult(chunk=chunk, rrf_score=score, rank=rank, **kw)


_D = [("a", 0.91), ("b", 0.85), ("c", 0.80)]
_S = [("c", 0.42), ("a", 0.30), ("d", 0.12)]
DENSE = [_make(i, s, dense=True, rank=n) for n, (i, s) in enumerate(_D, 1)]
SPARSE = [_make(i, s, dense=False, rank=n) for n, (i, s) in enumerate(_S, 1)]


def test_constants_table_matches_code() -> None:
    modules = {
        "app/search/engine.py": engine,
        "app/search/pipeline.py": pipeline,
        "app/storage/fulltext.py": fulltext,
    }
    rows = _rows("Constantes — verificada em CI")
    assert len(rows) == 7
    for name, value, where in rows:
        module = modules[where.strip("`")]
        actual = getattr(module, name.strip("`"))
        assert float(value) == pytest.approx(float(actual)), name


def test_hnsw_profiles_table_matches_code() -> None:
    rows = _rows("Perfis $(m, f, \\text{piso})$ — verificada em CI")
    documented = {r[0].strip("`"): tuple(int(x) for x in r[1:4]) for r in rows}
    assert documented == hnsw._PROFILES


def test_ef_search_examples_match_code() -> None:
    rows = _rows("Exemplos — verificada em CI")
    calls = {
        "`ef_search_for(10)`": ef_search_for(10),
        '`ef_search_for(50, recall="high", filtered=True)`': ef_search_for(
            50, recall="high", filtered=True
        ),
        '`ef_search_for(900, recall="high")`': ef_search_for(900, recall="high"),
    }
    assert {call: int(value) for call, value in rows} == calls


def test_worked_rrf_example_matches_fuse_results() -> None:
    rows = _rows("Resultado de `fuse_results(dense, sparse, alpha=0.5)` — verificada em CI")
    fused = fuse_results(DENSE, SPARSE, alpha=0.5)
    assert [(r.chunk.id, f"{r.rrf_score:.6f}", str(r.rank)) for r in fused] == [
        tuple(row) for row in rows
    ]
    k = engine.DEFAULT_RRF_K  # a fórmula fechada do artigo
    assert fused[0].rrf_score == pytest.approx(0.5 / (k + 1) + 0.5 / (k + 2), abs=1e-6)
    assert fused[1].rrf_score == pytest.approx(0.5 / (k + 3) + 0.5 / (k + 1), abs=1e-6)


def test_normalized_example_matches_doc() -> None:
    fused = fuse_results(DENSE, SPARSE, alpha=0.5, normalize_rrf=True)
    assert [(r.chunk.id, r.rrf_score) for r in fused] == [
        ("a", 1.0),
        ("c", 0.984623),
        ("b", 0.015377),
        ("d", 0.0),
    ]
    text = DOC.read_text(encoding="utf-8")
    assert "`a` → 1.0, `c` → 0.984623, `b` → 0.015377, `d` → 0.0" in text
    assert min_max_normalize([0.3, 0.3]) == [1.0, 1.0]
    assert min_max_normalize([None, math.nan, 2.0, 4.0]) == [0.0, 0.0, 0.0, 1.0]


def test_rrf_upper_bound_and_formula() -> None:
    k = engine.DEFAULT_RRF_K
    both_first = fuse_results(DENSE[:1], [_make("a", 0.5, dense=False, rank=1)], alpha=0.3)
    assert both_first[0].rrf_score == pytest.approx(1 / (k + 1), abs=1e-6)
    assert f"{1 / (k + 1):.6f}".replace(".", "{,}") in DOC.read_text(encoding="utf-8")
    runs = {
        "x": [RankedCandidate[str](id="d", rank=3)],
        "y": [RankedCandidate[str](id="d", rank=7)],
    }
    merged = compute_rrf(runs, RRFConfig(k=k, weights={"x": 2.0, "y": 0.5}))
    assert merged[0].rrf_score == pytest.approx(2.0 / (k + 3) + 0.5 / (k + 7), abs=1e-6)


def test_degraded_mode_is_pure_lexical_order() -> None:
    fused = fuse_results(DENSE, SPARSE, alpha=0.0)
    assert [r.chunk.id for r in fused] == ["c", "a", "d"]
    assert [r.rrf_score for r in fused] == [
        round(1 / (engine.DEFAULT_RRF_K + n), 6) for n in (1, 2, 3)
    ]


def test_breaker_and_weight_defaults_quoted_in_doc() -> None:
    text = DOC.read_text(encoding="utf-8")
    breaker = inspect.signature(CircuitBreaker).parameters
    assert f"threshold = {breaker['threshold'].default}" in text
    assert f"reset_seconds = {breaker['reset_seconds'].default:g}" in text
    assert "`{0.1, 0.2, content_weight, title_weight}`" in text
    assert '"{{0.1,0.2,{cw:g},{tw:g}}}"' in inspect.getsource(fulltext.PgFullTextSearch)
