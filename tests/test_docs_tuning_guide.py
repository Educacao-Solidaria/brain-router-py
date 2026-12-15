"""Guarda de drift de `docs/tuning-guide.md`: botões, exemplos de `alpha`/`k`, cortes e `ef_search`.

As tabelas marcadas "verificada em CI" no guia são lidas aqui e recalculadas com as funções e as
constantes reais (sem rede nem banco). Mudou o código sem atualizar o texto: o teste quebra.
"""

import dataclasses
import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from annotated_types import Ge, Le

from app.metrics import search_mode
from app.schemas.domain import Chunk, SearchResult
from app.schemas.mcp import HybridSearchInput
from app.search import pipeline, rerank
from app.search.engine import DEFAULT_RRF_K, RRFEngine, fuse_results
from app.search.pipeline import HybridSearchPipeline
from app.search.rerank import RerankConfig
from app.search.threshold import ScoreThresholdConfig
from app.settings import Settings
from app.storage import hnsw
from app.storage.hnsw import HnswBuildParams, ef_search_for
from app.storage.pgvector import PgVectorStore

DOC = Path(__file__).resolve().parents[1] / "docs" / "tuning-guide.md"
TEXT = DOC.read_text(encoding="utf-8")


def _rows(after: str) -> list[list[str]]:
    """Linhas da 1ª tabela depois do marcador `after`, sem cabeçalho nem separador."""
    lines = TEXT.splitlines()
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
    return rows[1:]


def _make(ident: str, score: float, *, dense: bool, rank: int) -> SearchResult:
    chunk = Chunk(id=ident, document_id=f"doc-{ident}", content=f"texto {ident}", token_count=2)
    kw = {"dense_score": score} if dense else {"sparse_score": score}
    return SearchResult(chunk=chunk, rrf_score=score, rank=rank, **kw)


_D = [("conceito", 0.88), ("sinonimo", 0.84), ("artigo-12", 0.79)]
_S = [("artigo-12", 0.61), ("sigla", 0.40), ("conceito", 0.22)]
DENSE = [_make(i, s, dense=True, rank=n) for n, (i, s) in enumerate(_D, 1)]
SPARSE = [_make(i, s, dense=False, rank=n) for n, (i, s) in enumerate(_S, 1)]


def _field_range(name: str) -> str:
    meta = {type(m): m for m in HybridSearchInput.model_fields[name].metadata}
    return f"{meta[Ge].ge:g}–{meta[Le].le:g}"


def _default(func: Callable[..., Any], name: str) -> Any:
    return inspect.signature(func).parameters[name].default


def _field_default(cls: Any, name: str) -> Any:
    return next(f.default for f in dataclasses.fields(cls) if f.name == name)


def _pipeline(**kw: Any) -> None:
    HybridSearchPipeline(vector_store=None, text_search=None, embedder=None, **kw)  # type: ignore[arg-type]


def _negative(name: str) -> Callable[[], object]:
    changes: dict[str, Any] = {name: -0.1}
    return lambda: ScoreThresholdConfig(**changes)


# botão -> (padrão real, faixa real, pedido fora da faixa que precisa falhar)
_KNOBS: dict[str, tuple[Any, str, Callable[[], object] | None]] = {
    "alpha": (HybridSearchInput.model_fields["alpha"].default, _field_range("alpha"), None),
    "top_k": (HybridSearchInput.model_fields["top_k"].default, _field_range("top_k"), None),
    "k": (_default(RRFEngine, "k"), "≥ 1", lambda: RRFEngine(k=0)),
    "candidate_multiplier": (
        _default(HybridSearchPipeline, "candidate_multiplier"),
        "≥ 1",
        lambda: _pipeline(candidate_multiplier=0),
    ),
    "expansion_weight": (
        _default(HybridSearchPipeline, "expansion_weight"),
        "0–1",
        lambda: _pipeline(expansion_weight=1.1),
    ),
    **{
        name: (
            _field_default(ScoreThresholdConfig, name),
            "≥ 0",
            _negative(name),
        )
        for name in ("min_vector_score", "min_sparse_score", "min_rrf_score")
    },
    "min_rerank_score": (
        _field_default(ScoreThresholdConfig, "min_rerank_score"),
        "0–1",
        lambda: ScoreThresholdConfig(min_rerank_score=1.1),
    ),
    "min_keep": (
        _field_default(ScoreThresholdConfig, "min_keep"),
        "≥ 0",
        lambda: ScoreThresholdConfig(min_keep=-1),
    ),
    "rerank_weight": (
        _field_default(RerankConfig, "rerank_weight"),
        "0–1",
        lambda: RerankConfig(rerank_weight=1.1),
    ),
    "recall": (_default(PgVectorStore, "recall"), ", ".join(hnsw._PROFILES), None),
}


def test_knobs_table_matches_code() -> None:
    rows = _rows("## 1. Os botões e seus padrões — verificada em CI")
    assert [r[0].strip("`") for r in rows] == list(_KNOBS)
    for name, default, limits, where in rows:
        actual, bounds, invalid = _KNOBS[name.strip("`")]
        assert default == str(actual), name
        assert limits == bounds, name
        if invalid is not None:
            with pytest.raises(ValueError):
                invalid()
        if "env `" in where:  # a variável existe no Settings com o mesmo padrão
            env = where.split("`")[1]
            assert env == name.strip("`").upper()
            assert Settings.model_fields[env.lower()].default == actual


def test_alpha_sweep_matches_fuse_results() -> None:
    rows = _rows("Ordem fundida por `alpha`")
    assert len(rows) == 5
    for alpha, order, top in rows:
        fused = fuse_results(DENSE, SPARSE, alpha=float(alpha))
        assert order.split(", ") == [r.chunk.id for r in fused], alpha
        assert top == f"{fused[0].rrf_score:.6f}", alpha
    tie = fuse_results(DENSE, SPARSE, alpha=0.5)
    assert tie[0].rrf_score == tie[1].rrf_score == 0.016133
    assert "(0.016133)" in TEXT


def test_alpha_extremes_are_the_metric_modes() -> None:
    def mode(alpha: float) -> str:
        return search_mode(HybridSearchInput(query="q", alpha=alpha))

    assert (mode(1.0), mode(0.0), mode(0.3)) == ("dense", "lexical", "hybrid")
    source = inspect.getsource(HybridSearchPipeline)
    assert (
        "if body.alpha == 1.0:\n            dense_results, sparse_results = await run_dense(), []"
        in (source)
    )


def test_k_table_matches_formula() -> None:
    rows = _rows("Efeito para um motor com peso 1")
    assert [int(r[0]) for r in rows] == [10, 30, 60, 120]
    for k, top, gap, ratio in rows:
        n = int(k)
        assert top == f"{1 / (n + 1):.6f}"
        assert gap == f"{1 / (n + 1) - 1 / (n + 2):.6f}"
        assert ratio == f"{(n + 10) / (n + 1):.3f}"
    assert DEFAULT_RRF_K == 60
    assert f"{(DEFAULT_RRF_K + 10) / (DEFAULT_RRF_K + 1) - 1:.1%}".replace(".", ",") in TEXT


def _last_at(rank: int, *, both: bool) -> float:
    """`rrf_score` de quem ficou na posição `rank` da densa (e da esparsa, se `both`)."""
    run = [(f"p{i:03d}", 0.9, i) for i in range(1, rank + 1)]
    dense = [_make(i, s, dense=True, rank=n) for i, s, n in run]
    sparse = [_make(i, s, dense=False, rank=n) for i, s, n in run] if both else []
    return min(r.rrf_score for r in fuse_results(dense, sparse, alpha=0.5))


def test_cutoff_references_match_rrf() -> None:
    k = DEFAULT_RRF_K
    cases = {
        "1º nos dois motores (teto)": (1, True),
        "10º nos dois motores": (10, True),
        "1º num motor só": (1, False),
        "10º num motor só": (10, False),
        "40º num motor só": (40, False),
    }
    rows = _rows("com $k = 60$ e `alpha = 0.5`")
    assert [r[0] for r in rows] == list(cases)
    for label, value in rows:
        rank, both = cases[label]
        expected = _last_at(rank, both=both)
        assert expected == round((1.0 if both else 0.5) / (k + rank), 6), label
        assert float(value) == pytest.approx(expected, abs=1e-6), label
    # As recomendações do texto: 0.0082 só deixa quem os dois motores viram; 0.006 vai até o 23º.
    assert 0.5 / (k + 1) < 0.0082 < 1 / (k + 10)
    assert 0.5 / (k + 23) >= 0.006 > 0.5 / (k + 24)


def test_ef_search_table_matches_code() -> None:
    rows = _rows("`ef_search` por `top_k`")
    mult = pipeline.DEFAULT_CANDIDATE_MULTIPLIER
    assert "max(body.top_k, body.top_k * self._candidate_multiplier)" in inspect.getsource(pipeline)
    for top_k, fetch, fast, balanced, high, filtered in rows:
        fetch_k = min(pipeline.MAX_CANDIDATES, max(int(top_k), int(top_k) * mult))
        assert int(fetch) == fetch_k
        assert [int(fast), int(balanced), int(high)] == [
            ef_search_for(fetch_k, recall=r) for r in ("fast", "balanced", "high")
        ]
        assert int(filtered) == ef_search_for(fetch_k, recall="balanced", filtered=True)


def test_profiles_table_matches_build_params() -> None:
    rows = _rows("Perfis do índice — verificada em CI")
    documented = {name: (int(m), int(ef)) for name, m, ef in rows}
    actual = {name: HnswBuildParams.for_recall(name) for name in hnsw._PROFILES}  # type: ignore[arg-type]
    assert documented == {n: (p.m, p.ef_construction) for n, p in actual.items()}
    assert all(p.ef_construction == 4 * p.m for p in actual.values())


def test_quoted_behaviour_exists_in_code() -> None:
    assert "w * re_s + (1.0 - w) * rrf_s" in inspect.getsource(rerank)
    assert "min_keep" not in inspect.getsource(ScoreThresholdConfig.from_settings)
    for module in ("app.bench.vector_search", "app.evals.gate"):
        assert f"python -m {module}" in TEXT
        importlib.import_module(module)
