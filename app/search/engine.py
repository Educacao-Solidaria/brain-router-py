"""Motor completo de Reciprocal Rank Fusion (`RRFEngine`) para buscas dense + sparse.

Integra `compute_rrf` (`app.search.rrf`) com `deduplicate` e `min_max_normalize`
(`app.search.dedup`), convertendo listas de `SearchResult` dos motores vetorial e textual
em um ranking único, deduplicado, ponderado por `alpha` e pronto para o pipeline híbrido.
"""

import math
from collections.abc import Mapping, Sequence

from app.schemas.domain import Chunk, SearchResult
from app.search.dedup import deduplicate, min_max_normalize
from app.search.rrf import RankedCandidate, RRFConfig, compute_rrf
from app.search.threshold import _check_nonneg, filter_by_score

DEFAULT_RRF_K = 60


def _check_unit_float(value: float, name: str) -> float:
    if not isinstance(value, int | float) or type(value) is bool or not math.isfinite(value):
        raise ValueError(f"{name} deve ser numérico e finito, veio {value!r}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} deve estar em [0.0, 1.0], veio {value!r}")
    return float(value)


def _check_positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} deve ser inteiro >= 1, veio {value!r}")
    return value


class RRFEngine:
    """Combina rankings `dense` e `sparse` (ou múltiplos runs) via RRF + deduplicação."""

    def __init__(
        self,
        *,
        k: int = DEFAULT_RRF_K,
        deduplicate_results: bool = True,
        min_overlap: float = 0.5,
        normalize_rrf: bool = False,
        min_rrf_score: float = 0.0,
    ) -> None:
        self.k = _check_positive_int(k, "k")
        self.deduplicate_results = bool(deduplicate_results)
        self.min_overlap = _check_unit_float(min_overlap, "min_overlap")
        self.normalize_rrf = bool(normalize_rrf)
        self.min_rrf_score = _check_nonneg(min_rrf_score, "min_rrf_score")

    def fuse(
        self,
        dense_results: Sequence[SearchResult],
        sparse_results: Sequence[SearchResult],
        *,
        alpha: float = 0.5,
        top_k: int | None = None,
        min_rrf_score: float | None = None,
    ) -> list[SearchResult]:
        """Combina resultados densos e esparsos usando `alpha` (`1.0` denso, `0.0` esparso)."""
        alpha_val = _check_unit_float(alpha, "alpha")
        runs: dict[str, Sequence[SearchResult]] = {}
        weights: dict[str, float] = {}
        if alpha_val > 0.0:
            runs["dense"] = dense_results
            weights["dense"] = alpha_val
        if alpha_val < 1.0:
            runs["sparse"] = sparse_results
            weights["sparse"] = 1.0 - alpha_val
        return self.fuse_many(runs, weights=weights, top_k=top_k, min_rrf_score=min_rrf_score)

    def fuse_many(
        self,
        runs: Mapping[str, Sequence[SearchResult]],
        *,
        weights: Mapping[str, float] | None = None,
        top_k: int | None = None,
        min_rrf_score: float | None = None,
    ) -> list[SearchResult]:
        """Funde múltiplos rankings nomeados preservando `dense_score` e `sparse_score`."""
        if top_k is not None:
            _check_positive_int(top_k, "top_k")
        if min_rrf_score is not None:
            _check_nonneg(min_rrf_score, "min_rrf_score")
        if not runs:
            return []

        weight_map: dict[str, float] = {}
        for name in runs:
            w = 1.0 if weights is None else weights.get(name, 1.0)
            if not isinstance(w, int | float) or type(w) is bool or not math.isfinite(w) or w < 0.0:
                raise ValueError(f"peso inválido para {name!r}: {w!r}")
            weight_map[name] = float(w)

        chunks_by_id: dict[str, Chunk] = {}
        dense_scores: dict[str, float] = {}
        sparse_scores: dict[str, float] = {}
        ranked_runs: dict[str, list[RankedCandidate[Chunk]]] = {}

        for system, items in runs.items():
            seen_in_system: set[str] = set()
            candidates: list[RankedCandidate[Chunk]] = []
            for item in items:
                cid = item.chunk.id
                if cid in seen_in_system:
                    continue
                seen_in_system.add(cid)
                chunks_by_id.setdefault(cid, item.chunk)
                if item.dense_score is not None and math.isfinite(item.dense_score):
                    dense_scores.setdefault(cid, float(item.dense_score))
                if item.sparse_score is not None and math.isfinite(item.sparse_score):
                    sparse_scores.setdefault(cid, float(item.sparse_score))
                raw_score = (
                    item.dense_score
                    if system == "dense" and item.dense_score is not None
                    else item.sparse_score
                    if system == "sparse" and item.sparse_score is not None
                    else item.rrf_score
                )
                candidates.append(
                    RankedCandidate[Chunk](
                        id=cid,
                        rank=len(candidates) + 1,
                        score=raw_score,
                        payload=item.chunk,
                    )
                )
            if candidates and weight_map[system] > 0.0:
                ranked_runs[system] = candidates

        if not ranked_runs:
            return []

        merged = compute_rrf(ranked_runs, RRFConfig(k=self.k, weights=weight_map))
        results = [
            SearchResult(
                chunk=m.payload or chunks_by_id[m.id],
                dense_score=dense_scores.get(m.id),
                sparse_score=sparse_scores.get(m.id),
                rrf_score=m.rrf_score,
                rank=m.rank,
            )
            for m in merged
        ]

        if self.deduplicate_results:
            results = deduplicate(results, min_overlap=self.min_overlap)

        results.sort(key=lambda r: (-r.rrf_score, r.chunk.id))
        if self.normalize_rrf and results:
            normed = min_max_normalize([r.rrf_score for r in results])
            results = [
                r.model_copy(update={"rrf_score": round(s, 6), "rank": idx})
                for idx, (r, s) in enumerate(zip(results, normed, strict=True), start=1)
            ]
        else:
            results = [r.model_copy(update={"rank": idx}) for idx, r in enumerate(results, start=1)]

        cut = self.min_rrf_score if min_rrf_score is None else min_rrf_score
        if cut > 0.0 and results:
            results = filter_by_score(results, cut, score_attr="rrf_score", stage="rrf").kept
        return results[:top_k] if top_k is not None else results


def fuse_results(
    dense_results: Sequence[SearchResult],
    sparse_results: Sequence[SearchResult],
    *,
    alpha: float = 0.5,
    k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
    deduplicate_results: bool = True,
    min_overlap: float = 0.5,
    normalize_rrf: bool = False,
    min_rrf_score: float = 0.0,
) -> list[SearchResult]:
    """Atalho funcional para combinar listas `dense` e `sparse` com `RRFEngine`."""
    engine = RRFEngine(
        k=k,
        deduplicate_results=deduplicate_results,
        min_overlap=min_overlap,
        normalize_rrf=normalize_rrf,
        min_rrf_score=min_rrf_score,
    )
    return engine.fuse(dense_results, sparse_results, alpha=alpha, top_k=top_k)
