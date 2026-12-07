"""Filtro configurável de descarte de chunks com score abaixo do corte mínimo."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.schemas.domain import SearchResult
from app.settings import Settings

ScoreAttr = Literal["rrf_score", "dense_score", "sparse_score"]
ThresholdStage = Literal["dense", "sparse", "rrf", "rerank"]

_VALID_ATTRS = frozenset({"rrf_score", "dense_score", "sparse_score"})
_VALID_STAGES = frozenset({"dense", "sparse", "rrf", "rerank"})


def _check_nonneg(val: float, name: str) -> float:
    if not isinstance(val, int | float) or type(val) is bool or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} deve ser finito >= 0.0, veio {val!r}")
    return float(val)


def _check_unit_opt(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    f = _check_nonneg(val, name)
    if f > 1.0:
        raise ValueError(f"{name} deve estar em [0.0, 1.0], veio {val!r}")
    return f


@dataclass(frozen=True, slots=True)
class ScoreThresholdConfig:
    """Cortes mínimos de relevância por etapa do pipeline (`dense`, `sparse`, `rrf`, `rerank`)."""

    min_vector_score: float = 0.0
    min_sparse_score: float = 0.0
    min_rrf_score: float = 0.0
    min_rerank_score: float | None = None
    min_keep: int = 0

    def __post_init__(self) -> None:
        for attr in ("min_vector_score", "min_sparse_score", "min_rrf_score"):
            object.__setattr__(self, attr, _check_nonneg(getattr(self, attr), attr))
        object.__setattr__(
            self, "min_rerank_score", _check_unit_opt(self.min_rerank_score, "min_rerank_score")
        )
        if type(self.min_keep) is not int or self.min_keep < 0:
            raise ValueError(f"min_keep deve ser inteiro >= 0, veio {self.min_keep!r}")

    @classmethod
    def from_settings(cls, settings: Settings) -> "ScoreThresholdConfig":
        """Constrói configuração a partir das variáveis de ambiente de `Settings`."""
        return cls(
            min_vector_score=settings.min_vector_score,
            min_sparse_score=settings.min_sparse_score,
            min_rrf_score=settings.min_rrf_score,
            min_rerank_score=settings.min_rerank_score,
        )


@dataclass(frozen=True, slots=True)
class ThresholdReport:
    """Resultado do descarte por limiar com contagem e IDs removidos."""

    kept: list[SearchResult]
    dropped_count: int
    dropped_ids: tuple[str, ...]
    stage: ThresholdStage


def filter_by_score(
    results: Sequence[SearchResult],
    min_score: float,
    *,
    score_attr: ScoreAttr = "rrf_score",
    min_keep: int = 0,
    stage: ThresholdStage = "rrf",
) -> ThresholdReport:
    """Descarta resultados abaixo de `min_score` (respeitando `min_keep`) e renumera `rank`."""
    threshold = _check_nonneg(min_score, "min_score")
    if type(min_keep) is not int or min_keep < 0:
        raise ValueError(f"min_keep deve ser inteiro >= 0, veio {min_keep!r}")
    if score_attr not in _VALID_ATTRS:
        raise ValueError(f"score_attr inválido: {score_attr!r}")
    if stage not in _VALID_STAGES:
        raise ValueError(f"stage inválido: {stage!r}")
    if not results:
        return ThresholdReport([], 0, (), stage)

    if threshold == 0.0 and min_keep == 0:
        valid: list[SearchResult] = []
        bad: list[str] = []
        for r in results:
            raw = getattr(r, score_attr)
            if raw is not None and math.isfinite(raw) and raw >= 0.0:
                valid.append(r)
            else:
                bad.append(r.chunk.id)
        if not bad and all(r.rank == i for i, r in enumerate(valid, start=1)):
            return ThresholdReport(list(results), 0, (), stage)
        ranked = [
            r if r.rank == i else r.model_copy(update={"rank": i})
            for i, r in enumerate(valid, start=1)
        ]
        return ThresholdReport(ranked, len(bad), tuple(bad), stage)

    finite: list[SearchResult] = []
    above: list[SearchResult] = []
    for r in results:
        raw = getattr(r, score_attr)
        if raw is None or not math.isfinite(raw):
            continue
        finite.append(r)
        if float(raw) >= threshold:
            above.append(r)

    if len(above) < min_keep:
        chosen = sorted(finite, key=lambda r: (-float(getattr(r, score_attr)), r.rank))[:min_keep]
    else:
        chosen = above

    kept_refs = {id(r) for r in chosen}
    dropped = tuple(r.chunk.id for r in results if id(r) not in kept_refs)
    reranked = [
        r if r.rank == i else r.model_copy(update={"rank": i})
        for i, r in enumerate(chosen, start=1)
    ]
    return ThresholdReport(reranked, len(dropped), dropped, stage)


class ScoreThresholdFilter:
    """Aplica `ScoreThresholdConfig` em cada estágio da busca híbrida."""

    def __init__(self, config: ScoreThresholdConfig | None = None) -> None:
        self.config = config if config is not None else ScoreThresholdConfig()

    def filter_dense(
        self, results: Sequence[SearchResult], *, min_score: float | None = None
    ) -> ThresholdReport:
        cut = self.config.min_vector_score if min_score is None else min_score
        return filter_by_score(results, cut, score_attr="dense_score", stage="dense")

    def filter_sparse(
        self, results: Sequence[SearchResult], *, min_score: float | None = None
    ) -> ThresholdReport:
        cut = self.config.min_sparse_score if min_score is None else min_score
        return filter_by_score(results, cut, score_attr="sparse_score", stage="sparse")

    def filter_rrf(
        self, results: Sequence[SearchResult], *, min_score: float | None = None
    ) -> ThresholdReport:
        cut = self.config.min_rrf_score if min_score is None else min_score
        return filter_by_score(
            results, cut, score_attr="rrf_score", min_keep=self.config.min_keep, stage="rrf"
        )

    def filter_rerank(
        self, results: Sequence[SearchResult], *, min_score: float | None = None
    ) -> ThresholdReport:
        cut = (
            self.config.min_rerank_score
            if min_score is None
            else _check_unit_opt(min_score, "min_score")
        )
        if cut is None:
            return ThresholdReport(list(results), 0, (), "rerank")
        return filter_by_score(
            results, cut, score_attr="rrf_score", min_keep=self.config.min_keep, stage="rerank"
        )
