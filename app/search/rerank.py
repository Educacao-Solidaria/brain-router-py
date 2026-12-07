"""Pipeline de reranking para refinar os candidatos ranqueados pelo RRF."""

import asyncio
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.clients.interfaces import BaseRerankerClient
from app.errors.exceptions import RerankServiceError
from app.log import get_logger
from app.sanitize import sanitize_text
from app.schemas.domain import SearchResult
from app.search.dedup import min_max_normalize

log = get_logger(__name__)


@runtime_checkable
class _StrictRanker(Protocol):
    async def rank(
        self, query: str, documents: list[str], *, top_n: int
    ) -> list[tuple[int, float]]: ...


def _check_int(val: int, name: str, lo: int) -> int:
    if type(val) is not int or val < lo:
        raise ValueError(f"{name} deve ser inteiro >= {lo}, veio {val!r}")
    return val


def _check_unit(val: float, name: str) -> float:
    if not isinstance(val, int | float) or type(val) is bool or not math.isfinite(val):
        raise ValueError(f"{name} deve ser finito, veio {val!r}")
    if not 0.0 <= float(val) <= 1.0:
        raise ValueError(f"{name} deve estar em [0.0, 1.0], veio {val!r}")
    return float(val)


@dataclass(frozen=True, slots=True)
class RerankConfig:
    """Configuração do refinamento pós-RRF com cross-encoder e filtros."""

    candidates: int = 20
    rerank_weight: float = 1.0
    min_score: float | None = None
    min_keep: int = 0
    max_per_document: int | None = None
    timeout_seconds: float | None = None
    fallback_on_error: bool = True
    observe_metrics: bool = False

    def __post_init__(self) -> None:
        _check_int(self.candidates, "candidates", 1)
        _check_unit(self.rerank_weight, "rerank_weight")
        if self.min_score is not None:
            _check_unit(self.min_score, "min_score")
        _check_int(self.min_keep, "min_keep", 0)
        if self.max_per_document is not None:
            _check_int(self.max_per_document, "max_per_document", 1)
        if self.timeout_seconds is not None and (
            not isinstance(self.timeout_seconds, int | float)
            or type(self.timeout_seconds) is bool
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError(f"timeout_seconds deve ser > 0, veio {self.timeout_seconds!r}")


class RerankPipeline:
    """Refina resultados do RRF via cross-encoder, blend de scores, limiar e diversidade."""

    def __init__(self, reranker: BaseRerankerClient, config: RerankConfig | None = None) -> None:
        if not isinstance(reranker, BaseRerankerClient):
            raise TypeError(
                f"reranker deve herdar BaseRerankerClient, veio {type(reranker).__name__}"
            )
        self._reranker = reranker
        self.config = config if config is not None else RerankConfig()

    async def _score_pool(self, query: str, pool: list[SearchResult]) -> list[tuple[str, float]]:
        chunks = [r.chunk for r in pool]
        if isinstance(self._reranker, _StrictRanker):
            ranked = await self._reranker.rank(
                query, [c.content for c in chunks], top_n=len(chunks)
            )
            return [(pool[idx].chunk.id, float(score)) for idx, score in ranked]
        started = time.perf_counter()
        try:
            reranked = await self._reranker.rerank(query, chunks, top_n=len(chunks))
        finally:
            if self.config.observe_metrics:
                from app.metrics import RERANK_DURATION

                RERANK_DURATION.observe(time.perf_counter() - started)
        pairs = [(r.chunk.id, float(r.rrf_score)) for r in reranked if math.isfinite(r.rrf_score)]
        if self.config.observe_metrics:
            from app.metrics import RESULT_SCORE

            for _, s in pairs:
                RESULT_SCORE.observe(min(1.0, max(0.0, s)))
        return pairs

    def _diversify_and_slice(self, items: list[SearchResult], top_k: int) -> list[SearchResult]:
        cap = self.config.max_per_document
        if cap is not None:
            counts: dict[str, int] = {}
            kept: list[SearchResult] = []
            for item in items:
                n = counts.get(item.chunk.document_id, 0)
                if n < cap:
                    counts[item.chunk.document_id] = n + 1
                    kept.append(item)
            items = kept
        return [r.model_copy(update={"rank": i}) for i, r in enumerate(items[:top_k], start=1)]

    async def rerank_results(
        self, query: str, results: Sequence[SearchResult], *, top_k: int | None = None
    ) -> list[SearchResult]:
        """Reordena `results` do RRF aplicando blend, corte por score e diversidade."""
        if top_k is not None:
            _check_int(top_k, "top_k", 1)
        if not results:
            return []
        limit = len(results) if top_k is None else top_k
        cfg = self.config
        pool = list(results[: max(limit, cfg.candidates)])
        clean_q = sanitize_text(query).strip()
        if not clean_q or cfg.rerank_weight == 0.0:
            return self._diversify_and_slice(pool, limit)

        try:
            if cfg.timeout_seconds is not None:
                async with asyncio.timeout(cfg.timeout_seconds):
                    pairs = await self._score_pool(clean_q, pool)
            else:
                pairs = await self._score_pool(clean_q, pool)
        except (RerankServiceError, TimeoutError) as exc:
            if not cfg.fallback_on_error:
                raise
            log.warning("rerank_pipeline.fallback", reason=type(exc).__name__, candidates=len(pool))
            return self._diversify_and_slice(pool, limit)

        score_map = dict(pairs)
        raw_re = [score_map.get(r.chunk.id, 0.0) for r in pool]
        if cfg.rerank_weight < 1.0:
            all_unit = all(0.0 <= s <= 1.0 for s in raw_re)
            norm_re = raw_re if all_unit else min_max_normalize(raw_re)
            norm_rrf = min_max_normalize([r.rrf_score for r in pool])
            w = cfg.rerank_weight
            blended = [
                round(w * re_s + (1.0 - w) * rrf_s, 6)
                for re_s, rrf_s in zip(norm_re, norm_rrf, strict=True)
            ]
        else:
            blended = [round(s, 6) for s in raw_re]

        order_map = {r.chunk.id: idx for idx, r in enumerate(pool)}
        scored = [
            r.model_copy(update={"rrf_score": s})
            for r, s in zip(pool, blended, strict=True)
            if r.chunk.id in score_map or cfg.rerank_weight < 1.0
        ]
        scored.sort(key=lambda r: (-r.rrf_score, order_map[r.chunk.id]))

        if cfg.min_score is not None:
            above = [r for r in scored if r.rrf_score >= cfg.min_score]
            scored = above if len(above) >= cfg.min_keep else scored[: cfg.min_keep]
        return self._diversify_and_slice(scored, limit)

    async def __call__(
        self, query: str, results: Sequence[SearchResult], *, top_k: int | None = None
    ) -> list[SearchResult]:
        return await self.rerank_results(query, results, top_k=top_k)


async def rerank_rrf_results(
    query: str,
    results: Sequence[SearchResult],
    reranker: BaseRerankerClient,
    *,
    top_k: int | None = None,
    config: RerankConfig | None = None,
) -> list[SearchResult]:
    """Atalho funcional para refinar uma lista do RRF via `RerankPipeline`."""
    return await RerankPipeline(reranker, config).rerank_results(query, results, top_k=top_k)
