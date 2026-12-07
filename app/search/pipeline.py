"""Pipeline integrado de busca híbrida (`HybridSearchPipeline`): dense + sparse + RRF.

Conecta sanitização de entrada (`sanitize_text`), embedding da consulta (`BaseEmbeddingClient`),
busca paralela vetorial (`BaseVectorStore`) e textual (`BaseTextSearch`), fusão (`RRFEngine`)
e reranking opcional (`BaseRerankerClient`), implementando diretamente o contrato `SearchHandler`.
"""

import asyncio
import inspect
import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from app.clients.interfaces import BaseEmbeddingClient, BaseRerankerClient
from app.errors.exceptions import EmbeddingServiceError
from app.log import get_logger
from app.perf import timed
from app.sanitize import sanitize_text
from app.schemas.domain import SearchResult
from app.schemas.mcp import HybridSearchInput, HybridSearchOutput
from app.search.engine import RRFEngine
from app.search.expansion import QueryExpander
from app.search.fallback import DEGRADED
from app.search.rerank import RerankConfig, RerankPipeline
from app.search.threshold import ScoreThresholdConfig, ScoreThresholdFilter
from app.search.window import WindowContextExpander
from app.storage.filters import SearchFilters
from app.storage.interfaces import BaseTextSearch, BaseVectorStore
from app.storage.tenancy import filter_results_by_tenant, resolve_tenant
from app.telemetry_bridge import TelemetryBridge

DEFAULT_CANDIDATE_MULTIPLIER = 2
DEFAULT_RERANK_CANDIDATES = 20
MAX_CANDIDATES = 100

log = get_logger(__name__)


def _accepts_filters(fn: Callable[..., Any]) -> bool:
    try:
        return "filters" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _filter_results(results: list[SearchResult], filters: SearchFilters) -> list[SearchResult]:
    kept = [r for r in results if filters.matches_chunk(r.chunk)]
    return [r.model_copy(update={"rank": i}) for i, r in enumerate(kept, start=1)]


def _merge_rerank_config(cfg: RerankConfig, tcfg: ScoreThresholdConfig) -> RerankConfig:
    if (cfg.min_score is None and tcfg.min_rerank_score is not None) or (
        cfg.min_keep == 0 and tcfg.min_keep > 0
    ):
        return replace(
            cfg,
            min_score=tcfg.min_rerank_score if cfg.min_score is None else cfg.min_score,
            min_keep=tcfg.min_keep if cfg.min_keep == 0 else cfg.min_keep,
        )
    return cfg


class HybridSearchPipeline:
    """Orquestra busca densa e esparsa em paralelo, fusão RRF e reranking opcional."""

    def __init__(
        self,
        *,
        vector_store: BaseVectorStore,
        text_search: BaseTextSearch,
        embedder: BaseEmbeddingClient,
        rrf: RRFEngine | None = None,
        reranker: BaseRerankerClient | RerankPipeline | None = None,
        rerank_config: RerankConfig | None = None,
        expander: QueryExpander | None = None,
        expansion_weight: float = 0.5,
        collection: str = "default",
        candidate_multiplier: int = DEFAULT_CANDIDATE_MULTIPLIER,
        min_vector_score: float = 0.0,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        fallback_on_embedding_error: bool = False,
        window_expander: WindowContextExpander | None = None,
        require_tenant: bool = False,
        threshold_config: ScoreThresholdConfig | None = None,
        telemetry: TelemetryBridge | None = None,
    ) -> None:
        if not isinstance(collection, str) or not collection.strip() or "\x00" in collection:
            raise ValueError("collection inválida ou vazia")
        if type(candidate_multiplier) is not int or candidate_multiplier < 1:
            raise ValueError(f"candidate_multiplier deve ser >= 1, veio {candidate_multiplier!r}")
        if (
            not isinstance(min_vector_score, int | float)
            or type(min_vector_score) is bool
            or not math.isfinite(min_vector_score)
        ):
            raise ValueError(f"min_vector_score deve ser finito, veio {min_vector_score!r}")
        if (
            not isinstance(expansion_weight, int | float)
            or type(expansion_weight) is bool
            or not math.isfinite(expansion_weight)
            or not 0.0 <= float(expansion_weight) <= 1.0
        ):
            raise ValueError(f"expansion_weight deve estar em [0, 1], veio {expansion_weight!r}")
        if type(rerank_candidates) is not int or rerank_candidates < 1:
            raise ValueError(f"rerank_candidates deve ser >= 1, veio {rerank_candidates!r}")

        self._vector_store = vector_store
        self._text_search = text_search
        self._embedder = embedder
        self._rrf = rrf if rrf is not None else RRFEngine()
        tcfg = threshold_config if threshold_config is not None else ScoreThresholdConfig()
        if reranker is None:
            self._reranker: RerankPipeline | None = None
        elif isinstance(reranker, RerankPipeline):
            merged = _merge_rerank_config(reranker.config, tcfg)
            self._reranker = (
                reranker
                if merged is reranker.config
                else RerankPipeline(reranker._reranker, merged)
            )
        else:
            cfg = (
                _merge_rerank_config(rerank_config, tcfg)
                if rerank_config is not None
                else RerankConfig(
                    candidates=rerank_candidates,
                    min_score=tcfg.min_rerank_score,
                    min_keep=tcfg.min_keep,
                )
            )
            self._reranker = RerankPipeline(reranker, cfg)
        self._expander = expander
        self._expansion_weight = float(expansion_weight)
        self._collection = collection
        self._candidate_multiplier = candidate_multiplier
        self._min_vector_score = max(float(min_vector_score), tcfg.min_vector_score)
        self._threshold = ScoreThresholdFilter(tcfg)
        self._rerank_candidates = (
            max(rerank_candidates, self._reranker.config.candidates)
            if self._reranker is not None
            else rerank_candidates
        )
        self._fallback_on_embedding_error = bool(fallback_on_embedding_error)
        self._window_expander = window_expander
        self._require_tenant = bool(require_tenant)
        self._telemetry = telemetry
        self._vector_accepts_filters = _accepts_filters(vector_store.search_vector)
        self._text_accepts_filters = _accepts_filters(text_search.search_text)

    @timed("search.hybrid")
    async def search(
        self, body: HybridSearchInput, *, collection: str | None = None
    ) -> HybridSearchOutput:
        """Executa o fluxo completo de busca híbrida para `body`."""
        target = collection if collection is not None else self._collection
        if not isinstance(target, str) or not target.strip() or "\x00" in target:
            raise ValueError("collection inválida ou vazia")

        eff_tenant = resolve_tenant(body.tenant_id, require=self._require_tenant)
        scoped_body = (
            body.model_copy(update={"tenant_id": eff_tenant})
            if eff_tenant != body.tenant_id
            else body
        )
        filters = SearchFilters.from_search_input(scoped_body)
        started = time.perf_counter()
        clean_query = sanitize_text(body.query).strip()
        mode = "dense" if body.alpha == 1.0 else ("lexical" if body.alpha == 0.0 else "hybrid")
        tel = self._telemetry
        s_ctx = (
            tel.span(target, mode=mode, top_k=body.top_k, alpha=body.alpha)
            if tel
            else nullcontext(None)
        )
        with s_ctx as sp:
            if tel is not None:
                tel.stage(
                    "started",
                    collection=target,
                    mode=mode,
                    top_k=body.top_k,
                    alpha=body.alpha,
                    has_filters=filters is not None,
                    query_chars=len(clean_query),
                )
            try:
                out, degraded = await self._search_body(
                    body, target, eff_tenant, filters, started, clean_query
                )
            except Exception as exc:
                if tel is not None:
                    tel.stage(
                        "failed",
                        collection=target,
                        mode=mode,
                        error_type=type(exc).__qualname__,
                        duration_ms=(time.perf_counter() - started) * 1000,
                    )
                raise
            if sp is not None and sp.is_recording():
                sp.set_attribute("brain_router.search.results", len(out.results))
                sp.set_attribute("brain_router.search.degraded", degraded)
            if tel is not None:
                eff_m = "lexical" if degraded else mode
                tel.stage(
                    "completed",
                    collection=target,
                    mode=eff_m,
                    degraded=degraded,
                    total_found=out.total_found,
                    results=out.results,
                    duration_ms=out.execution_time_ms,
                )
            return out

    async def _search_body(
        self,
        body: HybridSearchInput,
        target: str,
        eff_tenant: str | None,
        filters: SearchFilters | None,
        started: float,
        clean_query: str,
    ) -> tuple[HybridSearchOutput, bool]:
        if not clean_query:
            ms = round((time.perf_counter() - started) * 1000, 3)
            return HybridSearchOutput(
                query=body.query, results=[], total_found=0, execution_time_ms=ms
            ), False

        fetch_k = min(MAX_CANDIDATES, max(body.top_k, body.top_k * self._candidate_multiplier))
        if self._reranker is not None:
            fetch_k = min(MAX_CANDIDATES, max(fetch_k, self._rerank_candidates))
        use_mem_v = filters is not None and not self._vector_accepts_filters
        use_mem_t = filters is not None and not self._text_accepts_filters
        dense_k = MAX_CANDIDATES if use_mem_v else fetch_k
        sparse_k = MAX_CANDIDATES if use_mem_t else fetch_k

        sparse_queries = [clean_query]
        if self._expander is not None and self._expansion_weight > 0.0 and body.alpha < 1.0:
            sparse_queries = list(self._expander.expand(clean_query).variants)

        dense_degraded = False

        async def run_dense() -> list[SearchResult]:
            nonlocal dense_degraded
            try:
                vector = await self._embedder.embed_query(clean_query)
            except EmbeddingServiceError as exc:
                if not self._fallback_on_embedding_error or body.alpha >= 1.0:
                    raise
                log.warning("search.dense_degraded", reason=exc.message)
                dense_degraded = True
                if self._telemetry is not None:
                    self._telemetry.stage(
                        "fallback",
                        collection=target,
                        mode="lexical",
                        reason_code=type(exc).__name__,
                    )
                return []
            kw: dict[str, Any] = {"limit": dense_k, "min_score": self._min_vector_score}
            if filters is not None and self._vector_accepts_filters:
                kw["filters"] = filters
            res = await self._vector_store.search_vector(target, vector, **kw)
            if filters is not None and not self._vector_accepts_filters:
                res = _filter_results(res, filters)
            if self._min_vector_score > 0.0 and res:
                res = self._threshold.filter_dense(res, min_score=self._min_vector_score).kept
            return res

        async def run_one_sparse(q_text: str) -> list[SearchResult]:
            kw: dict[str, Any] = {"limit": sparse_k}
            if filters is not None and self._text_accepts_filters:
                kw["filters"] = filters
            res = await self._text_search.search_text(target, q_text, **kw)
            if filters is not None and not self._text_accepts_filters:
                res = _filter_results(res, filters)
            if self._threshold.config.min_sparse_score > 0.0:
                res = self._threshold.filter_sparse(res).kept
            return res

        async def run_sparse() -> list[SearchResult]:
            if len(sparse_queries) == 1:
                return await run_one_sparse(sparse_queries[0])
            lists = await asyncio.gather(*(run_one_sparse(q) for q in sparse_queries))
            runs = {f"q{i}": lst for i, lst in enumerate(lists) if lst}
            if not runs:
                return []
            weights = {name: 1.0 if name == "q0" else self._expansion_weight for name in runs}
            return self._rrf.fuse_many(runs, weights=weights, top_k=sparse_k, min_rrf_score=0.0)

        if body.alpha == 1.0:
            dense_results, sparse_results = await run_dense(), []
        elif body.alpha == 0.0:
            dense_results, sparse_results = [], await run_sparse()
        else:
            dense_results, sparse_results = await asyncio.gather(run_dense(), run_sparse())

        if dense_degraded:
            DEGRADED.set("lexical")
        effective_alpha = 0.0 if dense_degraded else body.alpha
        rrf_cut = max(
            getattr(self._rrf, "min_rrf_score", 0.0), self._threshold.config.min_rrf_score
        )
        if rrf_cut > 0.0:
            fused_all = self._rrf.fuse(
                dense_results, sparse_results, alpha=effective_alpha, min_rrf_score=0.0
            )
            fused_all = self._threshold.filter_rrf(fused_all, min_score=rrf_cut).kept
        else:
            fused_all = self._rrf.fuse(dense_results, sparse_results, alpha=effective_alpha)
        total_found = len(fused_all)
        if self._telemetry is not None:
            self._telemetry.stage(
                "retrieval",
                collection=target,
                dense_count=len(dense_results),
                sparse_count=len(sparse_results),
                fused_count=total_found,
                degraded=dense_degraded,
                duration_ms=(time.perf_counter() - started) * 1000,
            )

        if self._reranker is not None and fused_all:
            re_t0 = time.perf_counter()
            results = await self._reranker.rerank_results(clean_query, fused_all, top_k=body.top_k)
            if self._telemetry is not None:
                self._telemetry.stage(
                    "rerank",
                    collection=target,
                    input_count=len(fused_all),
                    output_count=len(results),
                    duration_ms=(time.perf_counter() - re_t0) * 1000,
                )
            rcfg = self._reranker.config
            if (
                rcfg.min_score is not None
                and rcfg.max_per_document is None
                and len(fused_all) <= max(body.top_k, rcfg.candidates)
                and len(results) < body.top_k
            ):
                total_found = len(results)
        else:
            results = fused_all[: body.top_k]

        if self._window_expander is not None and results:
            results = await self._window_expander.expand_results(
                results, collection=target, tenant_id=eff_tenant
            )
        results = filter_results_by_tenant(results, eff_tenant)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        out = HybridSearchOutput(
            query=body.query, results=results, total_found=total_found, execution_time_ms=elapsed_ms
        )
        return out, dense_degraded

    async def __call__(self, body: HybridSearchInput) -> HybridSearchOutput:
        return await self.search(body)
