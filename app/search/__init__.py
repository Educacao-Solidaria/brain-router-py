"""Módulo de algoritmos de busca e fusão para o motor RAG."""

from app.search.compressor import (
    CompressedChunk,
    CompressionStats,
    CompressorConfig,
    ContextCompressor,
    compress_results,
    compress_text,
)
from app.search.engine import RRFEngine, fuse_results
from app.search.expansion import ExpandedQuery, QueryExpander, expand_query
from app.search.pipeline import HybridSearchPipeline
from app.search.rerank import RerankConfig, RerankPipeline, rerank_rrf_results
from app.search.router import (
    IntentCategory,
    RouteDecision,
    RouterConfig,
    RouteTarget,
    SemanticRouter,
    route_query,
)
from app.search.rrf import (
    RankedCandidate,
    RRFConfig,
    RRFMergedResult,
    compute_rrf,
)
from app.search.threshold import (
    ScoreThresholdConfig,
    ScoreThresholdFilter,
    ThresholdReport,
    filter_by_score,
)
from app.search.window import (
    ChunkWindowReader,
    WindowConfig,
    WindowContextExpander,
    expand_window_context,
)

__all__ = [
    "ChunkWindowReader",
    "CompressedChunk",
    "CompressionStats",
    "CompressorConfig",
    "ContextCompressor",
    "ExpandedQuery",
    "HybridSearchPipeline",
    "IntentCategory",
    "QueryExpander",
    "RRFConfig",
    "RRFEngine",
    "RRFMergedResult",
    "RankedCandidate",
    "RerankConfig",
    "RerankPipeline",
    "RouteDecision",
    "RouteTarget",
    "RouterConfig",
    "ScoreThresholdConfig",
    "ScoreThresholdFilter",
    "SemanticRouter",
    "ThresholdReport",
    "WindowConfig",
    "WindowContextExpander",
    "compress_results",
    "compress_text",
    "compute_rrf",
    "expand_query",
    "expand_window_context",
    "filter_by_score",
    "fuse_results",
    "rerank_rrf_results",
    "route_query",
]
