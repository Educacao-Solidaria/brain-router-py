"""Módulo de algoritmos de busca e fusão para o motor RAG."""

from app.search.engine import RRFEngine, fuse_results
from app.search.expansion import ExpandedQuery, QueryExpander, expand_query
from app.search.pipeline import HybridSearchPipeline
from app.search.rrf import (
    RankedCandidate,
    RRFConfig,
    RRFMergedResult,
    compute_rrf,
)

__all__ = [
    "ExpandedQuery",
    "HybridSearchPipeline",
    "QueryExpander",
    "RRFConfig",
    "RRFEngine",
    "RRFMergedResult",
    "RankedCandidate",
    "compute_rrf",
    "expand_query",
    "fuse_results",
]
