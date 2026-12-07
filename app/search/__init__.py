"""Módulo de algoritmos de busca e fusão para o motor RAG."""

from app.search.engine import RRFEngine, fuse_results
from app.search.rrf import (
    RankedCandidate,
    RRFConfig,
    RRFMergedResult,
    compute_rrf,
)

__all__ = [
    "RRFConfig",
    "RRFEngine",
    "RRFMergedResult",
    "RankedCandidate",
    "compute_rrf",
    "fuse_results",
]
