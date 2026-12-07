"""Módulo de avaliação e métricas de qualidade de RAG."""

from app.evals.faithfulness import (
    ChatJudge,
    ClaimVerdict,
    FaithfulnessConfig,
    LLMFaithfulnessEvaluator,
    extract_claims,
)
from app.evals.interfaces import BaseEvaluator, EvalInput, EvalOutput
from app.evals.metrics import (
    AnswerRelevanceEvaluator,
    ContextRelevanceEvaluator,
    FaithfulnessEvaluator,
)
from app.evals.relevance import (
    LLMRelevanceEvaluator,
    RelevanceConfig,
    RelevanceVerdict,
)

__all__ = [
    "AnswerRelevanceEvaluator",
    "BaseEvaluator",
    "ChatJudge",
    "ClaimVerdict",
    "ContextRelevanceEvaluator",
    "EvalInput",
    "EvalOutput",
    "FaithfulnessConfig",
    "FaithfulnessEvaluator",
    "LLMFaithfulnessEvaluator",
    "LLMRelevanceEvaluator",
    "RelevanceConfig",
    "RelevanceVerdict",
    "extract_claims",
]
