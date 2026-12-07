"""Módulo de avaliação e métricas de qualidade de RAG."""

from app.evals.context import (
    ChunkRelevanceVerdict,
    ContextEvalConfig,
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
)
from app.evals.dataset import generate_dataset as generate_dataset_samples
from app.evals.faithfulness import (
    ChatJudge,
    ClaimVerdict,
    FaithfulnessConfig,
    LLMFaithfulnessEvaluator,
    extract_claims,
)
from app.evals.hallucination import (
    HallucinationConfig,
    HallucinationDetector,
    HallucinationReport,
    HallucinationVerdict,
    SentenceFinding,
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
    "ChunkRelevanceVerdict",
    "ClaimVerdict",
    "ContextEvalConfig",
    "ContextPrecisionEvaluator",
    "ContextRecallEvaluator",
    "ContextRelevanceEvaluator",
    "EvalInput",
    "EvalOutput",
    "FaithfulnessConfig",
    "FaithfulnessEvaluator",
    "HallucinationConfig",
    "HallucinationDetector",
    "HallucinationReport",
    "HallucinationVerdict",
    "LLMFaithfulnessEvaluator",
    "LLMRelevanceEvaluator",
    "RelevanceConfig",
    "RelevanceVerdict",
    "SentenceFinding",
    "extract_claims",
    "generate_dataset_samples",
]
