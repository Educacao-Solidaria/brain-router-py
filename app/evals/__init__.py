"""Módulo de avaliação e métricas de qualidade de RAG."""

from app.evals.benchmark import (
    BenchmarkReport,
    LabeledCase,
    MetricAccuracy,
    build_benchmark,
    run_benchmark,
)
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
from app.evals.reporter import (
    ComparisonReport,
    DeltaStatus,
    EvalReporter,
    EvalRunRecord,
    MetricDelta,
    MetricSummary,
    ReportConfig,
)

__all__ = [
    "run_benchmark",
    "build_benchmark",
    "MetricAccuracy",
    "LabeledCase",
    "BenchmarkReport",
    "AnswerRelevanceEvaluator",
    "BaseEvaluator",
    "ChatJudge",
    "ChunkRelevanceVerdict",
    "ClaimVerdict",
    "ComparisonReport",
    "ContextEvalConfig",
    "ContextPrecisionEvaluator",
    "ContextRecallEvaluator",
    "ContextRelevanceEvaluator",
    "DeltaStatus",
    "EvalInput",
    "EvalOutput",
    "EvalReporter",
    "EvalRunRecord",
    "FaithfulnessConfig",
    "FaithfulnessEvaluator",
    "HallucinationConfig",
    "HallucinationDetector",
    "HallucinationReport",
    "HallucinationVerdict",
    "LLMFaithfulnessEvaluator",
    "LLMRelevanceEvaluator",
    "MetricDelta",
    "MetricSummary",
    "RelevanceConfig",
    "RelevanceVerdict",
    "ReportConfig",
    "SentenceFinding",
    "extract_claims",
    "generate_dataset_samples",
]
