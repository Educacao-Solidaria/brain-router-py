"""Tool MCP `run_eval` para disparo de suítes de avaliação de qualidade sob demanda."""

import asyncio
import math
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from statistics import fmean

from app.clients.interfaces import BaseEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.evals import (
    BaseEvaluator,
    ChatJudge,
    ContextEvalConfig,
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
    EvalInput,
    FaithfulnessConfig,
    LLMFaithfulnessEvaluator,
    LLMRelevanceEvaluator,
    RelevanceConfig,
    generate_dataset_samples,
)
from app.log import get_logger
from app.mcp.server import FastMCPServer
from app.perf import timed
from app.sanitize import sanitize_text
from app.schemas.domain import Chunk
from app.schemas.mcp import EvalMetric, EvalMetricName, EvalRunInput, EvalRunOutput
from app.storage.interfaces import InMemoryVectorStore

RUN_EVAL_TOOL = "run_eval"
RUN_EVAL_DESCRIPTION = (
    "Executa suítes de avaliação de qualidade RAG (faithfulness, relevance, "
    "context_precision, context_recall ou dataset_gate) sob demanda."
)
DEFAULT_EVAL_TIMEOUT_SECONDS = 30.0
DEFAULT_GATE_THRESHOLD = 0.85
ALL_METRICS: tuple[EvalMetricName, ...] = (
    "faithfulness",
    "relevance",
    "context_precision",
    "context_recall",
)

EvalHandler = Callable[[EvalRunInput], Awaitable[EvalRunOutput]]
log = get_logger(__name__)


def _build_evaluators(
    *,
    judge: ChatJudge | None,
    embedder: BaseEmbeddingClient | None,
    publish_metrics: bool,
    threshold: float | None,
) -> dict[EvalMetricName, BaseEvaluator]:
    lim = 0.7 if threshold is None else threshold
    return {
        "faithfulness": LLMFaithfulnessEvaluator(
            judge=judge,
            config=FaithfulnessConfig(threshold=lim, publish_metric=publish_metrics),
        ),
        "relevance": LLMRelevanceEvaluator(
            judge=judge,
            embedder=embedder,
            config=RelevanceConfig(threshold=lim, publish_metric=publish_metrics),
        ),
        "context_precision": ContextPrecisionEvaluator(
            judge=judge,
            embedder=embedder,
            config=ContextEvalConfig(threshold=lim, publish_metric=publish_metrics),
        ),
        "context_recall": ContextRecallEvaluator(
            judge=judge,
            embedder=embedder,
            config=ContextEvalConfig(threshold=lim, publish_metric=publish_metrics),
        ),
    }


def _dedup_metrics(selected: Sequence[EvalMetricName] | None) -> list[EvalMetricName]:
    if not selected:
        return list(ALL_METRICS)
    return list(dict.fromkeys(selected))


async def _eval_single(
    params: EvalRunInput,
    evaluators: dict[EvalMetricName, BaseEvaluator],
    names: list[EvalMetricName],
) -> tuple[list[EvalMetric], int]:
    query = sanitize_text(params.query).strip()
    if not query:
        raise BrainRouterError(
            "query vazia depois da limpeza", code="validation_error", http_status=422
        )
    inp = EvalInput(
        query=query,
        contexts=[sanitize_text(c).strip() for c in params.contexts],
        answer=sanitize_text(params.response).strip(),
        ground_truth=(
            None if params.ground_truth is None else sanitize_text(params.ground_truth).strip()
        ),
    )
    outs = await asyncio.gather(
        *(evaluators[n].evaluate(inp, threshold=params.threshold) for n in names)
    )
    metrics = [
        EvalMetric(name=o.metric_name, score=o.score, passed=o.passed, reasoning=o.reason)
        for o in outs
    ]
    return metrics, 1


async def _retrieve(sample: EvalInput) -> list[str]:
    """Indexa os contextos da amostra numa coleção própria e recupera pela busca léxica."""
    store = InMemoryVectorStore()
    col = str(sample.metadata["id"])
    await store.add_chunks(
        col,
        [Chunk(id=f"{col}:{i}", document_id=col, content=c) for i, c in enumerate(sample.contexts)],
    )
    found = await store.search_text(col, sample.query, limit=5)
    return [r.chunk.content for r in found]


async def _eval_dataset_gate(
    params: EvalRunInput,
    evaluators: dict[EvalMetricName, BaseEvaluator],
    names: list[EvalMetricName],
) -> tuple[list[EvalMetric], int]:
    limit = DEFAULT_GATE_THRESHOLD if params.threshold is None else params.threshold
    samples = generate_dataset_samples(params.sample_size, seed=0, distractors=4)
    scores: dict[EvalMetricName, list[float]] = {n: [] for n in names}
    for s in samples:
        item = s.model_copy(update={"contexts": await _retrieve(s)})
        outs = await asyncio.gather(*(evaluators[n].evaluate(item, threshold=limit) for n in names))
        for n, o in zip(names, outs, strict=True):
            scores[n].append(o.score)
    metrics: list[EvalMetric] = []
    for n in names:
        mean = round(fmean(scores[n]), 4)
        reasoning = f"Média em {len(samples)} amostras: {mean:.4f} (limiar {limit:.2f})."
        metrics.append(EvalMetric(name=n, score=mean, passed=mean >= limit, reasoning=reasoning))
    return metrics, len(samples)


def run_eval_handler(
    *,
    judge: ChatJudge | None = None,
    embedder: BaseEmbeddingClient | None = None,
    timeout_seconds: float = DEFAULT_EVAL_TIMEOUT_SECONDS,
    publish_metrics: bool = False,
) -> EvalHandler:
    """Constrói handler da MCP tool `run_eval` com timeout, máscara de erro e métricas."""
    if (
        not isinstance(timeout_seconds, int | float)
        or type(timeout_seconds) is bool
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(f"timeout_seconds deve ser > 0, veio {timeout_seconds!r}")

    async def execute(params: EvalRunInput) -> EvalRunOutput:
        started = time.perf_counter()
        names = _dedup_metrics(params.metrics)
        evaluators = _build_evaluators(
            judge=judge,
            embedder=embedder,
            publish_metrics=publish_metrics,
            threshold=params.threshold,
        )
        async with asyncio.timeout(float(timeout_seconds)):
            if params.suite == "dataset_gate":
                m_list, n_samples = await _eval_dataset_gate(params, evaluators, names)
            else:
                m_list, n_samples = await _eval_single(params, evaluators, names)
        overall = round(fmean(m.score for m in m_list), 4)
        passed_all = all(m.passed for m in m_list)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        parts = ", ".join(f"{m.name}={m.score:.2f}" for m in m_list)
        summary = f"[{params.suite}] {n_samples} amostra(s) | score={overall:.4f} | {parts}"
        return EvalRunOutput(
            metrics=m_list,
            overall_score=overall,
            passed_all=passed_all,
            evaluation_id=f"eval-{uuid.uuid4().hex[:12]}",
            suite=params.suite,
            sample_count=n_samples,
            duration_ms=elapsed_ms,
            summary=summary,
        )

    return execute


def eval_tool_handler(handler: EvalHandler) -> EvalHandler:
    """Adapta `EvalHandler` ao `FastMCPServer` com `@timed` e mascaramento seguro."""

    @timed("mcp.run_eval")
    async def handle(params: EvalRunInput) -> EvalRunOutput:
        try:
            return await handler(params)
        except TimeoutError:
            raise BrainRouterError(
                "tempo esgotado ao executar avaliação", code="eval_timeout", http_status=504
            ) from None
        except BrainRouterError:
            raise
        except Exception as exc:
            log.exception("mcp.run_eval_error", error=type(exc).__name__)
            raise BrainRouterError(
                "erro interno ao executar avaliação", code="internal_error", http_status=500
            ) from None

    return handle


def register_run_eval(
    server: FastMCPServer,
    run: EvalHandler | None = None,
    *,
    judge: ChatJudge | None = None,
    embedder: BaseEmbeddingClient | None = None,
    timeout_seconds: float = DEFAULT_EVAL_TIMEOUT_SECONDS,
    publish_metrics: bool = False,
    name: str = RUN_EVAL_TOOL,
    description: str = RUN_EVAL_DESCRIPTION,
) -> None:
    """Registra a tool `run_eval` no servidor `FastMCPServer`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name da tool MCP não pode ser vazio")
    target = (
        run
        if run is not None
        else run_eval_handler(
            judge=judge,
            embedder=embedder,
            timeout_seconds=timeout_seconds,
            publish_metrics=publish_metrics,
        )
    )
    server.register_tool(
        name=name,
        description=description,
        input_model=EvalRunInput,
        handler=eval_tool_handler(target),
    )
