"""Avaliadores de precisão (Average Precision@K) e recall dos contextos recuperados."""

import json
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.clients.interfaces import BaseEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.evals import faithfulness as _faith
from app.evals.interfaces import BaseEvaluator, EvalInput, EvalOutput
from app.evals.metrics import _tokenize
from app.evals.relevance import _cosine_unit
from app.log import get_logger
from app.metrics import record_eval_score
from app.sanitize import sanitize_text

log = get_logger(__name__)

_PREC_RUBRIC = (
    "Avalie se cada trecho numerado [i] ajuda a responder à pergunta/referência. "
    'Responda APENAS JSON válido: {"verdicts": [{"index": int, "relevant": bool, "reason": str}]}.'
)
_RECALL_RUBRIC = (
    "Avalie se cada afirmação da referência está sustentada pelos trechos numerados [i]. "
    'Responda APENAS JSON válido: {"verdicts": [{"claim": str, "supported": bool, '
    '"evidence_indices": [int], "reason": str}]}.'
)
_FALLBACK_EXCS = (
    BrainRouterError,
    ValidationError,
    json.JSONDecodeError,
    ValueError,
    TypeError,
    TimeoutError,
    OSError,
)
_EMBED_EXCS = (BrainRouterError, ValueError, TimeoutError, OSError)


class ChunkRelevanceVerdict(BaseModel):
    """Veredito de relevância de um trecho recuperado na posição `index`."""

    index: int = Field(..., ge=0)
    relevant: bool
    reason: str = ""


class _PrecisionPayload(BaseModel):
    verdicts: list[ChunkRelevanceVerdict] = Field(min_length=1)


@dataclass(frozen=True)
class ContextEvalConfig:
    """Parâmetros para avaliação de precisão e recall de contexto."""

    model: str = _faith.DEFAULT_EVAL_MODEL
    threshold: float = 0.7
    max_contexts: int = 20
    max_context_chars: int = 12_000
    embedding_weight: float = 0.5
    fallback_to_heuristic: bool = True
    publish_metric: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model inválido ou vazio")
        for attr, val in (
            ("threshold", self.threshold),
            ("embedding_weight", self.embedding_weight),
        ):
            ok = isinstance(val, int | float) and type(val) is not bool and math.isfinite(val)
            if not ok or not 0.0 <= float(val) <= 1.0:
                raise ValueError(f"{attr} deve estar em [0, 1], veio {val!r}")
        if type(self.max_contexts) is not int or self.max_contexts < 1:
            raise ValueError(f"max_contexts deve ser >= 1, veio {self.max_contexts!r}")
        if type(self.max_context_chars) is not int or self.max_context_chars < 100:
            raise ValueError(f"max_context_chars deve ser >= 100, veio {self.max_context_chars!r}")


def _number_contexts(contexts: Sequence[str], cfg: ContextEvalConfig) -> tuple[list[str], str]:
    capped = [sanitize_text(c).strip() for c in contexts[: cfg.max_contexts]]
    lines, used = list[str](), 0
    for idx, text in enumerate(capped):
        entry = f"[{idx}] {text}"
        if used + len(entry) > cfg.max_context_chars and lines:
            break
        lines.append(entry[: cfg.max_context_chars])
        used += len(entry)
    return capped, "\n".join(lines)


def _average_precision(flags: Sequence[bool]) -> tuple[float, list[float]]:
    rel, precisions, ap_terms = 0, list[float](), list[float]()
    for k, ok in enumerate(flags, start=1):
        if ok:
            rel += 1
            ap_terms.append(rel / k)
        precisions.append(round(rel / k, 4))
    return (round(sum(ap_terms) / rel, 4) if rel else 0.0), precisions


async def _embed_all(
    embedder: BaseEmbeddingClient | None, texts: Sequence[str], tag: str
) -> list[list[float]] | None:
    if embedder is None:
        return None
    try:
        vecs = await embedder.embed_documents(list(texts))
        return vecs if len(vecs) == len(texts) else None
    except _EMBED_EXCS as exc:
        log.warning(f"eval.{tag}_embed_error", error_type=type(exc).__name__)
        return None


class _BaseContextEvaluator(BaseEvaluator):
    def __init__(
        self,
        judge: _faith.ChatJudge | None = None,
        *,
        embedder: BaseEmbeddingClient | None = None,
        config: ContextEvalConfig | None = None,
    ) -> None:
        self._judge, self._embedder = judge, embedder
        self._config = config if config is not None else ContextEvalConfig()

    @property
    def default_threshold(self) -> float:
        return float(self._config.threshold)

    def _emit(self, *, score: float, limit: float, reason: str, **meta: Any) -> EvalOutput:
        norm = round(max(0.0, min(1.0, float(score))), 4)
        if self._config.publish_metric:
            record_eval_score(self.name, norm)
        return EvalOutput(
            metric_name=self.name,
            score=norm,
            passed=norm >= limit,
            threshold=limit,
            reason=reason,
            metadata=meta,
        )

    async def _ask_judge(self, rubric: str, user_msg: str) -> str:
        assert self._judge is not None
        msgs = [{"role": "system", "content": rubric}, {"role": "user", "content": user_msg}]
        reply = await self._judge.chat(msgs, model=self._config.model, temperature=0.0)
        content = getattr(reply, "content", reply)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("resposta vazia do LLM judge")
        return content

    async def _run_judge_or_fallback[T](
        self, llm_fn: Callable[[], Awaitable[T]], heur_fn: Callable[[], Awaitable[tuple[T, str]]]
    ) -> tuple[T, str]:
        if self._judge is None:
            return await heur_fn()
        try:
            return await llm_fn(), "llm"
        except _FALLBACK_EXCS as exc:
            if not self._config.fallback_to_heuristic:
                raise
            log.warning(f"eval.{self.name}_fallback", error_type=type(exc).__name__)
            res, h_mode = await heur_fn()
            return res, f"fallback:{h_mode}"


class ContextPrecisionEvaluator(_BaseContextEvaluator):
    """Mede se os trechos relevantes estão ranqueados no topo (Average Precision@K)."""

    @property
    def name(self) -> str:
        return "context_precision"

    async def _judge_precision(
        self, ref: str, numbered: str, n_ctx: int
    ) -> list[ChunkRelevanceVerdict]:
        raw = await self._ask_judge(
            _PREC_RUBRIC, f"Referência/Pergunta: {ref}\nContextos:\n{numbered}"
        )
        parsed = _PrecisionPayload.model_validate(json.loads(_faith._strip_fences(raw)))
        by_idx = {v.index: v for v in parsed.verdicts if 0 <= v.index < n_ctx}
        return [by_idx.get(i, ChunkRelevanceVerdict(index=i, relevant=False)) for i in range(n_ctx)]

    async def _heuristic_precision(
        self, ref: str, contexts: Sequence[str]
    ) -> tuple[list[ChunkRelevanceVerdict], str]:
        ref_tok = _tokenize(ref)
        vecs = await _embed_all(self._embedder, [ref, *contexts], self.name)
        w, verdicts = float(self._config.embedding_weight), list[ChunkRelevanceVerdict]()
        for i, ctx in enumerate(contexts):
            lex = len(ref_tok & _tokenize(ctx)) / len(ref_tok) if ref_tok else 1.0
            ok = (
                (w * _cosine_unit(vecs[0], vecs[i + 1]) + (1.0 - w) * lex >= 0.45)
                if vecs
                else lex >= 0.5
            )
            verdicts.append(ChunkRelevanceVerdict(index=i, relevant=ok))
        return verdicts, ("heuristic+embedding" if vecs is not None else "heuristic")

    async def evaluate(self, input_data: EvalInput, threshold: float | None = None) -> EvalOutput:
        limit = self.default_threshold if threshold is None else float(threshold)
        ref = sanitize_text(input_data.ground_truth or input_data.query).strip()
        if not input_data.contexts:
            return self._emit(
                score=0.0, limit=limit, reason="Nenhum contexto recuperado.", mode="empty_contexts"
            )
        if not _tokenize(ref):
            return self._emit(
                score=1.0, limit=limit, reason="Referência sem termos.", mode="trivial_reference"
            )
        capped, numbered = _number_contexts(input_data.contexts, self._config)
        verdicts, mode = await self._run_judge_or_fallback(
            lambda: self._judge_precision(ref, numbered, len(capped)),
            lambda: self._heuristic_precision(ref, capped),
        )
        score, p_at_k = _average_precision([v.relevant for v in verdicts])
        rel_idx = [v.index for v in verdicts if v.relevant]
        reason = f"Precisão de contexto ({mode}): AP={score:.4f}, {len(rel_idx)}/{len(capped)}."
        return self._emit(
            score=score,
            limit=limit,
            reason=reason,
            mode=mode,
            relevant_indices=rel_idx,
            precision_at_k=p_at_k,
            total_contexts=len(capped),
            relevant_count=len(rel_idx),
        )


class ContextRecallEvaluator(_BaseContextEvaluator):
    """Mede a fração de afirmações da referência cobertas pelos contextos recuperados."""

    @property
    def name(self) -> str:
        return "context_recall"

    async def _judge_recall(
        self, query: str, numbered: str, claims: Sequence[str], n_ctx: int
    ) -> list[_faith.ClaimVerdict]:
        msg = f"Pergunta: {query}\nContextos:\n{numbered}\nAfirmações:\n" + "\n".join(
            f"- {c}" for c in claims
        )
        return _faith._parse_verdicts(await self._ask_judge(_RECALL_RUBRIC, msg), n_ctx)

    async def _heuristic_recall(
        self, claims: Sequence[str], contexts: Sequence[str]
    ) -> tuple[list[_faith.ClaimVerdict], str]:
        verdicts = [_faith.attribute_claim_lexical(c, contexts) for c in claims]
        vecs = await _embed_all(self._embedder, [*claims, *contexts], self.name)
        if vecs is not None:
            c_vecs, ctx_vecs = vecs[: len(claims)], vecs[len(claims) :]
            for i, v in enumerate(verdicts):
                if not v.supported:
                    hits = [
                        j for j, cv in enumerate(ctx_vecs) if _cosine_unit(c_vecs[i], cv) >= 0.65
                    ]
                    if hits:
                        verdicts[i] = _faith.ClaimVerdict(
                            claim=v.claim,
                            supported=True,
                            evidence_indices=hits,
                            reason="Similaridade vetorial.",
                        )
        return verdicts, ("heuristic+embedding" if vecs is not None else "heuristic")

    async def evaluate(self, input_data: EvalInput, threshold: float | None = None) -> EvalOutput:
        limit = self.default_threshold if threshold is None else float(threshold)
        ref = sanitize_text(input_data.ground_truth or input_data.answer).strip()
        if not ref:
            return self._emit(
                score=0.0, limit=limit, reason="Referência vazia.", mode="empty_reference"
            )
        if not input_data.contexts:
            return self._emit(
                score=0.0, limit=limit, reason="Nenhum contexto.", mode="empty_contexts"
            )
        claims = _faith.extract_claims(ref, max_claims=self._config.max_contexts)
        if not claims:
            return self._emit(
                score=1.0, limit=limit, reason="Sem afirmações factuais.", mode="no_claims"
            )
        capped, numbered = _number_contexts(input_data.contexts, self._config)
        q = sanitize_text(input_data.query).strip()
        verdicts, mode = await self._run_judge_or_fallback(
            lambda: self._judge_recall(q, numbered, claims, len(capped)),
            lambda: self._heuristic_recall(claims, capped),
        )
        sup = sum(1 for v in verdicts if v.supported)
        missing = [v.claim for v in verdicts if not v.supported]
        attr = sorted({idx for v in verdicts if v.supported for idx in v.evidence_indices})
        return self._emit(
            score=sup / len(verdicts),
            limit=limit,
            reason=f"Recall de contexto ({mode}): {sup}/{len(verdicts)} afirmações atribuídas.",
            mode=mode,
            claims_total=len(verdicts),
            claims_attributed=sup,
            missing_claims=missing,
            attributed_contexts=attr,
        )
