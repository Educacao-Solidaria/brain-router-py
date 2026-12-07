"""Avaliação de fidelidade por extração de afirmações, atribuição e LLM judge."""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError

from app.errors.exceptions import BrainRouterError
from app.evals.interfaces import BaseEvaluator, EvalInput, EvalOutput
from app.evals.metrics import _tokenize
from app.log import get_logger
from app.metrics import record_eval_score
from app.sanitize import sanitize_text

log = get_logger(__name__)

DEFAULT_EVAL_MODEL = "openai/gpt-4o-mini"
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|;\s*")
_CITATION_TAG = re.compile(r"\s*\[\d+\]")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_RUBRIC = (
    "Avalie se cada afirmação da resposta está sustentada pelos trechos numerados [i]. "
    'Responda APENAS JSON válido: {"verdicts": [{"claim": str, "supported": bool, '
    '"evidence_indices": [int], "reason": str}]}. Sem suposições externas.'
)


@runtime_checkable
class ChatJudge(Protocol):
    """Contrato mínimo de cliente LLM compatível com `GatewayClient.chat`."""

    async def chat(self, messages: list[dict[str, str]], *, model: str, **options: Any) -> Any: ...


class ClaimVerdict(BaseModel):
    """Veredito de sustentação para uma afirmação extraída da resposta."""

    claim: str = Field(..., min_length=1)
    supported: bool
    evidence_indices: list[int] = Field(default_factory=list)
    reason: str = ""


class _JudgePayload(BaseModel):
    verdicts: list[ClaimVerdict] = Field(min_length=1)


@dataclass(frozen=True)
class FaithfulnessConfig:
    """Parâmetros do avaliador de fidelidade baseado em LLM judge e fallback léxico."""

    model: str = DEFAULT_EVAL_MODEL
    threshold: float = 0.7
    max_claims: int = 20
    max_context_chars: int = 12_000
    fallback_to_lexical: bool = True
    publish_metric: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model inválido ou vazio")
        if (
            not isinstance(self.threshold, int | float)
            or type(self.threshold) is bool
            or not math.isfinite(self.threshold)
            or not 0.0 <= float(self.threshold) <= 1.0
        ):
            raise ValueError(f"threshold deve estar em [0, 1], veio {self.threshold!r}")
        if type(self.max_claims) is not int or self.max_claims < 1:
            raise ValueError(f"max_claims deve ser >= 1, veio {self.max_claims!r}")
        if type(self.max_context_chars) is not int or self.max_context_chars < 100:
            raise ValueError(f"max_context_chars deve ser >= 100, veio {self.max_context_chars!r}")


def extract_claims(answer: str, *, max_claims: int = 20) -> list[str]:
    """Extrai afirmações declarativas únicas de `answer` preservando ordem."""
    clean = _CITATION_TAG.sub("", sanitize_text(answer)).strip()
    if not clean:
        return []
    claims: list[str] = []
    seen: set[str] = set()
    for part in _SENTENCE_SPLIT.split(clean):
        item = part.strip(" \t\r\n-•*.;!?")
        if not item or not _tokenize(item):
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            claims.append(item)
            if len(claims) >= max_claims:
                break
    return claims


def attribute_claim_lexical(claim: str, contexts: Sequence[str]) -> ClaimVerdict:
    """Atribui sustentação léxica por afirmação indicando os índices dos trechos de apoio."""
    c_tokens = _tokenize(claim)
    if not c_tokens:
        return ClaimVerdict(claim=claim, supported=False, reason="Sem termos avaliáveis.")
    hits = [
        idx
        for idx, ctx in enumerate(contexts)
        if len(c_tokens & _tokenize(ctx)) / len(c_tokens) >= 0.5
    ]
    if hits:
        return ClaimVerdict(
            claim=claim, supported=True, evidence_indices=hits, reason="Ancorada léxica."
        )
    union_tokens: set[str] = set()
    for ctx in contexts:
        union_tokens.update(_tokenize(ctx))
    ratio = len(c_tokens & union_tokens) / len(c_tokens)
    if ratio >= 0.65:
        all_hits = [i for i, ctx in enumerate(contexts) if c_tokens & _tokenize(ctx)]
        return ClaimVerdict(
            claim=claim,
            supported=True,
            evidence_indices=all_hits,
            reason="Combinada entre trechos.",
        )
    return ClaimVerdict(
        claim=claim, supported=False, evidence_indices=[], reason="Sem evidência no contexto."
    )


def _strip_fences(raw: str) -> str:
    return _FENCE.sub("", sanitize_text(raw).strip()).strip()


def _parse_verdicts(raw: str, n_ctx: int) -> list[ClaimVerdict]:
    parsed = _JudgePayload.model_validate(json.loads(_strip_fences(raw)))
    out: list[ClaimVerdict] = []
    for v in parsed.verdicts:
        valid_idx = sorted({i for i in v.evidence_indices if 0 <= i < n_ctx})
        grounded = bool(v.supported and valid_idx)
        reason = v.reason or (
            "Sustentada." if grounded else "Afirmação sem atribuição válida no contexto."
        )
        out.append(
            ClaimVerdict(
                claim=sanitize_text(v.claim).strip(),
                supported=grounded,
                evidence_indices=valid_idx,
                reason=reason,
            )
        )
    return out


class LLMFaithfulnessEvaluator(BaseEvaluator):
    """Avalia fidelidade decompondo a resposta em afirmações verificadas contra o contexto."""

    def __init__(
        self, judge: ChatJudge | None = None, config: FaithfulnessConfig | None = None
    ) -> None:
        self._judge = judge
        self._config = config if config is not None else FaithfulnessConfig()

    @property
    def name(self) -> str:
        return "faithfulness"

    @property
    def default_threshold(self) -> float:
        return float(self._config.threshold)

    def _messages(
        self, query: str, contexts: Sequence[str], claims: Sequence[str]
    ) -> list[dict[str, str]]:
        budget = self._config.max_context_chars
        ctx_lines: list[str] = []
        used = 0
        for i, ctx in enumerate(contexts):
            line = f"[{i}] {sanitize_text(ctx).strip()}"
            if used + len(line) > budget and ctx_lines:
                break
            ctx_lines.append(line[:budget])
            used += len(line)
        numbered_claims = "\n".join(f"- {c}" for c in claims)
        user_msg = (
            f"Pergunta: {sanitize_text(query).strip()}\n"
            f"Contextos:\n" + "\n".join(ctx_lines) + "\n"
            f"Afirmações:\n{numbered_claims}"
        )
        return [{"role": "system", "content": _RUBRIC}, {"role": "user", "content": user_msg}]

    async def _judge_claims(
        self, query: str, contexts: Sequence[str], claims: Sequence[str]
    ) -> list[ClaimVerdict]:
        assert self._judge is not None
        reply = await self._judge.chat(
            self._messages(query, contexts, claims), model=self._config.model, temperature=0.0
        )
        content = getattr(reply, "content", reply)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("resposta vazia do LLM judge")
        return _parse_verdicts(content, len(contexts))[: self._config.max_claims]

    def _finish(self, verdicts: Sequence[ClaimVerdict], *, mode: str, limit: float) -> EvalOutput:
        sup = sum(1 for v in verdicts if v.supported)
        score = round(sup / len(verdicts), 4)
        passed = score >= limit
        if self._config.publish_metric:
            record_eval_score(self.name, score)
        label = "LLM" if mode == "llm" else "léxica"
        return EvalOutput(
            metric_name=self.name,
            score=score,
            passed=passed,
            threshold=limit,
            reason=f"Fidelidade ({label}): {sup}/{len(verdicts)} afirmações sustentadas.",
            metadata={
                "mode": mode,
                "claims_total": len(verdicts),
                "claims_supported": sup,
                "unsupported_claims": [v.claim for v in verdicts if not v.supported],
                "attributed_contexts": sorted(
                    {idx for v in verdicts if v.supported for idx in v.evidence_indices}
                ),
                "verdicts": [v.model_dump() for v in verdicts],
            },
        )

    async def evaluate(self, input_data: EvalInput, threshold: float | None = None) -> EvalOutput:
        limit = self.default_threshold if threshold is None else float(threshold)
        if not sanitize_text(input_data.answer).strip():
            if self._config.publish_metric:
                record_eval_score(self.name, 0.0)
            return EvalOutput(
                metric_name=self.name,
                score=0.0,
                passed=False,
                threshold=limit,
                reason="Resposta gerada vazia.",
                metadata={"mode": "empty_answer", "claims_total": 0, "claims_supported": 0},
            )
        if not input_data.contexts:
            if self._config.publish_metric:
                record_eval_score(self.name, 0.0)
            return EvalOutput(
                metric_name=self.name,
                score=0.0,
                passed=False,
                threshold=limit,
                reason="Nenhum contexto fornecido para validar afirmações.",
                metadata={"mode": "empty_contexts", "claims_total": 0, "claims_supported": 0},
            )

        claims = extract_claims(input_data.answer, max_claims=self._config.max_claims)
        if not claims:
            if self._config.publish_metric:
                record_eval_score(self.name, 1.0)
            return EvalOutput(
                metric_name=self.name,
                score=1.0,
                passed=True,
                threshold=limit,
                reason="Resposta sem afirmações factuais avaliáveis.",
                metadata={"mode": "no_claims", "claims_total": 0, "claims_supported": 0},
            )

        if self._judge is None:
            verdicts = [attribute_claim_lexical(c, input_data.contexts) for c in claims]
            return self._finish(verdicts, mode="lexical", limit=limit)

        try:
            verdicts = await self._judge_claims(input_data.query, input_data.contexts, claims)
            return self._finish(verdicts, mode="llm", limit=limit)
        except (
            BrainRouterError,
            ValidationError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            TimeoutError,
            OSError,
        ) as exc:
            if not self._config.fallback_to_lexical:
                raise
            log.warning("eval.faithfulness_fallback", error_type=type(exc).__name__)
            verdicts = [attribute_claim_lexical(c, input_data.contexts) for c in claims]
            return self._finish(verdicts, mode="lexical_fallback", limit=limit)
