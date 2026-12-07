"""Avaliação de relevância resposta↔pergunta via LLM judge e fallback embedding/léxico."""

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.clients.interfaces import BaseEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.evals.faithfulness import DEFAULT_EVAL_MODEL, ChatJudge, _strip_fences
from app.evals.interfaces import BaseEvaluator, EvalInput, EvalOutput
from app.evals.metrics import _tokenize
from app.log import get_logger
from app.metrics import record_eval_score
from app.sanitize import sanitize_text

log = get_logger(__name__)

_RUBRIC = (
    "Avalie se a resposta responde diretamente à pergunta do usuário com cobertura e foco. "
    'Responda APENAS JSON válido: {"score": float (0..1), "addressed_aspects": [str], '
    '"missing_aspects": [str], "is_evasive": bool, "reason": str}.'
)
_EVASIVE_RE = re.compile(
    r"\b(?:não sei|não posso responder|sem informações|desculpe,? não)\b", re.IGNORECASE
)


class RelevanceVerdict(BaseModel):
    """Resultado estruturado da avaliação de relevância pelo LLM judge."""

    score: float = Field(..., ge=0.0, le=1.0)
    addressed_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    is_evasive: bool = False
    reason: str = ""


@dataclass(frozen=True)
class RelevanceConfig:
    """Parâmetros do avaliador de relevância resposta↔pergunta."""

    model: str = DEFAULT_EVAL_MODEL
    threshold: float = 0.7
    embedding_weight: float = 0.5
    max_answer_chars: int = 8_000
    fallback_to_similarity: bool = True
    publish_metric: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model inválido ou vazio")
        for attr, val in (
            ("threshold", self.threshold),
            ("embedding_weight", self.embedding_weight),
        ):
            if (
                not isinstance(val, int | float)
                or type(val) is bool
                or not math.isfinite(val)
                or not 0.0 <= float(val) <= 1.0
            ):
                raise ValueError(f"{attr} deve estar em [0, 1], veio {val!r}")
        if type(self.max_answer_chars) is not int or self.max_answer_chars < 100:
            raise ValueError(f"max_answer_chars deve ser >= 100, veio {self.max_answer_chars!r}")


def _cosine_unit(u: list[float], v: list[float]) -> float:
    if len(u) != len(v) or not u:
        return 0.0
    dot = sum(a * b for a, b in zip(u, v, strict=True))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return round(max(0.0, min(1.0, dot / (nu * nv))), 4)


def _lexical_relevance(query: str, answer: str) -> tuple[float, int, int]:
    q_tok, a_tok = _tokenize(query), _tokenize(answer)
    if not q_tok:
        return 1.0, 0, 0
    matched = len(q_tok & a_tok)
    score = round(matched / len(q_tok), 4)
    if _EVASIVE_RE.search(answer):
        score = min(score, 0.25)
    return score, matched, len(q_tok)


class LLMRelevanceEvaluator(BaseEvaluator):
    """Mede relevância da resposta à pergunta via LLM judge com fallback embedding/léxico."""

    def __init__(
        self,
        judge: ChatJudge | None = None,
        *,
        embedder: BaseEmbeddingClient | None = None,
        config: RelevanceConfig | None = None,
    ) -> None:
        self._judge = judge
        self._embedder = embedder
        self._config = config if config is not None else RelevanceConfig()

    @property
    def name(self) -> str:
        return "relevance"

    @property
    def default_threshold(self) -> float:
        return float(self._config.threshold)

    def _messages(self, query: str, answer: str) -> list[dict[str, str]]:
        q_clean = sanitize_text(query).strip()
        a_clean = sanitize_text(answer).strip()[: self._config.max_answer_chars]
        return [
            {"role": "system", "content": _RUBRIC},
            {"role": "user", "content": f"Pergunta: {q_clean}\nResposta: {a_clean}"},
        ]

    async def _judge_relevance(self, query: str, answer: str) -> RelevanceVerdict:
        assert self._judge is not None
        reply = await self._judge.chat(
            self._messages(query, answer), model=self._config.model, temperature=0.0
        )
        content = getattr(reply, "content", reply)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("resposta vazia do LLM judge")
        verdict = RelevanceVerdict.model_validate(json.loads(_strip_fences(content)))
        if verdict.is_evasive and verdict.score > 0.3:
            verdict = verdict.model_copy(update={"score": 0.3})
        return verdict

    async def _similarity_eval(
        self, query: str, answer: str, *, mode: str, limit: float
    ) -> EvalOutput:
        lex_score, matched, total_q = _lexical_relevance(query, answer)
        emb_score: float | None = None
        if self._embedder is not None:
            try:
                vecs = await self._embedder.embed_documents([query, answer])
                if len(vecs) == 2:
                    emb_score = _cosine_unit(vecs[0], vecs[1])
            except (BrainRouterError, ValueError, TimeoutError, OSError) as exc:
                log.warning("eval.relevance_embed_error", error_type=type(exc).__name__)
        if emb_score is not None:
            w = float(self._config.embedding_weight)
            score = round(w * emb_score + (1.0 - w) * lex_score, 4)
            eff_mode = f"{mode}+embedding"
        else:
            score = lex_score
            eff_mode = mode
        return self._emit(
            score=score,
            limit=limit,
            reason=f"Relevância ({eff_mode}): {matched}/{total_q} termos da pergunta cobertos.",
            metadata={
                "mode": eff_mode,
                "lexical_score": lex_score,
                "embedding_score": emb_score,
                "matched_terms": matched,
                "query_terms": total_q,
            },
        )

    def _emit(
        self, *, score: float, limit: float, reason: str, metadata: dict[str, Any]
    ) -> EvalOutput:
        norm = round(max(0.0, min(1.0, float(score))), 4)
        if self._config.publish_metric:
            record_eval_score(self.name, norm)
        return EvalOutput(
            metric_name=self.name,
            score=norm,
            passed=norm >= limit,
            threshold=limit,
            reason=reason,
            metadata=metadata,
        )

    async def evaluate(self, input_data: EvalInput, threshold: float | None = None) -> EvalOutput:
        limit = self.default_threshold if threshold is None else float(threshold)
        q_clean = sanitize_text(input_data.query).strip()
        a_clean = sanitize_text(input_data.answer).strip()
        if not a_clean:
            return self._emit(
                score=0.0,
                limit=limit,
                reason="Resposta vazia não responde à pergunta.",
                metadata={"mode": "empty_answer"},
            )
        if not _tokenize(q_clean):
            return self._emit(
                score=1.0,
                limit=limit,
                reason="Pergunta sem termos substantivos avaliáveis.",
                metadata={"mode": "trivial_query"},
            )
        if self._judge is None:
            return await self._similarity_eval(q_clean, a_clean, mode="lexical", limit=limit)

        try:
            verdict = await self._judge_relevance(q_clean, a_clean)
        except (
            BrainRouterError,
            ValidationError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            TimeoutError,
            OSError,
        ) as exc:
            if not self._config.fallback_to_similarity:
                raise
            log.warning("eval.relevance_fallback", error_type=type(exc).__name__)
            return await self._similarity_eval(
                q_clean, a_clean, mode="similarity_fallback", limit=limit
            )

        reason = verdict.reason or f"Relevância (LLM): score {verdict.score:.2f}."
        return self._emit(
            score=verdict.score,
            limit=limit,
            reason=reason,
            metadata={
                "mode": "llm",
                "addressed_aspects": verdict.addressed_aspects,
                "missing_aspects": verdict.missing_aspects,
                "is_evasive": verdict.is_evasive,
            },
        )
