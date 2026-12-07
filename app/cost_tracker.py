"""Calculador de custo estimado (tokens e USD) para embeddings e LLM por consulta RAG."""

import math
from collections.abc import Callable, Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from app.chunking.semantic import TokenCounter
from app.clients.gateway import Usage
from app.evals.faithfulness import DEFAULT_EVAL_MODEL
from app.log import get_logger
from app.tokens import DEFAULT_MODEL as DEFAULT_EMBEDDING_MODEL
from app.tokens import token_counter

log = get_logger(__name__)

StageKind = Literal["embedding", "rerank", "llm", "eval", "other"]
CostSource = Literal["estimated", "actual_usage"]
_ONE_M, _USD_QUANT = Decimal(1_000_000), Decimal("0.00000001")


def _finite_non_neg(value: Any, name: str) -> float:
    bad_num = not isinstance(value, int | float) or type(value) is bool
    if bad_num or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} deve ser finito >= 0, veio {value!r}")
    return float(value)


class ModelPricing(BaseModel, frozen=True):
    """Tabela de preço por 1M de tokens de entrada e saída (USD) de um modelo."""

    model_id: str = Field(min_length=1)
    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(0.0, ge=0.0)

    @field_validator("input_per_1m_usd", "output_per_1m_usd", mode="before")
    @classmethod
    def _check_price(cls, value: Any, info: ValidationInfo) -> float:
        return _finite_non_neg(value, info.field_name or "price")

    @property
    def prompt_per_token(self) -> float:
        return self.input_per_1m_usd / 1_000_000.0

    @property
    def completion_per_token(self) -> float:
        return self.output_per_1m_usd / 1_000_000.0

    @classmethod
    def from_per_token(
        cls, model_id: str, *, prompt: float, completion: float = 0.0
    ) -> "ModelPricing":
        """Constrói `ModelPricing` a partir do formato OpenRouter (USD por token unitário)."""
        p, c = _finite_non_neg(prompt, "prompt"), _finite_non_neg(completion, "completion")
        in_1m = float((Decimal(str(p)) * _ONE_M).quantize(_USD_QUANT, ROUND_HALF_UP))
        out_1m = float((Decimal(str(c)) * _ONE_M).quantize(_USD_QUANT, ROUND_HALF_UP))
        return cls(model_id=model_id.strip(), input_per_1m_usd=in_1m, output_per_1m_usd=out_1m)


_BASE_RATES: tuple[tuple[str, float, float], ...] = (
    ("openai/text-embedding-3-small", 0.02, 0.0),
    ("openai/text-embedding-3-large", 0.13, 0.0),
    ("openai/text-embedding-ada-002", 0.10, 0.0),
    ("openai/gpt-4o-mini", 0.15, 0.60),
    ("openai/gpt-4o", 2.50, 10.00),
    ("deepseek/deepseek-chat", 0.27, 1.10),
    ("deepseek/deepseek-r1", 0.55, 2.19),
    ("qwen/qwen-2.5-72b-instruct", 0.35, 0.40),
    ("meta-llama/llama-3.3-70b-instruct", 0.12, 0.30),
    ("anthropic/claude-3.5-sonnet", 3.00, 15.00),
)
DEFAULT_PRICING: dict[str, ModelPricing] = {
    mid: ModelPricing(model_id=mid, input_per_1m_usd=pin, output_per_1m_usd=pout)
    for mid, pin, pout in _BASE_RATES
}


def _parse_rate(raw: Any) -> float:
    if isinstance(raw, int | float | str) and type(raw) is not bool:
        try:
            num = float(raw)
            return num if math.isfinite(num) and num >= 0 else math.nan
        except ValueError:
            return math.nan
    return math.nan


def parse_openrouter_pricing(payload: Mapping[str, Any]) -> dict[str, ModelPricing]:
    """Converte resposta `GET /api/v1/models` da OpenRouter em tabela `ModelPricing`."""
    data = payload.get("data")
    if not isinstance(data, list):
        return {}
    out: dict[str, ModelPricing] = {}
    for item in data:
        if not isinstance(item, dict) or not isinstance(mid := item.get("id"), str):
            continue
        norm, pr = mid.strip().lower(), item.get("pricing")
        if not norm or not isinstance(pr, dict):
            continue
        p_in, p_out = _parse_rate(pr.get("prompt")), _parse_rate(pr.get("completion"))
        if not math.isnan(p_in) and not math.isnan(p_out):
            out[norm] = ModelPricing.from_per_token(norm, prompt=p_in, completion=p_out)
    return out


class StageCost(BaseModel):
    """Detalhamento de tokens e custo USD de uma etapa (embedding, LLM, rerank, eval)."""

    stage: StageKind
    model: str = Field(min_length=1)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(0, ge=0)
    total_tokens: int = Field(ge=0)
    input_cost_usd: float = Field(ge=0.0)
    output_cost_usd: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    source: CostSource = "estimated"
    priced: bool = True
    cached: bool = False


class QueryCostReport(BaseModel):
    """Consolidado de tokens e custo financeiro estimado (USD) por consulta."""

    query_tokens: int = Field(0, ge=0)
    embedding_tokens: int = Field(0, ge=0)
    llm_input_tokens: int = Field(0, ge=0)
    llm_output_tokens: int = Field(0, ge=0)
    total_tokens: int = Field(0, ge=0)
    embedding_cost_usd: float = Field(0.0, ge=0.0)
    llm_input_cost_usd: float = Field(0.0, ge=0.0)
    llm_output_cost_usd: float = Field(0.0, ge=0.0)
    total_cost_usd: float = Field(0.0, ge=0.0)
    stages: list[StageCost] = Field(default_factory=list)
    unpriced_models: list[str] = Field(default_factory=list)

    def format_summary(self) -> str:
        """Resumo textual em uma linha para auditoria e observabilidade."""
        return (
            f"tokens={self.total_tokens} (emb={self.embedding_tokens}, "
            f"llm_in={self.llm_input_tokens}, llm_out={self.llm_output_tokens}) | "
            f"custo=${self.total_cost_usd:.6f} USD"
        )


def _usd(tokens: int, per_1m: float) -> Decimal:
    return (Decimal(tokens) * Decimal(str(per_1m)) / _ONE_M).quantize(_USD_QUANT, ROUND_HALF_UP)


def _extract_usage(usage: Usage | Mapping[str, Any]) -> tuple[int, int]:
    if isinstance(usage, Usage):
        in_tok, out_tok = usage.prompt_tokens, usage.completion_tokens
    else:
        in_tok, out_tok = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    if in_tok < 0 or out_tok < 0:
        raise ValueError("contagem de tokens em usage não pode ser negativa")
    return in_tok, out_tok


class QueryCostSession:
    """Acumulador incremental de etapas para uma consulta específica."""

    def __init__(self, tracker: "CostTracker", *, query_tokens: int = 0) -> None:
        self._tracker, self._query_tokens = tracker, query_tokens
        self._stages: list[StageCost] = []

    def add_stage(self, stage: StageCost) -> StageCost:
        self._stages.append(stage)
        return stage

    def add_embedding(
        self, texts: str | Sequence[str], *, model: str | None = None, cached: bool = False
    ) -> StageCost:
        t = model or self._tracker.default_embedding_model
        return self.add_stage(
            self._tracker.estimate_stage("embedding", t, input_text=texts, cached=cached)
        )

    def add_llm(
        self,
        *,
        model: str | None = None,
        messages: Sequence[Mapping[str, Any]] = (),
        prompt_text: str = "",
        response_text: str = "",
        usage: Usage | Mapping[str, Any] | None = None,
    ) -> StageCost:
        target = model or self._tracker.default_llm_model
        msgs = [str(m.get("content", "")) for m in messages if m.get("content")]
        msgs = [*msgs, prompt_text] if prompt_text else msgs
        st = self._tracker.estimate_stage(
            "llm", target, input_text=msgs, output_text=response_text, usage=usage
        )
        return self.add_stage(st)

    def report(self) -> QueryCostReport:
        return self._tracker.summarize(self._stages, query_tokens=self._query_tokens)


class CostTracker:
    """Calculador configurável de tokens e custos USD (embeddings + LLM) por consulta."""

    def __init__(
        self,
        pricing: Mapping[str, ModelPricing] | None = None,
        *,
        default_embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        default_llm_model: str = DEFAULT_EVAL_MODEL,
        token_counter_fn: Callable[[str], TokenCounter] = token_counter,
        strict_unknown_model: bool = False,
    ) -> None:
        self._table: dict[str, ModelPricing] = dict(DEFAULT_PRICING)
        if pricing is not None:
            self._table.update({k.strip().lower(): v for k, v in pricing.items()})
        self.default_embedding_model = default_embedding_model
        self.default_llm_model = default_llm_model
        self._count_fn, self._strict = token_counter_fn, strict_unknown_model

    def resolve_pricing(self, model: str) -> tuple[ModelPricing, bool]:
        """Resolve `ModelPricing` para `model` (suporta sufixo `:free` e variantes OpenRouter)."""
        norm = model.strip().lower()
        if not norm:
            raise ValueError("nome de modelo não pode ser vazio")
        if norm in self._table:
            return self._table[norm], True
        base, _, variant = norm.partition(":")
        if variant == "free":
            return ModelPricing(model_id=norm, input_per_1m_usd=0.0), True
        if base in self._table:
            return self._table[base], True
        short = base.rsplit("/", 1)[-1]
        for key, item in self._table.items():
            if key.rsplit("/", 1)[-1] == short:
                return item, True
        if self._strict:
            raise KeyError(f"modelo sem tabela de preço cadastrada: {model}")
        log.warning("cost.unknown_model", model=norm)
        return ModelPricing(model_id=norm, input_per_1m_usd=0.0), False

    def count_text_tokens(self, texts: str | Sequence[str], model: str) -> int:
        """Conta tokens para uma string ou sequência usando o tokenizador de `model`."""
        items = (texts,) if isinstance(texts, str) else texts
        counter = self._count_fn(model)
        return sum(counter(t) for t in items if t)

    def estimate_stage(
        self,
        stage: StageKind,
        model: str,
        *,
        input_text: str | Sequence[str] = "",
        output_text: str = "",
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        usage: Usage | Mapping[str, Any] | None = None,
        cached: bool = False,
    ) -> StageCost:
        """Calcula `StageCost` a partir de `usage`, contagens explícitas ou texto bruto."""
        pricing, priced = self.resolve_pricing(model)
        if usage is not None:
            in_tok, out_tok = _extract_usage(usage)
            source: CostSource = "actual_usage"
        else:
            cnt = self.count_text_tokens
            in_tok = cnt(input_text, model) if input_tokens is None else input_tokens
            out_tok = cnt(output_text, model) if output_tokens is None else output_tokens
            source = "estimated"
        if in_tok < 0 or out_tok < 0:
            raise ValueError("input_tokens e output_tokens devem ser >= 0")
        in_usd = Decimal(0) if cached else _usd(in_tok, pricing.input_per_1m_usd)
        out_usd = Decimal(0) if cached else _usd(out_tok, pricing.output_per_1m_usd)
        in_c, out_c, tot_c = float(in_usd), float(out_usd), float(in_usd + out_usd)
        return StageCost(
            stage=stage,
            model=model.strip(),
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            input_cost_usd=in_c,
            output_cost_usd=out_c,
            total_cost_usd=tot_c,
            source=source,
            priced=priced,
            cached=cached,
        )

    def summarize(self, stages: Sequence[StageCost], *, query_tokens: int = 0) -> QueryCostReport:
        """Agrega etapas em `QueryCostReport` com soma exata em `Decimal`."""
        emb_tok = llm_in = llm_out = 0
        emb_u = llm_iu = llm_ou = oth_u = Decimal(0)
        unpriced: list[str] = []
        for s in stages:
            if not s.priced:
                unpriced.append(s.model)
            in_d, out_d = Decimal(str(s.input_cost_usd)), Decimal(str(s.output_cost_usd))
            if s.stage == "embedding":
                emb_tok, emb_u = emb_tok + s.total_tokens, emb_u + in_d + out_d
            elif s.stage == "llm":
                llm_in, llm_out = llm_in + s.input_tokens, llm_out + s.output_tokens
                llm_iu, llm_ou = llm_iu + in_d, llm_ou + out_d
            else:
                oth_u += in_d + out_d
        tot_tok = sum(s.total_tokens for s in stages)
        tot_u = (emb_u + llm_iu + llm_ou + oth_u).quantize(_USD_QUANT, ROUND_HALF_UP)
        eu, liu, lou, tu = float(emb_u), float(llm_iu), float(llm_ou), float(tot_u)
        return QueryCostReport(
            query_tokens=query_tokens,
            embedding_tokens=emb_tok,
            llm_input_tokens=llm_in,
            llm_output_tokens=llm_out,
            total_tokens=tot_tok,
            embedding_cost_usd=eu,
            llm_input_cost_usd=liu,
            llm_output_cost_usd=lou,
            total_cost_usd=tu,
            stages=list(stages),
            unpriced_models=list(dict.fromkeys(unpriced)),
        )

    def estimate_query(
        self,
        *,
        query: str = "",
        contexts: Sequence[str] = (),
        answer: str = "",
        system_prompt: str = "",
        embedding_model: str | None = None,
        llm_model: str | None = None,
        embedding_cached: bool = False,
        llm_usage: Usage | Mapping[str, Any] | None = None,
        extra_stages: Sequence[StageCost] = (),
    ) -> QueryCostReport:
        """Estima custo completo de uma consulta (embedding da pergunta + geração LLM)."""
        emb_m = embedding_model or self.default_embedding_model
        llm_m = llm_model or self.default_llm_model
        q_tok = self.count_text_tokens(query, emb_m) if query else 0
        stages: list[StageCost] = []
        if query:
            st = self.estimate_stage(
                "embedding", emb_m, input_tokens=q_tok, cached=embedding_cached
            )
            stages.append(st)
        llm_in = [p for p in (system_prompt, *contexts, query) if p]
        if llm_in or answer or llm_usage is not None:
            st = self.estimate_stage(
                "llm", llm_m, input_text=llm_in, output_text=answer, usage=llm_usage
            )
            stages.append(st)
        stages.extend(extra_stages)
        return self.summarize(stages, query_tokens=q_tok)

    def start_query(
        self, query: str = "", *, embedding_model: str | None = None
    ) -> QueryCostSession:
        """Inicia uma sessão incremental de contabilização para uma consulta."""
        emb_m = embedding_model or self.default_embedding_model
        q_tok = self.count_text_tokens(query, emb_m) if query else 0
        return QueryCostSession(self, query_tokens=q_tok)
