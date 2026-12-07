"""Detector automático de alucinações por verificação cruzada sentença↔evidência."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, Field

from app.chunking.sentences import Span, split_paragraphs, split_sentences
from app.evals.context import _FALLBACK_EXCS, ContextEvalConfig, _number_contexts
from app.evals.faithfulness import DEFAULT_EVAL_MODEL, ChatJudge, _strip_fences
from app.evals.interfaces import BaseEvaluator, EvalInput, EvalOutput
from app.evals.metrics import _tokenize
from app.log import get_logger
from app.metrics import record_eval_score
from app.sanitize import sanitize_text

log = get_logger(__name__)
HallucinationVerdict = Literal["supported", "unsupported", "contradicted"]

_CIT_RE = re.compile(r"\s*\[\d+\]")
_NUM_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?%?")
_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ]+")
_MONTHS = frozenset(
    "janeiro fevereiro março marco abril maio junho julho agosto setembro outubro novembro dezembro".split()  # noqa: E501, SIM905
)
_NEGS = frozenset(
    "não nao nunca jamais nem nenhum nenhuma proibido proibida vedado vedada impossível impossivel not never neither".split()  # noqa: E501, SIM905
)
_RUBRIC = (
    "Compare cada sentença numerada [j] da resposta contra os trechos [i] recuperados. "
    'Responda APENAS JSON válido: {"verdicts": [{"index": int, "verdict": '
    '"supported"|"unsupported"|"contradicted", "evidence_indices": [int], '
    '"confidence": float (0..1), "contradictions": [str], "reason": str}]}.'
)


class SentenceFinding(BaseModel):
    """Veredito de verificação cruzada para uma sentença extraída da resposta."""

    index: int = Field(ge=0)
    sentence: str = Field(min_length=1)
    span: Span
    verdict: HallucinationVerdict
    hallucinated: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_indices: list[int] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    reason: str = ""


class HallucinationReport(BaseModel):
    """Relatório consolidado da detecção de alucinações sobre a resposta."""

    hallucinated: bool
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    grounded_rate: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    total_sentences: int = Field(ge=0)
    supported_count: int = Field(ge=0)
    unsupported_count: int = Field(ge=0)
    contradicted_count: int = Field(ge=0)
    flagged_sentences: list[str] = Field(default_factory=list)
    flagged_spans: list[Span] = Field(default_factory=list)
    findings: list[SentenceFinding] = Field(default_factory=list)
    mode: str = "heuristic"


class _JudgeVerdict(BaseModel):
    index: int = Field(ge=0)
    verdict: HallucinationVerdict
    evidence_indices: list[int] = []
    confidence: float = Field(0.9, ge=0.0, le=1.0)
    contradictions: list[str] = []
    reason: str = ""


class _JudgePayload(BaseModel):
    verdicts: list[_JudgeVerdict] = Field(min_length=1)


@dataclass(frozen=True)
class HallucinationConfig:
    """Parâmetros do detector automático de alucinações."""

    model: str = DEFAULT_EVAL_MODEL
    threshold: float = 0.7
    max_sentences: int = 30
    max_context_chars: int = 12_000
    min_lexical_overlap: float = 0.5
    fallback_to_heuristic: bool = True
    publish_metric: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model inválido ou vazio")
        floats = (("threshold", self.threshold), ("min_lexical_overlap", self.min_lexical_overlap))
        for k, v in floats:
            if not isinstance(v, int | float) or type(v) is bool or not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{k} deve estar em [0, 1], veio {v!r}")
        ints = (
            ("max_sentences", self.max_sentences, 1),
            ("max_context_chars", self.max_context_chars, 100),
        )
        for k, v, lo in ints:
            if type(v) is not int or v < lo:
                raise ValueError(f"{k} deve ser >= {lo}, veio {v!r}")


def _numbers(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _NUM_RE.findall(text):
        norm = raw.rstrip("%").replace(",", ".")
        out.add(norm.rstrip("0").rstrip(".") or "0" if "." in norm else norm)
    return out


def _has_neg(text: str) -> bool:
    return any(w in _NEGS for w in _WORD_RE.findall(text.lower()))


def extract_sentence_spans(answer: str, *, max_sentences: int = 30) -> list[tuple[Span, str]]:
    """Extrai sentenças com spans `(start, end)` relativos ao texto sanitizado."""
    clean = sanitize_text(answer)
    if not clean.strip():
        return []
    spans: list[tuple[Span, str]] = []
    for p_st, p_en in split_paragraphs(clean):
        for st, en in split_sentences(clean, p_st, p_en):
            raw = clean[st:en]
            comp = _CIT_RE.sub("", raw).strip(" \t\r\n-•*")
            if comp and (_tokenize(comp) or _numbers(comp)):
                spans.append(((st, en), raw))
                if len(spans) >= max_sentences:
                    return spans
    return spans


def _best_sent(s_tok: set[str], contexts: Sequence[str], idxs: Sequence[int]) -> tuple[str, float]:
    best_s, best_r = "", -1.0
    for idx in idxs:
        for st, en in split_sentences(ctx := contexts[idx]):
            piece = ctx[st:en]
            if (r := len(s_tok & _tokenize(piece)) / len(s_tok)) > best_r:
                best_s, best_r = piece, r
    return best_s, max(0.0, best_r)


def _check_raw(
    comp: str, contexts: Sequence[str], min_overlap: float
) -> tuple[HallucinationVerdict, list[int], float, list[str], str]:
    s_tok, s_nums = _tokenize(comp), _numbers(comp)
    if not contexts:
        return "unsupported", [], 0.9, ["sem contexto"], "Nenhum contexto disponível."
    c_clean = [sanitize_text(c) for c in contexts]
    c_toks, c_nums = [_tokenize(c) for c in c_clean], [_numbers(c) for c in c_clean]
    if not s_tok:
        if hits := [i for i, nums in enumerate(c_nums) if s_nums <= nums]:
            return "supported", hits, 0.85, [], "Valores numéricos confirmados."
        v: HallucinationVerdict = "contradicted" if any(c_nums) else "unsupported"
        return v, [], 0.85, [f"número: {', '.join(sorted(s_nums))}"], "Valor numérico divergente."

    ratios = [len(s_tok & ct) / len(s_tok) for ct in c_toks]
    hits = [i for i, r in enumerate(ratios) if r >= min_overlap]
    union_r = len(s_tok & set().union(*c_toks)) / len(s_tok)
    if not hits and union_r >= max(min_overlap, 0.65):
        hits = [i for i, ct in enumerate(c_toks) if s_tok & ct]

    best_idx = max(range(len(ratios)), key=ratios.__getitem__)
    best_sent, s_ratio = _best_sent(s_tok, c_clean, hits or [best_idx])
    b_nums = _numbers(best_sent)
    if not hits:
        conflict = bool((s_nums - b_nums) and (b_nums - s_nums))
        if s_ratio >= 0.4 and (conflict or _has_neg(comp) != _has_neg(best_sent)):
            c_conf = round(0.7 + 0.25 * s_ratio, 4)
            return "contradicted", [], c_conf, ["contradição"], "Contradiz contexto."
        u_conf = round(max(0.55, 1.0 - union_r), 4)
        return "unsupported", [], u_conf, ["sem suporte"], "Sem cobertura."

    if miss_n := s_nums - set().union(*(c_nums[i] for i in hits)):
        ex = [
            i
            for i in range(len(c_toks))
            if i not in hits and s_tok & c_toks[i] and miss_n <= c_nums[i]
        ]
        if not (b_nums - s_nums) and ex:
            hits = sorted({*hits, *ex})
        else:
            nv: HallucinationVerdict = "contradicted" if (b_nums - s_nums) else "unsupported"
            tag = f"divergência numérica: {', '.join(sorted(miss_n))}"
            return nv, [], 0.9, [tag], f"Valor numérico não sustentado ({tag})."

    if s_mo := s_tok & _MONTHS:
        c_mo = set().union(*(c_toks[i] & _MONTHS for i in hits))
        if miss_m := s_mo - c_mo:
            mv: HallucinationVerdict = "contradicted" if (c_mo - s_mo) else "unsupported"
            tag = f"divergência temporal: {', '.join(sorted(miss_m))}"
            return mv, [], 0.88, [tag], f"Referência temporal não sustentada ({tag})."

    if s_ratio >= min_overlap and _has_neg(comp) != _has_neg(best_sent):
        p_conf = round(0.75 + 0.2 * s_ratio, 4)
        return "contradicted", [], p_conf, ["polaridade"], "Polaridade divergente."

    conf = round(max(ratios[i] for i in hits) if len(hits) == 1 else union_r, 4)
    return "supported", hits, min(1.0, conf), [], "Sentença sustentada pelo contexto."


_FindingRes = tuple[HallucinationVerdict, list[int], float, list[str], str]


def _to_finding(idx: int, sent: str, sp: Span, res: _FindingRes) -> SentenceFinding:
    vd, ev, conf, ctr, rsn = res
    return SentenceFinding(
        index=idx,
        sentence=sent,
        span=sp,
        verdict=vd,
        hallucinated=vd != "supported",
        confidence=conf,
        evidence_indices=ev,
        contradictions=ctr,
        reason=rsn,
    )


def verify_sentence(
    sentence: str, contexts: Sequence[str], *, min_overlap: float = 0.5
) -> SentenceFinding:
    """Verifica uma sentença contra `contexts` via cobertura léxica, números, datas e polaridade."""
    comp = _CIT_RE.sub("", sanitize_text(sentence)).strip()
    return _to_finding(0, sentence, (0, len(sentence)), _check_raw(comp, contexts, min_overlap))


class HallucinationDetector(BaseEvaluator):
    """Compara sentenças da resposta contra chunks recuperados para detectar alucinações."""

    def __init__(
        self, judge: ChatJudge | None = None, config: HallucinationConfig | None = None
    ) -> None:
        self._judge = judge
        self._config = config if config is not None else HallucinationConfig()

    @property
    def name(self) -> str:
        return "hallucination_free"

    @property
    def default_threshold(self) -> float:
        return float(self._config.threshold)

    def _messages(
        self, query: str, contexts: Sequence[str], sents: Sequence[str]
    ) -> list[dict[str, str]]:
        cfg = ContextEvalConfig(
            max_contexts=len(contexts), max_context_chars=self._config.max_context_chars
        )
        _, ctx_b = _number_contexts(contexts, cfg)
        s_b, q = "\n".join(f"[{j}] {s}" for j, s in enumerate(sents)), sanitize_text(query).strip()
        return [
            {"role": "system", "content": _RUBRIC},
            {"role": "user", "content": f"Pergunta: {q}\nContextos:\n{ctx_b}\nSentenças:\n{s_b}"},
        ]

    async def _judge_findings(
        self,
        judge: ChatJudge,
        query: str,
        contexts: Sequence[str],
        spans: Sequence[tuple[Span, str]],
    ) -> list[SentenceFinding]:
        msgs = self._messages(query, contexts, [s for _, s in spans])
        reply = await judge.chat(msgs, model=self._config.model, temperature=0.0)
        content = getattr(reply, "content", reply)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("resposta vazia do LLM judge")
        by_idx = {
            v.index: v
            for v in _JudgePayload.model_validate(json.loads(_strip_fences(content))).verdicts
        }
        findings, n_ctx, ov = [], len(contexts), self._config.min_lexical_overlap
        for j, (sp, sent) in enumerate(spans):
            if (v := by_idx.get(j)) is None:
                res: _FindingRes = _check_raw(_CIT_RE.sub("", sent).strip(), contexts, ov)
            else:
                ev = sorted({i for i in v.evidence_indices if 0 <= i < n_ctx})
                is_sup = v.verdict == "supported"
                vd: HallucinationVerdict = "unsupported" if is_sup and not ev else v.verdict
                rsn = v.reason or ("Sustentada." if vd == "supported" else "Sem atribuição.")
                ctr = [sanitize_text(c).strip() for c in v.contradictions if c]
                res = (vd, ev, round(float(v.confidence), 4), ctr, rsn)
            findings.append(_to_finding(j, sent, sp, res))
        return findings

    def _report(self, findings: Sequence[SentenceFinding], *, mode: str) -> HallucinationReport:
        total, flg = len(findings), [f for f in findings if f.hallucinated]
        rate = round(len(flg) / total, 4) if total else 0.0
        conf = round(fmean(f.confidence for f in findings), 4) if findings else 1.0
        return HallucinationReport(
            hallucinated=bool(flg),
            hallucination_rate=rate,
            grounded_rate=round(1.0 - rate, 4),
            confidence=conf,
            total_sentences=total,
            supported_count=sum(1 for f in findings if f.verdict == "supported"),
            unsupported_count=sum(1 for f in findings if f.verdict == "unsupported"),
            contradicted_count=sum(1 for f in findings if f.verdict == "contradicted"),
            flagged_sentences=[f.sentence for f in flg],
            flagged_spans=[f.span for f in flg],
            findings=list(findings),
            mode=mode,
        )

    async def detect(self, input_data: EvalInput) -> HallucinationReport:
        """Executa detecção de alucinações por sentença retornando `HallucinationReport`."""
        clean = sanitize_text(input_data.answer)
        if not (spans := extract_sentence_spans(clean, max_sentences=self._config.max_sentences)):
            return self._report([], mode="empty_answer" if not clean.strip() else "no_claims")
        ctxs, ov = input_data.contexts, self._config.min_lexical_overlap
        mode = "empty_contexts" if not ctxs else "heuristic"
        if ctxs and self._judge is not None:
            try:
                res = await self._judge_findings(self._judge, input_data.query, ctxs, spans)
                return self._report(res, mode="llm")
            except _FALLBACK_EXCS as exc:
                if not self._config.fallback_to_heuristic:
                    raise
                log.warning("eval.hallucination_fallback", error_type=type(exc).__name__)
                mode = "heuristic_fallback"
        items = [
            _to_finding(j, s, sp, _check_raw(_CIT_RE.sub("", s).strip(), ctxs, ov))
            for j, (sp, s) in enumerate(spans)
        ]
        return self._report(items, mode=mode)

    async def evaluate(self, input_data: EvalInput, threshold: float | None = None) -> EvalOutput:
        """Avalia aderência sem alucinações no contrato `BaseEvaluator`."""
        limit = self.default_threshold if threshold is None else float(threshold)
        report = await self.detect(input_data)
        if self._config.publish_metric:
            record_eval_score(self.name, report.grounded_rate)
        flagged = report.unsupported_count + report.contradicted_count
        reason = f"Alucinação ({report.mode}): {flagged}/{report.total_sentences} sinalizada(s)."
        return EvalOutput(
            metric_name=self.name,
            score=report.grounded_rate,
            passed=report.grounded_rate >= limit,
            threshold=limit,
            reason=reason,
            metadata=report.model_dump(),
        )
