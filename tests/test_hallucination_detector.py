"""Testes do detector automático de alucinações (`app.evals.hallucination`)."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from app import metrics
from app.bench.memleak import MAX_BYTES_PER_CALL, profile
from app.clients.gateway import GatewayClient, GatewayError
from app.evals import (
    BaseEvaluator,
    EvalInput,
    HallucinationConfig,
    HallucinationDetector,
    HallucinationReport,
    SentenceFinding,
    generate_dataset_samples,
)
from app.evals.hallucination import extract_sentence_spans, verify_sentence

_CTXS = [
    "A matrícula do curso de Informática Básica na unidade Centro abre em março.",
    "A bolsa cobre 50% com renda de até 2 salários mínimos e o certificado sai em 10 dias.",
]


class _FakeJudge:
    def __init__(self, reply: Any = None, *, exc: Exception | None = None) -> None:
        self._reply, self._exc = reply, exc

    async def chat(self, messages: list[dict[str, str]], *, model: str, **opts: Any) -> Any:
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(content=self._reply)


def test_config_spans_and_deterministic_contradictions() -> None:
    bad: list[tuple[str, Any]] = [("model", " "), ("threshold", -0.1), ("threshold", True)]
    bad += [("min_lexical_overlap", 1.1), ("max_sentences", 0), ("max_context_chars", 50)]
    for key, val in bad:
        with pytest.raises(ValueError):
            HallucinationConfig(**{key: val})

    ans = "A ma\u200btrícula abre em março [1]. A bolsa cobre 70%."
    spans = extract_sentence_spans(ans, max_sentences=1)
    assert len(spans) == 1 and spans[0][1] == "A matrícula abre em março [1]."
    assert ans.replace("\u200b", "")[spans[0][0][0] : spans[0][0][1]] == spans[0][1]
    assert extract_sentence_spans("   \x00 ") == []

    extra = [_CTXS[0] + " Biblioteca às 18h."]
    cases = [
        ("70%.", ["Bolsa de 70%."], "supported"),
        ("70%.", ["Bolsa de 50%."], "contradicted"),
        ("70%.", ["Sem valores."], "unsupported"),
        ("Bolsa cobre 70%.", _CTXS, "contradicted"),
        ("Matrícula abre em agosto.", _CTXS, "contradicted"),
        ("A matrícula não abre em março.", _CTXS, "contradicted"),
        ("Curso na unidade Centro e bolsa de 50%.", _CTXS, "supported"),
        ("Informática Básica renda salários planeta.", _CTXS, "supported"),
        ("Marte possui oceanos líquidos.", _CTXS, "unsupported"),
        ("Matrícula Centro não abre outubro domingo hoje.", _CTXS[:1], "contradicted"),
        ("A matrícula na unidade Centro não existe.", extra, "contradicted"),
    ]
    for sent, ctxs, expected in cases:
        assert verify_sentence(sent, ctxs).verdict == expected, sent


async def test_detector_heuristic_dataset_and_edge_cases() -> None:
    det = HallucinationDetector()
    assert isinstance(det, BaseEvaluator) and det.name == "hallucination_free"
    for sample in generate_dataset_samples(25, seed=0, distractors=4):
        assert (await det.evaluate(sample)).score == 1.0

    ans = "A matrícula abre em março. O transporte é grátis na cidade."
    out = await det.evaluate(EvalInput(query="Regras?", contexts=_CTXS, answer=ans), threshold=0.8)
    rep = HallucinationReport.model_validate(out.metadata)
    assert rep.hallucinated and rep.hallucination_rate == 0.5 and not out.passed
    assert (rep.supported_count, rep.unsupported_count) == (1, 1)
    assert rep.flagged_sentences == ["O transporte é grátis na cidade."]
    assert ans[rep.flagged_spans[0][0] : rep.flagged_spans[0][1]] == rep.flagged_sentences[0]
    for txt, mode in (("  ", "empty_answer"), ("ok !!", "no_claims")):
        assert (await det.detect(EvalInput(query="Q", contexts=_CTXS, answer=txt))).mode == mode
    empty_ctx = await det.detect(EvalInput(query="Q", contexts=[], answer="Algo afirmado."))
    assert empty_ctx.mode == "empty_contexts" and empty_ctx.hallucination_rate == 1.0


async def test_llm_judge_gateway_prometheus_fallback_and_tracemalloc() -> None:
    v0 = {"index": 0, "verdict": "supported", "evidence_indices": [0, 99], "confidence": 0.95}
    v1 = {"index": 1, "verdict": "supported", "evidence_indices": [], "reason": "sem fonte"}
    msg = {"role": "assistant", "content": f"```json\n{json.dumps({'verdicts': [v0, v1]})}\n```"}
    body = {"id": "1", "model": "m", "choices": [{"index": 0, "message": msg}]}
    tr = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    cfg = HallucinationConfig(threshold=0.7, publish_metric=True, max_context_chars=100)
    ans = "A matrícula abre em março. Transporte grátis. Bolsa de 50%."
    async with GatewayClient("http://gw:8080", transport=tr) as gw:
        inp = EvalInput(query="Regras?", contexts=[*_CTXS, "Texto longo " * 20], answer=ans)
        out = await HallucinationDetector(judge=gw, config=cfg).evaluate(inp)
    rep = HallucinationReport.model_validate(out.metadata)
    assert rep.mode == "llm" and len(rep.findings) == 3
    assert isinstance(rep.findings[0], SentenceFinding) and rep.findings[0].evidence_indices == [0]
    assert rep.findings[1].verdict == "unsupported" and rep.findings[2].verdict == "supported"

    fams = {f.name: f for f in text_string_to_metric_families(metrics.render().decode())}
    samps = fams["brain_router_eval_score"].samples
    vals = [s.value for s in samps if s.labels == {"metric": "hallucination_free"}]
    assert vals == [0.6667]

    q_in = EvalInput(query="Q", contexts=_CTXS, answer="A matrícula abre em março.")
    fb = await HallucinationDetector(judge=_FakeJudge(exc=GatewayError("down"))).detect(q_in)
    assert fb.mode == "heuristic_fallback" and not fb.hallucinated
    strict_cfg = HallucinationConfig(fallback_to_heuristic=False)
    with pytest.raises(ValueError, match="vazia"):
        await HallucinationDetector(judge=_FakeJudge(""), config=strict_cfg).detect(q_in)

    mem_det = HallucinationDetector()
    sample = EvalInput(query="Q", contexts=_CTXS, answer="A matrícula abre em março. Bolsa 50%.")

    async def call(_c: int, _n: int) -> None:
        await mem_det.evaluate(sample)
        await asyncio.sleep(0)

    prof = await profile(call, clients=4, seconds=2.6, warmup=1.0, interval=0.15)
    assert prof.bytes_per_call() <= MAX_BYTES_PER_CALL
