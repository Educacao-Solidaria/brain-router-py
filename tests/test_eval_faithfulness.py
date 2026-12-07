"""Testes do avaliador de fidelidade via LLM judge, atribuição de trechos e fallback."""

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from app import metrics
from app.clients.gateway import GatewayClient, GatewayError
from app.evals import (
    BaseEvaluator,
    EvalInput,
    FaithfulnessConfig,
    LLMFaithfulnessEvaluator,
    extract_claims,
)
from app.evals.faithfulness import attribute_claim_lexical

_CTX = ["A matrícula abre em fevereiro.", "A frequência mínima exigida nas aulas é setenta."]


class _FakeJudge:
    def __init__(self, reply: Any = None, *, exc: Exception | None = None) -> None:
        self._reply, self._exc = reply, exc
        self.calls: list[tuple[list[dict[str, str]], str]] = []

    async def chat(self, messages: list[dict[str, str]], *, model: str, **options: Any) -> Any:
        self.calls.append((messages, model))
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(content=self._reply)


def test_extract_claims_lexical_attribution_and_config_validation() -> None:
    ans = (
        "A matrícula vai até março [1]. A bolsa cobre 70%.\n"
        "A matrícula vai até março; aulas à noite."
    )
    assert extract_claims(ans) == [
        "A matrícula vai até março",
        "A bolsa cobre 70%",
        "aulas à noite",
    ]
    assert extract_claims("  \x00 ") == [] and extract_claims("ok . !! \x00") == []
    assert len(extract_claims("Frase um. Frase dois. Frase três.", max_claims=2)) == 2
    assert attribute_claim_lexical("ok !", _CTX).supported is False
    combined = attribute_claim_lexical("Matrícula fevereiro frequência mínima regras", _CTX)
    assert combined.supported is True and combined.evidence_indices == [0, 1]

    bad_cfgs: tuple[dict[str, Any], ...] = (
        {"model": " "},
        {"threshold": 1.1},
        {"threshold": float("nan")},
        {"threshold": True},
        {"max_claims": 0},
        {"max_context_chars": 50},
    )
    for bad in bad_cfgs:
        with pytest.raises(ValueError):
            FaithfulnessConfig(**bad)


async def test_llm_faithfulness_judge_attribution_and_prometheus() -> None:
    payload = json.dumps(
        {
            "verdicts": [
                {
                    "claim": "Matrícula em março.",
                    "supported": True,
                    "evidence_indices": [0, 99],
                    "reason": "ok",
                },
                {
                    "claim": "Transporte gratuito.",
                    "supported": True,
                    "evidence_indices": [],
                    "reason": "sem fonte",
                },
            ]
        }
    )
    judge = _FakeJudge(f"```json\n{payload}\n```")
    cfg = FaithfulnessConfig(threshold=0.8, publish_metric=True, max_context_chars=120)
    ev = LLMFaithfulnessEvaluator(judge=judge, config=cfg)
    assert isinstance(ev, BaseEvaluator) and ev.name == "faithfulness"

    inp = EvalInput(
        query="Quando é a matrícula?",
        contexts=["A matrícula acontece em março.", "Texto extra muito longo " * 20],
        answer="Matrícula em março. Transporte gratuito.",
    )
    out = await ev.evaluate(inp)
    assert out.score == 0.5 and out.passed is False and "1/2" in out.reason
    assert out.metadata["attributed_contexts"] == [0]
    assert out.metadata["unsupported_claims"] == ["Transporte gratuito."]
    assert len(judge.calls) == 1 and "[1]" not in judge.calls[0][0][1]["content"]

    families = {f.name: f for f in text_string_to_metric_families(metrics.render().decode())}
    samples = [
        s.value
        for s in families["brain_router_eval_score"].samples
        if s.labels == {"metric": "faithfulness"}
    ]
    assert samples == [0.5]


async def test_gateway_judge_edge_cases_and_fallback() -> None:
    def gw_ok(req: httpx.Request) -> httpx.Response:
        body = {
            "id": "1",
            "model": "openai/gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "verdicts": [
                                    {
                                        "claim": "Bolsa de 70%.",
                                        "supported": True,
                                        "evidence_indices": [0],
                                    }
                                ]
                            }
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        return httpx.Response(200, json=body)

    async with GatewayClient("http://gw:8080", transport=httpx.MockTransport(gw_ok)) as gw:
        res = await LLMFaithfulnessEvaluator(judge=gw).evaluate(
            EvalInput(query="Qual a bolsa?", contexts=["A bolsa é de 70%."], answer="Bolsa de 70%.")
        )
        assert res.score == 1.0 and res.passed is True and res.metadata["mode"] == "llm"

    lex_ev = LLMFaithfulnessEvaluator(config=FaithfulnessConfig(publish_metric=True))
    lex_out = await lex_ev.evaluate(
        EvalInput(
            query="Regras", contexts=_CTX, answer="Matrícula abre em fevereiro. Marte é azul."
        )
    )
    assert lex_out.score == 0.5 and lex_out.metadata["mode"] == "lexical"

    fb_ev = LLMFaithfulnessEvaluator(judge=_FakeJudge(exc=GatewayError("down")))
    fb_out = await fb_ev.evaluate(
        EvalInput(query="Q", contexts=_CTX, answer="Matrícula abre em fevereiro.")
    )
    assert fb_out.score == 1.0 and fb_out.metadata["mode"] == "lexical_fallback"

    strict_ev = LLMFaithfulnessEvaluator(
        judge=_FakeJudge(""), config=FaithfulnessConfig(fallback_to_lexical=False)
    )
    with pytest.raises(ValueError, match="vazia"):
        await strict_ev.evaluate(
            EvalInput(query="Q", contexts=_CTX, answer="Matrícula abre em fevereiro.")
        )

    for pub in (False, True):
        ev = LLMFaithfulnessEvaluator(config=FaithfulnessConfig(publish_metric=pub))
        assert (await ev.evaluate(EvalInput(query="Q", contexts=_CTX, answer="   "))).score == 0.0
        assert (await ev.evaluate(EvalInput(query="Q", contexts=[], answer="Algo."))).score == 0.0
        assert (await ev.evaluate(EvalInput(query="Q", contexts=_CTX, answer="ok !!"))).score == 1.0
