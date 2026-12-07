"""Testes dos avaliadores de precisão e recall de contexto e `tracemalloc`."""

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
from app.clients.interfaces import BaseEmbeddingClient, MockEmbeddingClient
from app.errors.exceptions import EmbeddingServiceError
from app.evals import (
    BaseEvaluator,
    ContextEvalConfig,
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
    EvalInput,
)
from app.evals.context import _average_precision


class _FakeJudge:
    def __init__(self, reply: Any = None, *, exc: Exception | None = None) -> None:
        self._reply, self._exc = reply, exc

    async def chat(self, messages: list[dict[str, str]], *, model: str, **options: Any) -> Any:
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(content=self._reply)


class _TestEmb(BaseEmbeddingClient):
    dimension = 2

    def __init__(self, *, fail: bool = False, match: bool = False) -> None:
        self._fail, self._match = fail, match

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._fail:
            raise EmbeddingServiceError("down")
        if not self._match:
            return []
        return [
            [1.0, 0.0] if any(w in t.lower() for w in ("semântica", "sinônimo")) else [0.0, 0.0]
            for t in texts
        ]


def _inp(q: str, ctx: list[str], a: str = "x", gt: str | None = None) -> EvalInput:
    return EvalInput(query=q, contexts=ctx, answer=a, ground_truth=gt)


def test_average_precision_and_config_validation() -> None:
    assert _average_precision([True, True, False])[0] == 1.0
    assert _average_precision([False, True, True])[0] == 0.5833
    assert _average_precision([False, False])[0] == 0.0
    bad: tuple[dict[str, Any], ...] = (
        {"model": " "},
        {"threshold": 1.2},
        {"threshold": True},
        {"embedding_weight": -0.1},
        {"max_contexts": 0},
        {"max_context_chars": 40},
    )
    for kw in bad:
        with pytest.raises(ValueError):
            ContextEvalConfig(**kw)


async def test_context_precision_and_recall_llm_judge_and_prometheus() -> None:
    prec_json = json.dumps(
        {
            "verdicts": [
                {"index": 0, "relevant": False},
                {"index": 1, "relevant": True},
                {"index": 2, "relevant": True},
                {"index": 99, "relevant": True},
            ]
        }
    )

    def gw_ok(req: httpx.Request) -> httpx.Response:
        msg = {"role": "assistant", "content": prec_json}
        return httpx.Response(
            200, json={"id": "1", "model": "m", "choices": [{"index": 0, "message": msg}]}
        )

    cfg = ContextEvalConfig(threshold=0.7, publish_metric=True, max_context_chars=110)
    ctx = ["Aviso de biblioteca.", "A matrícula abre em março.", "Texto longo extra " * 15]
    async with GatewayClient("http://gw:8080", transport=httpx.MockTransport(gw_ok)) as gw:
        pev = ContextPrecisionEvaluator(judge=gw, config=cfg)
        assert isinstance(pev, BaseEvaluator) and pev.name == "context_precision"
        pout = await pev.evaluate(_inp("Quando abre matrícula?", ctx, "Março"))
        assert (
            pout.score == 0.5833 and not pout.passed and pout.metadata["relevant_indices"] == [1, 2]
        )

    rec_json = json.dumps(
        {
            "verdicts": [
                {"claim": "Matrícula em março.", "supported": True, "evidence_indices": [1]},
                {"claim": "Transporte grátis.", "supported": False, "evidence_indices": []},
            ]
        }
    )
    rev = ContextRecallEvaluator(judge=_FakeJudge(f"```json\n{rec_json}\n```"), config=cfg)
    assert isinstance(rev, BaseEvaluator) and rev.name == "context_recall"
    rout = await rev.evaluate(
        _inp("Regras?", ctx[:2], "x", "Matrícula em março. Transporte grátis.")
    )
    assert rout.score == 0.5 and rout.metadata["attributed_contexts"] == [1]
    assert rout.metadata["missing_claims"] == ["Transporte grátis."]

    families = {f.name: f for f in text_string_to_metric_families(metrics.render().decode())}
    seen = {
        s.labels["metric"]: s.value
        for s in families["brain_router_eval_score"].samples
        if s.labels["metric"] in ("context_precision", "context_recall")
    }
    assert seen == {"context_precision": 0.5833, "context_recall": 0.5}


async def test_fallbacks_edge_cases_and_tracemalloc() -> None:
    emb = MockEmbeddingClient(dimension=16)
    ctx = ["A matrícula abre em fevereiro.", "Biblioteca até dez."]

    pev_fb = ContextPrecisionEvaluator(judge=_FakeJudge(exc=GatewayError("down")), embedder=emb)
    p_res = await pev_fb.evaluate(_inp("Quando abre a matrícula?", ctx, "Fev"))
    assert p_res.metadata["mode"] == "fallback:heuristic+embedding" and p_res.score > 0.0

    pev_lex = ContextPrecisionEvaluator()
    assert (await pev_lex.evaluate(_inp("Matrícula?", ctx))).metadata["mode"] == "heuristic"
    bad_p = await ContextPrecisionEvaluator(embedder=_TestEmb(fail=True)).evaluate(
        _inp("Matrícula?", ctx)
    )
    assert bad_p.metadata["mode"] == "heuristic"
    assert (await pev_lex.evaluate(_inp("Matrícula?", []))).score == 0.0
    assert (await pev_lex.evaluate(_inp("ok ?", ctx))).score == 1.0

    rev_fb = ContextRecallEvaluator(
        judge=_FakeJudge(exc=GatewayError("down")), embedder=_TestEmb(match=True)
    )
    r_ctx = ["Matrícula em fevereiro.", "Equivalência semântica."]
    r_res = await rev_fb.evaluate(
        _inp("Q?", r_ctx, "Matrícula fevereiro. Sinônimo direto. Marte azul.")
    )
    assert r_res.metadata["mode"] == "fallback:heuristic+embedding" and r_res.score == 0.6667

    rev_bad = ContextRecallEvaluator(embedder=_TestEmb(fail=True))
    assert (await rev_bad.evaluate(_inp("Q?", ctx, "Marte azul."))).metadata["mode"] == "heuristic"
    assert (await rev_bad.evaluate(_inp("Q?", ctx, "   "))).score == 0.0
    assert (await rev_bad.evaluate(_inp("Q?", [], "Algo."))).score == 0.0
    assert (await rev_bad.evaluate(_inp("Q?", ctx, "ok !!"))).score == 1.0

    strict_cfg = ContextEvalConfig(fallback_to_heuristic=False)
    for cls in (ContextPrecisionEvaluator, ContextRecallEvaluator):
        with pytest.raises(ValueError, match="vazia"):
            await cls(judge=_FakeJudge(""), config=strict_cfg).evaluate(
                _inp("Matrícula?", ctx, "Matrícula fevereiro.")
            )

    p_mem, r_mem = ContextPrecisionEvaluator(embedder=emb), ContextRecallEvaluator(embedder=emb)
    sample = _inp("Matrícula fevereiro?", ctx, "Matrícula fevereiro.", "Matrícula fevereiro.")

    async def call(_c: int, _n: int) -> None:
        await p_mem.evaluate(sample)
        await r_mem.evaluate(sample)
        await asyncio.sleep(0)

    p = await profile(call, clients=4, seconds=1.4, warmup=0.2, interval=0.05)
    assert p.bytes_per_call() <= MAX_BYTES_PER_CALL
