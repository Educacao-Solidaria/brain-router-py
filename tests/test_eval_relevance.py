"""Testes do avaliador de relevância (`LLMRelevanceEvaluator`), fallback e `tracemalloc`."""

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
from app.evals import BaseEvaluator, EvalInput, LLMRelevanceEvaluator, RelevanceConfig
from app.evals.relevance import _cosine_unit, _lexical_relevance


class _FakeJudge:
    def __init__(self, reply: Any = None, *, exc: Exception | None = None) -> None:
        self._reply, self._exc = reply, exc

    async def chat(self, messages: list[dict[str, str]], *, model: str, **options: Any) -> Any:
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(content=self._reply)


class _BadEmb(BaseEmbeddingClient):
    def __init__(self, *, empty: bool = False) -> None:
        self._empty = empty

    @property
    def dimension(self) -> int:
        return 3

    async def embed_query(self, text: str) -> list[float]:
        raise EmbeddingServiceError("down")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._empty:
            return []
        raise EmbeddingServiceError("down")


def test_config_cosine_and_lexical_helpers() -> None:
    assert _cosine_unit([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine_unit([1.0], [1.0, 0.0]) == 0.0 and _cosine_unit([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert _lexical_relevance("ok ?", "resposta") == (1.0, 0, 0)
    evasive_score, _, _ = _lexical_relevance(
        "Quando abre matrícula?", "Não sei quando abre a matrícula."
    )
    assert evasive_score == 0.25

    bad: tuple[dict[str, Any], ...] = (
        {"model": " "},
        {"threshold": -0.1},
        {"threshold": True},
        {"embedding_weight": 1.2},
        {"embedding_weight": float("nan")},
        {"max_answer_chars": 20},
    )
    for kw in bad:
        with pytest.raises(ValueError):
            RelevanceConfig(**kw)


async def test_llm_relevance_gateway_evasive_clamp_and_prometheus() -> None:
    payload = json.dumps(
        {
            "score": 0.9,
            "addressed_aspects": [],
            "missing_aspects": ["prazo"],
            "is_evasive": True,
            "reason": "",
        }
    )

    def gw_ok(req: httpx.Request) -> httpx.Response:
        body = {
            "id": "1",
            "model": "openai/gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": payload}}],
        }
        return httpx.Response(200, json=body)

    cfg = RelevanceConfig(threshold=0.7, publish_metric=True)
    async with GatewayClient("http://gw:8080", transport=httpx.MockTransport(gw_ok)) as gw:
        ev = LLMRelevanceEvaluator(judge=gw, config=cfg)
        assert isinstance(ev, BaseEvaluator) and ev.name == "relevance"
        out = await ev.evaluate(
            EvalInput(query="Qual o prazo de matrícula?", answer="Não tenho essa informação agora.")
        )
        assert out.score == 0.3 and out.passed is False and out.metadata["is_evasive"] is True

    families = {f.name: f for f in text_string_to_metric_families(metrics.render().decode())}
    vals = [
        s.value
        for s in families["brain_router_eval_score"].samples
        if s.labels == {"metric": "relevance"}
    ]
    assert vals == [0.3]

    good_json = json.dumps(
        {
            "score": 0.95,
            "addressed_aspects": ["prazo de matrícula"],
            "missing_aspects": [],
            "is_evasive": False,
            "reason": "Respondeu diretamente ao prazo.",
        }
    )
    good_ev = LLMRelevanceEvaluator(judge=_FakeJudge(f"```json\n{good_json}\n```"), config=cfg)
    good_out = await good_ev.evaluate(
        EvalInput(query="Qual o prazo?", answer="O prazo vai até março.")
    )
    assert good_out.score == 0.95 and good_out.passed is True and good_out.metadata["mode"] == "llm"


async def test_fallbacks_edge_cases_and_tracemalloc() -> None:
    emb = MockEmbeddingClient(dimension=16)
    no_judge = LLMRelevanceEvaluator(embedder=emb)
    out = await no_judge.evaluate(
        EvalInput(query="Prazo de matrícula?", answer="O prazo de matrícula vai até março.")
    )
    assert out.metadata["mode"] == "lexical+embedding" and out.score > 0.7

    fb = LLMRelevanceEvaluator(judge=_FakeJudge(exc=GatewayError("down")), embedder=emb)
    fb_out = await fb.evaluate(EvalInput(query="Prazo da bolsa?", answer="A bolsa é 70%."))
    assert fb_out.metadata["mode"] == "similarity_fallback+embedding"

    bad_emb = LLMRelevanceEvaluator(embedder=_BadEmb())
    bad_out = await bad_emb.evaluate(EvalInput(query="Prazo da bolsa?", answer="Bolsa em março."))
    assert bad_out.metadata["mode"] == "lexical" and bad_out.metadata["embedding_score"] is None
    empty_emb = LLMRelevanceEvaluator(embedder=_BadEmb(empty=True))
    empty_out = await empty_emb.evaluate(EvalInput(query="Prazo da bolsa?", answer="Bolsa."))
    assert empty_out.metadata["mode"] == "lexical"

    strict = LLMRelevanceEvaluator(
        judge=_FakeJudge(""), config=RelevanceConfig(fallback_to_similarity=False)
    )
    with pytest.raises(ValueError, match="vazia"):
        await strict.evaluate(EvalInput(query="Qual o prazo?", answer="Em março."))

    assert (await no_judge.evaluate(EvalInput(query="Prazo?", answer="   "))).score == 0.0
    assert (await no_judge.evaluate(EvalInput(query="ok ?", answer="Algo."))).score == 1.0
    lex_only = await LLMRelevanceEvaluator().evaluate(
        EvalInput(query="Prazo da bolsa?", answer="Bolsa em março.")
    )
    assert lex_only.metadata["mode"] == "lexical"

    mem_ev = LLMRelevanceEvaluator(embedder=emb)

    async def call(_c: int, _n: int) -> None:
        await mem_ev.evaluate(EvalInput(query="Prazo de matrícula?", answer="Matrícula até março."))
        await asyncio.sleep(0)

    p = await profile(call, clients=4, seconds=1.4, warmup=0.2, interval=0.05)
    assert p.bytes_per_call() <= MAX_BYTES_PER_CALL
