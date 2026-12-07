"""Testes unitários do calculador de custo estimado por consulta (`app.cost_tracker`)."""

import asyncio
import math

import pytest

from app.bench.memleak import MAX_BYTES_PER_CALL, profile
from app.chunking import count_words
from app.clients.gateway import Usage
from app.cost_tracker import (
    DEFAULT_PRICING,
    CostTracker,
    ModelPricing,
    QueryCostReport,
    parse_openrouter_pricing,
)


def test_pricing_validation_openrouter_parsing_and_resolution() -> None:
    for kw in (
        {"model_id": "", "input_per_1m_usd": 0.1},
        {"model_id": "m", "input_per_1m_usd": -0.1},
        {"model_id": "m", "input_per_1m_usd": True},
        {"model_id": "m", "input_per_1m_usd": math.nan},
    ):
        with pytest.raises(ValueError):
            ModelPricing(**kw)

    p = ModelPricing.from_per_token("deepseek/deepseek-chat", prompt=2.7e-7, completion=1.1e-6)
    assert (p.input_per_1m_usd, p.output_per_1m_usd) == (0.27, 1.1)
    approx = pytest.approx
    assert p.prompt_per_token == approx(2.7e-7) and p.completion_per_token == approx(1.1e-6)

    raw = [
        {"id": "custom/model-x", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {"id": "bad/router", "pricing": {"prompt": "-1", "completion": "0.000001"}},
        {"id": "bad/str", "pricing": {"prompt": "nao", "completion": "0.000001"}},
        {"id": "", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "bad/none", "pricing": {"prompt": None, "completion": "0"}},
        {"id": "no-pricing"},
        "invalido",
    ]
    parsed = parse_openrouter_pricing({"data": raw})
    assert list(parsed) == ["custom/model-x"] and parsed["custom/model-x"].output_per_1m_usd == 2.0
    assert parse_openrouter_pricing({}) == {}

    tracker = CostTracker(parsed, token_counter_fn=lambda _: count_words)
    mini = DEFAULT_PRICING["openai/gpt-4o-mini"]
    assert tracker.resolve_pricing("openai/gpt-4o-mini:nitro") == (mini, True)
    assert tracker.resolve_pricing("gpt-4o-mini") == (mini, True)
    fp, fok = tracker.resolve_pricing("meta-llama/llama-3.3-70b-instruct:free")
    assert fok and (fp.input_per_1m_usd, fp.output_per_1m_usd) == (0.0, 0.0)
    up, uok = tracker.resolve_pricing("vendor/unpriced-model")
    assert not uok and up.input_per_1m_usd == 0.0

    strict = CostTracker(strict_unknown_model=True)
    with pytest.raises(KeyError, match="sem tabela"):
        strict.resolve_pricing("vendor/unpriced-model")
    with pytest.raises(ValueError, match="vazio"):
        strict.resolve_pricing("   ")


def test_stage_query_estimation_usage_cache_and_session() -> None:
    tracker, approx = CostTracker(token_counter_fn=lambda _: count_words), pytest.approx

    emb = tracker.estimate_stage(
        "embedding", "openai/text-embedding-3-small", input_text="cinco palavras aqui", cached=True
    )
    assert emb.input_tokens == 3 and emb.total_cost_usd == 0.0 and emb.cached

    with pytest.raises(ValueError, match=">= 0"):
        tracker.estimate_stage("llm", "openai/gpt-4o-mini", input_tokens=-1)
    with pytest.raises(ValueError, match="negativa"):
        tracker.estimate_stage("llm", "openai/gpt-4o-mini", usage={"prompt_tokens": -1})

    empty_rep = tracker.estimate_query()
    assert empty_rep.total_tokens == 0 and empty_rep.total_cost_usd == 0.0

    rep: QueryCostReport = tracker.estimate_query(
        query="Qual o prazo de matrícula?",
        contexts=["A matrícula abre em março."],
        answer="A matrícula abre em março.",
        system_prompt="Responda fielmente.",
        embedding_model="openai/text-embedding-3-small",
        llm_model="deepseek/deepseek-chat",
    )
    assert (rep.query_tokens, rep.embedding_tokens) == (5, 5)
    assert (rep.llm_input_tokens, rep.llm_output_tokens, rep.total_tokens) == (12, 5, 22)
    assert rep.embedding_cost_usd == approx(1e-7) and rep.total_cost_usd == approx(8.84e-6)
    assert rep.llm_input_cost_usd == approx(3.24e-6) and rep.llm_output_cost_usd == approx(5.5e-6)
    assert "custo=$0.000009 USD" in rep.format_summary()

    rerank = tracker.estimate_stage("rerank", "cohere/rerank-3", input_tokens=100, output_tokens=0)
    actual = tracker.estimate_query(
        query="Qual o prazo?",
        llm_model="anthropic/claude-3.5-sonnet",
        llm_usage=Usage(prompt_tokens=1000, completion_tokens=200),
        extra_stages=[rerank],
    )
    assert actual.llm_input_cost_usd == approx(0.003) and actual.llm_output_cost_usd == approx(
        0.003
    )
    assert (
        actual.unpriced_models == ["cohere/rerank-3"] and actual.stages[1].source == "actual_usage"
    )

    session = tracker.start_query("Qual a bolsa?")
    session.add_embedding("Qual a bolsa?")
    session.add_llm(
        model="qwen/qwen-2.5-72b-instruct",
        messages=[{"role": "user", "content": "Qual a bolsa?"}],
        prompt_text="Contexto extra.",
        response_text="Bolsa de cinquenta por cento.",
    )
    session.add_llm(
        model="qwen/qwen-2.5-72b-instruct", messages=[{"role": "user", "content": "Ok"}]
    )
    sr = session.report()
    assert (sr.embedding_tokens, sr.llm_input_tokens, sr.llm_output_tokens) == (3, 6, 5)


async def test_cost_tracker_with_real_tiktoken_and_tracemalloc() -> None:
    tracker = CostTracker()
    assert tracker.count_text_tokens("Matrícula em março.", "openai/text-embedding-3-small") > 0
    _ = tracker.estimate_query(query="Aquecimento.", answer="Ok.", llm_model="openai/gpt-4o-mini")

    async def call(_c: int, _n: int) -> None:
        q, ctx, ans = "Quando abre?", ["A matrícula abre em março."], "Abre em março."
        _ = tracker.estimate_query(
            query=q, contexts=ctx, answer=ans, llm_model="openai/gpt-4o-mini"
        )
        await asyncio.sleep(0)

    prof = await profile(call, clients=4, seconds=1.6, warmup=0.4, interval=0.15)
    assert prof.bytes_per_call() <= MAX_BYTES_PER_CALL
