"""Testes unitários da tool MCP `run_eval` (`app.mcp.eval`)."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from app.clients.interfaces import MockEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.mcp import RUN_EVAL_TOOL, FastMCPServer, register_run_eval, run_eval_handler
from app.perf import get_stats
from app.schemas.mcp import EvalRunInput, EvalRunOutput

_CTX = ["A matrícula do curso abre em março na secretaria da unidade Centro."]
_SINGLE = {
    "query": "Quando abre a matrícula do curso?",
    "response": "A matrícula do curso abre em março na secretaria.",
    "contexts": _CTX,
    "ground_truth": "A matrícula do curso abre em março.",
}


class _Judge:
    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, 0

    async def chat(self, messages: list[dict[str, str]], *, model: str, **options: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(content=self.reply)


async def _call(server: FastMCPServer, args: dict[str, Any]) -> dict[str, Any]:
    return await server.call_tool(RUN_EVAL_TOOL, args)


async def test_registers_schema_and_runs_single_eval_via_jsonrpc() -> None:
    server = FastMCPServer()
    register_run_eval(server)

    listed = await server.handle_jsonrpc({"jsonrpc": "2.0", "id": "1", "method": "tools/list"})
    tool = {t["name"]: t for t in listed["result"]["tools"]}[RUN_EVAL_TOOL]
    assert {"query", "response", "suite", "metrics", "threshold", "sample_size"} <= set(
        tool["inputSchema"]["properties"]
    )

    before = get_stats("mcp.run_eval").calls
    resp = await server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "2",
            "method": "tools/call",
            "params": {"name": RUN_EVAL_TOOL, "arguments": _SINGLE},
        }
    )
    assert resp["result"]["isError"] is False
    out = EvalRunOutput.model_validate(resp["result"]["structuredContent"])
    assert [m.name for m in out.metrics] == [
        "faithfulness",
        "relevance",
        "context_precision",
        "context_recall",
    ]
    assert out.suite == "single" and out.sample_count == 1 and out.duration_ms >= 0
    assert out.evaluation_id.startswith("eval-") and "[single]" in out.summary
    assert 0.0 <= out.overall_score <= 1.0
    assert out.passed_all is all(m.passed for m in out.metrics)
    assert get_stats("mcp.run_eval").calls == before + 1


async def test_metric_selection_dedup_threshold_and_sanitization() -> None:
    server = FastMCPServer()
    register_run_eval(server)

    res = await _call(
        server,
        {
            **_SINGLE,
            "query": "Quando abre a ma\u200btrícula do curso?",
            "metrics": ["relevance", "faithfulness", "relevance"],
            "threshold": 1.0,
        },
    )
    sc = res["structuredContent"]
    assert res["isError"] is False
    assert [m["name"] for m in sc["metrics"]] == ["relevance", "faithfulness"]
    assert sc["overall_score"] == round(sum(m["score"] for m in sc["metrics"]) / 2, 4)
    hi = await _call(server, {**_SINGLE, "metrics": ["faithfulness"], "threshold": 0.0})
    assert hi["structuredContent"]["passed_all"] is True
    lo = await _call(
        server,
        {**_SINGLE, "response": "Marte é azul.", "metrics": ["faithfulness"], "threshold": 0.9},
    )
    assert lo["structuredContent"]["passed_all"] is False
    assert lo["structuredContent"]["overall_score"] < 0.9


async def test_dataset_gate_suite_scores_synthetic_retrieval() -> None:
    server = FastMCPServer()
    register_run_eval(server)

    res = await _call(
        server,
        {"suite": "dataset_gate", "sample_size": 12, "metrics": ["faithfulness", "context_recall"]},
    )
    sc = res["structuredContent"]
    assert res["isError"] is False
    assert sc["suite"] == "dataset_gate" and sc["sample_count"] == 12
    assert [m["name"] for m in sc["metrics"]] == ["faithfulness", "context_recall"]
    assert all(m["score"] >= 0.85 and m["passed"] for m in sc["metrics"])
    assert sc["passed_all"] is True and "Média em 12 amostras" in sc["metrics"][0]["reasoning"]

    strict = await _call(
        server,
        {
            "suite": "dataset_gate",
            "sample_size": 5,
            "metrics": ["context_precision"],
            "threshold": 1.0,
        },
    )
    assert strict["structuredContent"]["metrics"][0]["name"] == "context_precision"


async def test_uses_llm_judge_when_provided() -> None:
    verdicts = {
        "verdicts": [{"claim": "Matrícula em março.", "supported": True, "evidence_indices": [0]}]
    }
    judge = _Judge(json.dumps(verdicts))
    server = FastMCPServer()
    register_run_eval(server, judge=judge, embedder=MockEmbeddingClient(dimension=8))

    res = await _call(server, {**_SINGLE, "metrics": ["faithfulness"]})
    sc = res["structuredContent"]
    assert judge.calls == 1 and sc["metrics"][0]["score"] == 1.0
    assert "LLM" in sc["metrics"][0]["reasoning"]


def test_input_schema_validation() -> None:
    assert EvalRunInput(suite="dataset_gate").query == ""
    for bad in (
        {"query": "  "},
        {"query": "q", "metrics": []},
        {"query": "q", "metrics": ["nope"]},
        {"query": "q", "threshold": 1.5},
        {"suite": "dataset_gate", "sample_size": 0},
        {"suite": "dataset_gate", "sample_size": 201},
        {"suite": "outra"},
    ):
        with pytest.raises(ValidationError):
            EvalRunInput.model_validate(bad)


async def test_validation_errors_timeout_and_error_masking() -> None:
    server = FastMCPServer()
    register_run_eval(server)
    bad = await _call(server, {"query": ""})
    assert bad["isError"] is True and "Argumentos inválidos" in bad["content"][0]["text"]

    invisible = await _call(server, {**_SINGLE, "query": "\u200b\x00 x"[:2]})
    assert invisible["isError"] is True and "limpeza" in invisible["content"][0]["text"]

    async def slow(_: EvalRunInput) -> EvalRunOutput:
        await asyncio.sleep(5)
        raise AssertionError("não deveria chegar")

    async def crash(_: EvalRunInput) -> EvalRunOutput:
        raise RuntimeError("postgresql://brain:SENHA_SECRETA@db/app")

    async def domain(_: EvalRunInput) -> EvalRunOutput:
        raise BrainRouterError("falha controlada", code="eval_error", http_status=400)

    register_run_eval(server, crash, name="eval_crash")
    register_run_eval(server, domain, name="eval_domain")
    raw = await server.call_tool("eval_crash", _SINGLE)
    assert raw["isError"] is True and "SENHA_SECRETA" not in raw["content"][0]["text"]
    assert "erro interno" in raw["content"][0]["text"]
    dom = await server.call_tool("eval_domain", _SINGLE)
    assert dom["isError"] is True and "falha controlada" in dom["content"][0]["text"]

    timed_out = FastMCPServer()
    register_run_eval(timed_out, run_eval_handler(timeout_seconds=0.001))
    await_slow = await timed_out.call_tool(
        RUN_EVAL_TOOL, {"suite": "dataset_gate", "sample_size": 200}
    )
    assert await_slow["isError"] is True and "tempo esgotado" in await_slow["content"][0]["text"]


def test_registration_and_handler_argument_validation() -> None:
    server = FastMCPServer()
    with pytest.raises(ValueError, match="name"):
        register_run_eval(server, name=" ")
    for bad in (0, -1, float("nan"), float("inf"), True, "30"):
        with pytest.raises(ValueError, match="timeout_seconds"):
            run_eval_handler(timeout_seconds=bad)  # type: ignore[arg-type]
    register_run_eval(server)
    with pytest.raises(ValueError, match="já foi registrada"):
        register_run_eval(server)
