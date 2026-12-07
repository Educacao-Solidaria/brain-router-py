"""Testes unitários para o gerador de relatórios de auditoria Markdown (`app.evals.reporter`)."""

import asyncio
from typing import Any

import pytest

from app.bench.memleak import MAX_BYTES_PER_CALL, profile
from app.evals import (
    ComparisonReport,
    EvalInput,
    EvalOutput,
    EvalReporter,
    EvalRunRecord,
    FaithfulnessEvaluator,
    HallucinationDetector,
    MetricSummary,
    ReportConfig,
    generate_dataset_samples,
)
from app.schemas.mcp import EvalMetric, EvalRunOutput


def _out(name: str, score: float, rsn: str = "ok", flg: list[str] | None = None) -> EvalOutput:
    meta = {} if flg is None else {"flagged_sentences": flg}
    return EvalOutput(
        metric_name=name, score=score, passed=score >= 0.7, threshold=0.7, reason=rsn, metadata=meta
    )


def test_config_and_record_builders_validation() -> None:
    bad: list[tuple[str, Any]] = [("decimals", -1), ("decimals", True), ("max_cell_chars", 10)]
    bad += [("regression_tolerance", -0.1), ("regression_tolerance", float("nan"))]
    for k, v in bad:
        with pytest.raises(ValueError):
            ReportConfig(**{k: v})

    with pytest.raises(ValueError, match="outputs vazio"):
        EvalRunRecord.from_outputs([])
    empty = EvalRunOutput(metrics=[], overall_score=0.0, passed_all=True, evaluation_id="e")
    with pytest.raises(ValueError, match="sem métricas"):
        EvalRunRecord.from_eval_run(empty)

    em = EvalMetric(name="faithfulness", score=0.92, passed=True, reasoning="Aderente")
    mcp = EvalRunOutput(metrics=[em], overall_score=0.92, passed_all=True, evaluation_id="eval-1")
    rec = EvalRunRecord.from_eval_run(mcp, label="baseline")
    assert (rec.label, rec.overall_score, rec.evaluation_id) == ("baseline", 0.92, "eval-1")
    assert "Qualidade RAG: mcp — passou" in EvalReporter().render_run(mcp, label="mcp")

    outs = [_out("faithfulness", 0.8), _out("faithfulness", 0.6), _out("relevance", 0.9)]
    agg = EvalRunRecord.from_outputs(outs, label="s", sample_count=2)
    assert {m.name: m for m in agg.metrics}["faithfulness"].score == 0.7
    assert agg.overall_score == 0.8 and agg.passed_all


def test_render_run_escaping_comparison_and_matrix() -> None:
    rep = EvalReporter(ReportConfig(decimals=4, max_cell_chars=50))
    dirty = "Falha\u200b com | pipe e `crase` \\ barra\ne quebra " + "x" * 60
    md1 = rep.render_run([_out("z_metric", 0.9, dirty)], label="unico")
    assert "### Auditoria de Qualidade RAG: unico — passou" in md1
    assert "\\| pipe e \\`crase\\` \\\\ barra e quebra" in md1 and "…" in md1 and "\x00" not in md1

    r_none = EvalRunRecord(
        label="n/a",
        metrics=[MetricSummary(name="m", score=0.5)],
        overall_score=0.5,
        passed_all=True,
    )
    assert "| m | 0.5000 | — | — | — |" in rep.render_run(r_none)

    o1 = [_out("relevance", 0.85), _out("faithfulness", 0.6, flg=["Frase|A\x00"])]
    r1 = EvalRunRecord.from_outputs(o1, label="base|1", evaluation_id="id-1")
    md_r1 = rep.render_run(r1)
    assert "### Auditoria de Qualidade RAG: base|1 — **reprovado**" in md_r1
    assert "ID: `id-1`" in md_r1 and "#### Sentenças/itens sinalizados" in md_r1
    assert "- `faithfulness`: Frase|A" in md_r1

    o2 = [_out("relevance", 0.85004), _out("faithfulness", 0.9), _out("hallucination_free", 0.95)]
    r2 = EvalRunRecord.from_outputs(o2, label="candidato")
    cmp_rep: ComparisonReport = rep.compare(r1, r2)
    assert (cmp_rep.improved_count, cmp_rep.regressed_count, cmp_rep.unchanged_count) == (1, 0, 1)
    assert cmp_rep.passed_all and "aprovado" in cmp_rep.markdown
    assert "| hallucination_free | — | 0.9500 | — | 0.7000 | adicionada |" in cmp_rep.markdown

    r3 = EvalRunRecord.from_outputs([_out("faithfulness", 0.4)], label="pior")
    reg = rep.compare(r2, r3)
    assert reg.regressed_count == 1 and not reg.passed_all and "**regrediu**" in reg.markdown
    assert "| relevance | 0.8500 | — | — | 0.7000 | removida |" in reg.markdown

    unordered = EvalReporter(ReportConfig(sort_metrics=False, include_details=False))
    md_un = unordered.render_run(r1)
    assert md_un.index("| relevance |") < md_un.index("| faithfulness |")
    assert "sinalizados" not in md_un

    matrix = unordered.render_matrix([r1, r2, [_out("faithfulness", 0.4)]])
    assert "| Métrica | base\\|1 | candidato | run-3 |" in matrix
    assert "| **Média geral** | 0.7250 | 0.9000 | 0.4000 |" in matrix
    with pytest.raises(ValueError, match="ao menos 2"):
        rep.render_matrix([r1])


async def test_audit_end_to_end_and_tracemalloc() -> None:
    rep = EvalReporter()
    with pytest.raises(ValueError, match="vazios"):
        await rep.audit([], [EvalInput(query="Q", answer="A")])
    with pytest.raises(ValueError, match="vazios"):
        await rep.audit([FaithfulnessEvaluator()], [])

    samples = generate_dataset_samples(5, seed=0, distractors=3)
    evs = [FaithfulnessEvaluator(), HallucinationDetector()]
    rec, md = await rep.audit(evs, samples, label="gate")
    assert rec.suite == "suite" and rec.sample_count == 5 and rec.passed_all
    assert rec.overall_score == 1.0 and "### Auditoria de Qualidade RAG: gate — passou" in md

    b = EvalRunRecord.from_outputs([_out("faithfulness", 0.8), _out("relevance", 0.7)], label="b")
    c = EvalRunRecord.from_outputs([_out("faithfulness", 0.9), _out("relevance", 0.8)], label="c")

    async def call(_c: int, _n: int) -> None:
        _ = rep.compare(b, c).markdown
        _ = rep.render_run(c)
        await asyncio.sleep(0)

    prof = await profile(call, clients=4, seconds=2.0, warmup=0.4, interval=0.15)
    assert prof.bytes_per_call() <= MAX_BYTES_PER_CALL
