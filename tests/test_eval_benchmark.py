"""Teste de aceitação das métricas de avaliação: acurácia >90% contra o gabarito rotulado.

Offline e determinístico: sem LLM judge nem embeddings, todos os avaliadores rodam no modo
léxico sobre `build_benchmark` (derivado de `generate_dataset`).
"""

from collections import Counter

import pytest

from app.evals import (
    BaseEvaluator,
    BenchmarkReport,
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
    EvalInput,
    EvalOutput,
    HallucinationDetector,
    LLMFaithfulnessEvaluator,
    LLMRelevanceEvaluator,
    MetricAccuracy,
    build_benchmark,
    run_benchmark,
)
from app.evals.benchmark import MIN_ACCURACY, OFFLINE_THRESHOLDS, context_topics

METRICS = ("faithfulness", "hallucination_free", "relevance", "context_precision", "context_recall")


def _suite() -> list[BaseEvaluator]:
    return [
        LLMFaithfulnessEvaluator(),
        HallucinationDetector(),
        LLMRelevanceEvaluator(),
        ContextPrecisionEvaluator(),
        ContextRecallEvaluator(),
    ]


class _Always(BaseEvaluator):
    def __init__(self, name: str, verdict: bool) -> None:
        self._name, self._verdict = name, verdict
        self.thresholds: list[float | None] = []

    @property
    def name(self) -> str:
        return self._name

    async def evaluate(self, input_data: EvalInput, threshold: float | None = None) -> EvalOutput:
        self.thresholds.append(threshold)
        score = 1.0 if self._verdict else 0.0
        return EvalOutput(metric_name=self._name, score=score, passed=self._verdict, reason="stub")


async def test_acceptance_every_metric_above_90_percent() -> None:
    cases = build_benchmark(100, seed=0)
    report = await run_benchmark(_suite(), cases)

    assert report.passed, report.to_markdown()
    assert report.failing_metrics == []
    assert [m.metric for m in report.metrics] == list(METRICS)
    for m in report.metrics:
        assert m.accuracy > MIN_ACCURACY, (m.metric, m.misclassified)
        assert m.recall == 1.0, m.metric  # nenhuma resposta boa reprovada
        assert m.f1 > 0.9, m.metric
        assert m.tp > 0 and m.tn > 0, m.metric  # positivos e negativos de verdade
    assert report.overall_accuracy > 0.95


@pytest.mark.parametrize(("seed", "distractors"), [(1, 1), (7, 2), (3, 3)])
async def test_accuracy_holds_across_seeds_and_distractors(seed: int, distractors: int) -> None:
    report = await run_benchmark(_suite(), build_benchmark(60, seed=seed, distractors=distractors))
    assert report.passed, report.to_markdown()
    assert report.overall_accuracy > MIN_ACCURACY


async def test_benchmark_is_deterministic() -> None:
    first, second = build_benchmark(30, seed=5), build_benchmark(30, seed=5)
    assert first == second
    r1, r2 = await run_benchmark(_suite(), first), await run_benchmark(_suite(), second)
    assert r1.model_dump() == r2.model_dump()
    assert r1.to_markdown() == r2.to_markdown()


def test_build_benchmark_labels_and_variants() -> None:
    cases = build_benchmark(40, seed=2)
    kinds = Counter(c.kind for c in cases)
    assert set(kinds) == {"grounded", "off_topic", "entity_swap", "missing_gold"}
    assert kinds["grounded"] == kinds["missing_gold"] == 40
    assert len({c.case_id for c in cases}) == len(cases)

    by_id = {c.case_id: c for c in cases}
    for c in cases:
        base = by_id[c.case_id.rsplit("/", 1)[0] + "/grounded"].sample
        gold = base.contexts[int(base.metadata["gold_index"])]
        topic = base.metadata["topic"]
        if c.kind == "grounded":
            assert c.sample is base
            assert all(v for k, v in c.expected.items() if k != "context_precision")
            assert c.expected["context_precision"] == (base.metadata["gold_index"] == 0)
        elif c.kind == "off_topic":
            assert c.sample.answer != base.answer and c.sample.contexts == base.contexts
            assert not c.expected["faithfulness"] and not c.expected["relevance"]
            assert not context_topics([c.sample.answer]) & context_topics(base.contexts)
        elif c.kind == "entity_swap":
            assert c.sample.answer != base.answer
            assert "faithfulness" not in c.expected
            assert not c.expected["hallucination_free"] and not c.expected["relevance"]
        else:
            assert gold not in c.sample.contexts and c.sample.answer == base.answer
            assert c.expected["relevance"] and not c.expected["context_recall"]
            assert topic not in context_topics(c.sample.contexts)


def test_build_benchmark_rejects_tiny_size() -> None:
    with pytest.raises(ValueError, match="size"):
        build_benchmark(1)


def test_context_topics_matches_templates_only() -> None:
    sample = build_benchmark(2, seed=0)[0].sample
    assert sample.metadata["topic"] in context_topics(sample.contexts)
    assert context_topics(["texto livre sem template"]) == set()


def test_metric_accuracy_math() -> None:
    m = MetricAccuracy(metric="x", tp=8, tn=1, fp=1, fn=0)
    assert m.total == 10
    assert m.accuracy == pytest.approx(0.9)
    assert m.precision == pytest.approx(8 / 9)
    assert m.recall == 1.0
    assert m.f1 == pytest.approx(2 * (8 / 9) / (8 / 9 + 1))
    empty = MetricAccuracy(metric="y", tp=0, tn=0, fp=0, fn=0)
    assert (empty.accuracy, empty.precision, empty.recall, empty.f1) == (0.0, 0.0, 0.0, 0.0)


async def test_run_benchmark_counts_confusion_matrix() -> None:
    cases = build_benchmark(20, seed=0)
    yes, no = _Always("relevance", True), _Always("faithfulness", False)
    report = await run_benchmark([yes, no], cases)
    rel, faith = report.metrics

    pos_rel = sum(c.expected["relevance"] for c in cases)
    assert (rel.tp, rel.fp, rel.tn, rel.fn) == (pos_rel, len(cases) - pos_rel, 0, 0)
    labeled = [c for c in cases if "faithfulness" in c.expected]
    pos_faith = sum(c.expected["faithfulness"] for c in labeled)
    assert (faith.tp, faith.fn, faith.tn) == (0, pos_faith, len(labeled) - pos_faith)
    assert len(faith.misclassified) == pos_faith
    assert not report.passed and set(report.failing_metrics) == {"relevance", "faithfulness"}
    assert set(yes.thresholds) == {OFFLINE_THRESHOLDS["relevance"]}
    assert set(no.thresholds) == {None}


async def test_run_benchmark_threshold_override_and_unlabeled_metric() -> None:
    cases = build_benchmark(20, seed=0)
    stub = _Always("relevance", True)
    await run_benchmark([stub], cases, thresholds={})
    assert set(stub.thresholds) == {None}

    default = await run_benchmark([LLMRelevanceEvaluator()], cases, thresholds={})
    calibrated = await run_benchmark([LLMRelevanceEvaluator()], cases)
    assert calibrated.metrics[0].accuracy > default.metrics[0].accuracy

    unknown = await run_benchmark([_Always("desconhecida", True)], cases)
    assert unknown.metrics[0].total == 0 and not unknown.passed


async def test_run_benchmark_validates_arguments() -> None:
    cases = build_benchmark(4)
    with pytest.raises(ValueError, match="vazios"):
        await run_benchmark([], cases)
    with pytest.raises(ValueError, match="vazios"):
        await run_benchmark(_suite(), [])
    with pytest.raises(ValueError, match="min_accuracy"):
        await run_benchmark(_suite(), cases, min_accuracy=1.5)


def test_report_markdown() -> None:
    ok = BenchmarkReport(
        cases=4, min_accuracy=0.9, metrics=[MetricAccuracy(metric="m", tp=2, tn=2, fp=0, fn=0)]
    )
    md = ok.to_markdown()
    assert md.startswith("### Benchmark de evals — aprovado")
    assert "| m | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2 | 2 | 0 | 0 |" in md
    bad = ok.model_copy(update={"metrics": [MetricAccuracy(metric="m", tp=1, tn=0, fp=1, fn=0)]})
    assert "**reprovado**" in bad.to_markdown() and bad.failing_metrics == ["m"]
    assert not BenchmarkReport(cases=0, min_accuracy=0.9, metrics=[]).passed
