"""Benchmark de aceitação das métricas de avaliação RAG: acurácia contra um gabarito rotulado.

As métricas (`faithfulness`, `relevance`, `context_*`, `hallucination_free`) só servem de portão
se o veredito `passed` delas concordar com o que um humano diria. Este módulo mede isso:
`build_benchmark(n, seed=s)` deriva do dataset sintético (`generate_dataset`) variantes rotuladas
de cada amostra e `run_benchmark` compara o `passed` de cada avaliador com o rótulo, gerando
matriz de confusão, acurácia, precisão, recall e F1 por métrica.

Variantes (rótulo esperado por métrica; métrica ausente do rótulo não é contada):

- `grounded`: resposta de referência com o trecho certo nos contextos → tudo passa, exceto
  `context_precision`, que só passa com o trecho certo em 1º (AP de ranking).
- `off_topic`: resposta de outra amostra cujo tema não está em nenhum contexto → falham
  fidelidade, alucinação e relevância; contextos intactos (métricas de contexto como `grounded`).
- `entity_swap`: resposta de outra amostra com o mesmo tema de um distrator (mesmo template,
  curso/datas/números trocados) → falham alucinação e relevância. A fidelidade não é rotulada:
  no modo léxico ela mede cobertura de termos e não distingue entidades do mesmo template — é
  o papel do `HallucinationDetector` (números e negações).
- `missing_gold`: o trecho certo é removido dos contextos → falham fidelidade, alucinação e as
  métricas de contexto; a resposta continua relevante à pergunta.

Determinístico e offline: sem LLM judge nem embeddings, os avaliadores caem no modo léxico.
"""

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.evals.dataset import _TEMPLATES, generate_dataset
from app.evals.interfaces import BaseEvaluator, EvalInput

CaseKind = Literal["grounded", "off_topic", "entity_swap", "missing_gold"]
MIN_ACCURACY = 0.90
# Limiares calibrados para o modo léxico (sem LLM): a relevância léxica é a fração dos termos
# da pergunta repetidos na resposta, e uma resposta correta e concisa cobre ~40% deles.
OFFLINE_THRESHOLDS: Mapping[str, float] = {"relevance": 0.35}


@dataclass(frozen=True)
class LabeledCase:
    """Amostra de avaliação com o veredito esperado por métrica (o gabarito)."""

    case_id: str
    kind: CaseKind
    sample: EvalInput
    expected: dict[str, bool] = field(default_factory=dict)


class MetricAccuracy(BaseModel):
    """Matriz de confusão de uma métrica (positivo = `passed=True`) e as taxas derivadas."""

    metric: str
    tp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    misclassified: list[str] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


class BenchmarkReport(BaseModel):
    """Resultado consolidado do benchmark: acurácia por métrica e global (micro)."""

    cases: int = Field(ge=0)
    min_accuracy: float = Field(ge=0.0, le=1.0)
    metrics: list[MetricAccuracy]

    @property
    def overall_accuracy(self) -> float:
        total = sum(m.total for m in self.metrics)
        return sum(m.tp + m.tn for m in self.metrics) / total if total else 0.0

    @property
    def failing_metrics(self) -> list[str]:
        return [m.metric for m in self.metrics if m.accuracy < self.min_accuracy]

    @property
    def passed(self) -> bool:
        return bool(self.metrics) and not self.failing_metrics

    def to_markdown(self) -> str:
        verdict = "aprovado" if self.passed else "**reprovado**"
        lines = [
            f"### Benchmark de evals — {verdict}",
            "",
            f"Casos: {self.cases} | Acurácia global: {self.overall_accuracy:.4f} | "
            f"Mínimo exigido: {self.min_accuracy:.2f}",
            "",
            "| Métrica | Acurácia | Precisão | Recall | F1 | TP | TN | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        lines.extend(
            f"| {m.metric} | {m.accuracy:.4f} | {m.precision:.4f} | {m.recall:.4f} | "
            f"{m.f1:.4f} | {m.tp} | {m.tn} | {m.fp} | {m.fn} |"
            for m in self.metrics
        )
        return "\n".join(lines) + "\n"


def _labels(kind: CaseKind, gold_first: bool) -> dict[str, bool]:
    ok = kind != "missing_gold"
    labels = {
        "context_precision": ok and gold_first,
        "context_recall": ok,
        "relevance": kind in ("grounded", "missing_gold"),
        "hallucination_free": kind == "grounded",
    }
    if kind != "entity_swap":  # limitação documentada do modo léxico da fidelidade
        labels["faithfulness"] = kind == "grounded"
    return labels


_TOPIC_RES = tuple(
    (t.topic, re.compile(re.sub(r"\\\{\w+\\\}", ".+?", re.escape(t.context)))) for t in _TEMPLATES
)


def context_topics(contexts: Sequence[str]) -> set[str]:
    """Temas dos templates do dataset sintético presentes nos contextos."""
    return {topic for c in contexts for topic, rx in _TOPIC_RES if rx.fullmatch(c)}


def build_benchmark(size: int = 60, *, seed: int = 0, distractors: int = 2) -> list[LabeledCase]:
    """Gera até `4 * size` casos rotulados e determinísticos a partir do dataset sintético."""
    if size < 2:
        raise ValueError("size deve ser >= 2 para trocar respostas entre amostras")
    samples = generate_dataset(size, seed=seed, distractors=distractors)
    cases: list[LabeledCase] = []
    for i, s in enumerate(samples):
        sid, gold, topic = str(s.metadata["id"]), int(s.metadata["gold_index"]), s.metadata["topic"]
        present, ring = context_topics(s.contexts), samples[i + 1 :] + samples[:i]
        off = next((o for o in ring if o.metadata["topic"] not in present), None)
        swap = next((o for o in ring if o.metadata["topic"] in present - {topic}), None)
        variants: list[tuple[CaseKind, EvalInput]] = [("grounded", s)]
        if off is not None:
            variants.append(("off_topic", s.model_copy(update={"answer": off.answer})))
        if swap is not None:
            variants.append(("entity_swap", s.model_copy(update={"answer": swap.answer})))
        rest = [c for j, c in enumerate(s.contexts) if j != gold]
        variants.append(("missing_gold", s.model_copy(update={"contexts": rest})))
        cases.extend(
            LabeledCase(f"{sid}/{kind}", kind, sample, _labels(kind, gold == 0))
            for kind, sample in variants
        )
    return cases


async def run_benchmark(
    evaluators: Sequence[BaseEvaluator],
    cases: Sequence[LabeledCase],
    *,
    min_accuracy: float = MIN_ACCURACY,
    thresholds: Mapping[str, float] | None = None,
) -> BenchmarkReport:
    """Executa cada avaliador sobre os casos rotulados e mede a concordância com o gabarito.

    `thresholds` sobrescreve o limiar por métrica (padrão `OFFLINE_THRESHOLDS`; `{}` usa o
    `default_threshold` de cada avaliador).
    """
    if not evaluators or not cases:
        raise ValueError("evaluators e cases não podem ser vazios")
    if not 0.0 <= min_accuracy <= 1.0:
        raise ValueError(f"min_accuracy deve estar em [0, 1], veio {min_accuracy!r}")
    limits = dict(OFFLINE_THRESHOLDS if thresholds is None else thresholds)
    metrics: list[MetricAccuracy] = []
    for ev in evaluators:
        scored = [c for c in cases if ev.name in c.expected]
        outs = await asyncio.gather(
            *(ev.evaluate(c.sample, threshold=limits.get(ev.name)) for c in scored)
        )
        cm = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        wrong: list[str] = []
        for case, out in zip(scored, outs, strict=True):
            exp = case.expected[ev.name]
            cm[("t" if out.passed == exp else "f") + ("p" if out.passed else "n")] += 1
            if out.passed != exp:
                wrong.append(case.case_id)
        metrics.append(MetricAccuracy(metric=ev.name, misclassified=wrong, **cm))
    return BenchmarkReport(cases=len(cases), min_accuracy=min_accuracy, metrics=metrics)
