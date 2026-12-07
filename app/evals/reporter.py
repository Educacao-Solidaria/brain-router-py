"""Gerador determinístico de relatórios de auditoria de qualidade RAG em Markdown."""

import asyncio
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, Field

from app.evals.interfaces import BaseEvaluator, EvalInput, EvalOutput
from app.sanitize import sanitize_text
from app.schemas.mcp import EvalRunOutput

DeltaStatus = Literal["improved", "regressed", "unchanged", "added", "removed"]
_STATUS_PT: dict[DeltaStatus, str] = {
    "improved": "melhorou",
    "regressed": "**regrediu**",
    "unchanged": "estável",
    "added": "adicionada",
    "removed": "removida",
}


class MetricSummary(BaseModel):
    """Resumo consolidado de uma métrica dentro de uma execução de avaliação."""

    name: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    passed: bool | None = None
    reasoning: str = ""
    flagged_items: list[str] = Field(default_factory=list)


class EvalRunRecord(BaseModel):
    """Registro normalizado de uma execução (pontual, suíte ou benchmark)."""

    label: str = Field(min_length=1)
    suite: str = "single"
    evaluation_id: str = ""
    sample_count: int = Field(1, ge=1)
    duration_ms: float = Field(0.0, ge=0.0)
    metrics: list[MetricSummary] = Field(min_length=1)
    overall_score: float = Field(ge=0.0, le=1.0)
    passed_all: bool

    @classmethod
    def from_eval_run(cls, run: EvalRunOutput, *, label: str | None = None) -> "EvalRunRecord":
        """Constrói `EvalRunRecord` a partir de `EvalRunOutput` do MCP `run_eval`."""
        if not run.metrics:
            raise ValueError("EvalRunOutput sem métricas para reportar")
        items = [
            MetricSummary(
                name=m.name, score=round(m.score, 6), passed=m.passed, reasoning=m.reasoning or ""
            )
            for m in run.metrics
        ]
        return cls(
            label=(label or run.suite or "run").strip() or "run",
            suite=run.suite,
            evaluation_id=run.evaluation_id,
            sample_count=run.sample_count,
            duration_ms=run.duration_ms,
            metrics=items,
            overall_score=round(run.overall_score, 6),
            passed_all=run.passed_all,
        )

    @classmethod
    def from_outputs(
        cls,
        outputs: Sequence[EvalOutput],
        *,
        label: str = "atual",
        suite: str = "single",
        sample_count: int = 1,
        duration_ms: float = 0.0,
        evaluation_id: str = "",
    ) -> "EvalRunRecord":
        """Agrega `EvalOutput`s (de 1 ou N amostras) por métrica em `EvalRunRecord`."""
        if not outputs:
            raise ValueError("outputs vazio: nenhuma métrica avaliada")
        grouped: dict[str, list[EvalOutput]] = {}
        for out in outputs:
            grouped.setdefault(out.metric_name, []).append(out)
        summaries: list[MetricSummary] = []
        for name, items in grouped.items():
            mean = round(fmean(i.score for i in items), 6)
            lims = [i.threshold for i in items]
            lim = lims[0] if len(set(lims)) == 1 else round(fmean(lims), 6)
            passed = all(i.passed for i in items) if len(items) == 1 else mean >= lim
            flg = list(
                dict.fromkeys(
                    t
                    for i in items
                    for t in (i.metadata.get("flagged_sentences") or ())
                    if isinstance(t, str) and t.strip()
                )
            )
            rsn = (
                items[0].reason
                if len(items) == 1
                else f"Média em {len(items)} amostra(s): {mean:.4f} (limiar {lim:.2f})."
            )
            summaries.append(
                MetricSummary(
                    name=name,
                    score=mean,
                    threshold=lim,
                    passed=passed,
                    reasoning=rsn,
                    flagged_items=flg,
                )
            )
        return cls(
            label=label.strip() or "atual",
            suite=suite,
            evaluation_id=evaluation_id,
            sample_count=sample_count,
            duration_ms=round(max(0.0, float(duration_ms)), 3),
            metrics=summaries,
            overall_score=round(fmean(s.score for s in summaries), 6),
            passed_all=all(s.passed is not False for s in summaries),
        )


class MetricDelta(BaseModel):
    """Variação comparativa entre baseline e candidato para uma métrica."""

    name: str
    baseline: float | None = None
    candidate: float | None = None
    delta: float | None = None
    threshold: float | None = None
    status: DeltaStatus


class ComparisonReport(BaseModel):
    """Relatório estruturado da comparação baseline vs candidato com Markdown renderizado."""

    baseline_label: str
    candidate_label: str
    baseline_overall: float = Field(ge=0.0, le=1.0)
    candidate_overall: float = Field(ge=0.0, le=1.0)
    overall_delta: float
    improved_count: int = Field(ge=0)
    regressed_count: int = Field(ge=0)
    unchanged_count: int = Field(ge=0)
    passed_all: bool
    deltas: list[MetricDelta]
    markdown: str


@dataclass(frozen=True)
class ReportConfig:
    """Parâmetros de formatação e detecção de regressão do `EvalReporter`."""

    decimals: int = 4
    max_cell_chars: int = 120
    regression_tolerance: float = 1e-4
    sort_metrics: bool = True
    include_details: bool = True

    def __post_init__(self) -> None:
        if type(self.decimals) is not int or not 0 <= self.decimals <= 6:
            raise ValueError(f"decimals deve estar em [0, 6], veio {self.decimals!r}")
        if type(self.max_cell_chars) is not int or self.max_cell_chars < 20:
            raise ValueError(f"max_cell_chars deve ser >= 20, veio {self.max_cell_chars!r}")
        tol = self.regression_tolerance
        if not isinstance(tol, int | float) or type(tol) is bool or not 0.0 <= float(tol) <= 0.5:
            raise ValueError(f"regression_tolerance deve estar em [0, 0.5], veio {tol!r}")


def _cell(value: str, max_len: int = 120) -> str:
    clean = " ".join(sanitize_text(value).split())
    if len(clean) > max_len:
        clean = clean[: max_len - 1].rstrip() + "…"
    return clean.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")


def _inline(value: str, max_len: int = 100) -> str:
    clean = " ".join(sanitize_text(value).split())
    return clean[: max_len - 1].rstrip() + "…" if len(clean) > max_len else clean


def _row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


RunSource = EvalRunRecord | EvalRunOutput | Sequence[EvalOutput]


class EvalReporter:
    """Compila resultados de avaliação e comparações baseline↔candidato em Markdown."""

    def __init__(self, config: ReportConfig | None = None) -> None:
        self._config = config if config is not None else ReportConfig()

    def normalize(self, run: RunSource, *, label: str | None = None) -> EvalRunRecord:
        """Normaliza `EvalRunRecord`, `EvalRunOutput` ou `Sequence[EvalOutput]`."""
        if isinstance(run, EvalRunRecord):
            return run.model_copy(update={"label": label}) if label else run
        if isinstance(run, EvalRunOutput):
            return EvalRunRecord.from_eval_run(run, label=label)
        return EvalRunRecord.from_outputs(run, label=label or "atual")

    def _keys(self, names: Iterable[str]) -> list[str]:
        return sorted(set(names)) if self._config.sort_metrics else list(dict.fromkeys(names))

    def _fmt(self, value: float | None, *, signed: bool = False) -> str:
        return "—" if value is None else f"{value:{'+' if signed else ''}.{self._config.decimals}f}"

    def render_run(
        self, run: RunSource, *, label: str | None = None, title: str | None = None
    ) -> str:
        """Renderiza relatório Markdown completo de uma única execução de avaliação."""
        rec, f = self.normalize(run, label=label), self._fmt
        verdict = "passou" if rec.passed_all else "**reprovado**"
        heading = _inline(title or f"Auditoria de Qualidade RAG: {rec.label}")
        id_part = f" | ID: `{_inline(rec.evaluation_id, 40)}`" if rec.evaluation_id else ""
        meta = (
            f"Suíte: `{_inline(rec.suite, 40)}` | Amostras: {rec.sample_count} | "
            f"Score médio: {f(rec.overall_score)} | Duração: {rec.duration_ms:.1f} ms{id_part}"
        )
        lines = [
            f"### {heading} — {verdict}",
            "",
            meta,
            "",
            _row("Métrica", "Score", "Limiar", "Situação", "Detalhe"),
            "|---|---:|---:|---|---|",
        ]
        by_name = {m.name: m for m in rec.metrics}
        details: list[tuple[str, list[str]]] = []
        for name in self._keys(by_name):
            m = by_name[name]
            st = "—" if m.passed is None else ("passou" if m.passed else "**reprovado**")
            rsn = _cell(m.reasoning or "—", self._config.max_cell_chars)
            lines.append(_row(_cell(m.name, 64), f(m.score), f(m.threshold), st, rsn))
            if m.flagged_items:
                details.append((m.name, m.flagged_items))
        if self._config.include_details and details:
            lines += ["", "#### Sentenças/itens sinalizados"]
            for m_name, items in details:
                lines.extend(f"- `{_inline(m_name, 40)}`: {_inline(i, 140)}" for i in items)
        return "\n".join(lines) + "\n"

    def compare(
        self,
        baseline: RunSource,
        candidate: RunSource,
        *,
        baseline_label: str | None = None,
        candidate_label: str | None = None,
        title: str = "Auditoria Comparativa de Qualidade RAG",
    ) -> ComparisonReport:
        """Compara baseline vs candidato e compila `ComparisonReport` com tabela de deltas."""
        base = self.normalize(baseline, label=baseline_label or "baseline")
        cand = self.normalize(candidate, label=candidate_label or "candidato")
        b_map, c_map = {m.name: m for m in base.metrics}, {m.name: m for m in cand.metrics}
        tol, deltas = self._config.regression_tolerance, list[MetricDelta]()
        for name in self._keys([*b_map, *c_map]):
            bm, cm = b_map.get(name), c_map.get(name)
            bs, cs = (None if bm is None else bm.score), (None if cm is None else cm.score)
            if bs is not None and cs is not None:
                diff = round(cs - bs, self._config.decimals)
                st: DeltaStatus = (
                    "improved" if diff > tol else ("regressed" if diff < -tol else "unchanged")
                )
            else:
                diff, st = None, ("added" if cs is not None else "removed")
            src = cm if cm and cm.threshold is not None else bm
            lim = None if src is None else src.threshold
            deltas.append(
                MetricDelta(
                    name=name, baseline=bs, candidate=cs, delta=diff, threshold=lim, status=st
                )
            )
        imp = sum(1 for d in deltas if d.status == "improved")
        reg = sum(1 for d in deltas if d.status == "regressed")
        unc = sum(1 for d in deltas if d.status == "unchanged")
        ov_delta = round(cand.overall_score - base.overall_score, self._config.decimals)
        passed_all, f = cand.passed_all and reg == 0, self._fmt
        b_lbl, c_lbl = _cell(base.label, 40), _cell(cand.label, 40)
        lines = [
            f"### {_inline(title)} — {'aprovado' if passed_all else '**reprovado**'}",
            "",
            f"Comparação `{_inline(base.label, 40)}` → `{_inline(cand.label, 40)}` | "
            f"Média: {f(base.overall_score)} → {f(cand.overall_score)} ({f(ov_delta, signed=True)})"
            f" | Melhorias: {imp} | Regressões: {reg} | Estáveis: {unc}",
            "",
            _row("Métrica", b_lbl, c_lbl, "Delta", "Limiar", "Status"),
            "|---|---:|---:|---:|---:|---|",
        ]
        for d in deltas:
            bs_s, cs_s, d_s, l_s = (
                f(d.baseline),
                f(d.candidate),
                f(d.delta, signed=True),
                f(d.threshold),
            )
            lines.append(_row(_cell(d.name, 64), bs_s, cs_s, d_s, l_s, _STATUS_PT[d.status]))
        return ComparisonReport(
            baseline_label=base.label,
            candidate_label=cand.label,
            baseline_overall=base.overall_score,
            candidate_overall=cand.overall_score,
            overall_delta=ov_delta,
            improved_count=imp,
            regressed_count=reg,
            unchanged_count=unc,
            passed_all=passed_all,
            deltas=deltas,
            markdown="\n".join(lines) + "\n",
        )

    def render_matrix(self, runs: Sequence[RunSource], *, title: str = "Matriz Comparativa") -> str:
        """Compila múltiplas execuções nomeadas lado a lado em uma única tabela Markdown."""
        if len(runs) < 2:
            raise ValueError("render_matrix exige ao menos 2 execuções")
        recs = [
            self.normalize(r, label=None if isinstance(r, EvalRunRecord) else f"run-{i + 1}")
            for i, r in enumerate(runs)
        ]
        names = self._keys(m.name for r in recs for m in r.metrics)
        maps = [{m.name: m.score for m in r.metrics} for r in recs]
        hdr = _row("Métrica", *(_cell(r.label, 32) for r in recs))
        lines = [f"### {_inline(title)}", "", hdr, "|---|" + "---:|" * len(recs)]
        lines.extend(
            _row(_cell(name, 64), *(self._fmt(m.get(name)) for m in maps)) for name in names
        )
        lines.append(_row("**Média geral**", *(self._fmt(r.overall_score) for r in recs)))
        return "\n".join(lines) + "\n"

    async def audit(
        self,
        evaluators: Sequence[BaseEvaluator],
        inputs: Sequence[EvalInput],
        *,
        label: str = "auditoria",
        suite: str | None = None,
        threshold: float | None = None,
    ) -> tuple[EvalRunRecord, str]:
        """Executa avaliadores sobre `inputs` e retorna `(EvalRunRecord, markdown)`."""
        if not evaluators or not inputs:
            raise ValueError("evaluators e inputs não podem ser vazios")
        t0, n = time.perf_counter(), len(inputs)
        outs = await asyncio.gather(
            *(ev.evaluate(i, threshold=threshold) for i in inputs for ev in evaluators)
        )
        ms, s_name = (time.perf_counter() - t0) * 1000, suite or ("single" if n == 1 else "suite")
        rec = EvalRunRecord.from_outputs(
            outs, label=label, suite=s_name, sample_count=n, duration_ms=ms
        )
        return rec, self.render_run(rec)
