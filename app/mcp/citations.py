"""Anotador de fontes e citações com referências exatas para respostas RAG."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import urlparse

from app.mcp.synthesizer import CitationRef
from app.sanitize import sanitize_text
from app.schemas.domain import SearchResult
from app.schemas.mcp import AnswerCitation

InlineStyle = Literal["source_tag", "bracket_only"]
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
_CITE_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def format_source_label(
    *,
    chunk_id: str,
    source_uri: str | None = None,
    title: str | None = None,
    document_id: str = "",
) -> str:
    """Formata referência exata no padrão `[Fonte: arquivo.md #chunk-id]`."""
    raw_src = ""
    if source_uri and (clean_uri := sanitize_text(source_uri).strip()):
        parsed = urlparse(clean_uri)
        path = parsed.path or clean_uri
        raw_src = PurePosixPath(path).name or clean_uri
    elif title and (clean_title := sanitize_text(title).strip()):
        raw_src = clean_title
    elif document_id:
        raw_src = sanitize_text(document_id).strip()
    else:
        raw_src = "desconhecida"
    cid = sanitize_text(chunk_id).strip() or "0"
    return f"[Fonte: {raw_src} #{cid}]"


@dataclass(frozen=True, slots=True)
class CitationConfig:
    """Configuração de anotação inline e rodapé bibliográfico."""

    inline_style: InlineStyle = "source_tag"
    append_references: bool = True
    drop_invalid_markers: bool = False
    deduplicate_adjacent: bool = True

    def __post_init__(self) -> None:
        if self.inline_style not in ("source_tag", "bracket_only"):
            raise ValueError(f"inline_style inválido: {self.inline_style!r}")


@dataclass(frozen=True, slots=True)
class AnnotatedCitation:
    """Citação mapeada com referência exata, linhas opcionais e contagem de uso."""

    index: int
    label: str
    chunk_id: str
    document_id: str
    source_uri: str | None
    title: str | None
    score: float
    line_start: int | None = None
    line_end: int | None = None
    occurrences: int = 0


@dataclass(frozen=True, slots=True)
class AnnotatedAnswer:
    """Resposta anotada com citações exatas, cobertura e marcadores inválidos."""

    text: str
    cited: tuple[AnnotatedCitation, ...]
    uncited_indices: tuple[int, ...]
    invalid_indices: tuple[int, ...]
    citation_coverage: float


def _to_entries(
    sources: Sequence[CitationRef | AnswerCitation | SearchResult],
) -> dict[int, AnnotatedCitation]:
    out: dict[int, AnnotatedCitation] = {}
    for pos, item in enumerate(sources, start=1):
        if isinstance(item, SearchResult):
            ch = item.chunk
            m = ch.metadata
            p = m.get("position")
            ls = (
                p.get("line_start")
                if isinstance(p, dict) and type(p.get("line_start")) is int
                else None
            )
            le = (
                p.get("line_end")
                if isinstance(p, dict) and type(p.get("line_end")) is int
                else None
            )
            src = str(m["source_uri"]) if m.get("source_uri") else None
            title = str(m["title"]) if m.get("title") else None
            idx, cid, did, score = pos, ch.id, ch.document_id, item.rrf_score
        else:
            idx = item.index
            cid, did = item.chunk_id, item.document_id
            src, title, score = item.source_uri, item.title, item.score
            ls, le = None, None
        lbl = format_source_label(chunk_id=cid, source_uri=src, title=title, document_id=did)
        out[idx] = AnnotatedCitation(idx, lbl, cid, did, src, title, score, ls, le, 0)
    return out


class CitationAnnotator:
    """Anota `[N]` e `[N, M]` na resposta gerada com metadados exatos de origem."""

    def __init__(self, config: CitationConfig | None = None) -> None:
        self.config = config if config is not None else CitationConfig()

    def annotate(
        self,
        answer: str,
        sources: Sequence[CitationRef | AnswerCitation | SearchResult],
    ) -> AnnotatedAnswer:
        """Substitui/valida marcadores protegendo blocos de código e gera rodapé `Fontes:`."""
        clean = sanitize_text(answer).strip()
        if not clean:
            return AnnotatedAnswer("", (), tuple(range(1, len(sources) + 1)), (), 0.0)

        entries = _to_entries(sources)
        code_stash: list[str] = []

        def _stash(match: re.Match[str]) -> str:
            idx = len(code_stash)
            code_stash.append(match.group(0))
            return f"__CITE_CODE_{idx}__"

        working = _CODE_FENCE_RE.sub(_stash, clean)
        counts: dict[int, int] = {}
        order_seen: list[int] = []
        invalid: list[int] = []

        def _replace(match: re.Match[str]) -> str:
            nums = [int(part.strip()) for part in match.group(1).split(",")]
            rendered: list[str] = []
            for num in nums:
                if num in entries:
                    counts[num] = counts.get(num, 0) + 1
                    if num not in order_seen:
                        order_seen.append(num)
                    entry = entries[num]
                    tag = entry.label if self.config.inline_style == "source_tag" else f"[{num}]"
                    if not (self.config.deduplicate_adjacent and rendered and rendered[-1] == tag):
                        rendered.append(tag)
                else:
                    if num not in invalid:
                        invalid.append(num)
                    if not self.config.drop_invalid_markers:
                        rendered.append(f"[{num}]")
            return " ".join(rendered)

        annotated = _CITE_GROUP_RE.sub(_replace, working)
        if self.config.deduplicate_adjacent and self.config.inline_style == "source_tag":
            for entry in entries.values():
                esc = re.escape(entry.label)
                annotated = re.sub(rf"{esc}(?:\s+{esc})+", entry.label, annotated)
        annotated = re.sub(r"[ \t]{2,}", " ", annotated)
        annotated = re.sub(r"\s+([.,;:])", r"\1", annotated).strip()

        for idx, code in enumerate(code_stash):
            annotated = annotated.replace(f"__CITE_CODE_{idx}__", code)

        cited = tuple(
            AnnotatedCitation(
                e.index,
                e.label,
                e.chunk_id,
                e.document_id,
                e.source_uri,
                e.title,
                e.score,
                e.line_start,
                e.line_end,
                counts[i],
            )
            for i in order_seen
            if (e := entries[i]) is not None
        )
        uncited = tuple(i for i in entries if i not in counts)

        if self.config.append_references and cited:
            lines = ["Fontes:"]
            for c in cited:
                loc = c.source_uri or c.title or c.document_id or "base"
                line_rng = (
                    f" L{c.line_start}-L{c.line_end}"
                    if c.line_start is not None and c.line_end is not None
                    else ""
                )
                lines.append(f"- [{c.index}] {c.label} — {loc}{line_rng}")
            annotated = f"{annotated}\n\n" + "\n".join(lines)

        cov = round(len(cited) / len(entries), 4) if entries else 1.0
        return AnnotatedAnswer(annotated, cited, uncited, tuple(invalid), cov)


def annotate_citations(
    answer: str,
    sources: Sequence[CitationRef | AnswerCitation | SearchResult],
    *,
    config: CitationConfig | None = None,
) -> AnnotatedAnswer:
    """Atalho funcional para anotar citações de uma resposta gerada."""
    return CitationAnnotator(config).annotate(answer, sources)
