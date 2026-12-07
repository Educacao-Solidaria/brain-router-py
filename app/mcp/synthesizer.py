"""Sintetizador dinâmico de prompts com seleção de relevância e orçamento de tokens."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from app.chunking.semantic import TokenCounter, count_words
from app.mcp.prompts import _GROUNDING_RULES
from app.sanitize import sanitize_text
from app.schemas.domain import Chunk, SearchResult
from app.schemas.mcp import HybridSearchOutput
from app.search.compressor import ContextCompressor
from app.search.dedup import deduplicate

PromptMode = Literal["qa", "compare", "extract_facts"]
_VALID_MODES = frozenset({"qa", "compare", "extract_facts"})
_CLOSING_TAG_RE = re.compile(r"</(evidencias|pergunta|tema|instrucoes)>", re.IGNORECASE)


def _escape_delimiters(text: str) -> str:
    return _CLOSING_TAG_RE.sub(r"&lt;/\1&gt;", text)


def _check_int(val: int, name: str, lo: int) -> int:
    if type(val) is not int or val < lo:
        raise ValueError(f"{name} deve ser inteiro >= {lo}, veio {val!r}")
    return val


@dataclass(frozen=True, slots=True)
class SynthesizerConfig:
    """Configuração do orçamento de tokens, filtragem e formatação do prompt final."""

    max_context_tokens: int = 3000
    max_total_tokens: int | None = None
    min_relevance_score: float = 0.0
    max_chunks: int | None = None
    deduplicate: bool = True
    allow_partial_first: bool = True
    include_system_prompt: bool = True
    language: str = "pt-BR"
    mode: PromptMode = "qa"

    def __post_init__(self) -> None:
        _check_int(self.max_context_tokens, "max_context_tokens", 1)
        if self.max_total_tokens is not None:
            _check_int(self.max_total_tokens, "max_total_tokens", 1)
        if (
            not isinstance(self.min_relevance_score, int | float)
            or type(self.min_relevance_score) is bool
            or self.min_relevance_score < 0.0
        ):
            raise ValueError(f"min_relevance_score inválido: {self.min_relevance_score!r}")
        if self.max_chunks is not None:
            _check_int(self.max_chunks, "max_chunks", 1)
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode inválido: {self.mode!r}")
        if not isinstance(self.language, str) or not sanitize_text(self.language).strip():
            raise ValueError("language não pode ser vazio")


@dataclass(frozen=True, slots=True)
class CitationRef:
    """Metadados de uma fonte injetada no bloco `[index]` de `<evidencias>`."""

    index: int
    chunk_id: str
    document_id: str
    source_uri: str | None
    title: str | None
    score: float
    tokens: int
    headers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SynthesizedPrompt:
    """Prompt final pronto para `GatewayClient.chat` ou resposta `prompts/get` do MCP."""

    query: str
    messages: list[dict[str, str]]
    mcp_messages: list[dict[str, Any]]
    citations: tuple[CitationRef, ...]
    context_tokens: int
    total_tokens: int
    dropped_count: int


def _format_header(num: int, item: SearchResult | None) -> str:
    if item is None:
        return f"[{num}]"
    m = item.chunk.metadata
    parts = [f"id={item.chunk.id}"]
    if src := sanitize_text(str(m.get("source_uri") or "")).strip():
        parts.append(f"fonte={_escape_delimiters(src)}")
    if title := sanitize_text(str(m.get("title") or "")).strip():
        parts.append(f"titulo={_escape_delimiters(title)}")
    if isinstance(hdrs := m.get("headers"), list) and hdrs:
        sec = " > ".join(sanitize_text(str(h)).strip() for h in hdrs if str(h).strip())
        if sec:
            parts.append(f"secao={_escape_delimiters(sec)}")
    return f"[{num}] ({', '.join(parts)})"


def _fit_prefix(header: str, body: str, budget: int, count: TokenCounter) -> tuple[str, int] | None:
    words = body.split()
    if not words:
        return None
    lo, hi, best = 1, len(words), None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = f"{header}\n{' '.join(words[:mid])}..."
        tok = count(cand)
        if tok <= budget:
            best = (cand, tok)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class PromptSynthesizer:
    """Seleciona evidências relevantes e monta prompts respeitando orçamento de tokens."""

    def __init__(
        self,
        config: SynthesizerConfig | None = None,
        *,
        count_tokens: TokenCounter = count_words,
        compressor: ContextCompressor | None = None,
    ) -> None:
        self.config = config if config is not None else SynthesizerConfig()
        self._count = count_tokens
        self._compressor = compressor

    def _normalize_candidates(
        self, contexts: HybridSearchOutput | Sequence[SearchResult | str], *, query: str = ""
    ) -> tuple[list[tuple[SearchResult | None, str]], int]:
        raw_items: Sequence[SearchResult | str] = (
            contexts.results if isinstance(contexts, HybridSearchOutput) else contexts
        )
        results: list[SearchResult] = []
        raw_texts: list[str] = []
        filtered_out = 0
        for item in raw_items:
            if isinstance(item, SearchResult):
                clean = _escape_delimiters(sanitize_text(item.chunk.content).strip())
                if not clean:
                    filtered_out += 1
                    continue
                if (
                    self.config.min_relevance_score > 0.0
                    and item.rrf_score < self.config.min_relevance_score
                ):
                    filtered_out += 1
                    continue
                results.append(item)
            else:
                clean = _escape_delimiters(sanitize_text(str(item)).strip())
                if not clean:
                    filtered_out += 1
                    continue
                raw_texts.append(clean)

        if self.config.deduplicate and len(results) > 1:
            deduped = deduplicate(results, min_overlap=0.5)
            filtered_out += len(results) - len(deduped)
            results = deduped
        if self._compressor is not None:
            if results:
                results, _ = self._compressor.compress_results(results, query=query)
            raw_texts = [self._compressor.compress_text(t, query=query).text for t in raw_texts]

        out: list[tuple[SearchResult | None, str]] = [
            (r, _escape_delimiters(sanitize_text(r.chunk.content).strip())) for r in results
        ]
        out.extend((None, txt) for txt in raw_texts)
        return out, filtered_out

    def _mode_instruction(self) -> str:
        lang = sanitize_text(self.config.language).strip() or "pt-BR"
        if self.config.mode == "compare":
            return (
                f"{_GROUNDING_RULES}\nIdioma: {lang}. "
                "Estruture em: (1) Pontos convergentes [N], "
                "(2) Divergências ou lacunas entre fontes."
            )
        if self.config.mode == "extract_facts":
            return (
                f"{_GROUNDING_RULES}\nIdioma: {lang}. "
                "Extraia prazos, regras, números e requisitos objetivos citando [N]."
            )
        return f"{_GROUNDING_RULES}\nIdioma da resposta: {lang}."

    def synthesize(
        self,
        query: str,
        contexts: HybridSearchOutput | Sequence[SearchResult | str],
        *,
        extra_instruction: str | None = None,
    ) -> SynthesizedPrompt:
        """Filtra, deduplica e injeta trechos até o teto de tokens no prompt final."""
        clean_q = _escape_delimiters(sanitize_text(query).strip())
        if not clean_q:
            raise ValueError("query não pode ser vazia após sanitização")

        cfg = self.config
        sys_txt = self._mode_instruction()
        if extra_instruction and (
            clean_extra := _escape_delimiters(sanitize_text(extra_instruction).strip())
        ):
            sys_txt = f"{sys_txt}\n{clean_extra}"

        user_prefix = "" if cfg.include_system_prompt else f"{sys_txt}\n\n"
        tag = "tema" if cfg.mode == "compare" else "pergunta"
        skeleton_user = (
            f"{user_prefix}<{tag}>\n{clean_q}\n</{tag}>\n\n<evidencias>\n\n</evidencias>"
        )
        overhead = self._count(skeleton_user) + (
            self._count(sys_txt) if cfg.include_system_prompt else 0
        )

        ctx_budget = cfg.max_context_tokens
        if cfg.max_total_tokens is not None:
            ctx_budget = min(ctx_budget, max(0, cfg.max_total_tokens - overhead))

        candidates, dropped = self._normalize_candidates(contexts, query=clean_q)
        if cfg.max_chunks is not None and len(candidates) > cfg.max_chunks:
            dropped += len(candidates) - cfg.max_chunks
            candidates = candidates[: cfg.max_chunks]

        blocks: list[str] = []
        citations: list[CitationRef] = []
        used_tokens = 0

        for idx, (sr, body) in enumerate(candidates):
            num = len(blocks) + 1
            header = _format_header(num, sr)
            block = f"{header}\n{body}"
            block_tok = self._count(block)
            if used_tokens + block_tok <= ctx_budget:
                blocks.append(block)
                used_tokens += block_tok
            elif not blocks and cfg.allow_partial_first and ctx_budget > 0:
                if fitted := _fit_prefix(header, body, ctx_budget, self._count):
                    block, block_tok = fitted
                    blocks.append(block)
                    used_tokens += block_tok
                else:
                    dropped += len(candidates) - idx
                    break
            else:
                dropped += len(candidates) - idx
                break

            ch: Chunk | None = sr.chunk if sr is not None else None
            m = ch.metadata if ch is not None else {}
            hdrs = (
                tuple(str(h) for h in m.get("headers", []))
                if isinstance(m.get("headers"), list)
                else ()
            )
            citations.append(
                CitationRef(
                    index=num,
                    chunk_id=ch.id if ch is not None else f"ctx:{num}",
                    document_id=ch.document_id if ch is not None else "",
                    source_uri=str(m["source_uri"]) if m.get("source_uri") else None,
                    title=str(m["title"]) if m.get("title") else None,
                    score=sr.rrf_score if sr is not None else 0.0,
                    tokens=block_tok,
                    headers=hdrs,
                )
            )

        evidence = "\n\n".join(blocks) if blocks else "(nenhuma evidência recuperada)"
        user_txt = (
            f"{user_prefix}<{tag}>\n{clean_q}\n</{tag}>\n\n<evidencias>\n{evidence}\n</evidencias>"
        )
        messages = (
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}]
            if cfg.include_system_prompt
            else [{"role": "user", "content": user_txt}]
        )
        mcp_messages = [
            {"role": m["role"], "content": {"type": "text", "text": m["content"]}} for m in messages
        ]
        total_tok = sum(self._count(m["content"]) for m in messages)
        return SynthesizedPrompt(
            query=clean_q,
            messages=messages,
            mcp_messages=mcp_messages,
            citations=tuple(citations),
            context_tokens=used_tokens if blocks else 0,
            total_tokens=total_tok,
            dropped_count=dropped,
        )


def synthesize_prompt(
    query: str,
    contexts: HybridSearchOutput | Sequence[SearchResult | str],
    *,
    max_context_tokens: int = 3000,
    min_relevance_score: float = 0.0,
    max_chunks: int | None = None,
    count_tokens: TokenCounter = count_words,
    mode: PromptMode = "qa",
) -> SynthesizedPrompt:
    """Atalho funcional para montar prompt final com injeção de contexto controlada."""
    cfg = SynthesizerConfig(
        max_context_tokens=max_context_tokens,
        min_relevance_score=min_relevance_score,
        max_chunks=max_chunks,
        mode=mode,
    )
    return PromptSynthesizer(cfg, count_tokens=count_tokens).synthesize(query, contexts)
