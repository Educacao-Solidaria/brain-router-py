"""Compressor de contexto semântico: remove frases vazias/redundantes economizando tokens."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from app.chunking.semantic import TokenCounter, count_words
from app.sanitize import sanitize_text
from app.schemas.domain import SearchResult

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9\[])")
_FILLER_LEAD_RE = re.compile(
    r"^(?:vale\s+(?:destacar|ressaltar|lembrar|notar)\s+que|"
    r"[ée]\s+importante\s+(?:destacar|ressaltar|lembrar|notar)\s+que|"
    r"cabe\s+(?:destacar|ressaltar|lembrar|observar)\s+que|"
    r"al[ée]m\s+disso,\s*|em\s+resumo,\s*|de\s+forma\s+geral,\s*|"
    r"vale\s+mencionar\s+que|note\s+that|it\s+is\s+worth\s+mentioning\s+that)\s+",
    re.IGNORECASE,
)
_BOILERPLATE_SENT_RE = re.compile(
    r"^(?:veja\s+mais\s+detalhes|clique\s+aqui|confira\s+(?:os\s+detalhes|abaixo)|"
    r"leia\s+atentamente\s+as\s+instru[çc][õo]es|segue\s+abaixo|"
    r"para\s+mais\s+informa[çc][õo]es,\s*acesse|espero\s+ter\s+ajudado|"
    r"see\s+details\s+below|click\s+here\s+for\s+more)\b",
    re.IGNORECASE,
)
_FACT_RE = re.compile(r"(?:\d|\[\d+\]|https?://|`[^`]+`)")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _fold_words(text: str) -> set[str]:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return set(_WORD_RE.findall(plain))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _check_int(val: int, name: str, lo: int) -> int:
    if type(val) is not int or val < lo:
        raise ValueError(f"{name} deve ser inteiro >= {lo}, veio {val!r}")
    return val


def _check_unit(val: float, name: str) -> float:
    if not isinstance(val, int | float) or type(val) is bool or not 0.0 <= float(val) <= 1.0:
        raise ValueError(f"{name} deve estar em [0.0, 1.0], veio {val!r}")
    return float(val)


@dataclass(frozen=True, slots=True)
class CompressorConfig:
    """Configuração de compressão preservando fatos, código e cabeçalhos."""

    min_sentence_words: int = 2
    dedup_threshold: float = 0.8
    preserve_code_blocks: bool = True
    preserve_headers: bool = True
    strip_fillers: bool = True
    max_tokens_per_chunk: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.min_sentence_words, "min_sentence_words", 1)
        _check_unit(self.dedup_threshold, "dedup_threshold")
        if self.max_tokens_per_chunk is not None:
            _check_int(self.max_tokens_per_chunk, "max_tokens_per_chunk", 1)


@dataclass(frozen=True, slots=True)
class CompressionStats:
    """Métricas de economia de tokens da compressão."""

    original_tokens: int
    compressed_tokens: int
    saved_tokens: int
    compression_ratio: float
    sentences_removed: int
    fillers_stripped: int


@dataclass(frozen=True, slots=True)
class CompressedChunk:
    """Resultado textual comprimido acompanhado de `CompressionStats`."""

    text: str
    stats: CompressionStats


class ContextCompressor:
    """Limpa frases vazias e redundantes em trechos recuperados preservando fatos e código."""

    def __init__(
        self,
        config: CompressorConfig | None = None,
        *,
        count_tokens: TokenCounter = count_words,
    ) -> None:
        self.config = config if config is not None else CompressorConfig()
        self._count = count_tokens

    def _clean_sentence(self, raw: str) -> tuple[str | None, bool]:
        s = " ".join(raw.split()).strip()
        if not s:
            return None, False
        if self.config.strip_fillers and _BOILERPLATE_SENT_RE.search(s) and not _FACT_RE.search(s):
            return None, True
        stripped_lead = False
        if self.config.strip_fillers:
            cleaned = _FILLER_LEAD_RE.sub("", s, count=1).strip()
            if cleaned and len(cleaned.split()) >= self.config.min_sentence_words:
                stripped_lead = cleaned != s
                s = cleaned[0].upper() + cleaned[1:] if stripped_lead else cleaned
        words = s.split()
        if len(words) < self.config.min_sentence_words and not _FACT_RE.search(s):
            return None, True
        return s, stripped_lead

    def _compress_one(
        self,
        text: str,
        *,
        query: str | None = None,
        seen_sets: list[set[str]] | None = None,
    ) -> CompressedChunk:
        clean = sanitize_text(text).strip()
        if not clean:
            empty = CompressionStats(0, 0, 0, 1.0, 0, 0)
            return CompressedChunk("", empty)

        orig_tok = self._count(clean)
        code_blocks: list[str] = []
        working = clean
        if self.config.preserve_code_blocks:

            def _stash(match: re.Match[str]) -> str:
                idx = len(code_blocks)
                code_blocks.append(match.group(0))
                return f"__CODE_BLOCK_{idx}__"

            working = _CODE_BLOCK_RE.sub(_stash, working)

        local_seen: list[set[str]] = seen_sets if seen_sets is not None else []
        kept_units: list[tuple[int, str, bool]] = []  # (order, text, is_structural)
        removed, fillers = 0, 0
        unit_order = 0

        for para in re.split(r"\n{2,}", working):
            p = para.strip()
            if not p:
                continue
            if p.startswith("__CODE_BLOCK_") or (
                self.config.preserve_headers and p.startswith("#") and "\n" not in p
            ):
                kept_units.append((unit_order, p, True))
                unit_order += 1
                continue

            para_sents: list[str] = []
            for line in p.splitlines():
                ln = line.strip()
                if not ln:
                    continue
                if ln.startswith("__CODE_BLOCK_") or (
                    self.config.preserve_headers and ln.startswith("#")
                ):
                    para_sents.append(ln)
                    continue
                for sent in _SENTENCE_SPLIT_RE.split(ln):
                    cleaned, had_filler = self._clean_sentence(sent)
                    if had_filler:
                        fillers += 1
                    if cleaned is None:
                        removed += 1
                        continue
                    wset = _fold_words(cleaned)
                    is_dup = bool(wset) and any(
                        _jaccard(wset, prev) >= self.config.dedup_threshold for prev in local_seen
                    )
                    if is_dup and not (
                        _FACT_RE.search(cleaned) and not any(wset == prev for prev in local_seen)
                    ):
                        removed += 1
                        continue
                    if wset:
                        local_seen.append(wset)
                    para_sents.append(cleaned)
            if para_sents:
                kept_units.append((unit_order, " ".join(para_sents), False))
                unit_order += 1

        if self.config.max_tokens_per_chunk is not None and kept_units:
            kept_units, extra_rm = self._trim_to_budget(
                kept_units, self.config.max_tokens_per_chunk, query
            )
            removed += extra_rm

        if not kept_units:
            # Nunca apaga toda evidência: preserva texto original se tudo foi filtrado
            stats = CompressionStats(orig_tok, orig_tok, 0, 1.0, 0, fillers)
            return CompressedChunk(clean, stats)

        out_text = "\n\n".join(txt for _, txt, _ in kept_units)
        for idx, blk in enumerate(code_blocks):
            out_text = out_text.replace(f"__CODE_BLOCK_{idx}__", blk)
        comp_tok = self._count(out_text)
        saved = max(0, orig_tok - comp_tok)
        ratio = round(comp_tok / orig_tok, 4) if orig_tok > 0 else 1.0
        return CompressedChunk(
            out_text,
            CompressionStats(orig_tok, comp_tok, saved, ratio, removed, fillers),
        )

    def _trim_to_budget(
        self, units: list[tuple[int, str, bool]], budget: int, query: str | None
    ) -> tuple[list[tuple[int, str, bool]], int]:
        q_words = _fold_words(query) if query else set()
        scored: list[tuple[float, int, str, bool, int]] = []
        for order, txt, structural in units:
            tok = self._count(txt)
            rel = 0.5 if structural else 0.0
            if q_words:
                u_words = _fold_words(txt)
                rel += len(q_words & u_words) / max(len(q_words), 1)
            if _FACT_RE.search(txt):
                rel += 0.25
            scored.append((rel, order, txt, structural, tok))

        scored.sort(key=lambda it: (-it[0], it[1]))
        chosen: list[tuple[int, str, bool]] = []
        used = 0
        for _, order, txt, structural, tok in scored:
            if used + tok <= budget or not chosen:
                chosen.append((order, txt, structural))
                used += tok
        chosen.sort(key=lambda it: it[0])
        return chosen, len(units) - len(chosen)

    def compress_text(self, text: str, *, query: str | None = None) -> CompressedChunk:
        """Comprime um único trecho de texto preservando blocos de código e fatos."""
        return self._compress_one(text, query=query)

    def compress_results(
        self, results: Sequence[SearchResult], *, query: str | None = None
    ) -> tuple[list[SearchResult], CompressionStats]:
        """Comprime uma lista de `SearchResult` removendo redundâncias entre trechos."""
        if not results:
            return [], CompressionStats(0, 0, 0, 1.0, 0, 0)
        seen_sets: list[set[str]] = []
        out: list[SearchResult] = []
        orig_total, comp_total, rm_total, fill_total = 0, 0, 0, 0

        for res in results:
            comp = self._compress_one(res.chunk.content, query=query, seen_sets=seen_sets)
            orig_total += comp.stats.original_tokens
            comp_total += comp.stats.compressed_tokens
            rm_total += comp.stats.sentences_removed
            fill_total += comp.stats.fillers_stripped
            meta = dict(res.chunk.metadata)
            meta["compression"] = {
                "original_tokens": comp.stats.original_tokens,
                "compressed_tokens": comp.stats.compressed_tokens,
                "saved_tokens": comp.stats.saved_tokens,
            }
            ch = res.chunk.model_copy(
                update={
                    "content": comp.text,
                    "token_count": comp.stats.compressed_tokens,
                    "metadata": meta,
                }
            )
            out.append(res.model_copy(update={"chunk": ch}))

        saved = max(0, orig_total - comp_total)
        ratio = round(comp_total / orig_total, 4) if orig_total > 0 else 1.0
        return out, CompressionStats(orig_total, comp_total, saved, ratio, rm_total, fill_total)


def compress_text(
    text: str,
    *,
    query: str | None = None,
    config: CompressorConfig | None = None,
    count_tokens: TokenCounter = count_words,
) -> CompressedChunk:
    """Atalho funcional para compressão de um trecho textual."""
    return ContextCompressor(config, count_tokens=count_tokens).compress_text(text, query=query)


def compress_results(
    results: Sequence[SearchResult],
    *,
    query: str | None = None,
    config: CompressorConfig | None = None,
    count_tokens: TokenCounter = count_words,
) -> tuple[list[SearchResult], CompressionStats]:
    """Atalho funcional para compressão em lote de `SearchResult`s."""
    return ContextCompressor(config, count_tokens=count_tokens).compress_results(
        results, query=query
    )
