"""Expansão de contexto por janela deslizante para recuperar chunks vizinhos."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.sanitize import sanitize_text
from app.schemas.domain import Chunk, SearchResult


@runtime_checkable
class ChunkWindowReader(Protocol):
    """Contrato de leitura em lote de chunks por `document_id` para janela deslizante."""

    async def fetch_document_chunks(
        self, collection_name: str, document_ids: Sequence[str], *, tenant_id: str | None = None
    ) -> Sequence[Chunk]: ...


class _StaticReader:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)

    async def fetch_document_chunks(
        self, col: str, document_ids: Sequence[str], *, tenant_id: str | None = None
    ) -> Sequence[Chunk]:
        wanted = set(document_ids)
        return [
            c
            for c in self._chunks
            if c.document_id in wanted
            and (tenant_id is None or c.metadata.get("tenant_id") == tenant_id)
        ]


def _check_int(val: int, name: str, lo: int, hi: int | None = None) -> None:
    if type(val) is not int or val < lo or (hi is not None and val > hi):
        raise ValueError(f"{name} inválido: {val!r}")


@dataclass(frozen=True, slots=True)
class WindowConfig:
    """Configuração da janela deslizante em torno de cada chunk recuperado."""

    before: int = 1
    after: int = 1
    max_window_tokens: int | None = None
    separator: str = "\n\n"
    deduplicate_overlap: bool = True
    merge_windows: bool = True
    replace_content: bool = True

    def __post_init__(self) -> None:
        _check_int(self.before, "before", 0, 20)
        _check_int(self.after, "after", 0, 20)
        if self.max_window_tokens is not None:
            _check_int(self.max_window_tokens, "max_window_tokens", 1)
        if not isinstance(self.separator, str) or "\x00" in self.separator:
            raise ValueError("separator deve ser str válida sem NUL")


def chunk_sort_key(chunk: Chunk) -> tuple[int, int, int, str]:
    """Chave determinística para ordenar chunks dentro do mesmo `document_id`."""
    meta = chunk.metadata
    for key in ("chunk_index", "index", "position"):
        if type(val := meta.get(key)) is int and val >= 0:
            return (0, val, 0, chunk.id)
    if ":" in chunk.id and (suffix := chunk.id.rsplit(":", 1)[1]).isdigit():
        return (0, int(suffix), 0, chunk.id)
    pos = meta.get("position")
    if isinstance(pos, dict) and type(sc := pos.get("start_char")) is int and sc >= 0:
        ec = pos.get("end_char")
        return (1, sc, ec if type(ec) is int and ec >= sc else sc, chunk.id)
    return (2, 0, 0, chunk.id)


def _overlap_len(acc: str, nxt: str) -> int:
    for k in range(min(len(acc), len(nxt)), 3, -1):
        if not (acc.endswith(nxt[:k]) and (k == len(acc) or acc[-k - 1].isspace())):
            continue
        if k < len(nxt) and not nxt[k].isspace():
            continue
        is_ln = (k == len(acc) or acc[-k - 1] == "\n") and (k == len(nxt) or nxt[k] == "\n")
        if is_ln or k >= 12 or len(nxt[:k].split()) >= 2:
            return k
    return 0


def stitch_chunks(
    chunks: Sequence[Chunk], *, separator: str = "\n\n", deduplicate_overlap: bool = True
) -> str:
    """Costura chunks consecutivos removendo cabeçalhos repetidos e sobreposições."""
    acc, prev = "", None
    for chunk in chunks:
        if not (txt := sanitize_text(chunk.content).strip()):
            continue
        if not acc or prev is None:
            acc, prev = txt, chunk
            continue
        if deduplicate_overlap:
            p_hdr, c_hdr = prev.metadata.get("headers"), chunk.metadata.get("headers")
            if isinstance(p_hdr, list) and p_hdr and p_hdr == c_hdr:
                prefix = "\n".join(str(h) for h in p_hdr) + "\n\n"
                if txt.startswith(prefix) and len(txt) > len(prefix):
                    txt = txt[len(prefix) :].lstrip()
            if k := _overlap_len(acc, txt):
                acc, prev = f"{acc}{txt[k:]}", chunk
                continue
        acc, prev = f"{acc}{separator}{txt}", chunk
    return acc


def _tokens(c: Chunk) -> int:
    return c.token_count if c.token_count > 0 else len(c.content.split())


def _merged_position(chunks: Sequence[Chunk]) -> dict[str, Any] | None:
    spans, starts, ends = [], [], []
    for c in chunks:
        if not isinstance(p := c.metadata.get("position"), dict):
            continue
        sc, ec = p.get("start_char"), p.get("end_char")
        if type(sc) is int and type(ec) is int and 0 <= sc <= ec:
            spans.append((sc, ec))
            if type(ls := p.get("line_start")) is int and ls >= 1:
                starts.append(ls)
            if type(le := p.get("line_end")) is int and le >= 1:
                ends.append(le)
    if not spans:
        return None
    return {
        "start_char": min(s for s, _ in spans),
        "end_char": max(e for _, e in spans),
        "line_start": min(starts) if starts else None,
        "line_end": max(ends) if ends else None,
    }


class WindowContextExpander:
    """Recupera e integra vizinhos imediatos para cada chunk retornado na busca."""

    def __init__(
        self, reader: ChunkWindowReader | Sequence[Chunk] | Any, config: WindowConfig | None = None
    ) -> None:
        inner = getattr(reader, "_inner", reader)
        if isinstance(inner, ChunkWindowReader):
            self._reader: ChunkWindowReader = inner
        elif isinstance(reader, Sequence) and not isinstance(reader, str | bytes):
            self._reader = _StaticReader(reader)
        else:
            raise TypeError("reader deve implementar ChunkWindowReader ou ser sequência de Chunk")
        self.config = config if config is not None else WindowConfig()

    def _fits(self, chunks: Sequence[Chunk]) -> bool:
        limit = self.config.max_window_tokens
        return limit is None or sum(_tokens(c) for c in chunks) <= limit

    def _span(self, docs: list[Chunk], idx: int) -> tuple[int, int]:
        cfg, lo, hi = self.config, idx, idx
        l_ok, r_ok = cfg.before > 0, cfg.after > 0
        for d in range(1, max(cfg.before, cfg.after) + 1):
            if l_ok and d <= cfg.before and lo > 0:
                if self._fits(docs[lo - 1 : hi + 1]):
                    lo -= 1
                else:
                    l_ok = False
            if r_ok and d <= cfg.after and hi + 1 < len(docs):
                if self._fits(docs[lo : hi + 2]):
                    hi += 1
                else:
                    r_ok = False
            if not (l_ok or r_ok):
                break
        return lo, hi

    async def expand_results(
        self,
        results: Sequence[SearchResult],
        *,
        collection: str = "default",
        tenant_id: str | None = None,
    ) -> list[SearchResult]:
        """Recupera vizinhos em lote por `document_id` e expande cada `SearchResult`."""
        if not results:
            return []
        ids = list(dict.fromkeys(r.chunk.document_id for r in results if r.chunk.document_id))
        fetched = (
            await self._reader.fetch_document_chunks(collection, ids, tenant_id=tenant_id)
            if ids
            else ()
        )
        by_doc: dict[str, list[Chunk]] = {}
        seen: set[str] = set()
        for c in fetched:
            if c.id not in seen:
                seen.add(c.id)
                by_doc.setdefault(c.document_id, []).append(c)
        for grp in by_doc.values():
            grp.sort(key=chunk_sort_key)

        cache: dict[tuple[str, Any], list[Chunk]] = {}
        groups: list[tuple[tuple[str, Any], SearchResult, list[Chunk], int, int, int]] = []
        for res in results:
            a = res.chunk
            a_ten = a.metadata.get("tenant_id")
            if tenant_id is not None and a_ten is not None and a_ten != tenant_id:
                continue
            t_id = tenant_id if tenant_id is not None else a_ten
            key = (a.document_id, t_id)
            if key not in cache:
                base = by_doc.get(a.document_id, [])
                cache[key] = (
                    base
                    if t_id is None
                    else [c for c in base if c.metadata.get("tenant_id") == t_id]
                )
            dc = cache[key]
            if (idx := next((i for i, c in enumerate(dc) if c.id == a.id), None)) is None:
                groups.append((key, res, [a], 0, 0, 0))
                continue
            lo, hi = self._span(dc, idx)
            merged = False
            if self.config.merge_windows:
                for pos, (gk, gr, gc, gl, gh, gi) in enumerate(groups):
                    if gk == key and gc is dc and max(gl, lo) <= min(gh, hi):
                        n_lo, n_hi = min(gl, lo), max(gh, hi)
                        if self._fits(dc[n_lo : n_hi + 1]):
                            groups[pos] = (gk, gr, gc, n_lo, n_hi, gi)
                            merged = True
                            break
            if not merged:
                groups.append((key, res, dc, lo, hi, idx))

        cfg, out = self.config, list[SearchResult]()
        for rank, (_, res, dc, lo, hi, idx) in enumerate(groups, start=1):
            a, sl = res.chunk, dc[lo : hi + 1]
            sep, dedup = cfg.separator, cfg.deduplicate_overlap
            stitched = stitch_chunks(sl, separator=sep, deduplicate_overlap=dedup) or a.content
            meta = dict(a.metadata)
            win: dict[str, Any] = {
                "anchor_id": a.id,
                "chunk_ids": [c.id for c in sl],
                "before": idx - lo,
                "after": hi - idx,
            }
            if cfg.replace_content:
                win["anchor_content"] = a.content
                if span := _merged_position(sl):
                    meta["position"] = span
                txt, tok = stitched, (len(stitched.split()) if a.token_count > 0 else 0)
            else:
                win["content"], txt, tok = stitched, a.content, a.token_count
            meta["window"] = win
            ch = a.model_copy(update={"content": txt, "token_count": tok, "metadata": meta})
            out.append(res.model_copy(update={"chunk": ch, "rank": rank}))
        return out


async def expand_window_context(
    results: Sequence[SearchResult],
    reader: ChunkWindowReader | Sequence[Chunk] | Any,
    *,
    before: int = 1,
    after: int = 1,
    collection: str = "default",
    tenant_id: str | None = None,
    max_window_tokens: int | None = None,
    merge_windows: bool = True,
) -> list[SearchResult]:
    """Atalho funcional para expandir vizinhos de uma lista de `SearchResult`."""
    cfg = WindowConfig(
        before=before, after=after, max_window_tokens=max_window_tokens, merge_windows=merge_windows
    )
    exp = WindowContextExpander(reader, cfg)
    return await exp.expand_results(results, collection=collection, tenant_id=tenant_id)
