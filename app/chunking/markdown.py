"""Chunking inteligente para Markdown: preserva blocos de código, tabelas e cabeçalhos."""

import bisect
import re
from dataclasses import dataclass
from itertools import pairwise

from app.chunking.semantic import TokenCounter, count_words
from app.chunking.sentences import split_sentences
from app.schemas import Chunk, ChunkPosition

_HEADING_RE = re.compile(r"^[ ]{0,3}(#{1,6})(?:\s+(.*?))?\s*$")
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|?)+\s*$")
_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _Block:
    kind: str  # "prose" | "code" | "table" | "heading_only"
    text: str
    start: int
    end: int
    headers: tuple[str, ...]
    section_start: int | None = None
    splittable_prose: bool = False


def _lines_with_offsets(text: str) -> list[_Line]:
    lines: list[_Line] = []
    pos = 0
    for raw in text.splitlines(keepends=True):
        stripped = raw.rstrip("\r\n")
        lines.append(_Line(stripped, pos, pos + len(stripped)))
        pos += len(raw)
    return lines


def _is_table_header(lines: list[_Line], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    head, sep = lines[idx].text, lines[idx + 1].text
    return "|" in head and "|" in sep and bool(_TABLE_SEP_RE.fullmatch(sep))


def _parse_blocks(text: str) -> list[_Block]:
    lines = _lines_with_offsets(text)
    blocks: list[_Block] = []
    stack: list[tuple[int, str, int, int]] = []  # (level, heading, start, end)
    pending_heading = False
    i, n = 0, len(lines)

    def cur_headers() -> tuple[str, ...]:
        return tuple(h for _, h, _, _ in stack)

    def sec_start() -> int | None:
        return stack[-1][2] if stack else None

    while i < n:
        line = lines[i]
        if not line.text.strip():
            i += 1
            continue

        if m := _FENCE_RE.match(line.text):
            fence, info = m.group(1), m.group(2)
            if not (fence[0] == "`" and "`" in info):
                start, j = line.start, i + 1
                close_re = re.compile(rf"^[ ]{{0,3}}{re.escape(fence[0])}{{{len(fence)},}}\s*$")
                while j < n and not close_re.match(lines[j].text):
                    j += 1
                end_idx = j if j < n else n - 1
                end = lines[end_idx].end
                hdrs, sstart = cur_headers(), sec_start()
                blocks.append(_Block("code", text[start:end], start, end, hdrs, sstart))
                pending_heading, i = False, end_idx + 1
                continue

        if m := _HEADING_RE.match(line.text):
            level = len(m.group(1))
            title = re.sub(r"\s+#+\s*$", "", (m.group(2) or "").strip()).strip()
            if title:
                if pending_heading and stack and level <= stack[-1][0]:
                    _, htxt, hs, he = stack[-1]
                    blocks.append(_Block("heading_only", htxt, hs, he, cur_headers(), hs))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, f"{'#' * level} {title}", line.start, line.end))
                pending_heading = True
                i += 1
                continue

        if _is_table_header(lines, i):
            start, j = line.start, i + 2
            while (
                j < n
                and lines[j].text.strip()
                and "|" in lines[j].text
                and not _FENCE_RE.match(lines[j].text)
            ):
                j += 1
            end = lines[j - 1].end
            blocks.append(_Block("table", text[start:end], start, end, cur_headers(), sec_start()))
            pending_heading, i = False, j
            continue

        start, j = line.start, i + 1
        while (
            j < n
            and lines[j].text.strip()
            and not _FENCE_RE.match(lines[j].text)
            and not _HEADING_RE.match(lines[j].text)
            and not _is_table_header(lines, j)
        ):
            j += 1
        end = lines[j - 1].end
        hdrs, sstart = cur_headers(), sec_start()
        blocks.append(_Block("prose", text[start:end], start, end, hdrs, sstart, True))
        pending_heading, i = False, j

    if pending_heading and stack:
        _, htxt, hs, he = stack[-1]
        blocks.append(_Block("heading_only", htxt, hs, he, cur_headers(), hs))
    return blocks


def _join_headers(
    headers: tuple[str, ...], max_tokens: int, count: TokenCounter
) -> tuple[str, tuple[str, ...]]:
    for idx in range(len(headers)):
        kept = headers[idx:]
        prefix = "\n\n".join(kept)
        if count(prefix) < max_tokens:
            return prefix, kept
    return "", ()


def _split_code(block: _Block, budget: int, count: TokenCounter) -> list[_Block]:
    if count(block.text) <= budget:
        return [block]
    raw_lines = block.text.splitlines()
    if len(raw_lines) <= 2:
        return [block]
    opener, body, closer = raw_lines[0], raw_lines[1:-1], raw_lines[-1]
    if not _FENCE_RE.match(closer):
        body, closer = raw_lines[1:], opener[:3]
    out: list[_Block] = []
    cur: list[str] = []
    for ln in body:
        cand = "\n".join([opener, *cur, ln, closer])
        if cur and count(cand) > budget:
            txt = "\n".join([opener, *cur, closer])
            out.append(
                _Block("code", txt, block.start, block.end, block.headers, block.section_start)
            )
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        txt = "\n".join([opener, *cur, closer])
        out.append(_Block("code", txt, block.start, block.end, block.headers, block.section_start))
    return out or [block]


def _split_table(block: _Block, budget: int, count: TokenCounter) -> list[_Block]:
    if count(block.text) <= budget:
        return [block]
    rows = block.text.splitlines()
    if len(rows) <= 3:
        return [block]
    hdr, sep, data = rows[0], rows[1], rows[2:]
    out: list[_Block] = []
    cur: list[str] = []
    for row in data:
        if cur and count("\n".join([hdr, sep, *cur, row])) > budget:
            txt = "\n".join([hdr, sep, *cur])
            out.append(
                _Block("table", txt, block.start, block.end, block.headers, block.section_start)
            )
            cur = [row]
        else:
            cur.append(row)
    if cur:
        txt = "\n".join([hdr, sep, *cur])
        out.append(_Block("table", txt, block.start, block.end, block.headers, block.section_start))
    return out


def _split_prose(block: _Block, budget: int, count: TokenCounter) -> list[_Block]:
    def piece(s: int, e: int) -> _Block:
        return _Block(
            "prose",
            block.text[s:e],
            block.start + s,
            block.start + e,
            block.headers,
            block.section_start,
            True,
        )

    pieces: list[_Block] = []
    for s, e in split_sentences(block.text):
        if count(block.text[s:e]) <= budget:
            pieces.append(piece(s, e))
        else:
            ps = pe = s
            for w in _WORD_RE.finditer(block.text, s, e):
                if pe > ps and count(block.text[ps : w.end()]) > budget:
                    pieces.append(piece(ps, pe))
                    ps = w.start()
                pe = w.end()
            if pe > ps:
                pieces.append(piece(ps, pe))
    return pieces or [block]


def chunk_markdown(
    text: str,
    document_id: str,
    *,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    count_tokens: TokenCounter = count_words,
) -> list[Chunk]:
    """Divide Markdown preservando blocos de código, tabelas e cabeçalhos no início dos chunks."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens deve ser >= 1, veio {max_tokens}")
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens deve ser >= 0, veio {overlap_tokens}")
    if not text.strip():
        return []

    raw_blocks = _parse_blocks(text)
    if not raw_blocks:
        return []

    items: list[_Block] = []
    for blk in raw_blocks:
        prefix, _ = _join_headers(blk.headers, max_tokens, count_tokens)
        budget = max(1, max_tokens - count_tokens(prefix)) if prefix else max_tokens
        if blk.kind == "code":
            items.extend(_split_code(blk, budget, count_tokens))
        elif blk.kind == "table":
            items.extend(_split_table(blk, budget, count_tokens))
        elif blk.kind == "prose":
            items.extend(_split_prose(blk, budget, count_tokens))
        else:
            items.append(blk)

    newlines = [m.start() for m in re.finditer("\n", text)]
    chunks: list[Chunk] = []
    cur: list[_Block] = []
    seen_sections: set[tuple[str, ...]] = set()

    def join_body(group: list[_Block]) -> str:
        parts = [group[0].text]
        for prev, nxt in pairwise(group):
            same_para = (
                prev.kind == "prose"
                and nxt.kind == "prose"
                and prev.end <= nxt.start
                and "\n\n" not in text[prev.end : nxt.start]
            )
            parts.append((" " if same_para else "\n\n") + nxt.text)
        return "".join(parts)

    def render_text(group: list[_Block], prefix: str) -> str:
        body = join_body(group)
        if not prefix or (len(group) == 1 and group[0].kind == "heading_only"):
            return body
        return f"{prefix}\n\n{body}"

    def flush(group: list[_Block]) -> None:
        if not group:
            return
        headers = group[0].headers
        prefix, kept_headers = _join_headers(headers, max_tokens, count_tokens)
        content = render_text(group, prefix)
        first_in_sec = headers not in seen_sections
        seen_sections.add(headers)
        sec_start = group[0].section_start
        start = sec_start if (first_in_sec and sec_start is not None) else group[0].start
        end = max(start, group[-1].end)
        line_start = bisect.bisect_left(newlines, start) + 1
        pos = ChunkPosition(
            start_char=start,
            end_char=end,
            line_start=line_start,
            line_end=line_start + text[start:end].count("\n"),
        )
        meta: dict[str, object] = {"position": pos.model_dump()}
        if kept_headers:
            meta["headers"] = list(kept_headers)
        chunks.append(
            Chunk(
                id=f"{document_id}:{len(chunks)}",
                document_id=document_id,
                content=content,
                token_count=count_tokens(content),
                metadata=meta,
            )
        )

    for blk in items:
        if cur and cur[0].headers != blk.headers:
            flush(cur)
            cur = []
        prefix, _ = _join_headers(blk.headers, max_tokens, count_tokens)
        if cur and count_tokens(render_text([*cur, blk], prefix)) > max_tokens:
            tail: list[_Block] = []
            if overlap_tokens > 0 and blk.kind == "prose":
                used_ov = 0
                for prev in reversed(cur):
                    if not prev.splittable_prose:
                        break
                    pt = count_tokens(prev.text)
                    if used_ov + pt > overlap_tokens:
                        break
                    if count_tokens(render_text([prev, *tail, blk], prefix)) > max_tokens:
                        break
                    tail.insert(0, prev)
                    used_ov += pt
            flush(cur)
            cur = [*tail, blk]
        else:
            cur.append(blk)

    flush(cur)
    return chunks
