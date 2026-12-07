"""Parser modular para Markdown: frontmatter, cabeçalhos, blocos de código e seções."""

import re
from typing import Any

from app.parsers.interfaces import BaseParser, ParsedDocument, ParsedSection, extract_meta
from app.sanitize import sanitize_text

_FM_RE = re.compile(r"^---[ \t]*\n(?:(.*?)\n)?---[ \t]*(?:\n|$)", re.DOTALL)
_HEADING_RE = re.compile(r"^[ ]{0,3}(#{1,6})(?:\s+(.*?))?\s*$")
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


def _uq(v: str) -> str:
    return v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'" else v


def _frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not (m := _FM_RE.match(text)):
        return {}, text
    meta: dict[str, Any] = {}
    cur: list[str] | None = None
    for ln in (m.group(1) or "").splitlines():
        if not (s := ln.strip()) or s.startswith("#"):
            continue
        if cur is not None and s.startswith("- "):
            if item := _uq(s[2:].strip()).strip():
                cur.append(item)
            continue
        if ":" not in s:
            return {}, text
        rk, rv = s.split(":", 1)
        if not (k := rk.strip().lower()) or not all(c.isalnum() or c in "._-" for c in k):
            return {}, text
        val, cur = rv.strip(), None
        if not val:
            meta[k] = cur = []
        elif val.startswith("[") and val.endswith("]"):
            meta[k] = [x for p in val[1:-1].split(",") if (x := _uq(p.strip()).strip())]
        else:
            meta[k] = val.lower() == "true" if val.lower() in ("true", "false") else _uq(val)
    return meta, text[m.end() :]


class MarkdownParser(BaseParser):
    """Extrai frontmatter, cabeçalhos, seções e texto Markdown normalizado."""

    format = "markdown"
    suffixes = (".md", ".markdown")

    def parse(self, raw: str, *, source_uri: str | None = None) -> ParsedDocument:
        if not isinstance(raw, str):
            raise TypeError(f"raw deve ser str, veio {type(raw).__name__}")
        fm, body = _frontmatter(sanitize_text(raw))
        out, headings, sections = list[str](), list[str](), list[ParsedSection]()
        cur_h, cur_lvl, start, blanks, fence = None, 0, 0, 0, None

        for line in body.splitlines():
            if fence is not None:
                out.append(line)
                lead = line.lstrip(" ")
                r = lead.rstrip()
                if len(line) - len(lead) <= 3 and len(r) >= fence[1] and set(r) == {fence[0]}:
                    fence, blanks = None, 0
            elif (f := _FENCE_RE.match(line)) and not (f.group(1)[0] == "`" and "`" in f.group(2)):
                fence, blanks = (f.group(1)[0], len(f.group(1))), 0
                out.append(line.rstrip())
            elif not (stripped := line.rstrip()):
                if out and blanks == 0:
                    out.append("")
                blanks += 1
            else:
                blanks = 0
                hm = _HEADING_RE.match(stripped)
                ht = re.sub(r"\s+#+\s*$", "", hm.group(2) or "").strip() if hm else ""
                if hm and ht:
                    if part := "\n".join(out[start:]).strip():
                        sections.append(ParsedSection(part, cur_h, cur_lvl))
                    cur_lvl, cur_h = len(hm.group(1)), f"{'#' * len(hm.group(1))} {ht}"
                    headings.append(cur_h)
                    out.append(cur_h)
                    start = len(out)
                else:
                    out.append(stripped)

        if part := "\n".join(out[start:]).strip():
            sections.append(ParsedSection(part, cur_h, cur_lvl))
        text = "\n".join(out).strip()
        if text and not sections and headings:
            sections.append(ParsedSection(text, headings[0], 1))
        fm_title, extra = extract_meta(fm, ("title", "titulo"))
        meta: dict[str, Any] = {"format": "markdown", **extra}
        meta |= ({"headings": headings} if headings else {}) | ({"frontmatter": fm} if fm else {})
        h1 = next((h[2:] for h in headings if h.startswith("# ")), None)
        title = fm_title or h1 or (headings[0].lstrip("# ") if headings else None)
        return ParsedDocument("markdown", text, title, tuple(sections), meta)
