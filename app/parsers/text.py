"""Parser modular para conteúdo em texto plano (`.txt`, `.text`)."""

import re

from app.chunking.sentences import split_paragraphs
from app.parsers.interfaces import BaseParser, ParsedDocument, ParsedSection
from app.sanitize import sanitize_text

_MULTI_BLANK_RE = re.compile(r"\n{3,}")


class TextParser(BaseParser):
    """Normaliza quebras/caracteres invisíveis e segmenta parágrafos de texto plano."""

    format = "text"
    suffixes = (".txt", ".text")

    def parse(self, raw: str, *, source_uri: str | None = None) -> ParsedDocument:
        if not isinstance(raw, str):
            raise TypeError(f"raw deve ser str, veio {type(raw).__name__}")
        lines = [line.rstrip() for line in sanitize_text(raw).splitlines()]
        text = _MULTI_BLANK_RE.sub("\n\n", "\n".join(lines)).strip()
        if not text:
            meta = {"format": "text", "line_count": 0, "paragraph_count": 0}
            return ParsedDocument("text", "", metadata=meta)
        sections = tuple(ParsedSection(text[s:e]) for s, e in split_paragraphs(text))
        meta = {
            "format": "text",
            "line_count": text.count("\n") + 1,
            "paragraph_count": len(sections),
        }
        return ParsedDocument("text", text, sections=sections, metadata=meta)
