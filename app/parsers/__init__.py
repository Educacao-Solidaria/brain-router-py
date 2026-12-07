"""Parsers modulares para Markdown, texto plano e JSON estruturado."""

from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

from app.parsers.interfaces import (
    BaseParser,
    DocumentFormat,
    ParsedDocument,
    ParsedSection,
    ParserError,
)
from app.parsers.json_parser import JsonParser
from app.parsers.markdown import MarkdownParser
from app.parsers.text import TextParser


def _ext_of(uri: str | None) -> str:
    if not uri:
        return ""
    if (s := uri.strip()).startswith(".") and "/" not in s and "\\" not in s:
        return s.lower()
    p = urlparse(s)
    return Path(p.path if p.scheme else s).suffix.lower()


class ParserRegistry:
    """Despacha documentos para o parser adequado por formato, extensão ou URI."""

    def __init__(self, parsers: Sequence[BaseParser] | None = None) -> None:
        self._by_format: dict[DocumentFormat, BaseParser] = {}
        self._by_suffix: dict[str, BaseParser] = {}
        for p in (MarkdownParser(), TextParser(), JsonParser()) if parsers is None else parsers:
            self.register(p)

    def register(self, parser: BaseParser) -> None:
        if not isinstance(parser, BaseParser):
            raise TypeError(f"parser deve herdar de BaseParser, veio {type(parser).__name__}")
        self._by_format[parser.format] = parser
        for s in parser.suffixes:
            if not (norm := s.strip().lower()).startswith("."):
                raise ValueError(f"extensão inválida para parser: {s!r}")
            self._by_suffix[norm] = parser

    def parse(
        self,
        raw: str,
        source_uri: str | None = None,
        *,
        fmt: DocumentFormat | None = None,
        default_format: DocumentFormat | None = None,
    ) -> ParsedDocument:
        if fmt is not None:
            if fmt not in self._by_format:
                raise ParserError(f"formato não suportado: {fmt}")
            return self._by_format[fmt].parse(raw, source_uri=source_uri)
        if ext := _ext_of(source_uri):
            if ext not in self._by_suffix:
                raise ParserError(f"extensão não suportada: {ext}")
            return self._by_suffix[ext].parse(raw, source_uri=source_uri)
        if default_format is not None and default_format in self._by_format:
            return self._by_format[default_format].parse(raw, source_uri=source_uri)
        raise ParserError("não foi possível identificar o formato do documento")


_DEFAULT = ParserRegistry()
parse_document = _DEFAULT.parse


def parse_file(
    path: Path, *, max_bytes: int = 2 * 1024 * 1024, fmt: DocumentFormat | None = None
) -> ParsedDocument:
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError(f"max_bytes deve ser inteiro >= 1, veio {max_bytes!r}")
    try:
        if path.is_symlink() or not path.is_file():
            raise ParserError("arquivo inválido ou symlink")
        if path.stat().st_size > max_bytes:
            raise ParserError(f"maior que {max_bytes} bytes")
        raw = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ParserError(f"UTF-8 inválido (byte {exc.start})") from None
    except OSError as exc:
        raise ParserError(f"erro de leitura ({type(exc).__name__})") from None
    return _DEFAULT.parse(raw, path.suffix, fmt=fmt)


__all__ = [
    "BaseParser",
    "DocumentFormat",
    "JsonParser",
    "MarkdownParser",
    "ParsedDocument",
    "ParsedSection",
    "ParserError",
    "ParserRegistry",
    "TextParser",
    "parse_document",
    "parse_file",
]
