"""Contratos abstratos, modelos e utilitários para parsers modulares."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from app.errors.exceptions import BrainRouterError
from app.sanitize import sanitize_text

DocumentFormat = Literal["markdown", "text", "json"]


class ParserError(BrainRouterError):
    """Erro determinístico de validação ou decodificação durante o parsing."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, code="validation_error", http_status=422)


@dataclass(frozen=True, slots=True)
class ParsedSection:
    content: str
    heading: str | None = None
    level: int = 0


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    format: DocumentFormat
    content: str
    title: str | None = None
    sections: tuple[ParsedSection, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.content.strip()


class BaseParser(ABC):
    format: ClassVar[DocumentFormat]
    suffixes: ClassVar[tuple[str, ...]]

    @abstractmethod
    def parse(self, raw: str, *, source_uri: str | None = None) -> ParsedDocument: ...


def extract_meta(
    src: Mapping[str, Any], keys: tuple[str, ...]
) -> tuple[str | None, dict[str, Any]]:
    def get_s(v: Any) -> str | None:
        return c if isinstance(v, str) and (c := sanitize_text(v).strip()) else None

    title = next((c for k in keys if (c := get_s(src.get(k)))), None)
    meta: dict[str, Any] = {k: c for k in ("category", "categoria") if (c := get_s(src.get(k)))}
    if isinstance(raw := src.get("tags"), list):
        tags = [
            sanitize_text(str(t)).strip()
            for t in raw
            if not isinstance(t, dict | list | type(None))
        ]
        if tags := [t for t in tags if t]:
            meta["tags"] = tags
    return title, meta
