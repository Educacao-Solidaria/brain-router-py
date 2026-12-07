"""Schemas Pydantic para registro e agregação de avaliações dos usuários (+1/-1)."""

import json
import unicodedata
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from app.sanitize import sanitize_text

FeedbackRating = Literal[-1, 1]


class UserFeedback(BaseModel):
    """Avaliação positiva (+1) ou negativa (-1) sobre uma resposta do pipeline RAG."""

    id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4000)
    answer: str = Field(default="", max_length=20000)
    rating: FeedbackRating
    comment: str | None = Field(default=None, max_length=2000)
    collection_id: str = Field(default="default", min_length=1, max_length=256)
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    chunk_ids: list[str] = Field(default_factory=list, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("query", "answer", "comment", mode="before")
    @classmethod
    def _clean(cls, v: object, info: Any) -> str | None:
        if v is None:
            return "" if info.field_name == "answer" else None
        if not isinstance(v, str):
            raise ValueError("valor textual obrigatório")
        c = sanitize_text(v).strip()
        if info.field_name == "query" and not c:
            raise ValueError("query não pode ser vazia")
        return (c or None) if info.field_name == "comment" else c

    @field_validator("tenant_id", "collection_id", mode="before")
    @classmethod
    def _ident(cls, v: object) -> str:
        bad = not isinstance(v, str) or not v.strip()
        if bad or sanitize_text(str(v)) != unicodedata.normalize("NFC", str(v)):
            raise ValueError("identificador inválido ou vazio")
        return str(v).strip()

    @field_validator("chunk_ids", "metadata", mode="before")
    @classmethod
    def _json_val(cls, v: object) -> Any:
        return json.loads(v) if isinstance(v, str) else v


class FeedbackSummary(BaseModel):
    """Agregação de notas para calibração do pipeline por tenant e coleção."""

    tenant_id: str | None = None
    collection_id: str | None = None
    total: int = 0
    positive: int = 0
    negative: int = 0
    approval_rate: float = 0.0
    average_rating: float = 0.0
