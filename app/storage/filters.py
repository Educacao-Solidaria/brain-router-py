"""Filtros dinâmicos de busca híbrida (`SearchFilters`) por tenant, data, categoria e JSONB."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Self

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.errors.exceptions import BrainRouterError
from app.schemas.collection import ChunkFilter
from app.schemas.domain import Chunk
from app.schemas.mcp import HybridSearchInput

_PRED_TENANT = "d.tenant_id = :filter_tenant_id"
_PRED_AFTER = "d.created_at >= :filter_created_after"
_PRED_BEFORE = "d.created_at <= :filter_created_before"
_PRED_CATEGORY = (
    "(c.metadata->>'category' = :filter_category OR c.metadata->>'categoria' = :filter_category)"
)
_PRED_META = "c.metadata @> CAST(CAST(:filter_metadata AS text) AS jsonb)"


def build_where(filters: "SearchFilters | None") -> tuple[str, dict[str, Any]]:
    """Constrói cláusulas WHERE dinâmicas (somente predicados ativos) e parâmetros seguros."""
    if filters is None or filters.is_empty:
        return "", {}
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if filters.tenant_id is not None:
        clauses.append(_PRED_TENANT)
        params["filter_tenant_id"] = filters.tenant_id
    if filters.created_after is not None:
        clauses.append(_PRED_AFTER)
        params["filter_created_after"] = filters.created_after
    if filters.created_before is not None:
        clauses.append(_PRED_BEFORE)
        params["filter_created_before"] = filters.created_before
    if filters.category is not None:
        clauses.append(_PRED_CATEGORY)
        params["filter_category"] = filters.category
    combined = {**filters.metadata, **({"tags": filters.tags} if filters.tags else {})}
    if combined:
        clauses.append(_PRED_META)
        params["filter_metadata"] = json.dumps(combined, ensure_ascii=False)
    return " AND ".join(clauses), params


def _clean_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} deve ser string não vazia e sem caractere NUL")
    return value.strip()


def _normalize_dt(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _json_contains(haystack: Any, needle: Any) -> bool:
    if isinstance(needle, dict):
        return isinstance(haystack, dict) and all(
            k in haystack and _json_contains(haystack[k], v) for k, v in needle.items()
        )
    if isinstance(needle, list):
        return isinstance(haystack, list) and all(
            any(_json_contains(item, sub) for item in haystack) for sub in needle
        )
    return bool(haystack == needle and type(haystack) is type(needle))


class SearchFilters(BaseModel):
    """Filtros estruturados para `PgVectorStore`, `PgFullTextSearch` e `HybridSearchPipeline`."""

    tenant_id: str | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_after: datetime | None = None
    created_before: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tenant_id", "category")
    @classmethod
    def _valid_str(cls, v: str | None) -> str | None:
        return None if v is None else _clean_text(v, "campo")

    @field_validator("tags")
    @classmethod
    def _valid_tags(cls, values: list[str]) -> list[str]:
        return [_clean_text(t, "tags") for t in values]

    @field_validator("created_after", "created_before")
    @classmethod
    def _valid_dt(cls, v: datetime | None) -> datetime | None:
        return _normalize_dt(v)

    @field_validator("metadata")
    @classmethod
    def _valid_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(value, ensure_ascii=False)
        if "\x00" in raw or "\\u0000" in raw.lower():
            raise ValueError("metadata não pode conter caractere NUL")
        return value

    @model_validator(mode="after")
    def _check_date_range(self) -> Self:
        if (
            self.created_after is not None
            and self.created_before is not None
            and self.created_after > self.created_before
        ):
            raise ValueError("created_after não pode ser posterior a created_before")
        return self

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.tenant_id,
                self.category,
                self.tags,
                self.created_after,
                self.created_before,
                self.metadata,
            )
        )

    def matches_chunk(
        self, chunk: Chunk, *, tenant_id: str | None = None, created_at: datetime | None = None
    ) -> bool:
        """Avalia o filtro em memória sobre um `Chunk` (fallback/InMemoryVectorStore)."""
        meta = chunk.metadata
        if self.tenant_id is not None:
            actual = tenant_id if tenant_id is not None else meta.get("tenant_id")
            if actual != self.tenant_id:
                return False
        if self.category is not None and (
            meta.get("category") != self.category and meta.get("categoria") != self.category
        ):
            return False
        if self.tags and not _json_contains(meta.get("tags"), self.tags):
            return False
        if self.created_after is not None or self.created_before is not None:
            raw_dt = created_at if created_at is not None else meta.get("created_at")
            dt = (
                _normalize_dt(datetime.fromisoformat(raw_dt))
                if isinstance(raw_dt, str)
                else _normalize_dt(raw_dt)
            )
            if dt is None:
                return False
            if self.created_after is not None and dt < self.created_after:
                return False
            if self.created_before is not None and dt > self.created_before:
                return False
        return not (self.metadata and not _json_contains(meta, self.metadata))

    @classmethod
    def from_chunk_filter(cls, flt: ChunkFilter, *, tenant_id: str | None = None) -> Self:
        return cls(
            tenant_id=tenant_id,
            tags=list(flt.tags),
            created_after=flt.created_after,
            created_before=flt.created_before,
        )

    @classmethod
    def from_search_input(cls, body: HybridSearchInput) -> Self | None:
        raw: Mapping[str, Any] = body.filter_metadata or {}
        if body.tenant_id is None and not raw:
            return None
        meta = dict(raw)
        category = meta.pop("category", None)
        if category is None:
            category = meta.pop("categoria", None)
        tags = meta.pop("tags", [])
        created_after = meta.pop("created_after", None)
        created_before = meta.pop("created_before", None)
        try:
            flt = cls(
                tenant_id=body.tenant_id,
                category=category,
                tags=tags if tags is not None else [],
                created_after=created_after,
                created_before=created_before,
                metadata=meta,
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise BrainRouterError(
                f"filtro de busca inválido: {exc}", code="validation_error", http_status=422
            ) from None
        return None if flt.is_empty else flt
