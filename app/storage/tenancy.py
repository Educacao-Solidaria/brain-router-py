"""Isolamento multitenant rígido entre consultas, ferramentas MCP e camada de armazenamento."""

import inspect
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from app.errors.exceptions import BrainRouterError, TenantIsolationError
from app.sanitize import sanitize_text
from app.schemas.domain import Chunk, SearchResult
from app.storage.filters import SearchFilters
from app.storage.interfaces import BaseTextSearch, BaseVectorStore

TENANT_CONTEXT: ContextVar[str | None] = ContextVar("active_tenant_id", default=None)
MAX_TENANT_LENGTH = 128


def validate_tenant_id(tenant_id: str) -> str:
    """Valida identificador de tenant sem controles/invisíveis e normalizado em NFC."""
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise BrainRouterError(
            "tenant_id vazio ou ausente", code="validation_error", http_status=422
        )
    if len(tenant_id) > MAX_TENANT_LENGTH or sanitize_text(tenant_id) != unicodedata.normalize(
        "NFC", tenant_id
    ):
        raise BrainRouterError(
            "tenant_id inválido ou com controles", code="validation_error", http_status=422
        )
    return tenant_id.strip()


def current_tenant() -> str | None:
    """Retorna o tenant ativo no contexto assíncrono atual, se houver."""
    return TENANT_CONTEXT.get()


@contextmanager
def tenant_scope(tenant_id: str) -> Iterator[str]:
    """Fixa o tenant autenticado no contexto atual, restaurando o anterior na saída."""
    clean = validate_tenant_id(tenant_id)
    token = TENANT_CONTEXT.set(clean)
    try:
        yield clean
    finally:
        TENANT_CONTEXT.reset(token)


def resolve_tenant(requested: str | None = None, *, require: bool = False) -> str | None:
    """Resolve `tenant_id` efetivo contra o contexto ativo, bloqueando spoofing cruzado."""
    scoped = current_tenant()
    clean_req = validate_tenant_id(requested) if requested is not None else None
    if scoped is not None and clean_req is not None and clean_req != scoped:
        raise TenantIsolationError("acesso cruzado entre tenants recusado")
    effective = scoped if scoped is not None else clean_req
    if require and effective is None:
        raise TenantIsolationError("tenant_id obrigatório para consulta isolada")
    return effective


def enforce_filters(
    filters: SearchFilters | None = None, *, tenant_id: str | None = None, require: bool = False
) -> SearchFilters | None:
    """Injeta `tenant_id` efetivo em `SearchFilters`, recusando conflitos entre tenants."""
    req_t = filters.tenant_id if filters is not None else None
    if tenant_id is not None:
        clean_fixed = validate_tenant_id(tenant_id)
        if req_t is not None and validate_tenant_id(req_t) != clean_fixed:
            raise TenantIsolationError("filtro de tenant conflitante recusado")
        eff = resolve_tenant(clean_fixed, require=require)
    else:
        eff = resolve_tenant(req_t, require=require)
    if eff is None:
        return filters
    return (
        SearchFilters(tenant_id=eff)
        if filters is None
        else filters.model_copy(update={"tenant_id": eff})
    )


def chunk_belongs_to_tenant(chunk: Chunk, tenant_id: str | None) -> bool:
    """Confere se o `Chunk` pertence estritamente ao `tenant_id` esperado."""
    if tenant_id is None:
        return True
    actual = chunk.metadata.get("tenant_id")
    return (tenant_id == "default") if actual is None else str(actual) == tenant_id


def filter_results_by_tenant(
    results: Sequence[SearchResult], tenant_id: str | None
) -> list[SearchResult]:
    """Defesa em profundidade: descarta resultados fora do tenant e renumera ranks."""
    if tenant_id is None:
        return list(results)
    kept = [r for r in results if chunk_belongs_to_tenant(r.chunk, tenant_id)]
    return [r.model_copy(update={"rank": idx}) for idx, r in enumerate(kept, start=1)]


def _accepts_filters(fn: Any) -> bool:
    try:
        return "filters" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class _TenantMixin:
    _fixed: str | None
    _require: bool

    def _effective(self, requested: str | None = None) -> str | None:
        eff = resolve_tenant(requested or self._fixed, require=self._require)
        if self._fixed is not None and eff != self._fixed:
            raise TenantIsolationError("acesso negado fora do tenant vinculado")
        return eff


class TenantScopedVectorStore(_TenantMixin, BaseVectorStore):
    """Wrapper estrito que isola gravações, buscas e exclusões por `tenant_id`."""

    def __init__(
        self, inner: BaseVectorStore, *, tenant_id: str | None = None, require_tenant: bool = True
    ) -> None:
        self._inner = inner
        self._fixed = validate_tenant_id(tenant_id) if tenant_id is not None else None
        self._require = require_tenant
        self._has_filters = _accepts_filters(inner.search_vector)

    async def add_chunks(self, collection_name: str, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        raw_t = chunks[0].metadata.get("tenant_id")
        eff = self._effective(str(raw_t) if raw_t else None)
        assert eff is not None
        tagged: list[Chunk] = []
        for ch in chunks:
            c_ten = ch.metadata.get("tenant_id")
            if c_ten is not None and validate_tenant_id(str(c_ten)) != eff:
                raise TenantIsolationError("lote contém chunk de outro tenant")
            tagged.append(ch.model_copy(update={"metadata": {**ch.metadata, "tenant_id": eff}}))
        return await self._inner.add_chunks(collection_name, tagged)

    async def search_vector(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        min_score: float = 0.0,
        *,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        eff = self._effective(filters.tenant_id if filters is not None else None)
        kw: dict[str, Any] = {
            "limit": limit if self._has_filters else max(limit, 100),
            "min_score": min_score,
        }
        if self._has_filters:
            kw["filters"] = enforce_filters(filters, tenant_id=eff, require=self._require)
        rows = await self._inner.search_vector(collection_name, query_vector, **kw)
        return filter_results_by_tenant(rows, eff)[:limit]

    async def fetch_document_chunks(
        self, collection_name: str, document_ids: Sequence[str], *, tenant_id: str | None = None
    ) -> list[Chunk]:
        eff = self._effective(tenant_id)
        fetcher = getattr(self._inner, "fetch_document_chunks", None)
        if fetcher is None:
            return []
        rows: Sequence[Chunk] = await fetcher(collection_name, document_ids, tenant_id=eff)
        return [c for c in rows if chunk_belongs_to_tenant(c, eff)]

    async def delete_document(
        self,
        collection_name: str,
        *,
        document_id: str | None = None,
        source_uri: str | None = None,
        tenant_id: str = "default",
    ) -> tuple[int, int]:
        eff = self._effective(tenant_id) or tenant_id
        if (deleter := getattr(self._inner, "delete_document", None)) is not None:
            res: tuple[int, int] = await deleter(
                collection_name, document_id=document_id, source_uri=source_uri, tenant_id=eff
            )
            return res
        cols = getattr(self._inner, "_collections", None)
        if not isinstance(cols, dict):
            return 0, 0
        kept, removed, n_chunks = [], set[str](), 0
        for ch in cols.get(collection_name, []):
            hit = (
                chunk_belongs_to_tenant(ch, eff)
                and (document_id is None or ch.document_id == document_id)
                and (source_uri is None or ch.metadata.get("source_uri") == source_uri)
            )
            if hit:
                removed.add(ch.document_id)
                n_chunks += 1
            else:
                kept.append(ch)
        if collection_name in cols:
            cols[collection_name] = kept
        return len(removed), n_chunks

    async def delete_collection(self, collection_name: str) -> bool:
        return await self._inner.delete_collection(collection_name)

    async def count_chunks(self, collection_name: str) -> int:
        return await self._inner.count_chunks(collection_name)


class TenantScopedTextSearch(_TenantMixin, BaseTextSearch):
    """Wrapper estrito para `BaseTextSearch` impondo isolamento por `tenant_id`."""

    def __init__(
        self, inner: BaseTextSearch, *, tenant_id: str | None = None, require_tenant: bool = True
    ) -> None:
        self._inner = inner
        self._fixed = validate_tenant_id(tenant_id) if tenant_id is not None else None
        self._require = require_tenant
        self._has_filters = _accepts_filters(inner.search_text)

    async def search_text(
        self,
        collection_name: str,
        query: str,
        limit: int = 10,
        *,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        eff = self._effective(filters.tenant_id if filters is not None else None)
        kw: dict[str, Any] = {"limit": limit if self._has_filters else max(limit, 100)}
        if self._has_filters:
            kw["filters"] = enforce_filters(filters, tenant_id=eff, require=self._require)
        rows = await self._inner.search_text(collection_name, query, **kw)
        return filter_results_by_tenant(rows, eff)[:limit]
