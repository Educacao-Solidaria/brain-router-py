"""MCP Resources expondo coleções, volumes de documentos e índices vetoriais do RAG."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import asyncpg
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import DatabaseQueryError, TenantIsolationError
from app.mcp.server import FastMCPServer, ResourceReader
from app.perf import timed
from app.storage.interfaces import BaseVectorStore, InMemoryVectorStore
from app.storage.pgvector import DEFAULT_DIMENSION, PgVectorStore, _describe
from app.storage.tenancy import TenantScopedVectorStore, chunk_belongs_to_tenant, resolve_tenant
from app.tracing import TracedVectorStore

DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
RESOURCE_COLLECTIONS_URI = "rag://collections"
RESOURCE_INDICES_URI = "rag://indices"

_DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, DBAPIError)
_KIND: dict[str, Literal["vector", "fulltext", "index"]] = {
    **dict.fromkeys(("hnsw", "ivfflat", "cosine"), "vector"),
    **dict.fromkeys(("gin", "gist"), "fulltext"),
}
_COLS_BASE = (
    "SELECT d.collection_id, d.tenant_id, count(DISTINCT d.id) AS docs, count(c.id) AS chunks, "
    "count(c.embedding) AS emb FROM documents AS d LEFT JOIN chunks AS c ON c.document_id = d.id"
)
_IDX_SQL = text(
    "SELECT c.relname AS name, t.relname AS tbl, am.amname AS method, i.indisvalid AS valid "
    "FROM pg_index AS i JOIN pg_class AS c ON c.oid=i.indexrelid "
    "JOIN pg_class AS t ON t.oid=i.indrelid JOIN pg_am AS am ON am.oid=c.relam "
    "JOIN pg_namespace AS n ON n.oid=c.relnamespace "
    "WHERE n.nspname = current_schema() AND t.relname IN ('chunks', 'documents') ORDER BY 2, 1"
)
_VEC_BASE = (
    "SELECT count(*) FROM chunks c JOIN documents d ON d.id=c.document_id "
    "WHERE c.embedding IS NOT NULL"
)


@dataclass(frozen=True, slots=True)
class CollectionSummary:
    """Resumo volumétrico de uma coleção e tenant na base de conhecimento."""

    collection_id: str
    tenant_id: str
    document_count: int
    chunk_count: int
    embedded_chunks: int
    pending_chunks: int
    embedding_model: str
    dimension: int | None


@dataclass(frozen=True, slots=True)
class VectorIndexInfo:
    """Metadados de um índice vetorial ou textual exposto via `rag://indices`."""

    name: str
    table: str
    method: str
    kind: Literal["vector", "fulltext", "index"]
    valid: bool = True
    dimension: int | None = None
    recall: str | None = None
    vector_count: int = 0


def _unwrap(
    store: BaseVectorStore | Database, req: bool
) -> tuple[PgVectorStore | InMemoryVectorStore | Database, str | None]:
    fixed: str | None = None
    cur: Any = store
    while isinstance(cur, TenantScopedVectorStore | TracedVectorStore):
        if isinstance(cur, TenantScopedVectorStore):
            if cur._fixed is not None:
                if fixed is not None and fixed != cur._fixed:
                    raise TenantIsolationError("conflito de tenant nos wrappers do store")
                fixed = cur._fixed
            req = req or cur._require
        cur = cur._inner
    if not isinstance(cur, PgVectorStore | InMemoryVectorStore | Database):
        raise TypeError(f"store não suportado para recursos MCP: {type(cur).__name__}")
    return cur, resolve_tenant(fixed, require=req)


def _mem_cols(store: InMemoryVectorStore, eff: str | None, model: str) -> list[CollectionSummary]:
    out: list[CollectionSummary] = []
    for cid, chunks in sorted(store._collections.items()):
        if not chunks and eff is None:
            out.append(CollectionSummary(cid, "default", 0, 0, 0, 0, model, None))
            continue
        by_t: dict[str, list[Any]] = {}
        for ch in chunks:
            if chunk_belongs_to_tenant(ch, eff):
                by_t.setdefault(str(ch.metadata.get("tenant_id") or "default"), []).append(ch)
        for tid, grp in sorted(by_t.items()):
            emb = [c for c in grp if c.embedding is not None]
            dim = next((len(c.embedding) for c in emb if c.embedding), None)
            docs, n_c, n_e = len({c.document_id for c in grp}), len(grp), len(emb)
            out.append(CollectionSummary(cid, tid, docs, n_c, n_e, n_c - n_e, model, dim))
    return out


def _pg_meta(backend: PgVectorStore | Database) -> tuple[Database, int, str | None]:
    if isinstance(backend, PgVectorStore):
        return backend._db, backend.dimension, backend.recall
    return backend, DEFAULT_DIMENSION, None


class RagResourceCatalog:
    """Fornece leitura isolada por tenant das coleções e índices do motor RAG."""

    def __init__(
        self,
        store: BaseVectorStore | Database,
        *,
        require_tenant: bool = False,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self._store, self._require_tenant, self._model = (
            store,
            bool(require_tenant),
            embedding_model,
        )

    async def _pg[T](self, db: Database, op: str, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
        try:
            return await db.read(fn)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"mcp.resources.{op}: {_describe(exc)}") from exc

    @timed("mcp.resources.collections")
    async def list_collections(self) -> dict[str, Any]:
        backend, eff = _unwrap(self._store, self._require_tenant)
        if isinstance(backend, InMemoryVectorStore):
            rows = _mem_cols(backend, eff, self._model)
        else:
            db, dim, _ = _pg_meta(backend)
            where = " WHERE d.tenant_id = :t" if eff else ""
            stmt = text(f"{_COLS_BASE}{where} GROUP BY 1, 2 ORDER BY 1, 2")

            async def run(session: AsyncSession) -> list[CollectionSummary]:
                conn = await session.connection()
                res = (await conn.execute(stmt, {} if eff is None else {"t": eff})).all()
                m = self._model
                return [
                    CollectionSummary(
                        str(r.collection_id),
                        str(r.tenant_id),
                        int(r.docs),
                        int(r.chunks),
                        int(r.emb),
                        max(0, int(r.chunks) - int(r.emb)),
                        m,
                        dim,
                    )
                    for r in res
                ]

            rows = await self._pg(db, "collections", run)
        return {
            "tenant_id": eff,
            "total_collections": len({r.collection_id for r in rows}),
            "total_documents": sum(r.document_count for r in rows),
            "total_chunks": sum(r.chunk_count for r in rows),
            "collections": [asdict(r) for r in rows],
        }

    @timed("mcp.resources.indices")
    async def list_indices(self) -> dict[str, Any]:
        backend, eff = _unwrap(self._store, self._require_tenant)
        if isinstance(backend, InMemoryVectorStore):
            vecs = [
                c
                for chs in backend._collections.values()
                for c in chs
                if chunk_belongs_to_tenant(c, eff) and c.embedding is not None
            ]
            dim = next((len(c.embedding) for c in vecs if c.embedding), None)
            idx = VectorIndexInfo(
                "in_memory_cosine", "memory", "cosine", "vector", True, dim, None, len(vecs)
            )
            return _idx_res("memory", eff, len(vecs), [idx])
        db, dim, recall = _pg_meta(backend)
        vec_sql = text(f"{_VEC_BASE}{' AND d.tenant_id = :t' if eff else ''}")

        async def run(session: AsyncSession) -> dict[str, Any]:
            conn = await session.connection()
            vc = int(await conn.scalar(vec_sql, {} if eff is None else {"t": eff}) or 0)
            items = []
            for r in (await conn.execute(_IDX_SQL)).all():
                k = _KIND.get(str(r.method), "index")
                d, rc, n = (dim, recall, vc) if k == "vector" else (None, None, 0)
                items.append(
                    VectorIndexInfo(
                        str(r.name), str(r.tbl), str(r.method), k, bool(r.valid), d, rc, n
                    )
                )
            return _idx_res("pgvector", eff, vc, items)

        return await self._pg(db, "indices", run)


def _idx_res(
    backend: str, eff: str | None, vc: int, items: list[VectorIndexInfo]
) -> dict[str, Any]:
    return {
        "backend": backend,
        "tenant_id": eff,
        "total_indices": len(items),
        "total_vectors": vc,
        "indices": [asdict(i) for i in items],
    }


def _reader(fn: Any) -> ResourceReader:
    async def _read(_u: str) -> str:
        return json.dumps(await fn(), ensure_ascii=False)

    return _read


def register_rag_resources(
    server: FastMCPServer,
    store: BaseVectorStore | Database,
    *,
    require_tenant: bool = False,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> RagResourceCatalog:
    """Registra os recursos MCP `rag://collections` e `rag://indices`."""
    cat = RagResourceCatalog(store, require_tenant=require_tenant, embedding_model=embedding_model)
    c_desc, i_desc = "Lista coleções e volumes por tenant.", "Lista índices vetoriais e volumes."
    server.register_resource(
        RESOURCE_COLLECTIONS_URI, "rag_collections", c_desc, _reader(cat.list_collections)
    )
    server.register_resource(
        RESOURCE_INDICES_URI, "rag_vector_indices", i_desc, _reader(cat.list_indices)
    )
    return cat
