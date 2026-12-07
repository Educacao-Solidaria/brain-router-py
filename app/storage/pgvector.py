"""Cliente pgvector (`PgVectorStore`) sobre PostgreSQL/asyncpg com índice HNSW cosine."""

import json
import math
import re
from collections.abc import Sequence

import asyncpg
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import DatabaseQueryError
from app.schemas.domain import Chunk, SearchResult
from app.storage.bulk import insert_chunks
from app.storage.filters import SearchFilters, build_where
from app.storage.hnsw import (
    EF_SEARCH_RANGE,
    HnswBuildParams,
    Recall,
    apply_ef_search,
    ef_search_for,
)
from app.storage.interfaces import BaseVectorStore

DEFAULT_DIMENSION, DEFAULT_HNSW_INDEX = 1536, "ix_chunks_embedding_hnsw"
_INDEX_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, DBAPIError)
_UPSERT_DOC = text(
    "INSERT INTO documents (id, collection_id, title, source_uri, tenant_id) "
    "VALUES (:id, :collection_id, :title, :source_uri, :tenant_id) ON CONFLICT (id) DO NOTHING"
)
# `ORDER BY c.embedding <=> ...` ascendente preserva o HNSW; `<= 2.0` descarta `NaN` de zeros.
_SEARCH_BASE = (
    "SELECT c.id, c.document_id, c.content, c.token_count, c.metadata, "
    "1 - (c.embedding <=> CAST(CAST(:query AS text) AS vector)) AS score "
    "FROM chunks AS c JOIN documents AS d ON d.id = c.document_id "
    "WHERE d.collection_id = :collection AND c.embedding IS NOT NULL "
    "AND (c.embedding <=> CAST(CAST(:query AS text) AS vector)) <= 2.0 "
    "AND (1 - (c.embedding <=> CAST(CAST(:query AS text) AS vector))) >= :min_score "
)
_SEARCH_ORDER = "ORDER BY c.embedding <=> CAST(CAST(:query AS text) AS vector) LIMIT :limit"
_SEARCH_VECTOR = text(_SEARCH_BASE + _SEARCH_ORDER)
_COUNT_CHUNKS = text(
    "SELECT count(*) FROM chunks AS c JOIN documents AS d ON d.id = c.document_id "
    "WHERE d.collection_id = :collection"
)
_FETCH_SQL = (
    "SELECT c.id, c.document_id, c.content, c.token_count, c.metadata "
    "FROM chunks AS c JOIN documents AS d ON d.id = c.document_id "
    "WHERE d.collection_id = :collection "
    "AND c.document_id IN (SELECT jsonb_array_elements_text(CAST(CAST(:doc_ids AS text) AS jsonb)))"
)
_DELETE_COLLECTION = text("DELETE FROM documents WHERE collection_id = :collection")
_DELETE_DOC_BY_ID = text(
    "WITH victim_docs AS ("
    "  SELECT id FROM documents WHERE collection_id = :collection AND tenant_id = :tenant "
    "  AND id = :document_id FOR UPDATE"
    "), del_chunks AS ("
    "  DELETE FROM chunks WHERE document_id IN (SELECT id FROM victim_docs) RETURNING id"
    "), del_docs AS ("
    "  DELETE FROM documents WHERE id IN (SELECT id FROM victim_docs) RETURNING id"
    ") SELECT (SELECT count(*) FROM del_docs) AS docs, (SELECT count(*) FROM del_chunks) AS chunks"
)
_DELETE_DOC_BY_URI = text(
    "WITH victim_docs AS ("
    "  SELECT id FROM documents WHERE collection_id = :collection AND tenant_id = :tenant "
    "  AND source_uri = :source_uri FOR UPDATE"
    "), del_chunks AS ("
    "  DELETE FROM chunks WHERE document_id IN (SELECT id FROM victim_docs) RETURNING id"
    "), del_docs AS ("
    "  DELETE FROM documents WHERE id IN (SELECT id FROM victim_docs) RETURNING id"
    ") SELECT (SELECT count(*) FROM del_docs) AS docs, (SELECT count(*) FROM del_chunks) AS chunks"
)
_DELETE_DOC_BY_BOTH = text(
    "WITH victim_docs AS ("
    "  SELECT id FROM documents WHERE collection_id = :collection AND tenant_id = :tenant "
    "  AND id = :document_id AND source_uri = :source_uri FOR UPDATE"
    "), del_chunks AS ("
    "  DELETE FROM chunks WHERE document_id IN (SELECT id FROM victim_docs) RETURNING id"
    "), del_docs AS ("
    "  DELETE FROM documents WHERE id IN (SELECT id FROM victim_docs) RETURNING id"
    ") SELECT (SELECT count(*) FROM del_docs) AS docs, (SELECT count(*) FROM del_chunks) AS chunks"
)
_ADVISORY_LOCK = text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))")
_INDEX_STATUS = text(
    "SELECT i.indisvalid FROM pg_index AS i JOIN pg_class AS c ON c.oid = i.indexrelid "
    "JOIN pg_namespace AS n ON n.oid = c.relnamespace "
    "WHERE n.nspname = current_schema() AND c.relname = :name"
)


def _describe(exc: Exception) -> str:
    err = getattr(getattr(exc, "orig", None), "__cause__", None) or exc
    if isinstance(err, asyncpg.PostgresError):
        return f"SQLSTATE {err.sqlstate}: {err.message}"
    return type(err).__name__


def _is_finite(val: object) -> bool:
    return isinstance(val, int | float) and type(val) is not bool and math.isfinite(val)


def _check_collection(name: str) -> str:
    if not isinstance(name, str) or not name.strip() or "\x00" in name:
        raise ValueError("collection_name inválido ou vazio")
    return name


class PgVectorStore(BaseVectorStore):
    """Armazenamento e busca vetorial por cosseno (`<=>`) sobre `pgvector`."""

    def __init__(
        self,
        db: Database,
        *,
        recall: Recall = "balanced",
        dimension: int = DEFAULT_DIMENSION,
        index_name: str = DEFAULT_HNSW_INDEX,
        filtered: bool = True,
    ) -> None:
        HnswBuildParams.for_recall(recall)
        if type(dimension) is not int or dimension < 1:
            raise ValueError(f"dimension deve ser inteiro >= 1, veio {dimension!r}")
        if not isinstance(index_name, str) or not _INDEX_RE.fullmatch(index_name):
            raise ValueError(f"index_name inválido para identificador PostgreSQL: {index_name!r}")
        self._db, self.recall, self.dimension = db, recall, dimension
        self.index_name, self._filtered = index_name, bool(filtered)

    def _check_vector(self, vector: Sequence[float], label: str) -> None:
        if len(vector) != self.dimension or not all(_is_finite(v) for v in vector):
            raise ValueError(f"{label} inválido: esperado vetor finito dim={self.dimension}")

    async def add_chunks(self, collection_name: str, chunks: list[Chunk]) -> int:
        _check_collection(collection_name)
        if not chunks:
            return 0
        docs: dict[str, dict[str, str]] = {}
        for c in chunks:
            if not c.document_id.strip():
                raise ValueError(f"chunk {c.id!r} sem document_id válido")
            if c.embedding is not None:
                self._check_vector(c.embedding, f"chunk {c.id!r}")
            if c.document_id not in docs:
                m = c.metadata
                docs[c.document_id] = {
                    "id": c.document_id,
                    "collection_id": collection_name,
                    "title": str(m.get("title") or "").strip() or c.document_id,
                    "source_uri": str(m.get("source_uri") or ""),
                    "tenant_id": str(m.get("tenant_id") or "default"),
                }
        try:
            async with self._db.session() as session:
                await (await session.connection()).execute(_UPSERT_DOC, list(docs.values()))
                return await insert_chunks(session, chunks, method="copy")
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"add_chunks: {_describe(exc)}") from exc

    async def search_vector(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        min_score: float = 0.0,
        *,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        _check_collection(collection_name)
        self._check_vector(query_vector, "query_vector")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"limit deve ser inteiro >= 1, veio {limit!r}")
        if not _is_finite(min_score):
            raise ValueError(f"min_score deve ser numérico e finito, veio {min_score!r}")
        if all(v == 0.0 for v in query_vector):
            return []

        cap = min(limit, EF_SEARCH_RANGE[1])
        ef = ef_search_for(cap, recall=self.recall, filtered=self._filtered)
        where_sql, filter_params = build_where(filters)
        stmt = (
            text(f"{_SEARCH_BASE}AND {where_sql} {_SEARCH_ORDER}") if where_sql else _SEARCH_VECTOR
        )
        params = {
            "collection": collection_name,
            "query": json.dumps(query_vector, separators=(",", ":")),
            "min_score": float(min_score),
            "limit": limit,
            **filter_params,
        }

        async def run(session: AsyncSession) -> list[SearchResult]:
            await apply_ef_search(session, ef)
            rows = (await (await session.connection()).execute(stmt, params)).all()
            out: list[SearchResult] = []
            for r in rows:
                if r.score is None or not math.isfinite(r.score):
                    continue
                s = max(-1.0, min(1.0, float(r.score)))
                meta = dict(r.metadata or {})
                c = Chunk(
                    id=r.id,
                    document_id=r.document_id,
                    content=r.content,
                    token_count=int(r.token_count),
                    metadata=meta,
                )
                out.append(SearchResult(chunk=c, dense_score=s, rrf_score=s, rank=len(out) + 1))
            return out

        try:
            return await self._db.read(run)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"search_vector: {_describe(exc)}") from exc

    async def delete_document(
        self,
        collection_name: str,
        *,
        document_id: str | None = None,
        source_uri: str | None = None,
        tenant_id: str = "default",
    ) -> tuple[int, int]:
        """Remove atomicamante documento(s) e chunks associados em `collection_name`."""
        _check_collection(collection_name)
        _check_collection(tenant_id)
        if document_id is None and source_uri is None:
            raise ValueError("informe document_id ou source_uri")
        params: dict[str, str] = {"collection": collection_name, "tenant": tenant_id}
        if document_id is not None and source_uri is not None:
            stmt = _DELETE_DOC_BY_BOTH
            params |= {"document_id": document_id, "source_uri": source_uri}
        elif document_id is not None:
            stmt = _DELETE_DOC_BY_ID
            params["document_id"] = document_id
        else:
            stmt = _DELETE_DOC_BY_URI
            params["source_uri"] = source_uri or ""
        try:
            async with self._db.session() as session:
                conn = await session.connection()
                if source_uri is not None:
                    lock_key = json.dumps([tenant_id, collection_name, source_uri])
                    await conn.execute(_ADVISORY_LOCK, {"key": lock_key})
                row = (await conn.execute(stmt, params)).one()
                return int(row.docs), int(row.chunks)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"delete_document: {_describe(exc)}") from exc

    async def delete_collection(self, collection_name: str) -> bool:
        _check_collection(collection_name)
        try:
            async with self._db.session() as session:
                conn = await session.connection()
                res = await conn.execute(_DELETE_COLLECTION, {"collection": collection_name})
                return bool(res.rowcount and res.rowcount > 0)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"delete_collection: {_describe(exc)}") from exc

    async def count_chunks(self, collection_name: str) -> int:
        _check_collection(collection_name)

        async def run(session: AsyncSession) -> int:
            conn = await session.connection()
            return int(await conn.scalar(_COUNT_CHUNKS, {"collection": collection_name}) or 0)

        try:
            return await self._db.read(run)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"count_chunks: {_describe(exc)}") from exc

    async def fetch_document_chunks(
        self, collection_name: str, document_ids: Sequence[str], *, tenant_id: str | None = None
    ) -> list[Chunk]:
        """Recupera chunks dos `document_ids` em lote para expansão de janela deslizante."""
        _check_collection(collection_name)
        if tenant_id is not None:
            _check_collection(tenant_id)
        unique = list(dict.fromkeys(d for d in document_ids if isinstance(d, str) and d.strip()))
        if not unique:
            return []
        clause = " AND d.tenant_id = :tenant_id" if tenant_id is not None else ""
        stmt = text(f"{_FETCH_SQL}{clause} ORDER BY c.document_id, c.id")
        params = {"collection": collection_name, "doc_ids": json.dumps(unique)} | (
            {"tenant_id": tenant_id} if tenant_id is not None else {}
        )

        async def run(session: AsyncSession) -> list[Chunk]:
            rows = (await (await session.connection()).execute(stmt, params)).all()
            return [
                Chunk(
                    id=r.id,
                    document_id=r.document_id,
                    content=r.content,
                    token_count=int(r.token_count),
                    metadata=dict(r.metadata or {}),
                )
                for r in rows
            ]

        try:
            return await self._db.read(run)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"fetch_document_chunks: {_describe(exc)}") from exc

    async def ensure_hnsw_index(
        self,
        *,
        params: HnswBuildParams | None = None,
        concurrently: bool = True,
        recreate: bool = False,
    ) -> bool:
        """Cria ou recria o índice HNSW cosine em `chunks.embedding`. False se já válido."""
        build = params if params is not None else HnswBuildParams.for_recall(self.recall)
        if not isinstance(build, HnswBuildParams):
            raise TypeError(f"params deve ser HnswBuildParams, veio {type(build).__name__}")

        async def index_valid(session: AsyncSession) -> bool | None:
            conn = await session.connection()
            val = await conn.scalar(_INDEX_STATUS, {"name": self.index_name})
            return None if val is None else bool(val)

        mode = "CONCURRENTLY " if concurrently else ""
        drop_sql = text(f"DROP INDEX {mode}IF EXISTS {self.index_name}")
        create_sql = text(
            f"CREATE INDEX {mode}IF NOT EXISTS {self.index_name} ON chunks "
            f"USING hnsw (embedding vector_cosine_ops) {build.with_clause()}"
        )

        async def apply_ddl(conn: AsyncConnection, *, drop: bool) -> None:
            if drop:
                await conn.execute(drop_sql)
            await conn.execute(create_sql)

        try:
            valid = await self._db.read(index_valid)
            if valid is True and not recreate:
                return False
            drop = valid is False or recreate
            if concurrently:
                async with self._db.engine.connect() as conn:
                    level = await conn.get_isolation_level()
                    await conn.execution_options(isolation_level="AUTOCOMMIT")
                    try:
                        await apply_ddl(conn, drop=drop)
                    finally:
                        await conn.rollback()
                        await conn.execution_options(isolation_level=level)
            else:
                async with self._db.session() as session:
                    await apply_ddl(await session.connection(), drop=drop)
            return True
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"ensure_hnsw_index: {_describe(exc)}") from exc
