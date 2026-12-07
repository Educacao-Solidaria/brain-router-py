"""Testes unitários do `PgVectorStore` (`app.storage.pgvector`) sem banco de dados."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest
from sqlalchemy.exc import DBAPIError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import DatabaseQueryError
from app.schemas.domain import Chunk
from app.storage.hnsw import HnswBuildParams
from app.storage.interfaces import BaseVectorStore
from app.storage.pgvector import DEFAULT_HNSW_INDEX, PgVectorStore


def _chunk(cid: str = "c1", doc: str = "d1", vec: list[float] | None = None, **meta: Any) -> Chunk:
    emb = vec if vec is not None else [1.0, 0.0, 0.0]
    return Chunk(id=cid, document_id=doc, content=f"x {cid}", embedding=emb, metadata=meta)


def _fake_db(*, execute_result: Any = None, scalar_value: Any = None) -> tuple[Database, Any, Any]:
    conn = MagicMock()
    conn.execute = AsyncMock(return_value=execute_result or MagicMock(rowcount=0))
    conn.scalar = AsyncMock(return_value=scalar_value)
    conn.rollback, conn.get_isolation_level = AsyncMock(), AsyncMock(return_value="READ COMMITTED")
    conn.execution_options = AsyncMock()
    session = MagicMock(spec=AsyncSession)
    session.connection = AsyncMock(return_value=conn)

    @asynccontextmanager
    async def cm() -> AsyncIterator[Any]:
        yield session

    @asynccontextmanager
    async def conn_cm() -> AsyncIterator[Any]:
        yield conn

    async def read(work: Any, attempts: int = 3) -> Any:
        return await work(session)

    db = MagicMock(spec=Database)
    db.engine, db.session, db.read = MagicMock(connect=conn_cm), cm, AsyncMock(side_effect=read)
    return db, session, conn


def test_init_validates_settings_and_implements_base_vector_store() -> None:
    db, _, _ = _fake_db()
    store = PgVectorStore(db, recall="high", dimension=3, index_name="ix_custom_hnsw")
    assert isinstance(store, BaseVectorStore)
    assert (store.dimension, store.index_name, store.recall) == (3, "ix_custom_hnsw", "high")
    for kwargs in (
        {"recall": "ultra"},
        {"dimension": 0},
        {"dimension": True},
        {"index_name": ""},
        {"index_name": "IX_UPPER"},
        {"index_name": "a; DROP TABLE chunks"},
    ):
        with pytest.raises(ValueError):
            PgVectorStore(db, **kwargs)


async def test_validates_inputs_before_touching_the_database() -> None:
    db = MagicMock(spec=Database)
    db.read.side_effect = db.session.side_effect = AssertionError("não devia ir ao banco")
    store = PgVectorStore(db, dimension=3)
    assert await store.add_chunks("default", []) == 0
    assert await store.search_vector("default", [0.0, 0.0, 0.0]) == []
    for bad in ("", "   ", "a\x00b"):
        with pytest.raises(ValueError, match="collection_name"):
            await store.count_chunks(bad)
        with pytest.raises(ValueError, match="collection_name"):
            await store.delete_collection(bad)
    for bad_vec in ([1.0, 0.0], [1.0, float("nan"), 0.0], [1.0, float("inf"), 0.0]):
        with pytest.raises(ValueError):
            await store.search_vector("default", bad_vec)
        with pytest.raises(ValueError):
            await store.add_chunks("default", [_chunk(vec=bad_vec)])
    with pytest.raises(ValueError, match="document_id"):
        await store.add_chunks("default", [_chunk(doc=" ")])
    for call in (
        store.search_vector("default", [True, 0.0, 0.0]),
        store.search_vector("default", [1.0, 0.0, 0.0], limit=0),
        store.search_vector("default", [1.0, 0.0, 0.0], min_score=float("nan")),
    ):
        with pytest.raises(ValueError):
            await call
    with pytest.raises(TypeError, match="HnswBuildParams"):
        await store.ensure_hnsw_index(params="m=16")  # type: ignore[arg-type]


async def test_add_chunks_upserts_documents_and_delegates_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, session, conn = _fake_db()
    bulk_mock = AsyncMock(return_value=2)
    monkeypatch.setattr("app.storage.pgvector.insert_chunks", bulk_mock)
    chunks = [
        _chunk("c1", "doc-a", title="Guia", source_uri="file:///a.md", tenant_id="t1"),
        _chunk("c2", "doc-a"),
    ]
    assert await PgVectorStore(db, dimension=3).add_chunks("col-1", chunks) == 2
    stmt, rows = conn.execute.await_args.args
    assert "INSERT INTO documents" in str(stmt) and "ON CONFLICT (id) DO NOTHING" in str(stmt)
    expected = {"id": "doc-a", "collection_id": "col-1", "title": "Guia"}
    assert rows == [expected | {"source_uri": "file:///a.md", "tenant_id": "t1"}]
    bulk_mock.assert_awaited_once_with(session, chunks, method="copy")


async def test_search_vector_applies_ef_search_uses_cosine_and_filters_nan() -> None:
    def row(cid: str, score: float, meta: Any = None) -> Any:
        kw = {"document_id": "d1", "content": "x", "token_count": 1, "metadata": meta}
        return SimpleNamespace(id=cid, score=score, **kw)

    proxy = MagicMock()
    proxy.all.return_value = [row("c1", 1.0001, {"k": 1}), row("c0", float("nan")), row("c2", 0.75)]
    db, _, conn = _fake_db(execute_result=proxy)

    found = await PgVectorStore(db, recall="high", dimension=3).search_vector(
        "col-1", [1.0, 0.0, 0.0], limit=5, min_score=0.5
    )

    ef_stmt, ef_params = conn.execute.await_args_list[0].args
    assert "set_config('hnsw.ef_search'" in str(ef_stmt) and ef_params == {"value": "200"}
    search_stmt, search_params = conn.execute.await_args_list[1].args
    assert "<=>" in str(search_stmt) and "ORDER BY c.embedding <=>" in str(search_stmt)
    expected = {"collection": "col-1", "query": "[1.0,0.0,0.0]", "min_score": 0.5, "limit": 5}
    assert search_params == expected
    assert [(r.chunk.id, r.dense_score, r.sparse_score, r.rrf_score, r.rank) for r in found] == [
        ("c1", 1.0, None, 1.0, 1),
        ("c2", 0.75, None, 0.75, 2),
    ]


async def test_count_delete_and_error_masking() -> None:
    db_del, _, _ = _fake_db(execute_result=MagicMock(rowcount=2))
    assert await PgVectorStore(db_del, dimension=3).delete_collection("col-1") is True
    db_empty, _, _ = _fake_db(execute_result=MagicMock(rowcount=0))
    assert await PgVectorStore(db_empty, dimension=3).delete_collection("col-1") is False
    assert await PgVectorStore(_fake_db(scalar_value=7)[0], dimension=3).count_chunks("col-1") == 7

    pg_err = asyncpg.PostgresError("bad vector")
    pg_err.sqlstate = "22000"
    orig = Exception()
    orig.__cause__ = pg_err
    db_err, _, conn_err = _fake_db()
    conn_err.execute.side_effect = DBAPIError("SELECT [0.123]", {"q": "[0.123]"}, orig)
    with pytest.raises(DatabaseQueryError, match="SQLSTATE 22000") as exc:
        await PgVectorStore(db_err, dimension=3).search_vector("col-1", [0.123, 0.0, 0.0])
    assert "0.123" not in str(exc.value)


async def test_ensure_hnsw_index_handles_existing_recreate_and_concurrent_ddl() -> None:
    db_ok, _, conn_ok = _fake_db(scalar_value=True)
    assert await PgVectorStore(db_ok, dimension=3).ensure_hnsw_index() is False
    conn_ok.execute.assert_not_awaited()

    db_new, _, conn_new = _fake_db(scalar_value=None)
    assert await PgVectorStore(db_new, recall="fast", dimension=3).ensure_hnsw_index() is True
    conn_new.rollback.assert_awaited_once()
    assert [c.kwargs for c in conn_new.execution_options.await_args_list] == [
        {"isolation_level": "AUTOCOMMIT"},
        {"isolation_level": "READ COMMITTED"},
    ]
    assert str(conn_new.execute.await_args.args[0]) == (
        f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {DEFAULT_HNSW_INDEX} ON chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 12, ef_construction = 48)"
    )

    db_rec, _, conn_rec = _fake_db(scalar_value=True)
    custom = HnswBuildParams(m=24, ef_construction=96)
    ok = await PgVectorStore(db_rec, dimension=3).ensure_hnsw_index(
        params=custom, concurrently=False, recreate=True
    )
    assert ok is True
    assert [str(c.args[0]) for c in conn_rec.execute.await_args_list] == [
        f"DROP INDEX IF EXISTS {DEFAULT_HNSW_INDEX}",
        f"CREATE INDEX IF NOT EXISTS {DEFAULT_HNSW_INDEX} ON chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 24, ef_construction = 96)",
    ]


async def test_fetch_document_chunks_and_error_masking() -> None:
    proxy = MagicMock()
    proxy.all.return_value = [
        SimpleNamespace(id="d1:0", document_id="d1", content="A", token_count=1, metadata={}),
        SimpleNamespace(id="d1:1", document_id="d1", content="B", token_count=1, metadata=None),
    ]
    db, _, conn = _fake_db(execute_result=proxy)
    pg = PgVectorStore(db, dimension=3)
    assert await pg.fetch_document_chunks("col", [" ", ""]) == []
    conn.execute.assert_not_awaited()
    rows = await pg.fetch_document_chunks("col", ["d1", "d1"], tenant_id="t1")
    assert [r.id for r in rows] == ["d1:0", "d1:1"]
    stmt, params = conn.execute.await_args.args
    assert "jsonb_array_elements_text" in str(stmt) and "d.tenant_id = :tenant_id" in str(stmt)
    assert params == {"collection": "col", "doc_ids": '["d1"]', "tenant_id": "t1"}

    pg_err = asyncpg.PostgresError("boom")
    pg_err.sqlstate = "42P01"
    orig = Exception()
    orig.__cause__ = pg_err
    conn.execute.side_effect = DBAPIError("SELECT", {}, orig)
    with pytest.raises(DatabaseQueryError, match="SQLSTATE 42P01"):
        await pg.fetch_document_chunks("col", ["d1"])
