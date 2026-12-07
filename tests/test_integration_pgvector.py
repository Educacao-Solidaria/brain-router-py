"""Testes de integração do `PgVectorStore` e da migração 0005 contra pgvector real."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.db import Database
from app.schemas.domain import Chunk
from app.settings import get_settings
from app.storage.hnsw import HnswBuildParams
from app.storage.pgvector import _SEARCH_VECTOR, DEFAULT_HNSW_INDEX, PgVectorStore
from app.tracing import TracedVectorStore

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


def _vec(axis: int, second: float = 0.0) -> list[float]:
    v = [0.0] * 1536
    v[axis] = 1.0
    if second:
        v[axis + 1] = second
        norm = sum(x * x for x in v) ** 0.5
        v = [x / norm for x in v]
    return v


@pytest.fixture(scope="module", autouse=True)
def _at_head() -> None:
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")


@pytest.fixture
async def pg_db() -> AsyncIterator[Database]:
    get_settings.cache_clear()
    db = Database.from_settings(get_settings())
    try:
        yield db
    finally:
        await db.dispose()


async def test_migration_0005_created_valid_hnsw_cosine_index(pg_db: Database) -> None:
    sql = text(
        "SELECT i.indisvalid, am.amname, opc.opcname, c.reloptions FROM pg_index AS i "
        "JOIN pg_class AS c ON c.oid = i.indexrelid JOIN pg_am AS am ON am.oid = c.relam "
        "JOIN pg_opclass AS opc ON opc.oid = i.indclass[0] WHERE c.relname = :name"
    )
    async with pg_db.engine.connect() as conn:
        row = (await conn.execute(sql, {"name": DEFAULT_HNSW_INDEX})).one()
    assert (row.indisvalid, row.amname, row.opcname) == (True, "hnsw", "vector_cosine_ops")
    assert sorted(row.reloptions) == ["ef_construction=64", "m=16"]


async def test_crud_cosine_search_isolation_and_hnsw_plan(pg_db: Database) -> None:
    store = PgVectorStore(pg_db, recall="balanced")
    col_a, col_b = f"pgv-a-{uuid.uuid4().hex[:8]}", f"pgv-b-{uuid.uuid4().hex[:8]}"
    doc_a, doc_b = f"doc-{col_a}", f"doc-{col_b}"
    chunks_a = [
        Chunk(
            id=f"{col_a}:near",
            document_id=doc_a,
            content="Exato",
            embedding=_vec(0),
            metadata={"title": "Doc A", "source_uri": "file:///a.md", "tag": "ok"},
        ),
        Chunk(id=f"{col_a}:mid", document_id=doc_a, content="Parcial", embedding=_vec(0, 1.0)),
        Chunk(id=f"{col_a}:orth", document_id=doc_a, content="Ortogonal", embedding=_vec(2)),
        Chunk(id=f"{col_a}:zero", document_id=doc_a, content="Zero", embedding=[0.0] * 1536),
        Chunk(id=f"{col_a}:null", document_id=doc_a, content="Sem vetor", embedding=None),
    ]
    other = Chunk(id=f"{col_b}:other", document_id=doc_b, content="Outra", embedding=_vec(0))

    try:
        assert await store.add_chunks(col_a, chunks_a) == 5
        assert await store.add_chunks(col_b, [other]) == 1
        assert await store.count_chunks(col_a) == 5

        found = await TracedVectorStore(store).search_vector(
            col_a, _vec(0), limit=10, min_score=0.5
        )
        assert [r.chunk.id for r in found] == [f"{col_a}:near", f"{col_a}:mid"]
        assert found[0].dense_score == pytest.approx(1.0, abs=1e-5)
        assert found[1].dense_score == pytest.approx(2**-0.5, abs=1e-5)
        assert [r.rank for r in found] == [1, 2] and found[0].chunk.metadata["tag"] == "ok"

        async with pg_db.engine.connect() as conn:
            await conn.execute(text("SET enable_seqscan = off"))
            await conn.execute(text("SET enable_sort = off"))
            rows = await conn.execute(
                text(f"EXPLAIN {_SEARCH_VECTOR.text}"),
                {"collection": col_a, "query": str(_vec(0)), "min_score": 0.0, "limit": 5},
            )
            plan = "\n".join(row[0] for row in rows)
            await conn.rollback()
        assert DEFAULT_HNSW_INDEX in plan, plan

        assert await store.delete_collection(col_a) is True
        assert await store.delete_collection(col_a) is False
        assert await store.count_chunks(col_a) == 0 and await store.count_chunks(col_b) == 1
    finally:
        await store.delete_collection(col_a)
        await store.delete_collection(col_b)


async def test_ensure_hnsw_index_noop_and_recreate_with_tuned_params(pg_db: Database) -> None:
    store = PgVectorStore(pg_db)
    assert await store.ensure_hnsw_index() is False
    try:
        fast = HnswBuildParams.for_recall("fast")
        assert await store.ensure_hnsw_index(params=fast, recreate=True) is True
        async with pg_db.engine.connect() as conn:
            options = await conn.scalar(
                text("SELECT reloptions FROM pg_class WHERE relname = :name"),
                {"name": DEFAULT_HNSW_INDEX},
            )
        assert sorted(options) == ["ef_construction=48", "m=12"]
    finally:
        await store.ensure_hnsw_index(params=HnswBuildParams.for_recall("balanced"), recreate=True)
