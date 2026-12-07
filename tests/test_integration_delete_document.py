"""Testes de integração do `delete_document` MCP + remoção limpa no Postgres."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.db import Database
from app.mcp import FastMCPServer, register_delete_document, vector_delete_handler
from app.schemas import Chunk
from app.settings import get_settings
from app.storage import PgVectorStore

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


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


async def test_mcp_delete_document_removes_document_and_chunks_atomically(pg_db: Database) -> None:
    store = PgVectorStore(pg_db)
    col = f"del-{uuid.uuid4().hex[:8]}"
    vec = [1.0] + [0.0] * 1535
    chunks = [
        Chunk(
            id=f"{col}:1",
            document_id=f"{col}-d1",
            content="Trecho 1 do documento alvo.",
            embedding=vec,
            metadata={"title": "Doc 1", "source_uri": "file:///doc1.md", "tenant_id": "t-a"},
        ),
        Chunk(
            id=f"{col}:2",
            document_id=f"{col}-d1",
            content="Trecho 2 do documento alvo.",
            embedding=vec,
            metadata={"title": "Doc 1", "source_uri": "file:///doc1.md", "tenant_id": "t-a"},
        ),
        Chunk(
            id=f"{col}:keep",
            document_id=f"{col}-d2",
            content="Documento preservado.",
            embedding=vec,
            metadata={"title": "Doc 2", "source_uri": "file:///doc2.md", "tenant_id": "t-b"},
        ),
    ]
    server = FastMCPServer()
    register_delete_document(server, vector_delete_handler(store))

    try:
        await store.add_chunks(col, chunks)
        res = await server.call_tool(
            "delete_document",
            {"source_uri": "file:///doc1.md", "tenant_id": "t-a", "collection_id": col},
        )
        sc = res["structuredContent"]
        assert res["isError"] is False and sc["success"] is True
        assert sc["documents_deleted"] == 1 and sc["chunks_deleted"] == 2
        assert await store.count_chunks(col) == 1

        async with pg_db.engine.connect() as conn:
            orphans = await conn.scalar(
                text("SELECT count(*) FROM chunks WHERE document_id = :d"),
                {"d": f"{col}-d1"},
            )
            assert orphans == 0
    finally:
        await store.delete_collection(col)
