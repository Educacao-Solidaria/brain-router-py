"""Testes unitários da tool MCP `delete_document` e remoção limpa (`app.mcp.tools`)."""

from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest
from sqlmodel.ext.asyncio.session import AsyncSession

from app.clients.interfaces import MockEmbeddingClient
from app.db import Database
from app.errors.exceptions import DatabaseQueryError
from app.mcp import (
    DELETE_DOCUMENT_TOOL,
    FastMCPServer,
    register_delete_document,
    register_index_document,
    vector_delete_handler,
    vector_index_handler,
)
from app.perf import get_stats
from app.schemas.mcp import DeleteDocumentInput, DeleteDocumentOutput
from app.storage.interfaces import InMemoryVectorStore
from app.storage.pgvector import PgVectorStore


async def test_registers_delete_document_and_removes_indexed_chunks_cleanly() -> None:
    store = InMemoryVectorStore()
    embedder = MockEmbeddingClient(dimension=8)
    server = FastMCPServer()
    register_index_document(server, vector_index_handler(store, embedder, collection="docs"))
    register_delete_document(server, vector_delete_handler(store))

    tools = {t["name"]: t for t in server.list_tools()}
    assert DELETE_DOCUMENT_TOOL in tools
    assert {"document_id", "source_uri", "tenant_id", "collection_id"} <= set(
        tools[DELETE_DOCUMENT_TOOL]["inputSchema"]["properties"]
    )

    idx_a = await server.call_tool(
        "index_document",
        {
            "title": "Guia A",
            "content": " ".join(f"w{i}" for i in range(60)),
            "source_uri": "file:///a.txt",
            "tenant_id": "t1",
            "chunk_size": 50,
            "chunk_overlap": 0,
        },
    )
    await server.call_tool(
        "index_document",
        {
            "title": "Guia B",
            "content": "Texto B.",
            "source_uri": "file:///b.txt",
            "tenant_id": "t2",
        },
    )
    doc_a = idx_a["structuredContent"]["document_id"]
    total_before = await store.count_chunks("docs")
    assert total_before >= 3

    calls_before = get_stats("mcp.delete_document").calls
    # Tenant errado não apaga o documento de t1
    miss = await server.call_tool(
        "delete_document",
        {"document_id": doc_a, "tenant_id": "t2", "collection_id": "docs"},
    )
    assert miss["structuredContent"]["success"] is False
    assert miss["structuredContent"]["chunks_deleted"] == 0
    assert await store.count_chunks("docs") == total_before

    # Tenant certo remove atomicamente todos os chunks do documento A, mantendo o B
    hit = await server.call_tool(
        "delete_document",
        {"source_uri": "file:///a.txt", "tenant_id": "t1", "collection_id": "docs"},
    )
    sc = hit["structuredContent"]
    assert sc["success"] is True and sc["documents_deleted"] == 1
    assert sc["chunks_deleted"] == idx_a["structuredContent"]["chunks_created"]
    assert await store.count_chunks("docs") == 1
    assert get_stats("mcp.delete_document").calls == calls_before + 2


async def test_pgvector_delete_document_validation_and_error_masking() -> None:
    row = MagicMock(docs=1, chunks=3)
    res = MagicMock()
    res.one.return_value = row
    conn = MagicMock()
    conn.execute = AsyncMock(return_value=res)
    session = MagicMock(spec=AsyncSession)
    session.connection = AsyncMock(return_value=conn)

    class _Ctx:
        async def __aenter__(self) -> AsyncSession:
            return session

        async def __aexit__(self, *_: object) -> None:
            return None

    db = MagicMock(spec=Database)
    db.session.return_value = _Ctx()
    pg = PgVectorStore(db, dimension=3)

    assert await pg.delete_document("c1", document_id="d1") == (1, 3)
    assert await pg.delete_document("c1", document_id="d1", source_uri="u1") == (1, 3)
    with pytest.raises(ValueError, match="document_id"):
        await pg.delete_document("c1")

    pg_err = asyncpg.PostgresError("deadlock")
    pg_err.sqlstate = "40P01"
    conn.execute.side_effect = pg_err
    with pytest.raises(DatabaseQueryError, match="SQLSTATE 40P01"):
        await pg.delete_document("c1", source_uri="u1")

    server = FastMCPServer()
    bad = await server.call_tool("delete_document", {})
    assert bad["isError"] is True
    register_delete_document(server, vector_delete_handler(pg))
    empty_id = await server.call_tool("delete_document", {})
    assert empty_id["isError"] is True and "Argumentos inválidos" in empty_id["content"][0]["text"]

    async def crash(_: DeleteDocumentInput) -> DeleteDocumentOutput:
        raise RuntimeError("postgresql://brain:SENHA@db/app")

    register_delete_document(server, crash, name="del_crash")
    crashed = await server.call_tool("del_crash", {"document_id": "d1"})
    assert crashed["isError"] is True and "SENHA" not in crashed["content"][0]["text"]
    with pytest.raises(ValueError, match="name"):
        register_delete_document(server, crash, name=" ")
