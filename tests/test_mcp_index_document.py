"""Testes unitários da tool MCP `index_document` (`app.mcp.tools`)."""

from unittest.mock import AsyncMock

import pytest

from app.clients.interfaces import MockEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.mcp import (
    INDEX_DOCUMENT_TOOL,
    FastMCPServer,
    register_hybrid_search,
    register_index_document,
    vector_index_handler,
)
from app.perf import get_stats
from app.schemas.mcp import IndexDocumentInput, IndexDocumentOutput
from app.search import HybridSearchPipeline
from app.storage.interfaces import InMemoryVectorStore


async def test_registers_index_document_and_roundtrips_markdown_into_hybrid_search() -> None:
    store = InMemoryVectorStore()
    embedder = MockEmbeddingClient(dimension=16)
    server = FastMCPServer(name="brain-router", version="0.1.0")

    index = vector_index_handler(store, embedder, collection="docs")
    register_index_document(server, index)
    pipeline = HybridSearchPipeline(
        vector_store=store, text_search=store, embedder=embedder, collection="docs"
    )
    register_hybrid_search(server, pipeline)

    tools = {t["name"]: t for t in server.list_tools()}
    assert INDEX_DOCUMENT_TOOL in tools
    props = tools[INDEX_DOCUMENT_TOOL]["inputSchema"]["properties"]
    assert {"title", "content", "source_uri", "tenant_id", "chunk_size", "chunk_overlap"} <= set(
        props
    )

    calls_before = get_stats("mcp.index_document").calls
    md = (
        "# Matrícula\n\n"
        + " ".join(f"palavra{i}" for i in range(40))
        + "\n\n## Prazos\n\nA matrícula abre em fevereiro."
    )
    resp = await server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "10",
            "method": "tools/call",
            "params": {
                "name": "index_document",
                "arguments": {
                    "title": "Guia Escolar",
                    "content": md,
                    "source_uri": "file:///docs/guia.md",
                    "tenant_id": "escola-a",
                    "chunk_size": 50,
                    "chunk_overlap": 0,
                },
            },
        }
    )
    res = resp["result"]
    assert res["isError"] is False
    sc = res["structuredContent"]
    assert sc["success"] is True and sc["chunks_created"] >= 2 and sc["message"] == "indexado"
    assert await store.count_chunks("docs") == sc["chunks_created"]
    assert get_stats("mcp.index_document").calls == calls_before + 1

    # Chunks de .md preservam cabeçalho e metadados e são encontrados pela tool hybrid_search
    search_res = await server.call_tool("hybrid_search", {"query": "prazos fevereiro"})
    assert search_res["isError"] is False
    hits = search_res["structuredContent"]["results"]
    assert hits and hits[0]["chunk"]["metadata"]["source_uri"] == "file:///docs/guia.md"
    assert hits[0]["chunk"]["metadata"]["headers"] == ["# Matrícula", "## Prazos"]


async def test_validates_inputs_and_wraps_external_index_handler_safely() -> None:
    store = InMemoryVectorStore()
    embedder = MockEmbeddingClient(dimension=8)
    server = FastMCPServer()
    register_index_document(server, vector_index_handler(store, embedder))

    bad_schema = await server.call_tool(
        "index_document", {"title": "", "content": "x", "source_uri": "file:///a.txt"}
    )
    assert bad_schema["isError"] is True
    assert "Argumentos inválidos" in bad_schema["content"][0]["text"]

    for args in (
        {"title": "T", "content": "ok", "source_uri": "  "},
        {"title": "T", "content": "ok", "source_uri": "file:///a\x00b"},
        {"title": "\u200b ", "content": "ok", "source_uri": "file:///a.txt"},
        {"title": "T", "content": "\u200b\u202e", "source_uri": "file:///a.txt"},
    ):
        res = await server.call_tool("index_document", args)
        assert res["isError"] is True and "vazio" in res["content"][0]["text"]

    # Integração com IndexHandler externo (como app.ingest.index_handler) + mascaramento de erro
    external = AsyncMock(
        return_value=IndexDocumentOutput(
            document_id="doc-1", chunks_created=3, success=True, message="indexado"
        )
    )
    register_index_document(server, external, name="ext_ok")
    ok = await server.call_tool(
        "ext_ok", {"title": "Ata", "content": "Corpo", "source_uri": "file:///ata.txt"}
    )
    assert ok["isError"] is False and ok["structuredContent"]["chunks_created"] == 3
    assert external.await_args is not None
    assert isinstance(external.await_args.args[0], IndexDocumentInput)

    async def crash(_: IndexDocumentInput) -> IndexDocumentOutput:
        raise RuntimeError("postgresql://user:SENHA_VAZADA@db/app")

    register_index_document(server, crash, name="ext_crash")
    crashed = await server.call_tool(
        "ext_crash", {"title": "Ata", "content": "Corpo", "source_uri": "file:///ata.txt"}
    )
    assert crashed["isError"] is True
    assert "SENHA_VAZADA" not in crashed["content"][0]["text"]
    assert "erro interno" in crashed["content"][0]["text"]

    with pytest.raises(ValueError, match="collection"):
        vector_index_handler(store, embedder, collection=" ")
    with pytest.raises(ValueError, match="name"):
        register_index_document(server, external, name="")
    with pytest.raises(BrainRouterError):
        await vector_index_handler(store, embedder)(
            IndexDocumentInput(title="T", content="ok", source_uri="file:///a.txt", tenant_id=" ")
        )
