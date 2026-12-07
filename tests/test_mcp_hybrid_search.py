"""Testes unitários da tool MCP `hybrid_search` (`app.mcp.tools`)."""

import pytest

from app.clients.interfaces import MockEmbeddingClient
from app.errors.exceptions import DatabaseQueryError
from app.mcp import (
    HYBRID_SEARCH_TOOL,
    FastMCPServer,
    hybrid_search_handler,
    register_hybrid_search,
)
from app.perf import get_stats
from app.schemas import Chunk
from app.schemas.mcp import HybridSearchInput, HybridSearchOutput
from app.search import HybridSearchPipeline
from app.search.fallback import DEGRADED
from app.storage.interfaces import InMemoryVectorStore


async def _server_with_pipeline() -> tuple[FastMCPServer, InMemoryVectorStore]:
    store = InMemoryVectorStore()
    embedder = MockEmbeddingClient(dimension=16)
    texts = [
        ("c1", "A matrícula escolar abre em fevereiro."),
        ("c2", "A biblioteca empresta livros por duas semanas."),
        ("c3", "O transporte escolar sai às seis e meia."),
    ]
    vectors = await embedder.embed_documents([txt for _, txt in texts])
    await store.add_chunks(
        "default",
        [
            Chunk(id=cid, document_id="doc-1", content=txt, embedding=vec)
            for (cid, txt), vec in zip(texts, vectors, strict=True)
        ],
    )
    pipeline = HybridSearchPipeline(vector_store=store, text_search=store, embedder=embedder)
    server = FastMCPServer(name="brain-router", version="0.1.0")
    register_hybrid_search(server, pipeline)
    return server, store


async def test_registers_tool_schema_and_executes_hybrid_search_via_jsonrpc() -> None:
    server, _ = await _server_with_pipeline()

    listed = await server.handle_jsonrpc({"jsonrpc": "2.0", "id": "1", "method": "tools/list"})
    tools = listed["result"]["tools"]
    assert len(tools) == 1 and tools[0]["name"] == HYBRID_SEARCH_TOOL
    props = tools[0]["inputSchema"]["properties"]
    assert {"query", "top_k", "alpha", "tenant_id", "filter_metadata"} <= set(props)

    calls_before = get_stats("mcp.hybrid_search").calls
    resp = await server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "2",
            "method": "tools/call",
            "params": {
                "name": "hybrid_search",
                "arguments": {"query": "ma\u200btrícula e\u0301", "top_k": 2, "alpha": 0.5},
            },
        }
    )
    res = resp["result"]
    assert res["isError"] is False
    sc = res["structuredContent"]
    assert sc["query"] == "matrícula é"
    assert [r["chunk"]["id"] for r in sc["results"]] == ["c1", "c2"] or sc["results"][0]["chunk"][
        "id"
    ] == "c1"
    assert len(sc["results"]) == 2 and sc["total_found"] >= 2
    assert get_stats("mcp.hybrid_search").calls == calls_before + 1


async def test_validation_invisible_query_and_degraded_context_isolation() -> None:
    server, _ = await _server_with_pipeline()

    invalid = await server.call_tool("hybrid_search", {"query": "", "top_k": 5})
    assert invalid["isError"] is True and "Argumentos inválidos" in invalid["content"][0]["text"]

    invisible = await server.call_tool("hybrid_search", {"query": "\u200b \x00 \u202e"})
    assert invisible["isError"] is False
    assert invisible["structuredContent"]["results"] == []
    assert invisible["structuredContent"]["total_found"] == 0

    mark = DEGRADED.set("stale")
    try:

        async def leak(body: HybridSearchInput) -> HybridSearchOutput:
            assert DEGRADED.get() is None
            DEGRADED.set("lexical")
            return HybridSearchOutput(
                query=body.query, results=[], total_found=0, execution_time_ms=1
            )

        out = await hybrid_search_handler(leak, measure=False)(HybridSearchInput(query="teste"))
        assert out.query == "teste" and DEGRADED.get() == "stale"
    finally:
        DEGRADED.reset(mark)


async def test_masks_unexpected_errors_while_preserving_domain_errors() -> None:
    server = FastMCPServer()

    async def db_fail(body: HybridSearchInput) -> HybridSearchOutput:
        raise DatabaseQueryError("search_vector: SQLSTATE 57P01")

    async def secret_crash(body: HybridSearchInput) -> HybridSearchOutput:
        raise RuntimeError("postgresql://brain:SENHA_SECRETA@db/app")

    register_hybrid_search(server, db_fail, name="fail_domain", measure=False)
    register_hybrid_search(server, secret_crash, name="fail_raw", measure=False)

    dom_res = await server.call_tool("fail_domain", {"query": "oi"})
    assert dom_res["isError"] is True and "SQLSTATE 57P01" in dom_res["content"][0]["text"]

    raw_res = await server.call_tool("fail_raw", {"query": "oi"})
    assert raw_res["isError"] is True
    assert "SENHA_SECRETA" not in raw_res["content"][0]["text"]
    assert "erro interno" in raw_res["content"][0]["text"]

    with pytest.raises(ValueError, match="name"):
        register_hybrid_search(server, db_fail, name=" ")
