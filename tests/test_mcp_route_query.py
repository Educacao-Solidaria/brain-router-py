"""Testes unitários da tool MCP `route_query` (`app.mcp.tools`)."""

import pytest

from app.clients.interfaces import BaseEmbeddingClient, MockEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.mcp import (
    ROUTE_QUERY_TOOL,
    FastMCPServer,
    register_hybrid_search,
    register_route_query,
)
from app.perf import get_stats
from app.schemas import Chunk
from app.schemas.mcp import RouteQueryInput, RouteQueryOutput
from app.search import HybridSearchPipeline, RouterConfig, SemanticRouter
from app.storage.interfaces import InMemoryVectorStore


class _TopicEmbedder(BaseEmbeddingClient):
    dimension = 2

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [1.0, 0.0] if "trancamento" in low or "matrícula" in low else [0.0, 1.0]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


async def test_registers_route_query_schema_and_routes_via_jsonrpc() -> None:
    server = FastMCPServer(name="brain-router", version="0.1.0")
    register_route_query(server)

    listed = await server.handle_jsonrpc({"jsonrpc": "2.0", "id": "1", "method": "tools/list"})
    tools = {t["name"]: t for t in listed["result"]["tools"]}
    assert ROUTE_QUERY_TOOL in tools
    assert {"query", "rag_threshold", "domain_keywords"} <= set(
        tools[ROUTE_QUERY_TOOL]["inputSchema"]["properties"]
    )

    calls_before = get_stats("mcp.route_query").calls
    rag_resp = await server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "2",
            "method": "tools/call",
            "params": {
                "name": "route_query",
                "arguments": {"query": "Quando abre a ma\u200btrícula e quais documentos levar?"},
            },
        }
    )
    sc = rag_resp["result"]["structuredContent"]
    assert rag_resp["result"]["isError"] is False
    assert sc["route"] == "rag" and sc["needs_rag"] is True and sc["suggested_top_k"] == 5
    assert sc["query"] == "Quando abre a matrícula e quais documentos levar?"
    assert get_stats("mcp.route_query").calls == calls_before + 1

    direct = await server.call_tool("route_query", {"query": "Oi, tudo bem?"})
    assert direct["isError"] is False
    assert direct["structuredContent"]["route"] == "direct_llm"
    assert direct["structuredContent"]["needs_rag"] is False
    assert direct["structuredContent"]["suggested_top_k"] is None


async def test_route_query_overrides_embeddings_and_conditional_hybrid_flow() -> None:
    store = InMemoryVectorStore()
    embedder = MockEmbeddingClient(dimension=8)
    vec = (await embedder.embed_documents(["A matrícula escolar abre em março."]))[0]
    await store.add_chunks(
        "default",
        [
            Chunk(
                id="d1:0",
                document_id="d1",
                content="A matrícula escolar abre em março.",
                embedding=vec,
            )
        ],
    )
    pipeline = HybridSearchPipeline(vector_store=store, text_search=store, embedder=embedder)
    router = SemanticRouter(
        RouterConfig(rag_threshold=0.5, semantic_weight=0.75, default_to_rag_on_ambiguous=False),
        embedder=_TopicEmbedder(),
    )
    server = FastMCPServer()
    register_route_query(server, router)
    register_hybrid_search(server, pipeline)

    # Override de domain_keywords + rag_threshold via JSON-RPC sem alterar o router base
    custom = await server.call_tool(
        "route_query",
        {"query": "Cardápio da merenda", "domain_keywords": ["merenda"], "rag_threshold": 0.4},
    )
    assert custom["structuredContent"]["route"] == "rag"

    # Roteamento semântico com protótipo em cache decide RAG -> chama hybrid_search
    dec = await server.call_tool("route_query", {"query": "Procedimento para trancamento?"})
    assert dec["structuredContent"]["needs_rag"] is True
    search = await server.call_tool(
        "hybrid_search",
        {"query": "Quando abre a matrícula?", "top_k": dec["structuredContent"]["suggested_top_k"]},
    )
    assert (
        search["isError"] is False
        and search["structuredContent"]["results"][0]["chunk"]["id"] == "d1:0"
    )

    # Consulta invisível retorna clarification / direct_llm sem erro
    inv = await server.call_tool("route_query", {"query": "\u200b \x00"})
    assert inv["isError"] is False and inv["structuredContent"]["intent"] == "clarification"


async def test_route_query_validation_and_error_masking() -> None:
    server = FastMCPServer()

    async def domain_fail(body: RouteQueryInput) -> RouteQueryOutput:
        raise BrainRouterError("falha controlada", code="router_error", http_status=400)

    async def crash(body: RouteQueryInput) -> RouteQueryOutput:
        raise RuntimeError("postgresql://brain:SENHA_SECRETA@db/app")

    register_route_query(server)
    register_route_query(server, domain_fail, name="route_domain")
    register_route_query(server, crash, name="route_crash")

    bad = await server.call_tool("route_query", {"query": ""})
    assert bad["isError"] is True and "Argumentos inválidos" in bad["content"][0]["text"]

    dom = await server.call_tool("route_domain", {"query": "oi"})
    assert dom["isError"] is True and "falha controlada" in dom["content"][0]["text"]

    raw = await server.call_tool("route_crash", {"query": "oi"})
    assert raw["isError"] is True
    assert "SENHA_SECRETA" not in raw["content"][0]["text"]
    assert "erro interno" in raw["content"][0]["text"]

    with pytest.raises(ValueError, match="name"):
        register_route_query(server, name=" ")
