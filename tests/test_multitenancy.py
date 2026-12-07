"""Testes unitários de isolamento multitenant rígido em storage, busca e MCP."""

import pytest

from app.clients.gateway import GatewayClient
from app.clients.interfaces import MockEmbeddingClient
from app.errors.exceptions import BrainRouterError, TenantIsolationError
from app.mcp import (
    FastMCPServer,
    register_delete_document,
    register_generate_rag_answer,
    register_hybrid_search,
    register_index_document,
    vector_delete_handler,
    vector_index_handler,
)
from app.schemas import Chunk
from app.schemas.mcp import HybridSearchInput
from app.search import HybridSearchPipeline, WindowConfig, WindowContextExpander
from app.storage import (
    InMemoryVectorStore,
    SearchFilters,
    TenantScopedTextSearch,
    TenantScopedVectorStore,
    current_tenant,
    enforce_filters,
    resolve_tenant,
    tenant_scope,
    validate_tenant_id,
)
from app.testing.openrouter_stream import StreamMock, StreamScript


def test_tenant_validation_scope_and_anti_spoofing() -> None:
    assert validate_tenant_id(" escola-a ") == "escola-a"
    for bad in ("", "   ", "t\x00a", "t\u200ba", "a" * 129):
        with pytest.raises(BrainRouterError) as exc:
            validate_tenant_id(bad)
        assert exc.value.http_status == 422

    assert current_tenant() is None
    with pytest.raises(TenantIsolationError) as exc_req:
        resolve_tenant(None, require=True)
    assert exc_req.value.http_status == 403

    with tenant_scope("escola-a") as active:
        assert active == "escola-a" and current_tenant() == "escola-a"
        assert resolve_tenant(None, require=True) == "escola-a"
        assert resolve_tenant("escola-a") == "escola-a"
        flt = enforce_filters(SearchFilters(category="editais"))
        assert flt is not None and flt.tenant_id == "escola-a"
        assert enforce_filters(None, tenant_id="escola-a") == SearchFilters(tenant_id="escola-a")
        with pytest.raises(TenantIsolationError):
            resolve_tenant("escola-b")
        with pytest.raises(TenantIsolationError):
            enforce_filters(SearchFilters(tenant_id="escola-b"))
        with pytest.raises(TenantIsolationError):
            enforce_filters(SearchFilters(tenant_id="escola-b"), tenant_id="escola-a")
    assert current_tenant() is None


async def test_scoped_stores_prevent_crowding_leaks_and_mixed_batches() -> None:
    raw = InMemoryVectorStore()
    sv, st = TenantScopedVectorStore(raw), TenantScopedTextSearch(raw)
    emb = MockEmbeddingClient(dimension=4)
    vb = (await emb.embed_documents(["matrícula escola b"]))[0]
    va = (await emb.embed_documents(["matrícula escola a"]))[0]

    with tenant_scope("escola-b"):
        await sv.add_chunks(
            "docs",
            [
                Chunk(id=f"b:{i}", document_id="db", content="matrícula escola b", embedding=vb)
                for i in range(15)
            ],
        )
    with tenant_scope("escola-a"):
        assert await sv.add_chunks("docs", []) == 0
        await sv.add_chunks(
            "docs", [Chunk(id="a:0", document_id="da", content="matrícula escola a", embedding=va)]
        )
        with pytest.raises(TenantIsolationError):
            await sv.add_chunks(
                "docs",
                [
                    Chunk(
                        id="x:0", document_id="dx", content="x", metadata={"tenant_id": "escola-b"}
                    )
                ],
            )

    pipe = HybridSearchPipeline(
        vector_store=sv, text_search=st, embedder=emb, collection="docs", require_tenant=True
    )
    with pytest.raises(TenantIsolationError):
        await pipe(HybridSearchInput(query="matrícula", top_k=2))

    with tenant_scope("escola-a"):
        out = await pipe(HybridSearchInput(query="matrícula", top_k=2))
        assert [r.chunk.id for r in out.results] == ["a:0"]
        assert await sv.fetch_document_chunks("docs", ["da", "db"]) == [out.results[0].chunk]


async def test_window_isolation_and_mcp_tools_enforce_tenant_context() -> None:
    raw = InMemoryVectorStore()
    sv = TenantScopedVectorStore(raw)
    emb = MockEmbeddingClient(dimension=8)
    vec = (await emb.embed_documents(["Matrícula escola A."]))[0]
    await raw.add_chunks(
        "default",
        [
            Chunk(id="d:0", document_id="d", content="Segredo sem tenant.", embedding=[0.1] * 8),
            Chunk(
                id="d:1",
                document_id="d",
                content="Matrícula escola A.",
                embedding=vec,
                metadata={"tenant_id": "escola-a"},
            ),
            Chunk(
                id="d:2",
                document_id="d",
                content="Segredo escola B.",
                metadata={"tenant_id": "escola-b"},
            ),
        ],
    )
    pipe = HybridSearchPipeline(
        vector_store=sv,
        text_search=TenantScopedTextSearch(raw),
        embedder=emb,
        window_expander=WindowContextExpander(sv, WindowConfig(before=1, after=1)),
        require_tenant=True,
    )
    with tenant_scope("escola-a"):
        res = await pipe(HybridSearchInput(query="Matrícula", top_k=2))
        assert res.results[0].chunk.metadata["window"]["chunk_ids"] == ["d:1"]
        assert "Segredo" not in res.results[0].chunk.content

    sse = StreamMock(StreamScript(tokens=["Resposta isolada."]))
    async with GatewayClient("http://gateway:8080", transport=sse.transport) as gw:
        server = FastMCPServer()
        register_index_document(server, vector_index_handler(sv, emb))
        register_hybrid_search(server, pipe)
        register_delete_document(server, vector_delete_handler(sv))
        register_generate_rag_answer(server, search=pipe, llm=gw)

        with tenant_scope("escola-a"):
            ok = await server.call_tool(
                "index_document",
                {"title": "N", "content": "Regra escola A.", "source_uri": "file:///a.md"},
            )
            assert ok["isError"] is False
            for tool, args in (
                ("hybrid_search", {"query": "Matrícula", "tenant_id": "escola-b"}),
                (
                    "index_document",
                    {"title": "X", "content": "Y", "source_uri": "u", "tenant_id": "escola-b"},
                ),
                ("delete_document", {"source_uri": "file:///a.md", "tenant_id": "escola-b"}),
                ("generate_rag_answer", {"query": "Matrícula?", "tenant_id": "escola-b"}),
            ):
                blocked = await server.call_tool(tool, args)
                assert (
                    blocked["isError"] is True
                    and "recusado" in blocked["content"][0]["text"].lower()
                )
            deleted = await server.call_tool("delete_document", {"source_uri": "file:///a.md"})
            assert (
                deleted["isError"] is False
                and deleted["structuredContent"]["documents_deleted"] == 1
            )
            with pytest.raises(TenantIsolationError):
                await TenantScopedVectorStore(raw, tenant_id="escola-b").search_vector(
                    "default", [0.1] * 8
                )
            with pytest.raises(TenantIsolationError):
                await TenantScopedTextSearch(raw, tenant_id="escola-b").search_text(
                    "default", "Segredo"
                )
            assert (
                await sv.count_chunks("default") >= 1
                and await sv.delete_collection("none") is False
            )
