"""Testes unitários da tool MCP `generate_rag_answer` e `GatewayClient.stream_chat`."""

import json

import httpx
import pytest
from pydantic import SecretStr

from app.clients.gateway import GatewayClient, GatewayError
from app.clients.interfaces import MockEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.evals.interfaces import EvalInput
from app.evals.metrics import FaithfulnessEvaluator
from app.mcp import (
    GENERATE_RAG_ANSWER_TOOL,
    FastMCPServer,
    register_generate_rag_answer,
)
from app.perf import get_stats
from app.schemas import Chunk
from app.schemas.mcp import HybridSearchInput, HybridSearchOutput
from app.search import ContextCompressor, HybridSearchPipeline, SemanticRouter
from app.storage.interfaces import InMemoryVectorStore
from app.testing.openrouter_stream import StreamMock, StreamScript


async def test_gateway_stream_chat_reads_sse_keepalives_unicode_and_errors() -> None:
    script = StreamScript(tokens=["A matrícula ", "abre em\u2028março ", "[1]."], keepalives=2)
    mock = StreamMock(script)
    async with GatewayClient(
        "http://gateway:8080", api_key=SecretStr("gw-k"), transport=mock.transport
    ) as gw:
        parts = [
            tok
            async for tok in gw.stream_chat(
                [{"role": "user", "content": "Quando?"}], model="openai/gpt-4o-mini"
            )
        ]
        assert parts == ["A matrícula ", "abre em\u2028março ", "[1]."]
        req_body = json.loads(mock.requests[0].content)
        assert req_body["stream"] is True and req_body["model"] == "openai/gpt-4o-mini"

        with pytest.raises(ValueError, match="messages"):
            async for _ in gw.stream_chat([], model="m"):
                pass

    fail_mid = StreamMock(StreamScript(tokens=["Oi ", "tudo"], fail_after=1))
    async with GatewayClient("http://gateway:8080", transport=fail_mid.transport) as gw_mid:
        with pytest.raises(GatewayError, match="Provider disconnected"):
            async for _ in gw_mid.stream_chat([{"role": "user", "content": "x"}], model="m"):
                pass

    http_err = StreamMock(StreamScript(tokens=["x"], status=503, error_message="gateway down"))
    async with GatewayClient("http://gateway:8080", transport=http_err.transport) as gw_http:
        with pytest.raises(GatewayError, match="HTTP 503"):
            async for _ in gw_http.stream_chat([{"role": "user", "content": "x"}], model="m"):
                pass


async def test_generate_rag_answer_e2e_streaming_routing_and_faithfulness() -> None:
    store, embedder = InMemoryVectorStore(), MockEmbeddingClient(dimension=8)
    txt = "Vale destacar que a matrícula presencial ocorre em março na secretaria [1]. Veja abaixo."
    vec = (await embedder.embed_documents([txt]))[0]
    await store.add_chunks(
        "default",
        [
            Chunk(
                id="d1:0",
                document_id="d1",
                content=txt,
                embedding=vec,
                metadata={"source_uri": "file:///matricula.md", "title": "Guia"},
            )
        ],
    )
    pipe = HybridSearchPipeline(vector_store=store, text_search=store, embedder=embedder)
    sse = StreamMock(StreamScript(tokens=["A matrícula ", "presencial ocorre em março [1]."]))
    seen_tokens: list[str] = []

    async with GatewayClient("http://gateway:8080", transport=sse.transport) as gw:
        server = FastMCPServer()
        register_generate_rag_answer(
            server,
            search=pipe,
            llm=gw,
            router=SemanticRouter(),
            compressor=ContextCompressor(),
            on_token=seen_tokens.append,
        )
        listed = await server.handle_jsonrpc({"jsonrpc": "2.0", "id": "1", "method": "tools/list"})
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        assert GENERATE_RAG_ANSWER_TOOL in tools

        before = get_stats("mcp.generate_rag_answer").calls
        resp = await server.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": "2",
                "method": "tools/call",
                "params": {
                    "name": "generate_rag_answer",
                    "arguments": {"query": "Quando ocorre a ma\u200btrícula?"},
                },
            }
        )
        sc = resp["result"]["structuredContent"]
        assert resp["result"]["isError"] is False
        assert sc["used_rag"] is True and sc["route"] == "rag" and sc["tokens_streamed"] == 2
        assert seen_tokens == ["A matrícula ", "presencial ocorre em março [1]."]
        assert sc["answer"] == "A matrícula presencial ocorre em março [1]."
        assert sc["citations"][0]["source_uri"] == "file:///matricula.md"
        assert get_stats("mcp.generate_rag_answer").calls == before + 1

        # Pergunta de saudação pula RAG pelo roteador semântico e envia direto ao LLM
        chat = await server.call_tool("generate_rag_answer", {"query": "Oi, tudo bem?"})
        assert chat["structuredContent"]["used_rag"] is False
        assert chat["structuredContent"]["route"] == "direct_llm"
        assert chat["structuredContent"]["citations"] == []

        # Verifica fidelidade acima do gate >= 0.85
        ev = await FaithfulnessEvaluator().evaluate(
            EvalInput(query=sc["query"], answer=sc["answer"], contexts=[txt])
        )
        assert ev.score >= 0.85 and ev.passed is True


async def test_generate_rag_answer_non_streaming_and_error_masking() -> None:
    def _chat(req: httpx.Request) -> httpx.Response:
        msg = {"role": "assistant", "content": "Resposta direta."}
        return httpx.Response(
            200,
            json={"model": "m", "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]},
        )

    async def empty_search(body: HybridSearchInput) -> HybridSearchOutput:
        return HybridSearchOutput(
            query=body.query, results=[], total_found=0, execution_time_ms=1.0
        )

    async def secret_crash(body: HybridSearchInput) -> HybridSearchOutput:
        raise RuntimeError("postgresql://brain:SENHA_SECRETA@db/app")

    async with GatewayClient("http://gateway:8080", transport=httpx.MockTransport(_chat)) as gw:
        server = FastMCPServer()
        register_generate_rag_answer(server, search=empty_search, llm=gw)
        ok = await server.call_tool(
            "generate_rag_answer", {"query": "Quando abre a matrícula?", "stream": False}
        )
        assert ok["isError"] is False and ok["structuredContent"]["answer"] == "Resposta direta."

        inv = await server.call_tool("generate_rag_answer", {"query": "\u200b \x00"})
        assert inv["isError"] is True and "limpeza" in inv["content"][0]["text"]

        register_generate_rag_answer(server, search=secret_crash, llm=gw, name="gen_crash")
        crashed = await server.call_tool("gen_crash", {"query": "Quando abre a matrícula?"})
        assert crashed["isError"] is True and "SENHA_SECRETA" not in crashed["content"][0]["text"]

        with pytest.raises(ValueError, match="name"):
            register_generate_rag_answer(server, search=empty_search, llm=gw, name=" ")
        with pytest.raises(BrainRouterError):
            raise BrainRouterError("ok")
