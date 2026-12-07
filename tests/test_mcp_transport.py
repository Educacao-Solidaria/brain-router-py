"""Testes unitários dos transportes `stdio` e `sse` do `FastMCPServer` (`app.mcp.transport`)."""

import asyncio
import io
import json
from typing import Any

import httpx
import pytest
from starlette.types import Message
from support import events

from app.__main__ import build_parser
from app.clients.interfaces import MockEmbeddingClient
from app.mcp import (
    FastMCPServer,
    create_mcp_sse_app,
    dispatch_jsonrpc_message,
    register_hybrid_search,
    serve_stdio,
)
from app.schemas import Chunk
from app.search import HybridSearchPipeline
from app.storage.interfaces import InMemoryVectorStore


async def _mcp_server() -> FastMCPServer:
    store = InMemoryVectorStore()
    embedder = MockEmbeddingClient(dimension=8)
    vec = (await embedder.embed_documents(["A matrícula abre em fevereiro."]))[0]
    await store.add_chunks(
        "default",
        [Chunk(id="c1", document_id="d1", content="A matrícula abre em fevereiro.", embedding=vec)],
    )
    server = FastMCPServer(name="brain-router", version="0.1.0")
    pipe = HybridSearchPipeline(vector_store=store, text_search=store, embedder=embedder)
    register_hybrid_search(server, pipe)
    return server


async def test_dispatch_jsonrpc_message_handles_valid_notifications_and_errors() -> None:
    server = await _mcp_server()

    assert await dispatch_jsonrpc_message(server, "{bad json") == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32700, "message": "Parse error: JSON inválido"},
    }
    assert await dispatch_jsonrpc_message(server, b"\xff") == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32700, "message": "Parse error: JSON inválido"},
    }
    for bad in (
        '{"jsonrpc": "1.0", "id": 1, "method": "ping"}',
        '{"jsonrpc": "2.0", "id": 1, "method": ""}',
        '{"jsonrpc": "2.0", "id": true, "method": "ping"}',
    ):
        err = await dispatch_jsonrpc_message(server, bad)
        assert err is not None and err["error"]["code"] == -32600

    # Notificações válidas não geram resposta
    notif = '{"jsonrpc": "2.0", "method": "notifications/initialized"}'
    assert await dispatch_jsonrpc_message(server, notif) is None


async def test_serve_stdio_roundtrips_ndjson_and_guards_line_limit() -> None:
    server = await _mcp_server()
    requests = [
        "",
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "s1",
                "method": "tools/call",
                "params": {"name": "hybrid_search", "arguments": {"query": "matrícula"}},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "pad": "x" * 260}),
    ]
    reader = io.StringIO("\n".join(requests) + "\n")
    writer = io.StringIO()
    await serve_stdio(server, reader=reader, writer=writer, max_line_bytes=256)

    lines = [json.loads(line) for line in writer.getvalue().splitlines()]
    assert [line["id"] for line in lines] == [1, "s1", None]
    assert lines[0]["result"]["serverInfo"]["name"] == "brain-router"
    assert lines[1]["result"]["structuredContent"]["results"][0]["chunk"]["id"] == "c1"
    assert lines[2]["error"]["code"] == -32600

    with pytest.raises(ValueError, match="max_line_bytes"):
        await serve_stdio(server, reader=reader, writer=writer, max_line_bytes=10)


async def test_sse_transport_streams_endpoint_and_messages_and_handles_http_rpc() -> None:
    server = await _mcp_server()
    app = create_mcp_sse_app(server, max_sessions=1, max_queue_size=1)
    transport = httpx.ASGITransport(app=app)

    # HTTP direto (/mcp, /healthz, erros em /messages)
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    async with httpx.AsyncClient(transport=transport, base_url="http://mcp") as http:
        assert (await http.get("/healthz")).json() == {
            "status": "ok",
            "transport": "sse",
            "sessions": 0,
        }
        assert (await http.post("/messages", json=ping)).status_code == 400
        assert (await http.post("/messages?session_id=nope", json=ping)).status_code == 404
        notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        assert (await http.post("/mcp", json=notif)).status_code == 204
        rpc = await http.post("/mcp", json={"jsonrpc": "2.0", "id": 9, "method": "tools/list"})
        assert rpc.status_code == 200
        assert rpc.json()["result"]["tools"][0]["name"] == "hybrid_search"

    # Fluxo ASGI SSE: GET /sse -> endpoint -> POST /messages -> message -> disconnect
    disconnect = asyncio.Event()
    got_endpoint = asyncio.Event()
    got_message = asyncio.Event()
    chunks: list[bytes] = []
    asked = False

    async def receive() -> Message:
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(msg: Message) -> None:
        if msg["type"] == "http.response.body" and msg.get("body"):
            chunks.append(msg["body"])
            raw = b"".join(chunks)
            if b"event: endpoint" in raw:
                got_endpoint.set()
            if b"event: message" in raw:
                got_message.set()

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/sse",
        "raw_path": b"/sse",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("mcp", 80),
    }
    sse_task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(got_endpoint.wait(), timeout=2.0)

    raw_str = b"".join(chunks).decode()
    endpoint_line = next(ln for ln in raw_str.splitlines() if ln.startswith("data: /messages?"))
    post_path = endpoint_line.removeprefix("data: ")

    async with httpx.AsyncClient(transport=transport, base_url="http://mcp") as http:
        assert (await http.get("/sse")).status_code == 503  # max_sessions=1
        msg_body = {"jsonrpc": "2.0", "id": 7, "method": "ping"}
        assert (await http.post(post_path, json=msg_body)).status_code == 202
        await asyncio.wait_for(got_message.wait(), timeout=2.0)

    disconnect.set()
    await asyncio.wait_for(sse_task, timeout=2.0)
    msg_raw = b"".join(
        p + b"\n\n" for p in b"".join(chunks).split(b"\n\n") if b"event: message" in p
    )
    parsed = events(msg_raw)
    assert any(ev == "message" and data["id"] == 7 and data["result"] == {} for ev, data in parsed)

    for bad in ({"max_sessions": 0}, {"max_queue_size": 0}, {"max_body_bytes": 10}):
        with pytest.raises(ValueError):
            create_mcp_sse_app(server, **bad)
    parsed_cli = build_parser().parse_args(["mcp", "--transport", "sse", "--port", "9000"])
    assert (parsed_cli.command, parsed_cli.transport, parsed_cli.port) == ("mcp", "sse", 9000)
