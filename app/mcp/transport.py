"""Transportes `stdio` (NDJSON) e `sse` (HTTP+SSE) para o `FastMCPServer`."""

import asyncio
import json
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, TextIO

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.errors import EXCEPTION_HANDLERS, BodyLimitMiddleware
from app.api.middleware import RequestIdMiddleware
from app.log import get_logger
from app.mcp.server import FastMCPServer

DEFAULT_MAX_LINE_BYTES = 1024 * 1024
DEFAULT_MAX_SESSIONS = 256
DEFAULT_QUEUE_SIZE = 128

log = get_logger(__name__)


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _valid_id(val: Any) -> bool:
    return val is None or (isinstance(val, str | int) and type(val) is not bool)


async def dispatch_jsonrpc_message(
    server: FastMCPServer, raw: str | bytes
) -> dict[str, Any] | None:
    """Interpreta uma mensagem JSON-RPC 2.0 e a despacha ao `FastMCPServer`.

    Retorna `None` para notificações válidas (sem `"id"`), conforme especificação JSON-RPC 2.0.
    """
    try:
        text_raw = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        payload = json.loads(text_raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _rpc_error(None, -32700, "Parse error: JSON inválido")

    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return _rpc_error(None, -32600, "Invalid Request: esperado objeto JSON-RPC 2.0")

    method = payload.get("method")
    if not isinstance(method, str) or not method.strip():
        req_id = payload.get("id") if _valid_id(payload.get("id")) else None
        return _rpc_error(req_id, -32600, "Invalid Request: campo 'method' obrigatório")

    if "id" not in payload:
        return None

    req_id = payload["id"]
    if not _valid_id(req_id):
        return _rpc_error(None, -32600, "Invalid Request: 'id' inválido")

    return await server.handle_jsonrpc(payload)


async def serve_stdio(
    server: FastMCPServer,
    *,
    reader: TextIO | None = None,
    writer: TextIO | None = None,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> None:
    """Executa o loop JSON-RPC 2.0 linha a linha (`NDJSON`) em `stdin`/`stdout`."""
    if type(max_line_bytes) is not int or max_line_bytes < 64:
        raise ValueError(f"max_line_bytes deve ser >= 64, veio {max_line_bytes!r}")
    inp = sys.stdin if reader is None else reader
    out = sys.stdout if writer is None else writer

    while True:
        line = await asyncio.to_thread(inp.readline)
        if line == "":
            break
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped.encode("utf-8", "replace")) > max_line_bytes:
            resp: dict[str, Any] | None = _rpc_error(
                None, -32600, f"Invalid Request: linha excede {max_line_bytes} bytes"
            )
        else:
            resp = await dispatch_jsonrpc_message(server, stripped)
        if resp is not None:
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()


def create_mcp_sse_app(
    server: FastMCPServer,
    *,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    max_queue_size: int = DEFAULT_QUEUE_SIZE,
    max_body_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> FastAPI:
    """Cria app FastAPI expondo o `FastMCPServer` via transporte HTTP+SSE e HTTP JSON-RPC."""
    if type(max_sessions) is not int or max_sessions < 1:
        raise ValueError(f"max_sessions deve ser >= 1, veio {max_sessions!r}")
    if type(max_queue_size) is not int or max_queue_size < 1:
        raise ValueError(f"max_queue_size deve ser >= 1, veio {max_queue_size!r}")
    if type(max_body_bytes) is not int or max_body_bytes < 64:
        raise ValueError(f"max_body_bytes deve ser >= 64, veio {max_body_bytes!r}")

    sessions: dict[str, asyncio.Queue[dict[str, Any] | None]] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            for q in list(sessions.values()):
                if q.full():
                    q.get_nowait()
                q.put_nowait(None)
            sessions.clear()

    app = FastAPI(
        title=f"{server.name}-mcp",
        version=server.version,
        exception_handlers=EXCEPTION_HANDLERS,
        lifespan=lifespan,
    )
    app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes)
    app.add_middleware(RequestIdMiddleware)

    def _check_session_slot() -> None:
        if len(sessions) >= max_sessions:
            raise HTTPException(status_code=503, detail="limite de sessões SSE atingido")

    @app.get(
        "/sse",
        response_class=EventSourceResponse,
        dependencies=[Depends(_check_session_slot)],
    )
    async def sse_endpoint() -> AsyncIterator[ServerSentEvent]:
        sid = uuid.uuid4().hex
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=max_queue_size)
        sessions[sid] = queue
        try:
            yield ServerSentEvent(event="endpoint", raw_data=f"/messages?session_id={sid}")
            while True:
                msg = await queue.get()
                if msg is None:
                    break
                yield ServerSentEvent(event="message", data=msg)
        finally:
            sessions.pop(sid, None)

    @app.post("/messages", status_code=202)
    async def messages_endpoint(
        request: Request,
        session_id: str | None = Query(default=None),
    ) -> JSONResponse:
        if not session_id:
            return JSONResponse({"error": "session_id obrigatório"}, status_code=400)
        queue = sessions.get(session_id)
        if queue is None:
            return JSONResponse({"error": "sessão SSE não encontrada"}, status_code=404)
        resp = await dispatch_jsonrpc_message(server, await request.body())
        if resp is not None:
            try:
                queue.put_nowait(resp)
            except asyncio.QueueFull:
                return JSONResponse({"error": "fila da sessão SSE cheia"}, status_code=503)
        return JSONResponse({"status": "accepted"}, status_code=202)

    @app.post("/mcp")
    async def rpc_endpoint(request: Request) -> Response:
        resp = await dispatch_jsonrpc_message(server, await request.body())
        if resp is None:
            return Response(status_code=204)
        return JSONResponse(resp, status_code=200)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "transport": "sse", "sessions": len(sessions)}

    return app


def serve_sse(server: FastMCPServer, *, host: str = "127.0.0.1", port: int = 8001) -> None:
    """Inicia servidor HTTP+SSE via `uvicorn` para o `FastMCPServer`."""
    import uvicorn

    uvicorn.run(create_mcp_sse_app(server), host=host, port=port, log_config=None)
