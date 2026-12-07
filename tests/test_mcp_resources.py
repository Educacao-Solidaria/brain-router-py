"""Testes unitários de MCP Resources (`app.mcp.resources` e `FastMCPServer`)."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import asyncpg
import httpx
import pytest

from app import mcp
from app.bench.memleak import MAX_BYTES_PER_CALL, profile
from app.errors.exceptions import DatabaseQueryError, TenantIsolationError
from app.log import configure_logging, shutdown_logging
from app.schemas import Chunk
from app.storage.interfaces import InMemoryVectorStore
from app.storage.pgvector import PgVectorStore
from app.storage.tenancy import TenantScopedVectorStore, tenant_scope
from app.tracing import TracedVectorStore


class _FakeDb:
    def __init__(self, cols: Any = None, idxs: Any = None, vc: int = 0, fail: bool = False) -> None:
        self.cols, self.idxs, self.vc, self.fail = cols or [], idxs or [], vc, fail
        self.queries: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        sql = str(stmt)
        self.queries.append((sql, params or {}))
        return SimpleNamespace(all=lambda: self.cols if "documents AS d" in sql else self.idxs)

    async def scalar(self, stmt: Any, params: dict[str, Any] | None = None) -> int:
        self.queries.append((str(stmt), params or {}))
        return self.vc

    async def read(self, fn: Any) -> Any:
        if self.fail:
            raise asyncpg.PostgresError("db down")

        async def conn() -> Any:
            return self

        return await fn(SimpleNamespace(connection=conn))


def _ch(cid: str, doc: str, emb: list[float] | None, tid: str) -> Chunk:
    return Chunk(id=cid, document_id=doc, content="x", embedding=emb, metadata={"tenant_id": tid})


async def _rj(srv: mcp.FastMCPServer, uri: str) -> dict[str, Any]:
    return dict(json.loads((await srv.read_resource(uri))["contents"][0]["text"]))


async def _rpc(http: httpx.AsyncClient, m: str, p: dict[str, Any] | None = None) -> Any:
    body = {"jsonrpc": "2.0", "id": 1, "method": m, **({"params": p} if p is not None else {})}
    return (await http.post("/mcp", json=body)).json()


async def test_server_resource_registry_jsonrpc_and_sse() -> None:
    srv = mcp.FastMCPServer(name="rag-res", version="1.0")
    srv.register_resource("rag://sync", "sync", "Sync", lambda _u: '{"ok": true}')
    for u, n in (("", "n"), ("rag://a b", "n"), ("rag://x", " "), ("rag://sync", "d")):
        with pytest.raises(ValueError):
            srv.register_resource(u, n, "", lambda _u: "x")
    with pytest.raises(ValueError):
        srv.register_resource("rag://x", "n", "", lambda _u: "x", mime_type=" ")

    async def _boom(_u: str) -> str:
        raise RuntimeError("segredo interno")

    srv.register_resource("rag://boom", "boom", "Erro", _boom)
    init = await srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert "resources" in init["result"]["capabilities"] and len(srv.list_resources()) == 2

    t = httpx.ASGITransport(app=mcp.create_mcp_sse_app(srv))
    async with httpx.AsyncClient(transport=t, base_url="http://mcp") as http:
        res_l = (await _rpc(http, "resources/list"))["result"]["resources"]
        assert [r["uri"] for r in res_l] == ["rag://sync", "rag://boom"]
        ok = await _rpc(http, "resources/read", {"uri": "rag://sync"})
        assert json.loads(ok["result"]["contents"][0]["text"]) == {"ok": True}
        for p, c in (({}, -32602), ({"uri": "rag://no"}, -32002), ({"uri": "rag://boom"}, -32603)):
            err = (await _rpc(http, "resources/read", p))["error"]
            assert err["code"] == c and "segredo" not in err["message"]


async def test_memory_resources_volumes_and_tenant_isolation() -> None:
    store, reg, Srv = InMemoryVectorStore(), mcp.register_rag_resources, mcp.FastMCPServer
    store._collections["empty"] = []
    c1, c2 = _ch("c1", "d1", [1.0, 0.0], "t1"), _ch("c2", "d1", None, "t1")
    await store.add_chunks("docs", [c1, c2, _ch("c3", "d2", [0.0, 1.0, 0.0], "t2")])
    srv, u_c, u_i = Srv(), mcp.RESOURCE_COLLECTIONS_URI, mcp.RESOURCE_INDICES_URI
    reg(srv, TracedVectorStore(store))

    cols = await _rj(srv, u_c)
    assert (cols["total_collections"], cols["total_documents"], cols["total_chunks"]) == (2, 2, 3)
    assert (await _rj(srv, u_i))["total_vectors"] == 2
    with tenant_scope("t1"):
        t1_c = await _rj(srv, u_c)
        c0 = t1_c["collections"][0]
        assert len(t1_c["collections"]) == 1
        assert (c0["embedded_chunks"], c0["pending_chunks"], c0["dimension"]) == (1, 1, 2)
        assert (await _rj(srv, u_i))["total_vectors"] == 1

    cat_u = reg(Srv(), TenantScopedVectorStore(store, require_tenant=True))
    with tenant_scope("t1"):
        assert len((await cat_u.list_collections())["collections"]) == 1

    scoped, srv_s = TenantScopedVectorStore(store, tenant_id="t1"), Srv()
    reg(srv_s, scoped)
    with tenant_scope("t2"):
        req = {"jsonrpc": "2.0", "id": 9, "method": "resources/read", "params": {"uri": u_c}}
        assert (await srv_s.handle_jsonrpc(req))["error"]["code"] == -32602

    b1 = reg(Srv(), TenantScopedVectorStore(scoped, tenant_id="t2"))
    b2 = reg(Srv(), store, require_tenant=True)
    for bad_cat, op in ((b1, "list_collections"), (b2, "list_indices")):
        with pytest.raises(TenantIsolationError):
            await getattr(bad_cat, op)()
    with pytest.raises(TypeError, match="store não suportado"):
        await reg(Srv(), object()).list_collections()  # type: ignore[arg-type]

    configure_logging("WARNING", json=False)
    try:

        async def call(_c: int, n: int) -> None:
            await srv.read_resource(u_c if n % 2 else u_i)
            await asyncio.sleep(0)

        p = await profile(call, clients=4, seconds=0.8, warmup=0.2, interval=0.05)
        assert p.bytes_per_call() <= MAX_BYTES_PER_CALL
    finally:
        shutdown_logging()


async def test_pgvector_resources_and_error_wrapping() -> None:
    ns, reg, Srv = SimpleNamespace, mcp.register_rag_resources, mcp.FastMCPServer
    u_c, u_i = mcp.RESOURCE_COLLECTIONS_URI, mcp.RESOURCE_INDICES_URI
    ix_m = (("h", "hnsw"), ("g", "gin"), ("b", "btree"))
    ix = [ns(name=n, tbl="c", method=m, valid=True) for n, m in ix_m]
    db = _FakeDb([ns(collection_id="edital", tenant_id="t1", docs=4, chunks=10, emb=8)], ix, 8)
    srv = Srv()
    reg(srv, PgVectorStore(db, dimension=1536, recall="high"))  # type: ignore[arg-type]
    assert (await _rj(srv, u_i))["total_indices"] == 3
    with tenant_scope("t1"):
        cols, idxs = await _rj(srv, u_c), await _rj(srv, u_i)
    assert cols["collections"][0]["pending_chunks"] == 2 and idxs["indices"][0]["recall"] == "high"
    assert [i["kind"] for i in idxs["indices"]] == ["vector", "fulltext", "index"]
    assert all(p == {"t": "t1"} for q, p in db.queries if ":t" in q)

    cat_err = reg(Srv(), PgVectorStore(_FakeDb(fail=True)))  # type: ignore[arg-type]
    for op in (cat_err.list_collections, cat_err.list_indices):
        with pytest.raises(DatabaseQueryError):
            await op()
