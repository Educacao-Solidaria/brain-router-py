"""Testes unitários dos schemas e stores de feedback com isolamento multitenant."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest
from pydantic import ValidationError

from app.bench.memleak import MAX_BYTES_PER_CALL, profile
from app.errors.exceptions import DatabaseQueryError, TenantIsolationError
from app.log import configure_logging, shutdown_logging
from app.schemas import UserFeedback
from app.storage import InMemoryFeedbackStore, PgFeedbackStore, tenant_scope

_T0, _NS = datetime.now(UTC), SimpleNamespace


class _FakeDb:
    def __init__(self, rows: Any = None, *, fail: bool = False, conflict: bool = False) -> None:
        self.rows, self.fail, self.conflict = rows or [], fail, conflict

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        s = str(stmt)
        if "INSERT" in s:
            return _NS(one_or_none=lambda: None if self.conflict else _NS(**(params or {})))
        return _NS(one=lambda: _NS(pos=2, neg=1)) if "FILTER" in s else _NS(all=lambda: self.rows)

    async def connection(self) -> Any:
        return self

    def session(self) -> Any:
        return self

    async def __aenter__(self) -> Any:
        if self.fail:
            raise asyncpg.PostgresError("write down")
        return self

    async def __aexit__(self, *_a: object) -> None:
        return None

    async def read(self, fn: Any) -> Any:
        if self.fail:
            raise asyncpg.PostgresError("read down")
        return await fn(self)


def _fb(fid: str, q: str, r: Any, s: int = 0, **kw: Any) -> UserFeedback:
    return UserFeedback(id=fid, query=q, rating=r, created_at=_T0 + timedelta(seconds=s), **kw)


async def test_feedback_validation_stores_isolation_and_tracemalloc() -> None:
    fb = UserFeedback(query="  matrícula \x00  ", answer="ok\x00", rating=1, comment="  bom  ")
    assert (fb.query, fb.answer, fb.comment, fb.rating) == ("matrícula", "ok", "bom", 1)
    assert UserFeedback(query="q", rating=-1, comment="   ").comment is None
    for k, v in (("query", 123), ("query", " "), ("rating", 0), ("tenant_id", "a\x00")):
        with pytest.raises(ValidationError):
            UserFeedback(**({"query": "q", "rating": 1} | {k: v}))

    st = InMemoryFeedbackStore()
    await st.record(_fb("f1", "p1", 1, 0, collection_id="c1", tenant_id="t1"))
    await st.record(_fb("f2", "p2", -1, 1, collection_id="c1", tenant_id="t1"))
    await st.record(_fb("f3", "p3", 1, 2, collection_id="c2", tenant_id="t2"))
    t1_r = [r.id for r in await st.list_feedback(tenant_id="t1", collection_id="c1")]
    neg = [r.id for r in await st.list_feedback(rating=-1, limit=1)]
    assert t1_r == ["f2", "f1"] and neg == ["f2"]
    s1 = await st.summarize(tenant_id="t1", collection_id="c1")
    got = (s1.total, s1.positive, s1.negative, s1.approval_rate, s1.average_rating)
    assert got == (2, 1, 1, 0.5, 0.0) and (await st.summarize(collection_id="none")).total == 0

    with pytest.raises(TenantIsolationError):
        await st.record(_fb("f1", "hijack", -1, tenant_id="t2"))
    ls = st.list_feedback
    for op in (ls(collection_id=" "), ls(rating=0), ls(limit=0)):
        with pytest.raises(ValueError):
            await op

    with pytest.raises(TenantIsolationError):
        await InMemoryFeedbackStore(require_tenant=True).summarize()
    scoped = InMemoryFeedbackStore(tenant_id="t1", require_tenant=True)
    r4 = await scoped.record(_fb("f4", "nova", 1))
    assert r4.tenant_id == "t1" and (await scoped.summarize()).total == 1
    with pytest.raises(TenantIsolationError):
        await scoped.record(_fb("f5", "spoof", 1, tenant_id="t2"))
    with tenant_scope("t2"), pytest.raises(TenantIsolationError):
        await scoped.list_feedback()

    raw = _fb("f1", "q", 1, tenant_id="t1").model_dump() | {"chunk_ids": '["k1"]'}
    pg = PgFeedbackStore(_FakeDb([_NS(**raw)]))  # type: ignore[arg-type]
    rec = await pg.record(_fb("f1", "q", 1, tenant_id="t1", chunk_ids=["k1"]))
    assert rec.chunk_ids == ["k1"] and (await pg.summarize(tenant_id="t1")).positive == 2
    assert len(await pg.list_feedback(tenant_id="t1", collection_id="c1", rating=1)) == 1
    with pytest.raises(TenantIsolationError):
        await PgFeedbackStore(_FakeDb(conflict=True)).record(_fb("x", "q", 1))  # type: ignore[arg-type]
    bad = PgFeedbackStore(_FakeDb(fail=True))  # type: ignore[arg-type]
    for bad_op in (bad.record(_fb("x", "q", 1)), bad.list_feedback(), bad.summarize()):
        with pytest.raises(DatabaseQueryError):
            await bad_op

    configure_logging("WARNING", json=False)
    try:
        with tenant_scope("t1"):

            async def call(_c: int, n: int) -> None:
                await scoped.record(_fb(f"k{n % 8}", "q", 1))
                await scoped.summarize()
                await asyncio.sleep(0)

            p = await profile(call, clients=4, seconds=0.9, warmup=0.2, interval=0.05)
            assert p.bytes_per_call() <= MAX_BYTES_PER_CALL
    finally:
        shutdown_logging()
