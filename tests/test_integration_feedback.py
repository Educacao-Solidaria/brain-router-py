"""Testes de integração da tabela `user_feedback` (0006) e `PgFeedbackStore` contra Postgres."""

import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import TenantIsolationError
from app.schemas import UserFeedback
from app.settings import get_settings
from app.storage import PgFeedbackStore, tenant_scope

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", autouse=True)
def _at_head() -> None:
    command.upgrade(Config(str(Path(__file__).resolve().parents[1] / "alembic.ini")), "head")


async def test_pg_feedback_crud_summary_and_isolation() -> None:
    get_settings.cache_clear()
    db = Database.from_settings(get_settings())
    t1, t2, Fb = f"fb-{uuid.uuid4().hex[:8]}", f"fb-{uuid.uuid4().hex[:8]}", UserFeedback
    s, kw = PgFeedbackStore(db), {"tenant_id": t1, "collection_id": "ed"}
    try:
        f1 = await s.record(Fb(query="q1", answer="a1", rating=1, **kw))
        await s.record(Fb(query="q2", rating=-1, **kw))
        await s.record(Fb(query="q3", rating=1, tenant_id=t2, collection_id="ed"))
        u = await s.record(Fb(id=f1.id, query="q1", rating=-1, comment="ok", **kw))
        assert u.rating == -1 and u.comment == "ok"
        with pytest.raises(TenantIsolationError):
            await s.record(Fb(id=f1.id, query="q1", rating=1, tenant_id=t2))
        sc = PgFeedbackStore(db, tenant_id=t1, require_tenant=True)
        with tenant_scope(t1):
            rows, sm = (
                await sc.list_feedback(collection_id="ed"),
                await sc.summarize(collection_id="ed"),
            )
            assert len(rows) == 2 and sm.total == 2 and sm.negative == 2
    finally:
        async with db.session() as ses:
            stmt = text("DELETE FROM user_feedback WHERE tenant_id IN (:t1, :t2)")
            await (await ses.connection()).execute(stmt, {"t1": t1, "t2": t2})
        await db.dispose()


@pytest.mark.parametrize("vals", ["('b1', '', 1)", "('b2', 'ok', 0)"])
async def test_user_feedback_check_constraints(db_session: AsyncSession, vals: str) -> None:
    sql = text(f"INSERT INTO user_feedback (id, query, rating) VALUES {vals}")
    with pytest.raises(IntegrityError):
        await (await db_session.connection()).execute(sql)
