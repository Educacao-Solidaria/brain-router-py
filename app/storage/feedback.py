"""Armazenamento de avaliações dos usuários (+1/-1) com isolamento multitenant."""

import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

import asyncpg
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import DatabaseQueryError, TenantIsolationError
from app.schemas.feedback import FeedbackSummary, UserFeedback
from app.storage.pgvector import _describe
from app.storage.tenancy import _TenantMixin, validate_tenant_id

_DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, DBAPIError)
_T = "user_feedback"
_COLS = (
    "id, tenant_id, collection_id, query, answer, rating, comment, chunk_ids, metadata, created_at"
)
_UPSERT = text(
    f"INSERT INTO {_T} ({_COLS}) VALUES "
    "(:id, :tenant_id, :collection_id, :query, :answer, :rating, :comment, "
    "CAST(CAST(:chunk_ids AS text) AS jsonb), CAST(CAST(:metadata AS text) AS jsonb), :created_at) "
    "ON CONFLICT (id) DO UPDATE SET collection_id=EXCLUDED.collection_id, query=EXCLUDED.query, "
    "answer=EXCLUDED.answer, rating=EXCLUDED.rating, comment=EXCLUDED.comment, "
    "chunk_ids=EXCLUDED.chunk_ids, metadata=EXCLUDED.metadata "
    f"WHERE {_T}.tenant_id = EXCLUDED.tenant_id RETURNING {_COLS}"
)
_SUM = (
    f"SELECT count(*) FILTER (WHERE rating>0) pos, count(*) FILTER (WHERE rating<0) neg FROM {_T}"
)


def _check_args(cid: str | None, rating: int | None, limit: int) -> str | None:
    bad_c = cid is not None and (not isinstance(cid, str) or not cid.strip() or "\x00" in cid)
    bad_r = rating is not None and (type(rating) is not int or rating not in (-1, 1))
    if bad_c or bad_r or type(limit) is not int or not (1 <= limit <= 500):
        raise ValueError("parâmetros de consulta inválidos")
    return None if cid is None else cid.strip()


def _where(
    eff: str | None, cid: str | None, rating: int | None = None
) -> tuple[str, dict[str, Any]]:
    pairs = (("tenant_id", eff), ("collection_id", cid), ("rating", rating))
    p = {k: v for k, v in pairs if v is not None}
    return (f" WHERE {' AND '.join(f'{k} = :{k}' for k in p)}" if p else ""), p


def _match(f: UserFeedback, eff: str | None, cid: str | None, rating: int | None = None) -> bool:
    ok_t, ok_c = eff is None or f.tenant_id == eff, cid is None or f.collection_id == cid
    return ok_t and ok_c and (rating is None or f.rating == rating)


class BaseFeedbackStore(_TenantMixin, ABC):
    """Contrato assíncrono para persistência e consulta de feedback com isolamento por tenant."""

    def __init__(self, *, tenant_id: str | None = None, require_tenant: bool = False) -> None:
        self._fixed = validate_tenant_id(tenant_id) if tenant_id is not None else None
        self._require = bool(require_tenant)

    @abstractmethod
    async def _save(self, feedback: UserFeedback) -> UserFeedback: ...

    @abstractmethod
    async def _fetch(
        self, eff: str | None, cid: str | None, rating: int | None, limit: int
    ) -> list[UserFeedback]: ...

    @abstractmethod
    async def _counts(self, eff: str | None, cid: str | None) -> tuple[int, int]: ...

    async def record(self, feedback: UserFeedback) -> UserFeedback:
        has_t = "tenant_id" in feedback.model_fields_set
        eff = self._effective(validate_tenant_id(feedback.tenant_id) if has_t else None)
        return await self._save(
            feedback.model_copy(update={"tenant_id": eff or feedback.tenant_id})
        )

    async def list_feedback(
        self,
        *,
        collection_id: str | None = None,
        tenant_id: str | None = None,
        rating: int | None = None,
        limit: int = 50,
    ) -> list[UserFeedback]:
        cid, eff = _check_args(collection_id, rating, limit), self._effective(tenant_id)
        return await self._fetch(eff, cid, rating, limit)

    async def summarize(
        self, *, collection_id: str | None = None, tenant_id: str | None = None
    ) -> FeedbackSummary:
        cid, eff = _check_args(collection_id, None, 1), self._effective(tenant_id)
        pos, neg = await self._counts(eff, cid)
        tot = pos + neg
        app_r, avg_r = (round(pos / tot, 4), round((pos - neg) / tot, 4)) if tot else (0.0, 0.0)
        return FeedbackSummary(
            tenant_id=eff,
            collection_id=cid,
            total=tot,
            positive=pos,
            negative=neg,
            approval_rate=app_r,
            average_rating=avg_r,
        )


class InMemoryFeedbackStore(BaseFeedbackStore):
    """Armazenamento em memória para testes isolados e desenvolvimento local."""

    def __init__(self, *, tenant_id: str | None = None, require_tenant: bool = False) -> None:
        super().__init__(tenant_id=tenant_id, require_tenant=require_tenant)
        self._items: dict[str, UserFeedback] = {}

    async def _save(self, feedback: UserFeedback) -> UserFeedback:
        cur = self._items.get(feedback.id)
        if cur is not None and cur.tenant_id != feedback.tenant_id:
            raise TenantIsolationError("conflito de tenant ao gravar feedback")
        self._items[feedback.id] = feedback
        return feedback

    async def _fetch(
        self, eff: str | None, cid: str | None, rating: int | None, limit: int
    ) -> list[UserFeedback]:
        rows = [f for f in self._items.values() if _match(f, eff, cid, rating)]
        return sorted(rows, key=lambda f: f.created_at, reverse=True)[:limit]

    async def _counts(self, eff: str | None, cid: str | None) -> tuple[int, int]:
        hits = [f for f in self._items.values() if _match(f, eff, cid)]
        pos = sum(1 for f in hits if f.rating > 0)
        return pos, len(hits) - pos


class PgFeedbackStore(BaseFeedbackStore):
    """Armazenamento transacional de avaliações em PostgreSQL (`user_feedback`)."""

    def __init__(
        self, db: Database, *, tenant_id: str | None = None, require_tenant: bool = False
    ) -> None:
        super().__init__(tenant_id=tenant_id, require_tenant=require_tenant)
        self._db = db

    async def _read[T](self, op: str, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
        try:
            return await self._db.read(fn)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"feedback.{op}: {_describe(exc)}") from exc

    async def _save(self, feedback: UserFeedback) -> UserFeedback:
        c_j, m_j = json.dumps(feedback.chunk_ids), json.dumps(feedback.metadata)
        params = feedback.model_dump() | {"chunk_ids": c_j, "metadata": m_j}
        try:
            async with self._db.session() as session:
                row = (await (await session.connection()).execute(_UPSERT, params)).one_or_none()
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"feedback.record: {_describe(exc)}") from exc
        if row is None:
            raise TenantIsolationError("conflito de tenant ao gravar feedback")
        return UserFeedback.model_validate(row, from_attributes=True)

    async def _fetch(
        self, eff: str | None, cid: str | None, rating: int | None, limit: int
    ) -> list[UserFeedback]:
        where, params = _where(eff, cid, rating)
        sql = text(f"SELECT {_COLS} FROM {_T}{where} ORDER BY created_at DESC LIMIT :limit")

        async def run(session: AsyncSession) -> list[UserFeedback]:
            conn = await session.connection()
            rows = (await conn.execute(sql, params | {"limit": limit})).all()
            return [UserFeedback.model_validate(r, from_attributes=True) for r in rows]

        return await self._read("list", run)

    async def _counts(self, eff: str | None, cid: str | None) -> tuple[int, int]:
        where, params = _where(eff, cid)

        async def run(session: AsyncSession) -> tuple[int, int]:
            row = (await (await session.connection()).execute(text(f"{_SUM}{where}"), params)).one()
            return int(row.pos or 0), int(row.neg or 0)

        return await self._read("summarize", run)
