"""Testes unitários do `PgFullTextSearch` (`app.storage.fulltext`) sem banco."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest
from sqlalchemy.exc import DBAPIError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import DatabaseQueryError
from app.schemas.mcp import HybridSearchInput
from app.search.fallback import text_search_handler
from app.storage.fulltext import PgFullTextSearch
from app.storage.interfaces import BaseTextSearch


def _fake_db(rows: list[Any] | None = None) -> tuple[Database, MagicMock]:
    proxy = MagicMock()
    proxy.all.return_value = rows or []
    conn = MagicMock()
    conn.execute = AsyncMock(return_value=proxy)
    session = MagicMock(spec=AsyncSession)
    session.connection = AsyncMock(return_value=conn)

    async def read(work: Any, attempts: int = 3) -> Any:
        return await work(session)

    db = MagicMock(spec=Database)
    db.read = AsyncMock(side_effect=read)
    return db, conn


def test_init_validates_weights_normalization_and_mode() -> None:
    db, _ = _fake_db()
    engine = PgFullTextSearch(
        db, title_weight=1.0, content_weight=0.25, normalization=32, match_mode="any"
    )
    assert isinstance(engine, BaseTextSearch)
    attrs = (engine.title_weight, engine.content_weight, engine.normalization, engine.match_mode)
    assert attrs == (1.0, 0.25, 32, "any")
    for kwargs in (
        {"title_weight": -0.1},
        {"content_weight": float("nan")},
        {"title_weight": True},
        {"title_weight": 0.0, "content_weight": 0.0},
        {"normalization": -1},
        {"normalization": 64},
        {"normalization": True},
        {"match_mode": "bm25"},
    ):
        with pytest.raises(ValueError):
            PgFullTextSearch(db, **kwargs)


async def test_validates_inputs_and_skips_db_for_blank_or_invisible_query() -> None:
    db = MagicMock(spec=Database)
    db.read.side_effect = AssertionError("não devia ir ao banco")
    engine = PgFullTextSearch(db)

    assert await engine.search_text("default", "   \n\t ") == []
    assert await engine.search_text("default", "\u200b\u202e\x00") == []
    for bad_col in ("", "  ", "a\x00b"):
        with pytest.raises(ValueError, match="collection_name"):
            await engine.search_text(bad_col, "matrícula")
    for bad_limit in (0, -2, True):
        with pytest.raises(ValueError, match="limit"):
            await engine.search_text("default", "matrícula", limit=bad_limit)
    with pytest.raises(TypeError, match="str"):
        await engine.search_text("default", 123)  # type: ignore[arg-type]


async def test_search_text_sanitizes_weights_a_b_ranks_and_integrates_fallback_handler() -> None:
    def row(cid: str, score: float, meta: Any = None) -> Any:
        kw = {"document_id": "d1", "content": f"txt {cid}", "token_count": 3, "metadata": meta}
        return SimpleNamespace(id=cid, score=score, **kw)

    rows = [row("c1", 0.52, {"tag": "a"}), row("c-nan", float("nan")), row("c2", 0.21)]
    db, conn = _fake_db(rows)
    engine = PgFullTextSearch(db, title_weight=1.0, content_weight=0.4)

    # NFD + caractere invisível: sanitize_text limpa antes de ir ao Postgres
    found = await engine.search_text("col-1", "ma\u200btrícula e\u0301", limit=5)

    stmt, params = conn.execute.await_args.args
    sql = str(stmt)
    assert "setweight(d.title_tsv, 'A') || setweight(c.content_tsv, 'B')" in sql
    assert "ts_rank_cd(" in sql and "websearch_to_tsquery('portuguese'" in sql
    assert params == {
        "collection": "col-1",
        "query": "matrícula é",
        "weights": "{0.1,0.2,0.4,1}",
        "norm": 33,
        "limit": 5,
    }
    assert [(r.chunk.id, r.dense_score, r.sparse_score, r.rrf_score, r.rank) for r in found] == [
        ("c1", None, 0.52, 0.52, 1),
        ("c2", None, 0.21, 0.21, 2),
    ]

    handler = text_search_handler(engine, collection="col-1")
    out = await handler(HybridSearchInput(query="matrícula", top_k=2))
    assert len(out.results) == 2 and out.total_found == 2


async def test_any_mode_and_safe_error_masking() -> None:
    db_any, conn_any = _fake_db([])
    await PgFullTextSearch(db_any, match_mode="any").search_text("col-1", "matrícula bolsa")
    stmt, _ = conn_any.execute.await_args.args
    assert "plainto_tsquery('portuguese'" in str(stmt)

    pg_err = asyncpg.PostgresError("syntax error")
    pg_err.sqlstate = "42601"
    orig = Exception()
    orig.__cause__ = pg_err
    db_err, conn_err = _fake_db()
    conn_err.execute.side_effect = DBAPIError("SELECT segredo-usuario", {"query": "segredo"}, orig)
    with pytest.raises(DatabaseQueryError, match="SQLSTATE 42601") as exc:
        await PgFullTextSearch(db_err).search_text("col-1", "segredo")
    assert "segredo" not in str(exc.value)
