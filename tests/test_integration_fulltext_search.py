"""Testes de integração do `PgFullTextSearch` (`app.storage.fulltext`) contra Postgres real."""

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.db import Database
from app.schemas.domain import Chunk
from app.settings import get_settings
from app.storage.fulltext import PgFullTextSearch
from app.storage.pgvector import PgVectorStore

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def _at_head() -> None:
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")


@pytest.fixture
async def pg_db() -> AsyncIterator[Database]:
    get_settings.cache_clear()
    db = Database.from_settings(get_settings())
    try:
        yield db
    finally:
        await db.dispose()


async def test_title_weight_a_beats_content_weight_b_and_supports_cross_field_and_isolation(
    pg_db: Database,
) -> None:
    store = PgVectorStore(pg_db)
    col_a, col_b = f"ft-a-{uuid.uuid4().hex[:8]}", f"ft-b-{uuid.uuid4().hex[:8]}"
    chunks_a = [
        Chunk(
            id=f"{col_a}:content-only",
            document_id=f"{col_a}-d1",
            content="A matrícula dos alunos acontece na secretaria em fevereiro.",
            metadata={"title": "Guia Geral", "source_uri": "file:///1.md"},
        ),
        Chunk(
            id=f"{col_a}:title-only",
            document_id=f"{col_a}-d2",
            content="O calendário escolar começa em fevereiro.",
            metadata={"title": "Regimento de Matrículas", "source_uri": "file:///2.md"},
        ),
        Chunk(
            id=f"{col_a}:both",
            document_id=f"{col_a}-d3",
            content="A matrícula exige histórico escolar atualizado.",
            metadata={"title": "Matrícula e Bolsas", "source_uri": "file:///3.md"},
        ),
    ]
    other = Chunk(
        id=f"{col_b}:other",
        document_id=f"{col_b}-d1",
        content="Matrícula isolada em outra coleção.",
        metadata={"title": "Matrícula"},
    )

    try:
        await store.add_chunks(col_a, chunks_a)
        await store.add_chunks(col_b, [other])

        fts = PgFullTextSearch(pg_db)
        ranked = await fts.search_text(col_a, "ma\u200btrícula", limit=5)
        assert [r.chunk.id for r in ranked] == [
            f"{col_a}:both",
            f"{col_a}:title-only",
            f"{col_a}:content-only",
        ]
        scores = [r.sparse_score or 0.0 for r in ranked]
        assert ranked[0].sparse_score is not None and scores[0] > scores[1] > scores[2] > 0.0
        assert [r.rank for r in ranked] == [1, 2, 3]

        # Termo no título ("regimento") + termo no corpo ("fevereiro") casam juntos via websearch
        cross = await fts.search_text(col_a, "regimento fevereiro", limit=5)
        assert [r.chunk.id for r in cross] == [f"{col_a}:title-only"]

        # Negação websearch e stopwords apenas
        assert [r.chunk.id for r in await fts.search_text(col_a, "matrícula -fevereiro")] == [
            f"{col_a}:both"
        ]
        assert await fts.search_text(col_a, "os de a") == []

        # Modo OR (`any`) retorna inclusive documentos onde só um dos termos aparece
        any_found = await PgFullTextSearch(pg_db, match_mode="any").search_text(
            col_a, "regimento fevereiro"
        )
        assert len(any_found) == 2 and any_found[0].chunk.id == f"{col_a}:title-only"
    finally:
        await store.delete_collection(col_a)
        await store.delete_collection(col_b)


async def test_weighted_query_uses_gin_index_in_explain(pg_db: Database) -> None:
    from app.storage.fulltext import _SEARCH_WEBSEARCH

    col = f"ft-plan-{uuid.uuid4().hex[:8]}"
    async with pg_db.engine.connect() as conn:
        await conn.execute(
            text(
                "INSERT INTO documents (id, collection_id, title, source_uri) "
                "SELECT :p || i, :c, 'Titulo ' || i, 'u' || i FROM generate_series(1, 50) i"
            ),
            {"p": col + "-d", "c": col},
        )
        await conn.execute(
            text(
                "INSERT INTO chunks (id, document_id, content) "
                "SELECT :p || i, :d || ((i % 50) + 1), 'Texto escolar ' || i "
                "FROM generate_series(1, 300) i"
            ),
            {"p": col + "-k", "d": col + "-d"},
        )
        await conn.execute(text("ANALYZE documents"))
        await conn.execute(text("ANALYZE chunks"))
        await conn.execute(text("SET LOCAL enable_seqscan = off"))
        rows = await conn.execute(
            text(f"EXPLAIN {_SEARCH_WEBSEARCH.text}"),
            {
                "collection": col,
                "query": "regimento fevereiro",
                "weights": "{0.1,0.2,0.4,1}",
                "norm": 33,
                "limit": 5,
            },
        )
        plan = "\n".join(row[0] for row in rows)
        await conn.rollback()
    assert "ix_chunks_content_tsv" in plan, plan
