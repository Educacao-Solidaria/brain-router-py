"""Motor de busca textual PostgreSQL (`PgFullTextSearch`) com ponderação de campos.

Implementa `BaseTextSearch` usando `documents.title_tsv` (peso A) e `chunks.content_tsv`
(peso B) criados pela migração `0003_fulltext_portuguese`, combinando filtragem por índices
GIN (`ix_chunks_content_tsv`, `ix_documents_title_tsv`) com ranqueamento `ts_rank_cd`.
"""

import math
from typing import Literal

import asyncpg
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.db import Database
from app.errors.exceptions import DatabaseQueryError
from app.sanitize import sanitize_text
from app.schemas.domain import Chunk, SearchResult
from app.storage.filters import SearchFilters, build_where
from app.storage.interfaces import BaseTextSearch

MatchMode = Literal["websearch", "any"]

DEFAULT_TITLE_WEIGHT = 1.0  # peso A (4º slot do float4[]: {D, C, B, A})
DEFAULT_CONTENT_WEIGHT = 0.4  # peso B (3º slot do float4[]: {D, C, B, A})
DEFAULT_NORMALIZATION = 33  # 1 (1 + log(len)) | 32 (rank / (rank + 1) em [0, 1))

_DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, DBAPIError)
_VALID_MODES = frozenset({"websearch", "any"})

_SEARCH_WEBSEARCH_HEAD = (
    "WITH q AS NOT MATERIALIZED ("
    "  SELECT websearch_to_tsquery('portuguese', :query) AS exact_q,"
    "  CAST(replace(CAST(plainto_tsquery('portuguese', :query) AS text), ' & ', ' | ') AS tsquery)"
    "    AS any_q"
    "), candidates AS ("
    "  SELECT c.id FROM chunks AS c JOIN documents AS d ON d.id = c.document_id, q"
    "  WHERE d.collection_id = :collection AND c.content_tsv @@ q.any_q"
    "  UNION"
    "  SELECT c.id FROM chunks AS c JOIN documents AS d ON d.id = c.document_id, q"
    "  WHERE d.collection_id = :collection AND d.title_tsv @@ q.any_q"
    ") "
    "SELECT c.id, c.document_id, c.content, c.token_count, c.metadata, "
    "ts_rank_cd(CAST(CAST(:weights AS text) AS float4[]), "
    "setweight(d.title_tsv, 'A') || setweight(c.content_tsv, 'B'), "
    "q.exact_q, :norm) AS score "
    "FROM candidates AS cand "
    "JOIN chunks AS c ON c.id = cand.id "
    "JOIN documents AS d ON d.id = c.document_id "
    "CROSS JOIN q "
    "WHERE (setweight(d.title_tsv, 'A') || setweight(c.content_tsv, 'B')) @@ q.exact_q "
)
_SEARCH_WEBSEARCH = text(f"{_SEARCH_WEBSEARCH_HEAD}ORDER BY score DESC, c.id LIMIT :limit")

_SEARCH_ANY_HEAD = (
    "WITH q AS NOT MATERIALIZED ("
    "  SELECT CAST(replace(CAST(plainto_tsquery('portuguese', :query) AS text), ' & ', ' | ') "
    "    AS tsquery) AS exact_q"
    "), candidates AS ("
    "  SELECT c.id FROM chunks AS c JOIN documents AS d ON d.id = c.document_id, q"
    "  WHERE d.collection_id = :collection AND c.content_tsv @@ q.exact_q"
    "  UNION"
    "  SELECT c.id FROM chunks AS c JOIN documents AS d ON d.id = c.document_id, q"
    "  WHERE d.collection_id = :collection AND d.title_tsv @@ q.exact_q"
    ") "
    "SELECT c.id, c.document_id, c.content, c.token_count, c.metadata, "
    "ts_rank_cd(CAST(CAST(:weights AS text) AS float4[]), "
    "setweight(d.title_tsv, 'A') || setweight(c.content_tsv, 'B'), "
    "q.exact_q, :norm) AS score "
    "FROM candidates AS cand "
    "JOIN chunks AS c ON c.id = cand.id "
    "JOIN documents AS d ON d.id = c.document_id "
    "CROSS JOIN q "
)
_SEARCH_ANY = text(f"{_SEARCH_ANY_HEAD}ORDER BY score DESC, c.id LIMIT :limit")


def _describe(exc: Exception) -> str:
    err = getattr(getattr(exc, "orig", None), "__cause__", None) or exc
    if isinstance(err, asyncpg.PostgresError):
        return f"SQLSTATE {err.sqlstate}: {err.message}"
    return type(err).__name__


def _check_weight(value: float, name: str) -> float:
    if not isinstance(value, int | float) or type(value) is bool or not math.isfinite(value):
        raise ValueError(f"{name} deve ser numérico e finito, veio {value!r}")
    if value < 0.0:
        raise ValueError(f"{name} deve ser >= 0.0, veio {value!r}")
    return float(value)


class PgFullTextSearch(BaseTextSearch):
    """Motor de busca textual em português com ponderação título (A) vs conteúdo (B)."""

    def __init__(
        self,
        db: Database,
        *,
        title_weight: float = DEFAULT_TITLE_WEIGHT,
        content_weight: float = DEFAULT_CONTENT_WEIGHT,
        normalization: int = DEFAULT_NORMALIZATION,
        match_mode: MatchMode = "websearch",
    ) -> None:
        tw = _check_weight(title_weight, "title_weight")
        cw = _check_weight(content_weight, "content_weight")
        if tw == 0.0 and cw == 0.0:
            raise ValueError("title_weight e content_weight não podem ser ambos zero")
        if type(normalization) is not int or not (0 <= normalization <= 63):
            raise ValueError(f"normalization deve ser inteiro em [0, 63], veio {normalization!r}")
        if match_mode not in _VALID_MODES:
            raise ValueError(f"match_mode inválido: {match_mode!r}")
        self._db = db
        self.title_weight = tw
        self.content_weight = cw
        self.normalization = normalization
        self.match_mode: MatchMode = match_mode
        self._weights = f"{{0.1,0.2,{cw:g},{tw:g}}}"

    async def search_text(
        self,
        collection_name: str,
        query: str,
        limit: int = 10,
        *,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        if (
            not isinstance(collection_name, str)
            or not collection_name.strip()
            or "\x00" in collection_name
        ):
            raise ValueError("collection_name inválido ou vazio")
        if not isinstance(query, str):
            raise TypeError(f"query deve ser str, veio {type(query).__name__}")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"limit deve ser inteiro >= 1, veio {limit!r}")

        clean = sanitize_text(query).strip()
        if not clean:
            return []

        where_sql, filter_params = build_where(filters)
        order = "ORDER BY score DESC, c.id LIMIT :limit"
        if self.match_mode == "websearch":
            stmt = (
                text(f"{_SEARCH_WEBSEARCH_HEAD}AND {where_sql} {order}")
                if where_sql
                else _SEARCH_WEBSEARCH
            )
        else:
            stmt = (
                text(f"{_SEARCH_ANY_HEAD}WHERE {where_sql} {order}") if where_sql else _SEARCH_ANY
            )
        params = {
            "collection": collection_name,
            "query": clean,
            "weights": self._weights,
            "norm": self.normalization,
            "limit": limit,
            **filter_params,
        }

        async def run(session: AsyncSession) -> list[SearchResult]:
            rows = (await (await session.connection()).execute(stmt, params)).all()
            out: list[SearchResult] = []
            for r in rows:
                if r.score is None or not math.isfinite(r.score):
                    continue
                score = float(r.score)
                c = Chunk(
                    id=r.id,
                    document_id=r.document_id,
                    content=r.content,
                    token_count=int(r.token_count),
                    metadata=dict(r.metadata or {}),
                )
                res = SearchResult(chunk=c, sparse_score=score, rrf_score=score, rank=len(out) + 1)
                out.append(res)
            return out

        try:
            return await self._db.read(run)
        except _DB_ERRORS as exc:
            raise DatabaseQueryError(f"search_text: {_describe(exc)}") from exc
