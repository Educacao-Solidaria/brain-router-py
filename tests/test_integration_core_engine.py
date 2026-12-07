"""Suite de integração do core engine RAG contra PostgreSQL + pgvector real.

Valida todo o ciclo de vida sobre Postgres (`alembic upgrade head`, `PgVectorStore`,
`PgFullTextSearch`): ingestão e parsing (Markdown, JSON, texto), chunking, cache de embeddings,
expansão de consulta, busca híbrida com RRF, filtros dinâmicos, reranking, janela deslizante
de vizinhos, HTTP API + SSE, MCP tools/prompts, fallback léxico e remoção atômica.
"""

import hashlib
import math
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from support import events

from app import ingest
from app.api import create_app
from app.chunking import count_words
from app.clients.cache import CachedEmbeddingClient
from app.clients.interfaces import BaseEmbeddingClient, MockRerankerClient
from app.db import Database
from app.errors.exceptions import EmbeddingServiceError
from app.ingest import Options, ingest_directory
from app.mcp import (
    FastMCPServer,
    register_default_prompts,
    register_delete_document,
    register_hybrid_search,
    register_index_document,
    vector_delete_handler,
    vector_index_handler,
)
from app.schemas.mcp import HybridSearchInput
from app.search import (
    HybridSearchPipeline,
    QueryExpander,
    RRFEngine,
    WindowConfig,
    WindowContextExpander,
)
from app.search.fallback import DEGRADED_HEADER, LexicalFallback, text_search_handler
from app.settings import get_settings
from app.storage import PgFullTextSearch, PgVectorStore
from app.tracing import TracedVectorStore

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
MODEL = "openai/text-embedding-3-small"
_AXES: tuple[tuple[str, ...], ...] = (
    ("bolsa", "auxilio", "auxílio", "financiamento", "prouni", "fies", "mensalidade"),
    (
        "matricula",
        "matrícula",
        "inscricao",
        "inscrição",
        "secretaria",
        "historico",
        "histórico",
        "prazo",
    ),
    (
        "biblioteca",
        "livro",
        "livros",
        "acervo",
        "emprestimo",
        "empréstimo",
        "renovacao",
        "renovação",
    ),
    ("transporte", "onibus", "ônibus", "campus", "horario", "horário"),
)

_MD_DOC = (
    "---\ntitle: Guia Oficial\ncategory: secretaria\ntags: [matricula, prazos]\n---\n\n"
    "# Inscrição Escolar\n\n"
    + ("Apresente histórico escolar e documento oficial na secretaria antes do início letivo. " * 3)
    + "\n\n## Cronograma\n\n"
    + ("O prazo limite dez de março define a entrega presencial do comprovante acadêmico. " * 3)
    + "\n\n## Atendimento\n\n"
    + ("O horário atendimento presencial ocorre das oito às dezoito horas nos campi centrais. " * 3)
)
_JSON_DOC = (
    '{"titulo": "Edital ProUni", "categoria": "bolsas", "tags": ["prouni", "grad"], '
    '"descricao": "Edital de financiamento estudantil ProUni graduação integral."}'
)
_TXT_DOC = "Biblioteca central empresta livros por quatorze dias com renovação digital."


class _TopicEmbedder(BaseEmbeddingClient):
    """Gerador determinístico de vetores 1536-d orientado a tópicos (sem rede)."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.query_calls = 0

    @property
    def dimension(self) -> int:
        return 1536

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        v = [0.0] * 1536
        for ax, terms in enumerate(_AXES):
            hits = sum(1 for t in terms if t in low)
            if hits:
                v[ax] = float(hits)
        if not any(v[:4]):
            digest = hashlib.sha256(low.encode()).digest()
            for i in range(4, 8):
                v[i] = (digest[i] / 255.0) + 0.1
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed_query(self, text: str) -> list[float]:
        if self.fail:
            raise EmbeddingServiceError("provedor indisponível")
        self.query_calls += 1
        return self._vec(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


@dataclass
class _CoreEnv:
    db: Database
    col: str
    store: PgVectorStore
    fts: PgFullTextSearch
    raw_embedder: _TopicEmbedder
    embedder: CachedEmbeddingClient
    pipeline: HybridSearchPipeline
    server: FastMCPServer
    api: FastAPI


@pytest.fixture(scope="module", autouse=True)
def _at_head() -> None:
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")


@pytest.fixture
async def core_env() -> AsyncIterator[_CoreEnv]:
    get_settings.cache_clear()
    db, col = Database.from_settings(get_settings()), f"core-{uuid.uuid4().hex[:8]}"
    raw = _TopicEmbedder()
    cached = CachedEmbeddingClient(raw, model=MODEL)
    store, fts = PgVectorStore(db, recall="balanced"), PgFullTextSearch(db)
    pipeline = HybridSearchPipeline(
        vector_store=TracedVectorStore(store),
        text_search=fts,
        embedder=cached,
        expander=QueryExpander(),
        reranker=MockRerankerClient(),
        rrf=RRFEngine(k=60),
        window_expander=WindowContextExpander(store, WindowConfig(before=1, after=1)),
        collection=col,
    )
    idx_h = vector_index_handler(store, cached, collection=col)
    server = FastMCPServer(name="brain-router-core", version="0.1.0")
    register_index_document(server, idx_h)
    register_hybrid_search(server, pipeline)
    register_delete_document(server, vector_delete_handler(store))
    register_default_prompts(server)
    api = create_app(search=pipeline, index=idx_h)
    try:
        yield _CoreEnv(db, col, store, fts, raw, cached, pipeline, server, api)
    finally:
        await store.delete_collection(col)
        await db.dispose()


async def _seed_core_docs(env: _CoreEnv) -> None:
    docs = [
        ("Guia Oficial", _MD_DOC, "file:///guias/matricula.md", "escola-a", 50, 0),
        ("Edital ProUni", _JSON_DOC, "file:///editais/bolsas.json", "escola-a", 100, 0),
        ("Biblioteca", _TXT_DOC, "file:///guias/biblioteca.txt", "escola-b", 100, 0),
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=env.api), base_url="http://api"
    ) as http:
        for idx, (title, content, uri, tenant, csize, coverlap) in enumerate(docs):
            body = {
                "title": title,
                "content": content,
                "source_uri": uri,
                "tenant_id": tenant,
                "chunk_size": csize,
                "chunk_overlap": coverlap,
            }
            if idx == 0:
                res = await env.server.call_tool("index_document", body)
                assert res["isError"] is False and res["structuredContent"]["chunks_created"] >= 3
            else:
                resp = await http.post("/api/v1/index", json=body)
                assert resp.status_code == 201 and resp.json()["chunks_created"] >= 1


async def test_core_ingestion_hybrid_search_expansion_filters_and_window_context(
    core_env: _CoreEnv,
) -> None:
    await _seed_core_docs(core_env)
    assert await core_env.store.count_chunks(core_env.col) >= 5

    # 1. Busca híbrida (RRF + Rerank + filtros dinâmicos + janela deslizante no Postgres real)
    out = await core_env.pipeline(
        HybridSearchInput(
            query="prazo limite dez",
            top_k=3,
            alpha=0.5,
            tenant_id="escola-a",
            filter_metadata={"category": "secretaria", "tags": ["prazos"]},
        )
    )
    assert len(out.results) >= 1
    top = out.results[0].chunk
    assert top.metadata["source_uri"] == "file:///guias/matricula.md"
    assert len(top.metadata["window"]["chunk_ids"]) >= 2
    assert "histórico escolar" in top.content and "horário atendimento" in top.content

    # 2. Expansão semântica de consulta contra PgFullTextSearch ("bolsa" -> "financiamento")
    exp_out = await core_env.pipeline(
        HybridSearchInput(query="bolsa", top_k=3, alpha=0.0, tenant_id="escola-a")
    )
    assert [r.chunk.metadata["source_uri"] for r in exp_out.results] == [
        "file:///editais/bolsas.json"
    ]
    assert exp_out.results[0].chunk.metadata["format"] == "json"

    # 3. Busca densa isolada + cache de embedding de consulta repetida (1 chamada real)
    q_dense = HybridSearchInput(query="empréstimo livros", top_k=2, alpha=1.0, tenant_id="escola-b")
    before_calls = core_env.raw_embedder.query_calls
    d1 = await core_env.pipeline(q_dense)
    d2 = await core_env.pipeline(q_dense)
    assert core_env.raw_embedder.query_calls == before_calls + 1
    assert d1.results[0].chunk.metadata["source_uri"] == "file:///guias/biblioteca.txt"
    assert d2.results[0].chunk.id == d1.results[0].chunk.id


async def test_http_api_stream_and_mcp_prompts_roundtrip(core_env: _CoreEnv) -> None:
    await _seed_core_docs(core_env)
    transport = httpx.ASGITransport(app=core_env.api)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as http:
        resp = await http.post(
            "/api/v1/search",
            json={"query": "prazo limite dez", "top_k": 2, "tenant_id": "escola-a"},
            headers={"X-Request-Id": "core-req-1"},
        )
        assert resp.status_code == 200 and resp.headers["x-request-id"] == "core-req-1"
        results = resp.json()["results"]
        assert results[0]["chunk"]["metadata"]["source_uri"] == "file:///guias/matricula.md"

        stream = await http.post(
            "/api/v1/search/stream",
            json={"query": "prazo limite dez", "top_k": 2, "tenant_id": "escola-a"},
        )
        assert stream.status_code == 200
        *ev_rows, (done, summary) = events(stream.content)
        assert [ev[0] for ev in ev_rows] == ["result"] * len(ev_rows)
        assert done == "done" and summary["total_found"] >= 1

    rpc = await core_env.server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "tools/call",
            "params": {
                "name": "hybrid_search",
                "arguments": {"query": "prazo limite dez", "top_k": 1, "tenant_id": "escola-a"},
            },
        }
    )
    chunks_txt = [r["chunk"]["content"] for r in rpc["result"]["structuredContent"]["results"]]
    prompt = await core_env.server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": "2",
            "method": "prompts/get",
            "params": {
                "name": "rag_synthesis",
                "arguments": {"question": "Qual o prazo?", "contexts": chunks_txt},
            },
        }
    )
    msg = prompt["result"]["messages"][0]["content"]["text"]
    assert "<evidencias>" in msg and "prazo limite dez" in msg and "horário atendimento" in msg


async def test_directory_ingest_reindexing_and_atomic_delete(
    core_env: _CoreEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "token_counter", lambda model: count_words)
    await _seed_core_docs(core_env)

    guide = tmp_path / "calendario.md"
    guide.write_text("# Calendário\n\nAs provas ocorrem em junho.", encoding="utf-8")
    opts = Options(collection_id=core_env.col, tenant_id="escola-a")
    r1 = await ingest_directory(
        tmp_path, db=core_env.db, embedder=core_env.embedder, model=MODEL, options=opts
    )
    assert len(r1.indexed) == 1

    guide.write_text("# Calendário\n\nAs provas ocorrem em julho.", encoding="utf-8")
    r2 = await ingest_directory(
        tmp_path, db=core_env.db, embedder=core_env.embedder, model=MODEL, options=opts
    )
    assert len(r2.indexed) == 1
    assert await core_env.fts.search_text(core_env.col, "junho") == []
    assert len(await core_env.fts.search_text(core_env.col, "julho")) == 1

    deleted = await core_env.server.call_tool(
        "delete_document",
        {
            "source_uri": "file:///editais/bolsas.json",
            "tenant_id": "escola-a",
            "collection_id": core_env.col,
        },
    )
    sc = deleted["structuredContent"]
    assert (
        deleted["isError"] is False and sc["documents_deleted"] == 1 and sc["chunks_deleted"] >= 1
    )
    after_fts = await core_env.fts.search_text(core_env.col, "prouni")
    assert all(
        r.chunk.metadata.get("source_uri") != "file:///editais/bolsas.json" for r in after_fts
    )


async def test_degraded_lexical_fallback_against_real_postgres(core_env: _CoreEnv) -> None:
    await _seed_core_docs(core_env)
    broken = _TopicEmbedder(fail=True)

    # 1. Pipeline com fallback embutido preserva filtros de tenant sobre PgFullTextSearch
    resilient = HybridSearchPipeline(
        vector_store=core_env.store,
        text_search=core_env.fts,
        embedder=broken,
        collection=core_env.col,
        fallback_on_embedding_error=True,
    )
    app_res = create_app(search=resilient)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_res), base_url="http://api"
    ) as http:
        r_ok = await http.post("/api/v1/search", json={"query": "prouni", "tenant_id": "escola-a"})
        assert r_ok.status_code == 200 and r_ok.headers[DEGRADED_HEADER] == "lexical"
        assert (
            r_ok.json()["results"][0]["chunk"]["metadata"]["source_uri"]
            == "file:///editais/bolsas.json"
        )

    # 2. LexicalFallback externo: sem filtro degrada 200; com tenant_id recusa 502 com segurança
    strict = HybridSearchPipeline(
        vector_store=core_env.store,
        text_search=core_env.fts,
        embedder=broken,
        collection=core_env.col,
    )
    app_ext = create_app(
        search=LexicalFallback(strict, text_search_handler(core_env.fts, core_env.col))
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_ext), base_url="http://api"
    ) as http:
        r_unfiltered = await http.post("/api/v1/search", json={"query": "prouni"})
        assert (
            r_unfiltered.status_code == 200 and r_unfiltered.headers[DEGRADED_HEADER] == "lexical"
        )
        r_filtered = await http.post(
            "/api/v1/search", json={"query": "prouni", "tenant_id": "escola-a"}
        )
        assert (
            r_filtered.status_code == 502
            and r_filtered.json()["error"]["code"] == "embedding_service_error"
        )
