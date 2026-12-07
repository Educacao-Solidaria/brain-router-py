"""Tools MCP do motor RAG (`hybrid_search` e `index_document` no `FastMCPServer`)."""

import hashlib
import json
import unicodedata
from collections.abc import Awaitable, Callable

from app.chunking import TokenCounter, chunk_markdown, chunk_text, count_words
from app.clients.interfaces import BaseEmbeddingClient
from app.errors.exceptions import BrainRouterError
from app.log import get_logger
from app.mcp.server import FastMCPServer
from app.metrics import measured_search
from app.parsers import parse_document
from app.perf import timed
from app.sanitize import sanitize_text
from app.schemas.mcp import (
    DeleteDocumentInput,
    DeleteDocumentOutput,
    HybridSearchInput,
    HybridSearchOutput,
    IndexDocumentInput,
    IndexDocumentOutput,
    RouteQueryInput,
    RouteQueryOutput,
)
from app.search.fallback import DEGRADED
from app.search.router import RouterConfig, SemanticRouter
from app.storage.interfaces import BaseVectorStore, InMemoryVectorStore
from app.storage.pgvector import PgVectorStore
from app.storage.tenancy import TenantScopedVectorStore, resolve_tenant

HYBRID_SEARCH_TOOL = "hybrid_search"
HYBRID_SEARCH_DESCRIPTION = (
    "Busca híbrida combinando similaridade vetorial (dense) e busca lexical PostgreSQL "
    "(sparse) com fusão Reciprocal Rank Fusion (RRF)."
)

INDEX_DOCUMENT_TOOL = "index_document"
INDEX_DOCUMENT_DESCRIPTION = (
    "Ingere e indexa continuamente um documento na base RAG, gerando chunks e vetores."
)

DELETE_DOCUMENT_TOOL = "delete_document"
DELETE_DOCUMENT_DESCRIPTION = (
    "Exclui atomicamente um documento e todos os seus chunks e vetores associados."
)

ROUTE_QUERY_TOOL = "route_query"
ROUTE_QUERY_DESCRIPTION = (
    "Decide dinamicamente se uma consulta requer busca RAG na base ou resposta direta ao LLM."
)

SearchHandler = Callable[[HybridSearchInput], Awaitable[HybridSearchOutput]]
IndexHandler = Callable[[IndexDocumentInput], Awaitable[IndexDocumentOutput]]
DeleteHandler = Callable[[DeleteDocumentInput], Awaitable[DeleteDocumentOutput]]
RouteHandler = Callable[[RouteQueryInput], Awaitable[RouteQueryOutput]]

log = get_logger(__name__)


def _check_identifier(name: str, value: str) -> str:
    if not value.strip() or sanitize_text(value) != unicodedata.normalize("NFC", value):
        raise BrainRouterError(
            f"{name} vazio ou com caractere de controle ou invisível",
            code="validation_error",
            http_status=422,
        )
    return value


def hybrid_search_handler(
    search: SearchHandler, *, measure: bool = True
) -> Callable[[HybridSearchInput], Awaitable[HybridSearchOutput]]:
    """Adapta `SearchHandler` (`HybridSearchPipeline`, etc.) ao `FastMCPServer`."""
    runner = measured_search(search) if measure else search

    @timed("mcp.hybrid_search")
    async def handle(params: HybridSearchInput) -> HybridSearchOutput:
        eff_tenant = resolve_tenant(params.tenant_id)
        clean_query = sanitize_text(params.query).strip()
        if not clean_query:
            return HybridSearchOutput(
                query=params.query, results=[], total_found=0, execution_time_ms=0.0
            )
        sanitized = params.model_copy(update={"query": clean_query, "tenant_id": eff_tenant})
        mark = DEGRADED.set(None)
        try:
            return await runner(sanitized)
        except BrainRouterError:
            raise
        except Exception as exc:
            log.exception("mcp.hybrid_search_error", error=type(exc).__name__)
            raise BrainRouterError(
                "erro interno ao executar busca híbrida",
                code="internal_error",
                http_status=500,
            ) from None
        finally:
            DEGRADED.reset(mark)

    return handle


def register_hybrid_search(
    server: FastMCPServer,
    search: SearchHandler,
    *,
    name: str = HYBRID_SEARCH_TOOL,
    description: str = HYBRID_SEARCH_DESCRIPTION,
    measure: bool = True,
) -> None:
    """Registra a tool `hybrid_search` no servidor `FastMCPServer`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name da tool MCP não pode ser vazio")
    server.register_tool(
        name=name,
        description=description,
        input_model=HybridSearchInput,
        handler=hybrid_search_handler(search, measure=measure),
    )


def vector_index_handler(
    vector_store: BaseVectorStore,
    embedder: BaseEmbeddingClient,
    *,
    collection: str = "default",
    count_tokens: TokenCounter = count_words,
    use_markdown: bool = False,
) -> IndexHandler:
    """Handler de indexação contínua diretamente sobre `BaseVectorStore` + `BaseEmbeddingClient`."""
    if not isinstance(collection, str) or not collection.strip() or "\x00" in collection:
        raise ValueError("collection inválida ou vazia")

    async def index(body: IndexDocumentInput) -> IndexDocumentOutput:
        uri = _check_identifier("source_uri", body.source_uri)
        raw_t = body.tenant_id if "tenant_id" in body.model_fields_set else None
        tenant = resolve_tenant(raw_t) or _check_identifier("tenant_id", body.tenant_id)
        title = sanitize_text(body.title).strip()
        if not title:
            raise BrainRouterError(
                "title vazio depois da limpeza", code="validation_error", http_status=422
            )
        parsed = parse_document(
            body.content, uri, default_format="markdown" if use_markdown else "text"
        )
        if parsed.is_empty:
            raise BrainRouterError(
                "content vazio depois da limpeza", code="validation_error", http_status=422
            )
        content = parsed.content

        key = json.dumps(
            [tenant, collection, uri, body.chunk_size, body.chunk_overlap, embedder.dimension]
        )
        digest = hashlib.sha256(key.encode())
        digest.update(b"\n" + content.encode())
        doc_id = digest.hexdigest()[:32]

        chunker = chunk_markdown if (use_markdown or parsed.format == "markdown") else chunk_text
        chunks = chunker(
            content,
            doc_id,
            max_tokens=body.chunk_size,
            overlap_tokens=body.chunk_overlap,
            count_tokens=count_tokens,
        )
        if not chunks:
            raise BrainRouterError(
                "content vazio depois da limpeza", code="validation_error", http_status=422
            )
        vectors = await embedder.embed_documents([c.content for c in chunks])
        extra = {k: v for k, v in parsed.metadata.items() if k not in ("position", "source_uri")}
        rows = [
            c.model_copy(
                update={
                    "embedding": vec,
                    "metadata": {
                        **extra,
                        **c.metadata,
                        "title": title,
                        "source_uri": uri,
                        "tenant_id": tenant,
                    },
                }
            )
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        created = await vector_store.add_chunks(collection, rows)
        return IndexDocumentOutput(
            document_id=doc_id, chunks_created=created, success=True, message="indexado"
        )

    return index


def index_document_handler(index: IndexHandler) -> IndexHandler:
    """Adapta `IndexHandler` (`app.ingest.index_handler` ou `vector_index_handler`) ao MCP."""

    @timed("mcp.index_document")
    async def handle(params: IndexDocumentInput) -> IndexDocumentOutput:
        try:
            return await index(params)
        except BrainRouterError:
            raise
        except Exception as exc:
            log.exception("mcp.index_document_error", error=type(exc).__name__)
            raise BrainRouterError(
                "erro interno ao indexar documento",
                code="internal_error",
                http_status=500,
            ) from None

    return handle


def register_index_document(
    server: FastMCPServer,
    index: IndexHandler,
    *,
    name: str = INDEX_DOCUMENT_TOOL,
    description: str = INDEX_DOCUMENT_DESCRIPTION,
) -> None:
    """Registra a tool `index_document` no servidor `FastMCPServer`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name da tool MCP não pode ser vazio")
    server.register_tool(
        name=name,
        description=description,
        input_model=IndexDocumentInput,
        handler=index_document_handler(index),
    )


def vector_delete_handler(
    vector_store: PgVectorStore | InMemoryVectorStore | TenantScopedVectorStore,
) -> DeleteHandler:
    """Handler atômico de remoção de documento e seus chunks em `PgVectorStore` ou memória."""

    async def delete(body: DeleteDocumentInput) -> DeleteDocumentOutput:
        col = _check_identifier("collection_id", body.collection_id)
        raw_t = body.tenant_id if "tenant_id" in body.model_fields_set else None
        tenant = resolve_tenant(raw_t) or _check_identifier("tenant_id", body.tenant_id)
        doc_id = (
            _check_identifier("document_id", body.document_id)
            if body.document_id is not None
            else None
        )
        uri = (
            _check_identifier("source_uri", body.source_uri)
            if body.source_uri is not None
            else None
        )
        if isinstance(vector_store, PgVectorStore | TenantScopedVectorStore):
            docs_del, chunks_del = await vector_store.delete_document(
                col, document_id=doc_id, source_uri=uri, tenant_id=tenant
            )
        else:
            existing = vector_store._collections.get(col, [])
            kept, removed_docs, chunks_del = [], set[str](), 0
            for chunk in existing:
                c_tenant = str(chunk.metadata.get("tenant_id") or "default")
                c_uri = chunk.metadata.get("source_uri")
                match = (
                    c_tenant == tenant
                    and (doc_id is None or chunk.document_id == doc_id)
                    and (uri is None or c_uri == uri)
                )
                if match:
                    removed_docs.add(chunk.document_id)
                    chunks_del += 1
                else:
                    kept.append(chunk)
            if col in vector_store._collections:
                vector_store._collections[col] = kept
            docs_del = len(removed_docs)

        msg = "documento removido" if docs_del else "documento não encontrado"
        return DeleteDocumentOutput(
            document_id=doc_id,
            source_uri=uri,
            documents_deleted=docs_del,
            chunks_deleted=chunks_del,
            success=docs_del > 0,
            message=msg,
        )

    return delete


def delete_document_handler(delete: DeleteHandler) -> DeleteHandler:
    """Adapta `DeleteHandler` ao `FastMCPServer` com `@timed` e mascaramento seguro."""

    @timed("mcp.delete_document")
    async def handle(params: DeleteDocumentInput) -> DeleteDocumentOutput:
        try:
            return await delete(params)
        except BrainRouterError:
            raise
        except Exception as exc:
            log.exception("mcp.delete_document_error", error=type(exc).__name__)
            raise BrainRouterError(
                "erro interno ao remover documento",
                code="internal_error",
                http_status=500,
            ) from None

    return handle


def register_delete_document(
    server: FastMCPServer,
    delete: DeleteHandler,
    *,
    name: str = DELETE_DOCUMENT_TOOL,
    description: str = DELETE_DOCUMENT_DESCRIPTION,
) -> None:
    """Registra a tool `delete_document` no servidor `FastMCPServer`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name da tool MCP não pode ser vazio")
    server.register_tool(
        name=name,
        description=description,
        input_model=DeleteDocumentInput,
        handler=delete_document_handler(delete),
    )


def semantic_route_handler(router: SemanticRouter | None = None) -> RouteHandler:
    """Handler da MCP tool `route_query` sobre o `SemanticRouter`."""
    base = router if router is not None else SemanticRouter()

    async def route(params: RouteQueryInput) -> RouteQueryOutput:
        if params.rag_threshold is None and not params.domain_keywords:
            active = base
        else:
            bcfg = base.config
            cfg = RouterConfig(
                rag_threshold=params.rag_threshold
                if params.rag_threshold is not None
                else bcfg.rag_threshold,
                semantic_weight=bcfg.semantic_weight,
                default_to_rag_on_ambiguous=bcfg.default_to_rag_on_ambiguous,
                domain_keywords=(*bcfg.domain_keywords, *(params.domain_keywords or ())),
            )
            active = SemanticRouter(
                cfg,
                embedder=base._embedder,
                rag_prototypes=base._rag_texts,
                direct_prototypes=base._direct_texts,
            )
            active._proto_vecs = base._proto_vecs
        decision = await active.route(params.query)
        return RouteQueryOutput.model_validate(decision.model_dump())

    return route


def route_query_handler(route: RouteHandler) -> RouteHandler:
    """Adapta `RouteHandler` ao `FastMCPServer` com `@timed` e mascaramento seguro."""

    @timed("mcp.route_query")
    async def handle(params: RouteQueryInput) -> RouteQueryOutput:
        try:
            return await route(params)
        except BrainRouterError:
            raise
        except Exception as exc:
            log.exception("mcp.route_query_error", error=type(exc).__name__)
            raise BrainRouterError(
                "erro interno ao rotear consulta",
                code="internal_error",
                http_status=500,
            ) from None

    return handle


def register_route_query(
    server: FastMCPServer,
    route: RouteHandler | SemanticRouter | None = None,
    *,
    name: str = ROUTE_QUERY_TOOL,
    description: str = ROUTE_QUERY_DESCRIPTION,
) -> None:
    """Registra a tool `route_query` no servidor `FastMCPServer`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name da tool MCP não pode ser vazio")
    target = (
        semantic_route_handler(route)
        if route is None or isinstance(route, SemanticRouter)
        else route
    )
    server.register_tool(
        name=name,
        description=description,
        input_model=RouteQueryInput,
        handler=route_query_handler(target),
    )
