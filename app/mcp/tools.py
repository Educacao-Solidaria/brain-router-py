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
from app.perf import timed
from app.sanitize import sanitize_text
from app.schemas.mcp import (
    HybridSearchInput,
    HybridSearchOutput,
    IndexDocumentInput,
    IndexDocumentOutput,
)
from app.search.fallback import DEGRADED
from app.storage.interfaces import BaseVectorStore

HYBRID_SEARCH_TOOL = "hybrid_search"
HYBRID_SEARCH_DESCRIPTION = (
    "Busca híbrida combinando similaridade vetorial (dense) e busca lexical PostgreSQL "
    "(sparse) com fusão Reciprocal Rank Fusion (RRF)."
)

INDEX_DOCUMENT_TOOL = "index_document"
INDEX_DOCUMENT_DESCRIPTION = (
    "Ingere e indexa continuamente um documento na base RAG, gerando chunks e vetores."
)

SearchHandler = Callable[[HybridSearchInput], Awaitable[HybridSearchOutput]]
IndexHandler = Callable[[IndexDocumentInput], Awaitable[IndexDocumentOutput]]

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
        clean_query = sanitize_text(params.query).strip()
        if not clean_query:
            return HybridSearchOutput(
                query=params.query, results=[], total_found=0, execution_time_ms=0.0
            )
        sanitized = params.model_copy(update={"query": clean_query})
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
        tenant = _check_identifier("tenant_id", body.tenant_id)
        title = sanitize_text(body.title).strip()
        if not title:
            raise BrainRouterError(
                "title vazio depois da limpeza", code="validation_error", http_status=422
            )
        content = sanitize_text(body.content)
        if not content.strip():
            raise BrainRouterError(
                "content vazio depois da limpeza", code="validation_error", http_status=422
            )

        key = json.dumps(
            [tenant, collection, uri, body.chunk_size, body.chunk_overlap, embedder.dimension]
        )
        digest = hashlib.sha256(key.encode())
        digest.update(b"\n" + content.encode())
        doc_id = digest.hexdigest()[:32]

        chunker = chunk_markdown if (use_markdown or uri.lower().endswith(".md")) else chunk_text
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
        rows = [
            c.model_copy(
                update={
                    "embedding": vec,
                    "metadata": {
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
