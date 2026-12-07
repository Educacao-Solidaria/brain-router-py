"""Tools MCP do motor RAG (exposição do pipeline híbrido no `FastMCPServer`)."""

from collections.abc import Awaitable, Callable

from app.errors.exceptions import BrainRouterError
from app.log import get_logger
from app.mcp.server import FastMCPServer
from app.metrics import measured_search
from app.perf import timed
from app.sanitize import sanitize_text
from app.schemas.mcp import HybridSearchInput, HybridSearchOutput
from app.search.fallback import DEGRADED

HYBRID_SEARCH_TOOL = "hybrid_search"
HYBRID_SEARCH_DESCRIPTION = (
    "Busca híbrida combinando similaridade vetorial (dense) e busca lexical PostgreSQL "
    "(sparse) com fusão Reciprocal Rank Fusion (RRF)."
)

SearchHandler = Callable[[HybridSearchInput], Awaitable[HybridSearchOutput]]

log = get_logger(__name__)


def hybrid_search_handler(
    search: SearchHandler, *, measure: bool = True
) -> Callable[[HybridSearchInput], Awaitable[HybridSearchOutput]]:
    """Adapta `SearchHandler` (`HybridSearchPipeline`, `LexicalFallback`, etc.) ao `FastMCPServer`.

    Retorna corrotina (`inspect.iscoroutinefunction == True`), higieniza `query`, isola o
    `ContextVar` `DEGRADED`, registra métricas/latência e mascara exceções inesperadas.
    """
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
