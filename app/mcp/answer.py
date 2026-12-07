"""Tool MCP ponta a ponta `generate_rag_answer` com busca, síntese e streaming SSE direto."""

import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol, runtime_checkable

from app.errors.exceptions import BrainRouterError
from app.log import get_logger
from app.mcp.citations import CitationAnnotator, format_source_label
from app.mcp.server import FastMCPServer
from app.mcp.synthesizer import PromptSynthesizer, SynthesizerConfig
from app.perf import timed
from app.sanitize import sanitize_text
from app.schemas.mcp import (
    AnswerCitation,
    GenerateRagAnswerInput,
    GenerateRagAnswerOutput,
    HybridSearchInput,
    HybridSearchOutput,
)
from app.search.compressor import ContextCompressor
from app.search.fallback import DEGRADED
from app.search.router import SemanticRouter
from app.storage.tenancy import resolve_tenant

GENERATE_RAG_ANSWER_TOOL = "generate_rag_answer"
GENERATE_RAG_ANSWER_DESCRIPTION = (
    "Executa busca RAG condicional, sintetiza prompt com citações e gera resposta via SSE."
)

SearchHandler = Callable[[HybridSearchInput], Awaitable[HybridSearchOutput]]
GenerateAnswerHandler = Callable[[GenerateRagAnswerInput], Awaitable[GenerateRagAnswerOutput]]
TokenCallback = Callable[[str], Awaitable[None] | None]

log = get_logger(__name__)


@runtime_checkable
class AnswerGenerator(Protocol):
    """Contrato mínimo compatível com `GatewayClient` (SSE streaming e fallback síncrono)."""

    async def chat(self, messages: list[dict[str, str]], *, model: str, **options: Any) -> Any: ...

    def stream_chat(
        self, messages: list[dict[str, str]], *, model: str, **options: Any
    ) -> AsyncIterator[str]: ...


async def _emit_token(callback: TokenCallback | None, token: str) -> None:
    if callback is None:
        return
    res = callback(token)
    if inspect.isawaitable(res):
        await res


def rag_answer_handler(
    *,
    search: SearchHandler,
    llm: AnswerGenerator,
    router: SemanticRouter | None = None,
    compressor: ContextCompressor | None = None,
    annotator: CitationAnnotator | None = None,
    on_token: TokenCallback | None = None,
) -> GenerateAnswerHandler:
    """Orquestra roteamento, busca híbrida, compressão, síntese e geração SSE direta."""
    active_router = router if router is not None else SemanticRouter()
    active_compressor = compressor if compressor is not None else ContextCompressor()
    active_annotator = annotator if annotator is not None else CitationAnnotator()

    async def generate(params: GenerateRagAnswerInput) -> GenerateRagAnswerOutput:
        started = time.perf_counter()
        eff_tenant = resolve_tenant(params.tenant_id)
        clean_q = sanitize_text(params.query).strip()
        if not clean_q:
            raise BrainRouterError(
                "query vazia depois da limpeza", code="validation_error", http_status=422
            )

        if params.use_router:
            decision = await active_router.route(clean_q)
            used_rag, route_label = decision.needs_rag, decision.route
        else:
            used_rag, route_label = True, "rag"

        if used_rag:
            mark = DEGRADED.set(None)
            try:
                search_out = await search(
                    HybridSearchInput(
                        query=clean_q,
                        top_k=params.top_k,
                        alpha=params.alpha,
                        tenant_id=eff_tenant,
                        filter_metadata=params.filter_metadata,
                    )
                )
            finally:
                DEGRADED.reset(mark)
            syn_cfg = SynthesizerConfig(max_context_tokens=params.max_context_tokens)
            syn = PromptSynthesizer(
                syn_cfg, compressor=active_compressor if params.compress_context else None
            )
            prompt = syn.synthesize(clean_q, search_out)
            messages = prompt.messages
            citations = [
                AnswerCitation(
                    index=c.index,
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    source_uri=c.source_uri,
                    title=c.title,
                    score=c.score,
                    reference=format_source_label(
                        chunk_id=c.chunk_id,
                        source_uri=c.source_uri,
                        title=c.title,
                        document_id=c.document_id,
                    ),
                )
                for c in prompt.citations
            ]
            context_tokens = prompt.context_tokens
            total_found = search_out.total_found
        else:
            messages = [
                {"role": "system", "content": "Responda de forma clara e objetiva em pt-BR."},
                {"role": "user", "content": clean_q},
            ]
            citations, context_tokens, total_found = [], 0, 0

        streamed = 0
        if params.stream:
            parts: list[str] = []
            async for delta in llm.stream_chat(messages, model=params.model):
                parts.append(delta)
                streamed += 1
                await _emit_token(on_token, delta)
            answer_text = "".join(parts).strip()
        else:
            reply = await llm.chat(messages, model=params.model)
            answer_text = sanitize_text(str(reply.content)).strip()

        if not answer_text:
            raise BrainRouterError(
                "geração SSE retornou resposta vazia", code="gateway_error", http_status=502
            )

        annotated_out = active_annotator.annotate(answer_text, citations) if citations else None
        final_answer = (
            annotated_out.text
            if (params.annotate_citations and annotated_out is not None)
            else answer_text
        )
        cited_indices = [c.index for c in annotated_out.cited] if annotated_out is not None else []
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        return GenerateRagAnswerOutput(
            query=clean_q,
            answer=final_answer,
            annotated_answer=annotated_out.text if annotated_out is not None else None,
            route=route_label,
            used_rag=used_rag,
            model=params.model,
            citations=citations,
            cited_indices=cited_indices,
            tokens_streamed=streamed,
            context_tokens=context_tokens,
            total_found=total_found,
            execution_time_ms=elapsed,
        )

    return generate


def generate_rag_answer_handler(handler: GenerateAnswerHandler) -> GenerateAnswerHandler:
    """Adapta `GenerateAnswerHandler` ao `FastMCPServer` com `@timed` e mascaramento seguro."""

    @timed("mcp.generate_rag_answer")
    async def handle(params: GenerateRagAnswerInput) -> GenerateRagAnswerOutput:
        try:
            return await handler(params)
        except BrainRouterError:
            raise
        except Exception as exc:
            log.exception("mcp.generate_rag_answer_error", error=type(exc).__name__)
            raise BrainRouterError(
                "erro interno ao gerar resposta RAG",
                code="internal_error",
                http_status=500,
            ) from None

    return handle


def register_generate_rag_answer(
    server: FastMCPServer,
    *,
    search: SearchHandler,
    llm: AnswerGenerator,
    router: SemanticRouter | None = None,
    compressor: ContextCompressor | None = None,
    annotator: CitationAnnotator | None = None,
    on_token: TokenCallback | None = None,
    name: str = GENERATE_RAG_ANSWER_TOOL,
    description: str = GENERATE_RAG_ANSWER_DESCRIPTION,
) -> None:
    """Registra a tool `generate_rag_answer` no servidor `FastMCPServer`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name da tool MCP não pode ser vazio")
    handler = rag_answer_handler(
        search=search,
        llm=llm,
        router=router,
        compressor=compressor,
        annotator=annotator,
        on_token=on_token,
    )
    server.register_tool(
        name=name,
        description=description,
        input_model=GenerateRagAnswerInput,
        handler=generate_rag_answer_handler(handler),
    )
