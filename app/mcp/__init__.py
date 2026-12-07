"""Módulo do servidor FastMCP para ferramentas do ecossistema RAG."""

from app.mcp.prompts import (
    PROMPT_COMPARE_EVIDENCES,
    PROMPT_EXTRACT_FACTS,
    PROMPT_RAG_SYNTHESIS,
    format_evidence_blocks,
    register_default_prompts,
)
from app.mcp.server import FastMCPServer, PromptArgument, PromptRegistration, ToolRegistration
from app.mcp.tools import (
    DELETE_DOCUMENT_DESCRIPTION,
    DELETE_DOCUMENT_TOOL,
    HYBRID_SEARCH_DESCRIPTION,
    HYBRID_SEARCH_TOOL,
    INDEX_DOCUMENT_DESCRIPTION,
    INDEX_DOCUMENT_TOOL,
    delete_document_handler,
    hybrid_search_handler,
    index_document_handler,
    register_delete_document,
    register_hybrid_search,
    register_index_document,
    vector_delete_handler,
    vector_index_handler,
)
from app.mcp.transport import (
    create_mcp_sse_app,
    dispatch_jsonrpc_message,
    serve_sse,
    serve_stdio,
)

__all__ = [
    "DELETE_DOCUMENT_DESCRIPTION",
    "DELETE_DOCUMENT_TOOL",
    "FastMCPServer",
    "HYBRID_SEARCH_DESCRIPTION",
    "HYBRID_SEARCH_TOOL",
    "INDEX_DOCUMENT_DESCRIPTION",
    "INDEX_DOCUMENT_TOOL",
    "PROMPT_COMPARE_EVIDENCES",
    "PROMPT_EXTRACT_FACTS",
    "PROMPT_RAG_SYNTHESIS",
    "PromptArgument",
    "PromptRegistration",
    "ToolRegistration",
    "create_mcp_sse_app",
    "delete_document_handler",
    "dispatch_jsonrpc_message",
    "format_evidence_blocks",
    "hybrid_search_handler",
    "index_document_handler",
    "register_default_prompts",
    "register_delete_document",
    "register_hybrid_search",
    "register_index_document",
    "serve_sse",
    "serve_stdio",
    "vector_delete_handler",
    "vector_index_handler",
]
