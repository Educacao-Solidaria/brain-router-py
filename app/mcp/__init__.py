"""Módulo do servidor FastMCP para ferramentas do ecossistema RAG."""

from app.mcp.server import FastMCPServer, ToolRegistration
from app.mcp.tools import (
    HYBRID_SEARCH_DESCRIPTION,
    HYBRID_SEARCH_TOOL,
    INDEX_DOCUMENT_DESCRIPTION,
    INDEX_DOCUMENT_TOOL,
    hybrid_search_handler,
    index_document_handler,
    register_hybrid_search,
    register_index_document,
    vector_index_handler,
)
from app.mcp.transport import (
    create_mcp_sse_app,
    dispatch_jsonrpc_message,
    serve_sse,
    serve_stdio,
)

__all__ = [
    "FastMCPServer",
    "HYBRID_SEARCH_DESCRIPTION",
    "HYBRID_SEARCH_TOOL",
    "INDEX_DOCUMENT_DESCRIPTION",
    "INDEX_DOCUMENT_TOOL",
    "ToolRegistration",
    "create_mcp_sse_app",
    "dispatch_jsonrpc_message",
    "hybrid_search_handler",
    "index_document_handler",
    "register_hybrid_search",
    "register_index_document",
    "serve_sse",
    "serve_stdio",
    "vector_index_handler",
]
