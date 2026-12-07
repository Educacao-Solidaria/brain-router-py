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

__all__ = [
    "FastMCPServer",
    "HYBRID_SEARCH_DESCRIPTION",
    "HYBRID_SEARCH_TOOL",
    "INDEX_DOCUMENT_DESCRIPTION",
    "INDEX_DOCUMENT_TOOL",
    "ToolRegistration",
    "hybrid_search_handler",
    "index_document_handler",
    "register_hybrid_search",
    "register_index_document",
    "vector_index_handler",
]
