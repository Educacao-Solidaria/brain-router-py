"""Módulo do servidor FastMCP para ferramentas do ecossistema RAG."""

from app.mcp.server import FastMCPServer, ToolRegistration
from app.mcp.tools import (
    HYBRID_SEARCH_DESCRIPTION,
    HYBRID_SEARCH_TOOL,
    hybrid_search_handler,
    register_hybrid_search,
)

__all__ = [
    "FastMCPServer",
    "HYBRID_SEARCH_DESCRIPTION",
    "HYBRID_SEARCH_TOOL",
    "ToolRegistration",
    "hybrid_search_handler",
    "register_hybrid_search",
]
