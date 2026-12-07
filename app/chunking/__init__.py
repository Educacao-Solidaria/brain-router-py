"""Chunking de texto para indexação: parágrafos, sentenças pt-BR, Markdown e sobreposição."""

from app.chunking.markdown import chunk_markdown
from app.chunking.semantic import TokenCounter, chunk_text, count_words
from app.chunking.sentences import ABBREVIATIONS, Span, split_paragraphs, split_sentences

__all__ = [
    "ABBREVIATIONS",
    "Span",
    "TokenCounter",
    "chunk_markdown",
    "chunk_text",
    "count_words",
    "split_paragraphs",
    "split_sentences",
]
