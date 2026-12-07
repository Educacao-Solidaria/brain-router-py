"""Testes unitários da expansão semântica de consultas (`app.search.expansion`)."""

import pytest

from app.clients.interfaces import BaseEmbeddingClient
from app.schemas import Chunk
from app.schemas.mcp import HybridSearchInput
from app.search import HybridSearchPipeline, QueryExpander, expand_query
from app.storage.interfaces import InMemoryVectorStore


def test_expands_accents_technical_synonyms_and_respects_bounds() -> None:
    res = expand_query("Matrícula e autenticação")
    assert res.original == "Matrícula e autenticação"
    assert "inscricao" in res.terms_added
    assert "token" in res.terms_added
    assert "Matrícula" in res.synonyms_by_term and "autenticação" in res.synonyms_by_term
    assert "inscricao e autenticação" in res.variants
    assert res.lexical_query.startswith("Matrícula e autenticação ")

    capped = QueryExpander(max_synonyms_per_term=1, max_expanded_terms=2).expand(
        "matrícula bolsa frequência"
    )
    assert len(capped.terms_added) == 2
    assert len(capped.synonyms_by_term["matrícula"]) == 1


def test_preserves_quotes_negations_and_blank_or_invalid_inputs() -> None:
    empty = expand_query("  \u200b ")
    assert empty.original == "" and empty.terms_added == () and empty.variants == ()

    res = expand_query('"matrícula presencial" bolsa -fies')
    assert "matrícula" not in res.synonyms_by_term
    assert "fies" not in res.terms_added
    assert "auxilio" in res.terms_added

    custom = QueryExpander(
        {"rag": ["hybrid search"]}, merge_defaults=False, max_synonyms_per_term=2
    )
    out = custom.expand("rag matrícula")
    assert out.terms_added == ("hybrid search",)

    with pytest.raises(ValueError):
        QueryExpander(max_synonyms_per_term=0)
    with pytest.raises(ValueError):
        QueryExpander(max_expanded_terms=-1)
    with pytest.raises(TypeError, match="str"):
        custom.expand(123)  # type: ignore[arg-type]


async def test_hybrid_pipeline_with_query_expander_increases_lexical_recall() -> None:
    class _ZeroEmb(BaseEmbeddingClient):
        def __init__(self) -> None:
            self.queries: list[str] = []

        @property
        def dimension(self) -> int:
            return 2

        async def embed_query(self, text: str) -> list[float]:
            self.queries.append(text)
            return [1.0, 0.0]

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    store = InMemoryVectorStore()
    await store.add_chunks(
        "default",
        [
            Chunk(
                id="exact",
                document_id="d1",
                content="Guia de bolsa integral.",
                embedding=[0.0, 1.0],
            ),
            Chunk(
                id="syn",
                document_id="d2",
                content="Solicitação de auxilio estudantil.",
                embedding=[0.0, 1.0],
            ),
        ],
    )
    emb = _ZeroEmb()
    pipe = HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=emb,
        expander=QueryExpander(max_synonyms_per_term=2),
        expansion_weight=0.5,
    )
    out = await pipe(HybridSearchInput(query="bolsa", top_k=5, alpha=0.0))
    assert [r.chunk.id for r in out.results] == ["exact", "syn"]
    assert emb.queries == []  # alpha=0 não vetoriza

    # Na busca híbrida, embed_query recebe a pergunta original (sem ruído de expansão)
    hybrid = await pipe(HybridSearchInput(query="bolsa", top_k=5, alpha=0.5))
    assert emb.queries == ["bolsa"]
    assert {r.chunk.id for r in hybrid.results} == {"exact", "syn"}

    with pytest.raises(ValueError, match="expansion_weight"):
        HybridSearchPipeline(
            vector_store=store, text_search=store, embedder=emb, expansion_weight=1.5
        )
