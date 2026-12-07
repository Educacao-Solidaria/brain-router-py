"""Testes unitários do roteador semântico de intenção (`app.search.router`)."""

import json

import pytest

from app.clients.interfaces import BaseEmbeddingClient
from app.errors.exceptions import EmbeddingServiceError
from app.search import (
    RouteDecision,
    RouterConfig,
    SemanticRouter,
    route_query,
)


class _FakeTopicEmbedder(BaseEmbeddingClient):
    dimension = 3

    def __init__(self, *, fail_query: bool = False) -> None:
        self.fail_query = fail_query

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        if any(k in low for k in ("matrícula", "edital", "pgvector", "trancamento", "bolsa")):
            return [1.0, 0.0, 0.0]
        if any(k in low for k in ("oi", "obrigado", "traduza", "bom dia", "piada")):
            return [0.0, 1.0, 0.0]
        return [0.7, 0.7, 0.0]

    async def embed_query(self, text: str) -> list[float]:
        if self.fail_query:
            raise EmbeddingServiceError("upstream down")
        return self._vec(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def test_router_config_validation_and_empty_or_invalid_inputs() -> None:
    for kw in (
        {"rag_threshold": -0.1},
        {"rag_threshold": 1.1},
        {"semantic_weight": float("nan")},
        {"semantic_weight": True},
    ):
        with pytest.raises(ValueError):
            RouterConfig(**kw)

    router = SemanticRouter()
    with pytest.raises(TypeError, match="str"):
        router.classify_sync(123)  # type: ignore[arg-type]

    empty = router.classify_sync(" \u200b \x00 ")
    assert empty.route == "direct_llm" and empty.needs_rag is False
    assert empty.intent == "clarification" and empty.confidence == 1.0


@pytest.mark.parametrize(
    ("query", "expected_route", "expected_intent"),
    [
        ("Oi, tudo bem?", "direct_llm", "chitchat"),
        ("Bom dia! Muito obrigado pela ajuda.", "direct_llm", "chitchat"),
        ("12 * 15 + 3?", "direct_llm", "general_reasoning"),
        ("Traduza esta frase e corrija a gramática.", "direct_llm", "general_reasoning"),
        ("Quando abre a matrícula e quais documentos levar?", "rag", "document_reference"),
        ("Segundo o edital do ProUni, qual o prazo da bolsa?", "rag", "document_reference"),
        ("Como funciona o endpoint /api/v1/search no brain-router?", "rag", "knowledge_lookup"),
        ("Qual a latência máxima de SLA configurada?", "rag", "knowledge_lookup"),
        ("Regras?", "rag", "knowledge_lookup"),
    ],
)
def test_lexical_intent_classification_decisions(
    query: str, expected_route: str, expected_intent: str
) -> None:
    decision = SemanticRouter().classify_sync(query)
    assert isinstance(decision, RouteDecision)
    assert decision.route == expected_route
    assert decision.needs_rag is (expected_route == "rag")
    assert decision.intent == expected_intent
    assert 0.5 <= decision.confidence <= 1.0
    assert (
        (decision.suggested_top_k == 5)
        if decision.needs_rag
        else (decision.suggested_top_k is None)
    )
    assert json.loads(decision.model_dump_json())["route"] == expected_route


async def test_semantic_embedding_blending_custom_keywords_and_fallback() -> None:
    # Semântica por embedding promove consulta sem palavras-chave da tabela léxica ("trancamento")
    sem_router = SemanticRouter(
        RouterConfig(rag_threshold=0.5, semantic_weight=0.75, default_to_rag_on_ambiguous=False),
        embedder=_FakeTopicEmbedder(),
    )
    rag_res = await sem_router("Qual o procedimento institucional para trancamento?")
    assert rag_res.route == "rag" and rag_res.needs_rag is True
    assert any(s.startswith("semantic:") for s in rag_res.matched_signals)

    direct_res = await sem_router.route("Conte uma piada curta")
    assert (
        direct_res.route == "direct_llm"
        and await sem_router.should_use_rag("Conte uma piada") is False
    )

    # Vocabulário customizado de domínio via RouterConfig.domain_keywords
    custom = SemanticRouter(
        RouterConfig(domain_keywords=("merenda",), default_to_rag_on_ambiguous=False)
    )
    assert (await route_query("Cardápio da merenda", router=custom)).route == "rag"
    assert (await custom.route("Explique fotossíntese")).route == "direct_llm"

    # Falha no provedor de embeddings degrada com segurança para o classificador léxico
    resilient = SemanticRouter(embedder=_FakeTopicEmbedder(fail_query=True))
    fb = await resilient.route("Quando abre a matrícula?")
    assert fb.route == "rag" and fb.needs_rag is True
