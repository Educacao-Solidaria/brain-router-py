"""Roteador semântico de intenção para decidir entre busca RAG e resposta direta ao LLM."""

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.clients.interfaces import BaseEmbeddingClient
from app.errors.exceptions import EmbeddingServiceError
from app.log import get_logger
from app.sanitize import sanitize_text

log = get_logger(__name__)

RouteTarget = Literal["rag", "direct_llm"]
IntentCategory = Literal[
    "knowledge_lookup",
    "document_reference",
    "chitchat",
    "general_reasoning",
    "clarification",
]

_DOC_RAW = (
    "edital|documento|documentos|regimento|manual|regulamento|politica|estatuto|guia|faq|"
    "documentacao|arquivo|norma|artigo|clausula|contrato|anexo|pdf|base"
)
_DOMAIN_RAW = (
    "matricula|inscricao|rematricula|bolsa|auxilio|subsidio|financiamento|fies|prouni|"
    "mensalidade|frequencia|presenca|faltas|avaliacao|prova|nota|certificado|diploma|"
    "historico|graduacao|ead|docente|professor|discente|aluno|estudante|secretaria|campus|"
    "calendario|prazo|biblioteca|transporte|rag|embedding|vetor|rerank|cache|latencia|sla|"
    "mcp|api|endpoint|postgres|pgvector|gateway|token|auth|chunk"
)
_CHITCHAT_RAW = (
    "oi|ola|bom dia|boa tarde|boa noite|tudo bem|como vai|obrigado|obrigada|valeu|"
    "tchau|ate logo|hello|hi|thanks|thank you|bye"
)
_DIRECT_RAW = (
    "traduza|traduzir|reescreva|reescrever|corrija|corrigir|gramatica|piada|poema|"
    "calcule|resolva a equacao|escreva um email"
)
_QUESTION_RAW = (
    "qual|quais|quando|onde|como|quanto|quem|o que|me diga|me explique|liste|"
    "busque|procure|encontre|what|when|where|how|who"
)
_DOC_TERMS = frozenset(_DOC_RAW.split("|"))
_DOMAIN_TERMS = frozenset(_DOMAIN_RAW.split("|"))
_CHITCHAT_PHRASES = tuple(_CHITCHAT_RAW.split("|"))
_DIRECT_TASKS = tuple(_DIRECT_RAW.split("|"))
_QUESTION_STARTS = tuple(_QUESTION_RAW.split("|"))
_DEFAULT_RAG_PROTOTYPES = (
    "Qual o prazo de matrícula e quais documentos levar à secretaria?",
    "Segundo o edital do ProUni e FIES, quem tem direito à bolsa?",
    "Como funciona a busca híbrida no endpoint /api/v1/search e pgvector?",
)
_DEFAULT_DIRECT_PROTOTYPES = (
    "Oi, tudo bem? Bom dia!",
    "Muito obrigado pela ajuda, até logo.",
    "Traduza esta frase para inglês e corrija a gramática.",
)
_MATH_RE = re.compile(r"^\s*\d+(?:\.\d+)?(?:\s*[+\-*/^%]\s*\d+(?:\.\d+)?)+\s*[=?]*\s*$")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Configuração de limiares, peso semântico e vocabulário do roteador."""

    rag_threshold: float = 0.45
    semantic_weight: float = 0.5
    default_to_rag_on_ambiguous: bool = True
    domain_keywords: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for val, name in (
            (self.rag_threshold, "rag_threshold"),
            (self.semantic_weight, "semantic_weight"),
        ):
            if (
                not isinstance(val, int | float)
                or type(val) is bool
                or not math.isfinite(val)
                or not 0.0 <= float(val) <= 1.0
            ):
                raise ValueError(f"{name} deve estar em [0.0, 1.0], veio {val!r}")


class RouteDecision(BaseModel):
    """Decisão estruturada de roteamento pronta para MCP (`route_query`) e pipelines."""

    query: str
    route: RouteTarget
    needs_rag: bool
    intent: IntentCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    rag_score: float = Field(..., ge=0.0, le=1.0)
    reason: str
    matched_signals: tuple[str, ...] = ()
    suggested_top_k: int | None = None


class SemanticRouter:
    """Classifica consultas entre recuperação na base (`rag`) e envio direto (`direct_llm`)."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        *,
        embedder: BaseEmbeddingClient | None = None,
        rag_prototypes: Sequence[str] = _DEFAULT_RAG_PROTOTYPES,
        direct_prototypes: Sequence[str] = _DEFAULT_DIRECT_PROTOTYPES,
    ) -> None:
        self.config = config if config is not None else RouterConfig()
        self._embedder = embedder
        self._domain = _DOMAIN_TERMS | {
            w
            for kw in self.config.domain_keywords
            if (clean := _fold(sanitize_text(kw)).strip())
            for w in _WORD_RE.findall(clean)
        }
        self._rag_texts = tuple(t for t in rag_prototypes if t.strip())
        self._direct_texts = tuple(t for t in direct_prototypes if t.strip())
        self._proto_vecs: tuple[list[list[float]], list[list[float]]] | None = None

    def _lexical_score(self, clean: str) -> tuple[float, IntentCategory, list[str]]:
        folded = _fold(clean)
        words = set(_WORD_RE.findall(folded))
        signals: list[str] = []

        if _MATH_RE.fullmatch(folded):
            return 0.05, "general_reasoning", ["math_expression"]

        doc_hits = sorted(words & _DOC_TERMS)
        dom_hits = sorted(words & self._domain)
        if doc_hits:
            signals.extend(f"doc:{w}" for w in doc_hits[:3])
        if dom_hits:
            signals.extend(f"domain:{w}" for w in dom_hits[:4])
        if "/" in clean or re.search(r"\b[A-Z]{2,}-\d+\b", clean):
            signals.append("entity_or_path")

        has_chitchat = any(
            folded == p or folded.startswith(f"{p} ") or f" {p}" in folded
            for p in _CHITCHAT_PHRASES
        )
        has_direct_task = any(p in folded for p in _DIRECT_TASKS)
        is_question = clean.endswith("?") or any(
            folded == p or folded.startswith(f"{p} ") for p in _QUESTION_STARTS
        )

        if has_chitchat and not (doc_hits or dom_hits):
            return 0.08, "chitchat", ["chitchat"]
        if has_direct_task and not (doc_hits or dom_hits):
            return 0.15, "general_reasoning", ["direct_task"]

        score = 0.25 if self.config.default_to_rag_on_ambiguous else 0.15
        if doc_hits:
            score += min(0.55, 0.35 + 0.10 * (len(doc_hits) - 1))
        if dom_hits:
            score += min(0.55, 0.32 + 0.08 * (len(dom_hits) - 1))
        if "entity_or_path" in signals:
            score += 0.20
        if is_question:
            signals.append("question_form")
            score += (
                0.20 if (doc_hits or dom_hits or self.config.default_to_rag_on_ambiguous) else 0.05
            )

        score = min(1.0, max(0.0, score))
        if doc_hits:
            intent: IntentCategory = "document_reference"
        elif dom_hits or score >= self.config.rag_threshold:
            intent = "knowledge_lookup"
        else:
            intent = "general_reasoning"
        return score, intent, signals

    async def _semantic_score(self, clean: str) -> float | None:
        if self._embedder is None or not (self._rag_texts and self._direct_texts):
            return None
        try:
            if self._proto_vecs is None:
                n = len(self._rag_texts)
                all_vecs = await self._embedder.embed_documents(
                    [*self._rag_texts, *self._direct_texts]
                )
                self._proto_vecs = (all_vecs[:n], all_vecs[n:])
            q_vec = await self._embedder.embed_query(clean)
        except EmbeddingServiceError as exc:
            log.warning("semantic_router.embedding_fallback", reason=exc.message)
            return None
        rag_vecs, dir_vecs = self._proto_vecs
        sim_rag = max(_cosine(q_vec, v) for v in rag_vecs)
        sim_dir = max(_cosine(q_vec, v) for v in dir_vecs)
        return min(1.0, max(0.0, 0.5 + 0.5 * (sim_rag - sim_dir)))

    def _build_decision(
        self, clean: str, score: float, intent: IntentCategory, signals: list[str]
    ) -> RouteDecision:
        thr = self.config.rag_threshold
        needs_rag = score >= thr
        route: RouteTarget = "rag" if needs_rag else "direct_llm"
        margin = abs(score - thr) / max(thr, 1.0 - thr, 1e-9)
        confidence = round(min(1.0, max(0.5, 0.5 + 0.5 * margin)), 4)
        reason = (
            f"Consulta requer busca na base ({', '.join(signals) or 'ambiguidade segura'})"
            if needs_rag
            else f"Consulta dispensando RAG ({', '.join(signals) or 'sem sinais de domínio'})"
        )
        return RouteDecision(
            query=clean,
            route=route,
            needs_rag=needs_rag,
            intent="knowledge_lookup" if (needs_rag and intent == "general_reasoning") else intent,
            confidence=confidence,
            rag_score=round(score, 4),
            reason=reason,
            matched_signals=tuple(signals),
            suggested_top_k=5 if needs_rag else None,
        )

    def classify_sync(self, query: str) -> RouteDecision:
        """Classificação léxico-estrutural determinística sem I/O de embeddings."""
        if not isinstance(query, str):
            raise TypeError(f"query deve ser str, veio {type(query).__name__}")
        clean = sanitize_text(query).strip()
        if not clean:
            return RouteDecision(
                query="",
                route="direct_llm",
                needs_rag=False,
                intent="clarification",
                confidence=1.0,
                rag_score=0.0,
                reason="Consulta vazia ou composta apenas por caracteres invisíveis.",
            )
        score, intent, signals = self._lexical_score(clean)
        return self._build_decision(clean, score, intent, signals)

    async def route(self, query: str) -> RouteDecision:
        """Classifica a consulta combinando sinais léxicos e similaridade semântica."""
        base = self.classify_sync(query)
        if not base.query or self._embedder is None:
            return base
        sem = await self._semantic_score(base.query)
        if sem is None:
            return base
        lex_score, intent, signals = self._lexical_score(base.query)
        w = self.config.semantic_weight
        combined = min(1.0, max(0.0, w * sem + (1.0 - w) * lex_score))
        return self._build_decision(base.query, combined, intent, [*signals, f"semantic:{sem:.2f}"])

    async def should_use_rag(self, query: str) -> bool:
        return (await self.route(query)).needs_rag

    async def __call__(self, query: str) -> RouteDecision:
        return await self.route(query)


async def route_query(query: str, *, router: SemanticRouter | None = None) -> RouteDecision:
    """Atalho funcional para rotear uma consulta com `SemanticRouter` padrão."""
    return await (router if router is not None else SemanticRouter()).route(query)
