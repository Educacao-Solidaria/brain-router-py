"""Expansão semântica determinística de consultas com sinônimos técnicos e educacionais.

Enriquece termos da query com sinônimos afins (ignorando acentos, termos entre aspas e
negações `-termo`) para ampliar o recall léxico mantendo a intenção original da pergunta.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from app.sanitize import sanitize_text

_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("matricula", "inscricao", "rematricula", "ingresso"),
    ("bolsa", "auxilio", "subsidio", "financiamento", "fies", "prouni"),
    ("frequencia", "presenca", "assiduidade", "faltas"),
    ("avaliacao", "prova", "exame", "nota"),
    ("certificado", "diploma", "historico", "declaracao"),
    ("graduacao", "faculdade", "bacharelado", "licenciatura"),
    ("ead", "remoto", "online", "distancia"),
    ("docente", "professor", "instrutor"),
    ("discente", "aluno", "estudante"),
    ("rag", "recuperacao", "retrieval"),
    ("embedding", "vetor", "vetorial"),
    ("rerank", "reordenacao", "reranking"),
    ("cache", "memorizacao", "ttl"),
    ("latencia", "atraso", "throughput"),
    ("autenticacao", "auth", "token", "jwt", "credencial"),
    ("erro", "falha", "excecao"),
    ("banco", "database", "postgres", "sql"),
    ("mcp", "ferramenta", "tool"),
    ("api", "endpoint", "rest", "http"),
    ("chunk", "fragmento", "trecho"),
)

_TOKEN_RE = re.compile(r'"[^"]*"|-?\b[^\s"]+\b')


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def build_default_thesaurus() -> dict[str, tuple[str, ...]]:
    """Constrói mapa simétrico termo -> sinônimos a partir de `_SYNONYM_GROUPS`."""
    mapping: dict[str, list[str]] = {}
    for group in _SYNONYM_GROUPS:
        folded = [_fold(item) for item in group]
        for term in folded:
            bucket = mapping.setdefault(term, [])
            for other in folded:
                if other != term and other not in bucket:
                    bucket.append(other)
    return {k: tuple(v) for k, v in mapping.items()}


DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = build_default_thesaurus()


@dataclass(frozen=True, slots=True)
class ExpandedQuery:
    """Resultado da expansão semântica de uma consulta."""

    original: str
    terms_added: tuple[str, ...]
    synonyms_by_term: dict[str, tuple[str, ...]]
    lexical_query: str
    variants: tuple[str, ...]


class QueryExpander:
    """Expande termos de consulta usando sinônimos técnicos e educacionais."""

    def __init__(
        self,
        synonyms: Mapping[str, Iterable[str]] | None = None,
        *,
        merge_defaults: bool = True,
        max_synonyms_per_term: int = 3,
        max_expanded_terms: int = 6,
    ) -> None:
        if type(max_synonyms_per_term) is not int or max_synonyms_per_term < 1:
            raise ValueError(
                f"max_synonyms_per_term deve ser inteiro >= 1, veio {max_synonyms_per_term!r}"
            )
        if type(max_expanded_terms) is not int or max_expanded_terms < 1:
            raise ValueError(
                f"max_expanded_terms deve ser inteiro >= 1, veio {max_expanded_terms!r}"
            )
        base: dict[str, list[str]] = (
            {k: list(v) for k, v in DEFAULT_SYNONYMS.items()} if merge_defaults else {}
        )
        if synonyms:
            for raw_term, raw_syns in synonyms.items():
                key = _fold(sanitize_text(raw_term)).strip()
                if not key:
                    continue
                bucket = base.setdefault(key, [])
                for syn in raw_syns:
                    clean_syn = sanitize_text(syn).strip()
                    if clean_syn and _fold(clean_syn) != key and clean_syn not in bucket:
                        bucket.append(clean_syn)
        self._synonyms = {k: tuple(v) for k, v in base.items() if v}
        self.max_synonyms_per_term = max_synonyms_per_term
        self.max_expanded_terms = max_expanded_terms

    def expand(self, query: str) -> ExpandedQuery:
        """Retorna a query original enriquecida com sinônimos e variantes de busca."""
        if not isinstance(query, str):
            raise TypeError(f"query deve ser str, veio {type(query).__name__}")
        clean = sanitize_text(query).strip()
        if not clean:
            return ExpandedQuery("", (), {}, "", ())

        raw_tokens = _TOKEN_RE.findall(clean)
        negated = {_fold(tok[1:]) for tok in raw_tokens if tok.startswith("-") and len(tok) > 1}
        present = {_fold(tok) for tok in raw_tokens if not tok.startswith(('"', "-"))}

        added: list[str] = []
        seen_folded = set(present) | negated
        by_term: dict[str, tuple[str, ...]] = {}
        variants: list[str] = [clean]

        for tok in raw_tokens:
            if tok.startswith(('"', "-")):
                continue
            key = _fold(tok)
            if key in by_term or key not in self._synonyms:
                continue
            chosen: list[str] = []
            for syn in self._synonyms[key]:
                if (
                    len(added) >= self.max_expanded_terms
                    or len(chosen) >= self.max_synonyms_per_term
                ):
                    break
                sf = _fold(syn)
                if sf in seen_folded:
                    continue
                seen_folded.add(sf)
                chosen.append(syn)
                added.append(syn)
                variant = re.sub(rf"\b{re.escape(tok)}\b", syn, clean, count=1)
                if variant not in variants:
                    variants.append(variant)
            if chosen:
                by_term[tok] = tuple(chosen)

        lexical = f"{clean} {' '.join(added)}" if added else clean
        return ExpandedQuery(
            original=clean,
            terms_added=tuple(added),
            synonyms_by_term=by_term,
            lexical_query=lexical,
            variants=tuple(variants),
        )


def expand_query(query: str, *, max_synonyms_per_term: int = 3) -> ExpandedQuery:
    """Atalho funcional usando `QueryExpander` com o dicionário padrão."""
    return QueryExpander(max_synonyms_per_term=max_synonyms_per_term).expand(query)
