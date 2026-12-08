"""Documentação OpenAPI/Swagger da API HTTP v1: descrições, exemplos e headers do contrato.

O FastAPI gera o schema a partir das rotas e dos modelos Pydantic; o que ele não vê, este módulo
completa (contrato em `docs/api-v1.md`): o header `X-Request-Id` aceito e devolvido em toda
resposta, o `X-Search-Degraded` da busca em modo degradado, os erros do envelope com código e
exemplo (413/422/429/503), o `Retry-After` do 429, o corpo JSON (não SSE) dos erros do stream e
o formato dos eventos `result`/`done`/`error` do `text/event-stream`.

A UI interativa fica em `/docs` (Swagger UI) e `/redoc`, com o schema em `/openapi.json`;
`create_app(docs=False)` desliga as três.
"""

from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from app.api.middleware import REQUEST_ID_HEADER
from app.search.fallback import DEGRADED_HEADER

API_PREFIX = "/api/v1/"
REQUEST_ID_PATTERN = r"^[A-Za-z0-9._:-]{1,128}$"

API_DESCRIPTION = """\
API HTTP v1 do RAG híbrido (busca densa + full-text com fusão RRF), alternativa às tools MCP.

- **Content-Type**: `application/json` obrigatório; corpo até 2 MiB (`413 payload_too_large`).
- **Erros**: sempre `{"error": {"code": str, "message": str}}`, inclusive validação (422).
- **Rastreio**: `X-Request-Id` (`[A-Za-z0-9._:-]{1,128}`) é aceito e devolvido; inválido ou
  ausente, o servidor gera um id novo.
- **Stream**: `POST /api/v1/search/stream` responde `text/event-stream` com eventos `result`,
  `done` e `error`.
"""

TAGS: list[dict[str, str]] = [
    {"name": "busca", "description": "Busca híbrida (densa + full-text, fusão RRF)."},
    {"name": "indexação", "description": "Ingestão: limpeza, chunking e gravação dos chunks."},
    {"name": "saúde", "description": "Sondas de prontidão das dependências."},
]

# (caminho, método) → metadados da operação na UI.
ROUTE_DOCS: dict[tuple[str, str], dict[str, Any]] = {
    ("/api/v1/search", "post"): {
        "tags": ["busca"],
        "operationId": "hybridSearch",
        "summary": "Busca híbrida",
        "description": "Devolve os `top_k` chunks mais relevantes, ordenados por `rank` (RRF). "
        "`alpha` pondera a busca densa (1.0) contra a full-text (0.0).",
    },
    ("/api/v1/search/stream", "post"): {
        "tags": ["busca"],
        "operationId": "hybridSearchStream",
        "summary": "Busca híbrida em stream (SSE)",
        "description": "Mesma busca, um evento `result` por chunk (em ordem de `rank`) e um "
        "`done` no fim. Falha depois do 200 vira evento `error` com o envelope; antes dele, "
        "sai como erro HTTP JSON.",
    },
    ("/api/v1/index", "post"): {
        "tags": ["indexação"],
        "operationId": "indexDocument",
        "summary": "Indexa um documento",
        "description": "Limpa, divide em chunks (`chunk_size`/`chunk_overlap` em tokens) e grava "
        "o documento do tenant.",
    },
    ("/healthz", "get"): {
        "tags": ["saúde"],
        "operationId": "healthz",
        "summary": "Saúde do serviço",
        "description": "`200` com `ok`/`degraded`; `503` com `unavailable` e o mesmo corpo.",
    },
}

REQUEST_EXAMPLES: dict[str, dict[str, Any]] = {
    "/api/v1/search": {"query": "prazo de matrícula", "top_k": 5, "alpha": 0.5},
    "/api/v1/search/stream": {"query": "prazo de matrícula", "top_k": 3, "alpha": 0.5},
    "/api/v1/index": {
        "title": "Guia do aluno",
        "content": "A matrícula vai de 1 a 15 de março, pelo portal do aluno.",
        "source_uri": "file:///docs/guia.md",
        "tenant_id": "default",
        "chunk_size": 500,
        "chunk_overlap": 50,
    },
}

_GENERIC: dict[str, tuple[str, str]] = {
    "4XX": ("not_found", "rota inexistente"),
    "5XX": ("internal_error", "erro interno do servidor"),
}
_ERRORS: dict[str, tuple[str, str, str]] = {
    "413": ("Corpo acima de 2 MiB.", "payload_too_large", "corpo do pedido grande demais"),
    "422": ("Corpo inválido.", "validation_error", "query: campo obrigatório"),
    "429": ("Limite de pedidos.", "rate_limited", "pedidos demais deste cliente"),
    "503": ("Backend indisponível.", "backend_unavailable", "a busca não está configurada"),
}

_STREAM_DONE = {
    "type": "object",
    "required": ["total_found", "execution_time_ms"],
    "properties": {
        "total_found": {"type": "integer", "minimum": 0},
        "execution_time_ms": {"type": "number", "minimum": 0},
    },
}

_STREAM_DESCRIPTION = (
    "Eventos SSE: `event: result` (`data` = `SearchResult`), `event: done` (`data` = "
    "`SearchStreamDone`) e `event: error` (`data` = `ErrorBody`). Comentário `: ping` a cada 15 s."
)


def _request_id_header() -> dict[str, Any]:
    return {
        "description": "Id de rastreio do pedido (o recebido, se válido, ou um gerado).",
        "schema": {"type": "string", "pattern": REQUEST_ID_PATTERN},
    }


def _error_content(code: str, message: str) -> dict[str, Any]:
    return {
        "application/json": {
            "schema": {"$ref": "#/components/schemas/ErrorBody"},
            "example": {"error": {"code": code, "message": message}},
        }
    }


def _enrich(schema: dict[str, Any]) -> dict[str, Any]:
    schema.setdefault("components", {}).setdefault("schemas", {})["SearchStreamDone"] = _STREAM_DONE
    for path, item in schema.get("paths", {}).items():
        for method, op in item.items():
            op.update(ROUTE_DOCS.get((path, method), {}))
            responses: dict[str, Any] = op.setdefault("responses", {})
            op.setdefault("parameters", []).append(
                {
                    "name": REQUEST_ID_HEADER,
                    "in": "header",
                    "required": False,
                    "description": "Id de rastreio propagado nos logs e devolvido na resposta.",
                    "schema": {"type": "string", "pattern": REQUEST_ID_PATTERN},
                }
            )
            for key, generic in _GENERIC.items():  # erro antes do 200 é JSON, também no stream
                if key in responses:
                    responses[key]["content"] = _error_content(*generic)
            if path.startswith(API_PREFIX):
                if (example := REQUEST_EXAMPLES.get(path)) is not None:
                    op["requestBody"]["content"]["application/json"]["example"] = example
                for status, (desc, code, message) in _ERRORS.items():
                    content = _error_content(code, message)
                    responses[status] = {"description": desc, "content": content}
                responses["429"]["headers"] = {
                    "Retry-After": {
                        "description": "Segundos até poder tentar de novo.",
                        "schema": {"type": "integer", "minimum": 1},
                    }
                }
            for resp in responses.values():
                resp.setdefault("headers", {})[REQUEST_ID_HEADER] = _request_id_header()
    search_ok = schema["paths"].get("/api/v1/search", {}).get("post", {}).get("responses", {})
    if "200" in search_ok:
        search_ok["200"]["headers"][DEGRADED_HEADER] = {
            "description": "Presente quando a busca caiu num modo degradado (ex.: só full-text).",
            "schema": {"type": "string"},
        }
    stream = schema["paths"].get("/api/v1/search/stream", {}).get("post", {}).get("responses", {})
    if "200" in stream:
        stream["200"]["description"] = _STREAM_DESCRIPTION
    return schema


def install_openapi(app: FastAPI) -> None:
    """Troca o gerador de schema do `app` pelo enriquecido (gerado uma vez e reaproveitado)."""

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            base = get_openapi(
                title=app.title,
                version=app.version,
                summary=app.summary,
                description=API_DESCRIPTION,
                routes=app.routes,
                tags=TAGS,
                openapi_version=app.openapi_version,
                separate_input_output_schemas=app.separate_input_output_schemas,
            )
            app.openapi_schema = _enrich(base)
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]
