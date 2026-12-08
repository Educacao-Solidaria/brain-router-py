"""Documentação OpenAPI/Swagger da API v1 (`app.api.openapi`): cobertura de rotas e modelos."""

from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.api import create_app
from app.api.app import SWAGGER_UI_PARAMETERS
from app.api.middleware import REQUEST_ID_HEADER
from app.api.openapi import REQUEST_EXAMPLES, REQUEST_ID_PATTERN, ROUTE_DOCS, TAGS
from app.schemas.mcp import HybridSearchInput, IndexDocumentInput
from app.search.fallback import DEGRADED_HEADER

API_ROUTES = [(p, "post") for p in ("/api/v1/search", "/api/v1/search/stream", "/api/v1/index")]
ALL_ROUTES = [*API_ROUTES, ("/healthz", "get")]
MODELS = {"HybridSearchInput", "HybridSearchOutput", "SearchResult", "Chunk", "IndexDocumentInput"}
MODELS |= {"IndexDocumentOutput", "HealthReport", "ErrorBody", "ErrorDetail", "SearchStreamDone"}


def client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


@pytest.fixture(scope="module")
def schema() -> dict[str, Any]:
    return create_app().openapi()


def _op(schema: dict[str, Any], path: str, method: str) -> dict[str, Any]:
    op: dict[str, Any] = schema["paths"][path][method]
    return op


def test_every_route_is_documented_with_tag_summary_and_unique_operation_id(
    schema: dict[str, Any],
) -> None:
    documented = {(p, m) for p, item in schema["paths"].items() for m in item}
    assert documented == set(ALL_ROUTES) == set(ROUTE_DOCS)
    tag_names = {t["name"] for t in TAGS}
    ids = [_op(schema, p, m)["operationId"] for p, m in ALL_ROUTES]
    assert len(set(ids)) == len(ids)
    for path, method in ALL_ROUTES:
        op = _op(schema, path, method)
        assert op["summary"] and op["description"], path
        assert set(op["tags"]) <= tag_names, path
    assert [t["name"] for t in schema["tags"]] == [t["name"] for t in TAGS]
    assert "X-Request-Id" in schema["info"]["description"]
    assert schema["info"]["title"] == "brain-router-py"


def test_every_response_model_is_a_component(schema: dict[str, Any]) -> None:
    assert set(schema["components"]["schemas"]) >= MODELS
    props = schema["components"]["schemas"]["HybridSearchInput"]["properties"]
    assert props["top_k"]["minimum"] == 1 and props["top_k"]["maximum"] == 50
    assert all(p.get("description") for p in props.values())  # todo parâmetro descrito
    ok = _op(schema, "/api/v1/search", "post")["responses"]["200"]
    assert ok["content"]["application/json"]["schema"]["$ref"].endswith("/HybridSearchOutput")
    created = _op(schema, "/api/v1/index", "post")["responses"]["201"]
    assert created["content"]["application/json"]["schema"]["$ref"].endswith("/IndexDocumentOutput")


@pytest.mark.parametrize(("path", "method"), ALL_ROUTES)
def test_request_id_header_on_request_and_every_response(
    schema: dict[str, Any], path: str, method: str
) -> None:
    op = _op(schema, path, method)
    params = [p for p in op["parameters"] if p["name"] == REQUEST_ID_HEADER]
    assert len(params) == 1 and params[0]["in"] == "header" and not params[0]["required"]
    assert params[0]["schema"]["pattern"] == REQUEST_ID_PATTERN
    for status, resp in op["responses"].items():
        assert REQUEST_ID_HEADER in resp["headers"], (path, status)


@pytest.mark.parametrize(("path", "method"), API_ROUTES)
def test_api_errors_documented_with_envelope_examples(
    schema: dict[str, Any], path: str, method: str
) -> None:
    responses = _op(schema, path, method)["responses"]
    codes = {"413": "payload_too_large", "422": "validation_error", "429": "rate_limited"}
    codes["503"] = "backend_unavailable"
    for status, code in codes.items():
        content = responses[status]["content"]["application/json"]
        assert content["schema"]["$ref"].endswith("/ErrorBody")
        assert content["example"]["error"]["code"] == code
    assert "Retry-After" in responses["429"]["headers"]
    for key in ("4XX", "5XX"):  # o erro antes do stream começar também é JSON
        assert set(responses[key]["content"]) == {"application/json"}


@pytest.mark.parametrize(
    ("path", "model"),
    [
        ("/api/v1/search", HybridSearchInput),
        ("/api/v1/search/stream", HybridSearchInput),
        ("/api/v1/index", IndexDocumentInput),
    ],
)
def test_request_examples_are_valid_inputs(
    schema: dict[str, Any], path: str, model: type[HybridSearchInput | IndexDocumentInput]
) -> None:
    example = _op(schema, path, "post")["requestBody"]["content"]["application/json"]["example"]
    assert example == REQUEST_EXAMPLES[path]
    model.model_validate(example)


def test_search_degraded_header_and_stream_events(schema: dict[str, Any]) -> None:
    ok = _op(schema, "/api/v1/search", "post")["responses"]["200"]
    assert DEGRADED_HEADER in ok["headers"]
    stream = _op(schema, "/api/v1/search/stream", "post")["responses"]["200"]
    assert "text/event-stream" in stream["content"]
    for event in ("result", "done", "error", "SearchStreamDone"):
        assert event in stream["description"]
    health = _op(schema, "/healthz", "get")["responses"]
    assert health["503"]["content"]["application/json"]["schema"]["$ref"].endswith("/HealthReport")


def test_schema_is_built_once_and_metrics_stays_hidden() -> None:
    app = create_app()
    first = app.openapi()
    assert app.openapi() is first
    assert "/metrics" not in first["paths"]


async def test_swagger_ui_redoc_and_schema_are_served() -> None:
    async with client(create_app()) as http:
        docs = await http.get("/docs")
        redoc = await http.get("/redoc")
        spec = await http.get("/openapi.json", headers={REQUEST_ID_HEADER: "doc-1"})
    assert docs.status_code == 200 and "swagger-ui" in docs.text
    assert '"tryItOutEnabled": true' in docs.text and '"filter": true' in docs.text
    assert redoc.status_code == 200 and "redoc" in redoc.text.lower()
    assert spec.status_code == 200 and spec.headers[REQUEST_ID_HEADER] == "doc-1"
    assert set(spec.json()["paths"]) == {p for p, _ in ALL_ROUTES}
    assert SWAGGER_UI_PARAMETERS["tryItOutEnabled"] is True


async def test_docs_can_be_disabled() -> None:
    async with client(create_app(docs=False)) as http:
        statuses = [(await http.get(p)).status_code for p in ("/docs", "/redoc", "/openapi.json")]
    assert statuses == [404, 404, 404]
