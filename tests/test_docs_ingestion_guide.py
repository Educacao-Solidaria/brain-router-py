"""Guarda de drift de `docs/ingestion-guide.md`: campos, padrões, limites, exemplos e erros batem.

As tabelas e o exemplo marcados "verificada em CI" no guia são lidos aqui e comparados com o
schema pydantic, as constantes e a própria API (com indexação em memória, sem rede nem banco).
"""

import inspect
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from annotated_types import Ge, Le, MinLen

from app import ingest, tokens
from app.__main__ import build_parser
from app.api import app as api_app
from app.api import create_app
from app.chunking import chunk_text
from app.clients.interfaces import MockEmbeddingClient
from app.ingest import Options, index_handler
from app.mcp import tools
from app.mcp.tools import vector_index_handler
from app.schemas.mcp import IndexDocumentInput, IndexDocumentOutput
from app.storage.interfaces import InMemoryVectorStore

DOC = Path(__file__).resolve().parents[1] / "docs" / "ingestion-guide.md"
TEXT = DOC.read_text(encoding="utf-8")
INDEX = "/api/v1/index"
EXEMPLO = (
    "A matrícula abre em março. Traga RG e CPF.\n\n"
    "As aulas começam em abril. O material é gratuito.\n\n"
    "Dúvidas vão para a secretaria."
)
OK = {"title": "t", "content": "c", "source_uri": "u"}


def _rows(after: str) -> list[list[str]]:
    """Linhas da 1ª tabela depois do marcador `after`, sem cabeçalho nem separador."""
    lines = TEXT.splitlines()
    start = next(i for i, line in enumerate(lines) if after in line)
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not set("".join(cells)) <= set("-: "):
            rows.append(cells)
    return rows[1:]


def _bare(cell: str) -> str:
    return cell.strip("`")


def _app() -> Any:
    return create_app(index=vector_index_handler(InMemoryVectorStore(), MockEmbeddingClient(8)))


async def _post(app: Any, **kwargs: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as http:
        return await http.post(INDEX, **kwargs)


def test_input_fields_table_matches_schema() -> None:
    rows = _rows("Campos de `IndexDocumentInput` — verificada em CI")
    fields = IndexDocumentInput.model_fields
    assert [_bare(r[0]) for r in rows] == list(fields)
    for name, kind, required, default, limits in rows:
        info = fields[_bare(name)]
        assert _bare(kind) == getattr(info.annotation, "__name__", None), name
        assert (required == "sim") == info.is_required(), name
        if not info.is_required():
            assert _bare(default) == str(info.default), name
        meta = {type(m): m for m in info.metadata}
        if Ge in meta:
            assert limits == f"{meta[Ge].ge}–{meta[Le].le}", name
        if MinLen in meta:
            assert limits.startswith(f"mínimo {meta[MinLen].min_length} caractere"), name


def test_output_fields_table_matches_schema() -> None:
    rows = _rows("Campos de `IndexDocumentOutput` — verificada em CI")
    fields = IndexDocumentOutput.model_fields
    documented = {_bare(r[0]): _bare(r[1]) for r in rows}
    assert documented == {n: getattr(f.annotation, "__name__", "") for n, f in fields.items()}


async def test_request_example_is_valid_and_indexes() -> None:
    block = re.search(r"Exemplo de\s+pedido — verificada em CI:\n\n```json\n(.*?)```", TEXT, re.S)
    assert block is not None
    body = json.loads(block.group(1))
    IndexDocumentInput.model_validate(body)
    response = await _post(_app(), json=body)
    assert response.status_code == 201
    out = response.json()
    assert (out["success"], out["message"], out["chunks_created"]) == (True, "indexado", 1)
    assert re.fullmatch(r"[0-9a-f]{32}", out["document_id"])


def test_chunking_example_matches_chunk_text() -> None:
    rows = _rows("contando palavras; o texto tem três")
    chunks = chunk_text(EXEMPLO, "doc", max_tokens=12, overlap_tokens=4)
    documented = [(_bare(i), int(n), c.replace(" ⏎⏎ ", "\n\n")) for i, n, c in rows]
    assert documented == [(c.id, c.token_count, c.content) for c in chunks]
    assert '`chunk_text(EXEMPLO, "doc", max_tokens=12, overlap_tokens=4)`' in TEXT


def test_limits_table_matches_constants() -> None:
    modules = {
        "app/api/app.py": api_app,
        "app/ingest.py": ingest,
        "app/tokens.py": tokens,
        "app/mcp/tools.py": tools,
    }
    rows = _rows("## 7. Limites e padrões — verificada em CI")
    assert len(rows) == 6
    for name, value, where in rows:
        actual = getattr(modules[_bare(where)], _bare(name))
        if isinstance(actual, frozenset):
            assert value.split() == sorted(actual), name
        else:
            assert value == str(actual), name


def test_defaults_and_limits_agree_with_cli_options() -> None:
    fields = IndexDocumentInput.model_fields
    options = Options()
    assert (options.chunk_size, options.chunk_overlap, options.tenant_id) == (
        fields["chunk_size"].default,
        fields["chunk_overlap"].default,
        fields["tenant_id"].default,
    )
    Options(chunk_size=50, chunk_overlap=500)
    Options(chunk_size=4000, chunk_overlap=0)
    for size, overlap in ((49, 50), (4001, 50), (500, 501)):
        with pytest.raises(ValueError):
            Options(chunk_size=size, chunk_overlap=overlap)


_ERRORS: dict[str, dict[str, Any]] = {
    "source_uri: Field required": {"json": {"title": "t", "content": "c"}},
    "content: String should have at least 1 character": {"json": {**OK, "content": ""}},
    "chunk_size: Input should be greater than or equal to 50": {"json": {**OK, "chunk_size": 49}},
    "chunk_overlap: Input should be less than or equal to 500": {
        "json": {**OK, "chunk_overlap": 501}
    },
    "title vazio depois da limpeza": {"json": {**OK, "title": "\u200b "}},
    "content vazio depois da limpeza": {"json": {**OK, "content": "\u200b \n"}},
    "source_uri vazio ou com caractere de controle ou invisível": {
        "json": {**OK, "source_uri": "file:///a\x00.md"}
    },
    "corpo: Input should be a valid dictionary or object to extract fields from": {
        "content": json.dumps(OK).encode()
    },
    "corpo do pedido acima de 2097152 bytes": {"big": True},  # montado só no teste
    "a indexação não está configurada neste servidor": {"json": OK, "app": create_app},
}


async def test_errors_table_matches_api() -> None:
    rows = _rows("Erros da ingestão — verificada em CI")
    assert sorted(r[2] for r in rows) == sorted(_ERRORS)
    for status, code, message, _fix in rows:
        request = dict(_ERRORS[message])
        if request.pop("big", False):
            request["json"] = {**OK, "content": "a" * (api_app.DEFAULT_MAX_BODY_BYTES + 1)}
        app = request.pop("app", _app)()
        response = await _post(app, **request)
        assert response.status_code == int(status), message
        assert response.json() == {"error": {"code": _bare(code), "message": message}}


def test_quoted_behaviour_and_cli_flags_exist() -> None:
    source = inspect.getsource(index_handler)
    assert "sem mudança: esta versão já estava indexada" in source
    assert "`sem mudança: esta versão já estava indexada`" in TEXT
    section = TEXT.split("## 6.")[1].split("## 7.")[0]
    flags = set(re.findall(r"--[a-z][a-z-]+", section))
    assert flags == {"--tenant-id", "--dry-run"}
    for flag in flags:
        value = [] if flag == "--dry-run" else ["escola-a"]
        args = build_parser().parse_args(["ingest", "pasta", flag, *value])
        assert args.command == "ingest"
    assert tools.INDEX_DOCUMENT_TOOL in TEXT
