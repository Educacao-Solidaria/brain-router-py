"""Testes unitários dos parsers modulares (Markdown, texto plano e JSON)."""

from pathlib import Path

import pytest

from app import parsers as ap
from app.clients.interfaces import MockEmbeddingClient
from app.mcp import FastMCPServer, register_index_document, vector_index_handler
from app.storage.interfaces import InMemoryVectorStore


def test_text_parser_normalizes_whitespace_controls_and_paragraphs() -> None:
    parser = ap.TextParser()
    doc = parser.parse("\ufeffLinha 1  \r\n\r\n\r\nLinha\u200b 2\x00.\n\n  ")
    assert (doc.format, doc.content) == ("text", "Linha 1\n\nLinha 2.")
    assert [s.content for s in doc.sections] == ["Linha 1", "Linha 2."]
    assert doc.metadata == {"format": "text", "line_count": 3, "paragraph_count": 2}
    assert parser.parse(" \n\t\n ").is_empty is True
    with pytest.raises(TypeError):
        parser.parse(123)  # type: ignore[arg-type]


def test_markdown_parser_extracts_frontmatter_headings_fences_and_sections() -> None:
    md = (
        '---\ntitle: "Guia"\ncategory: secretaria\npublished: true\ntags: [matricula, prazos]\n'
        "obs:\n  - item 1\n  - item 2\n---\n\n# Matrícula ##\n\nTexto inicial.\n\n"
        "```python\n# comentário não é heading\nx = 1  \n```\n\n## Prazos\n\nAté março.\n\n\nFim."
    )
    doc = ap.MarkdownParser().parse(md)
    assert (doc.title, doc.metadata["category"]) == ("Guia", "secretaria")
    assert doc.metadata["tags"] == ["matricula", "prazos"]
    fm = doc.metadata["frontmatter"]
    assert fm["published"] is True and fm["obs"] == ["item 1", "item 2"]
    assert doc.metadata["headings"] == ["# Matrícula", "## Prazos"]
    assert not doc.content.startswith("---") and "# comentário não é heading" in doc.content
    assert [(s.heading, s.level) for s in doc.sections] == [("# Matrícula", 1), ("## Prazos", 2)]
    hr = ap.MarkdownParser().parse("---\n\n## Sub\n\nCorpo.\n---\n")
    assert "frontmatter" not in hr.metadata and hr.title == "Sub" and hr.content.startswith("---")
    assert ap.MarkdownParser().parse("# Só Título").sections[0].content == "# Só Título"


def test_json_parser_flattens_structures_sanitizes_strings_and_validates() -> None:
    raw = (
        '{"titulo":"Bolsa\\u200b","categoria":"auxilio","tags":["fies",2026],'
        '"regras":{"ativo":true,"n":null},"etapas":[{"nome":"A"}]}'
    )
    doc = ap.JsonParser().parse(raw)
    assert doc.title == "Bolsa" and doc.metadata["categoria"] == "auxilio"
    assert doc.metadata["tags"] == ["fies", "2026"]
    assert "regras.ativo: true" in doc.content and "etapas[0].nome: A" in doc.content
    assert "n:" not in doc.content
    arr = ap.JsonParser().parse('[{"title": "A", "v": 1}, {"v": 2}]')
    assert [s.heading for s in arr.sections] == ["A", "item[1]"]
    assert arr.sections[0].content == "title: A\nv: 1"
    assert ap.JsonParser().parse('"Texto\\ud800\\u0000"').content == "Texto\ufffd"
    assert ap.JsonParser().parse("{}").is_empty and ap.JsonParser().parse(" ").is_empty
    for bad in ("{broken", '{"x": NaN}', '{"a": {"b": 1}}'):
        with pytest.raises(ap.ParserError):
            ap.JsonParser(max_depth=1).parse(bad)
    with pytest.raises(ValueError, match="max_depth"):
        ap.JsonParser(max_depth=0)


def test_registry_dispatch_parse_file_and_errors(tmp_path: Path) -> None:
    assert ap.parse_document("# H1\n\nCorpo", "file:///guia.MD?v=1#top").title == "H1"
    assert ap.parse_document("Texto", "eval://0.1", default_format="text").format == "text"
    assert ap.parse_document('{"k": 1}', fmt="json").content == "k: 1"
    for target in ("file:///doc.pdf", "urn:unknown"):
        with pytest.raises(ap.ParserError) as err:
            ap.parse_document("x", target)
        assert err.value.http_status == 422

    md_file = tmp_path / "nota.md"
    md_file.write_text("# Título\n\nConteúdo.", encoding="utf-8")
    assert ap.parse_file(md_file).title == "Título"
    bad_utf8, link = tmp_path / "bad.txt", tmp_path / "link.txt"
    bad_utf8.write_bytes(b"\xff")
    link.symlink_to(md_file)
    for bad_path in (bad_utf8, link, tmp_path / "ausente.txt"):
        with pytest.raises(ap.ParserError):
            ap.parse_file(bad_path)
    with pytest.raises(ap.ParserError, match="maior que"):
        ap.parse_file(md_file, max_bytes=4)
    with pytest.raises(ValueError, match="max_bytes"):
        ap.parse_file(md_file, max_bytes=0)

    class CustomParser(ap.BaseParser):
        format, suffixes = "text", (".log",)

        def parse(self, raw: str, *, source_uri: str | None = None) -> ap.ParsedDocument:
            return ap.ParsedDocument("text", raw.strip())

    assert ap.ParserRegistry([CustomParser()]).parse(" ok ", "app.log").content == "ok"


async def test_parsers_integrate_with_mcp_index_document() -> None:
    store, embedder = InMemoryVectorStore(), MockEmbeddingClient(dimension=8)
    server = FastMCPServer()
    register_index_document(server, vector_index_handler(store, embedder, collection="docs"))
    body = {"title": "T", "content": '{"categoria": "bolsas", "q": "Oi?"}', "source_uri": "f.json"}
    assert (await server.call_tool("index_document", body))["isError"] is False
    stored = store._collections["docs"][0]
    assert stored.metadata["format"] == "json" and stored.metadata["categoria"] == "bolsas"
    assert "q: Oi?" in stored.content
