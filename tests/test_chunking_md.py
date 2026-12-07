"""Testes unitários do chunker Markdown (`app.chunking.markdown`)."""

import pytest

from app.chunking import chunk_markdown
from app.schemas import ChunkPosition


def test_validation_and_empty_inputs() -> None:
    for blank in ("", "   \n\t\n "):
        assert chunk_markdown(blank, "doc") == []
    for max_tok, ov in ((0, 0), (-1, 0), (10, -1)):
        with pytest.raises(ValueError):
            chunk_markdown("# A\n\nTexto.", "doc", max_tokens=max_tok, overlap_tokens=ov)


def test_preserves_section_headers_at_start_of_every_chunk() -> None:
    doc = (
        "# Guia Geral ##\n\n"
        "## Matrícula\n\n"
        "Primeira frase da matrícula escolar. Segunda frase sobre documentos obrigatórios.\n\n"
        "Terceira frase sobre prazos da secretaria. Quarta frase sobre atendimento.\n\n"
        "## Bolsas\n\n"
        "Texto curto de bolsa."
    )
    chunks = chunk_markdown(doc, "doc-1", max_tokens=16, overlap_tokens=0)

    assert [c.id for c in chunks] == [f"doc-1:{i}" for i in range(len(chunks))]
    mat_hdr = ["# Guia Geral", "## Matrícula"]
    mat_chunks = [c for c in chunks if c.metadata.get("headers") == mat_hdr]
    assert len(mat_chunks) >= 2
    for c in mat_chunks:
        assert c.content.startswith("# Guia Geral\n\n## Matrícula\n\n")
        assert c.token_count <= 16
        pos = ChunkPosition.model_validate(c.metadata["position"])
        assert 0 <= pos.start_char <= pos.end_char <= len(doc)

    assert chunks[-1].metadata["headers"] == ["# Guia Geral", "## Bolsas"]
    assert chunks[-1].content.startswith("# Guia Geral\n\n## Bolsas\n\nTexto curto de bolsa.")


def test_ignores_hash_comments_inside_code_blocks_and_keeps_fences_intact() -> None:
    doc = (
        "# Setup\n\n"
        "Instale primeiro.\n\n"
        "```python\n"
        "# comentário python não é heading\n"
        "def run():\n"
        "    return 42\n"
        "```\n\n"
        "Depois execute."
    )
    chunks = chunk_markdown(doc, "code", max_tokens=15, overlap_tokens=0)
    assert all(c.metadata["headers"] == ["# Setup"] for c in chunks)
    code_chunks = [c for c in chunks if "def run():" in c.content]
    assert len(code_chunks) == 1
    assert "# comentário python não é heading" in code_chunks[0].content
    assert code_chunks[0].content.count("```") == 2


def test_splits_oversized_code_block_with_balanced_fences() -> None:
    lines = "\n".join(f"x_{i} = {i}" for i in range(12))
    doc = f"# Código\n\n~~~python\n{lines}\n~~~"
    chunks = chunk_markdown(doc, "bigcode", max_tokens=14, overlap_tokens=0)

    assert len(chunks) >= 2
    for c in chunks:
        assert c.content.startswith("# Código\n\n~~~python\n")
        assert c.content.rstrip().endswith("~~~")
        assert c.metadata["headers"] == ["# Código"]


def test_preserves_small_tables_and_repeats_header_when_splitting_large_tables() -> None:
    small_doc = "# Serviços\n\n| Serviço | Porta |\n| --- | ---: |\n| api | 8000 |\n| db | 5432 |"
    (small,) = chunk_markdown(small_doc, "tbl-s", max_tokens=40, overlap_tokens=0)
    assert "| api | 8000 |" in small.content and "| db | 5432 |" in small.content

    rows = "\n".join(f"| item{i} | valor{i} |" for i in range(10))
    big_doc = f"# Preços\n\n| Item | Valor |\n| --- | --- |\n{rows}"
    parts = chunk_markdown(big_doc, "tbl-b", max_tokens=22, overlap_tokens=0)
    assert len(parts) >= 2
    for p in parts:
        assert p.content.startswith("# Preços\n\n| Item | Valor |\n| --- | --- |\n")
        assert p.metadata["headers"] == ["# Preços"]
    joined = "\n".join(p.content for p in parts)
    assert all(f"| item{i} | valor{i} |" in joined for i in range(10))


def test_overlap_preamble_consecutive_headings_and_tight_budget() -> None:
    doc = (
        "Preâmbulo curto.\n\n"
        "# Título Principal Muito Longo Aqui\n\n"
        "# Novo Título\n\n"
        "Frase um curta. Frase dois curta. Frase três curta. Frase quatro curta."
    )
    chunks = chunk_markdown(doc, "ov", max_tokens=12, overlap_tokens=4)
    assert chunks[0].content == "Preâmbulo curto." and "headers" not in chunks[0].metadata
    assert any(c.metadata.get("headers") == ["# Título Principal Muito Longo Aqui"] for c in chunks)
    novo = [c for c in chunks if c.metadata.get("headers") == ["# Novo Título"]]
    assert len(novo) >= 2
    assert "Frase três curta." in novo[0].content and "Frase três curta." in novo[1].content

    # Orçamento apertado derruba cabeçalhos externos e sentença gigante corta entre palavras
    tight_doc = "# Raiz Muito Grande\n\n## Sub\n\n" + " ".join(f"p{i}" for i in range(10))
    tight = chunk_markdown(tight_doc, "t", max_tokens=6, overlap_tokens=0)
    assert len(tight) >= 2 and all(c.metadata["headers"] == ["## Sub"] for c in tight)
    assert chunk_markdown("# Só Título", "h", max_tokens=10)[0].content == "# Só Título"
