"""Testes unitários do anotador de fontes e citações exatas (`app.mcp.citations`)."""

import pytest

from app.clients.gateway import GatewayClient
from app.clients.interfaces import MockEmbeddingClient
from app.evals.interfaces import EvalInput
from app.evals.metrics import FaithfulnessEvaluator
from app.mcp import (
    CitationAnnotator,
    CitationConfig,
    CitationRef,
    FastMCPServer,
    annotate_citations,
    format_source_label,
    register_generate_rag_answer,
)
from app.schemas import Chunk, SearchResult
from app.search import HybridSearchPipeline
from app.storage.interfaces import InMemoryVectorStore
from app.testing.openrouter_stream import StreamMock, StreamScript


def test_format_source_label_and_config_validation() -> None:
    assert (
        format_source_label(chunk_id="chunk-3", source_uri="file:///docs/arquivo.md")
        == "[Fonte: arquivo.md #chunk-3]"
    )
    assert format_source_label(chunk_id="c1", title="Edital") == "[Fonte: Edital #c1]"
    assert format_source_label(chunk_id="c1", document_id="doc-9") == "[Fonte: doc-9 #c1]"
    assert format_source_label(chunk_id="c1") == "[Fonte: desconhecida #c1]"

    with pytest.raises(ValueError, match="inline_style"):
        CitationConfig(inline_style="html")  # type: ignore[arg-type]

    empty = annotate_citations("  \u200b ", [CitationRef(1, "c1", "d1", "u", None, 0.9, 5)])
    assert empty.text == "" and empty.uncited_indices == (1,) and empty.citation_coverage == 0.0


def test_annotates_inline_grouped_markers_protects_code_and_handles_invalid() -> None:
    sources: list[CitationRef | SearchResult] = [
        SearchResult(
            chunk=Chunk(
                id="chunk-3",
                document_id="doc-1",
                content="A matrícula abre em março.",
                metadata={
                    "source_uri": "file:///guias/matricula.md",
                    "title": "Guia",
                    "position": {"start_char": 0, "end_char": 26, "line_start": 10, "line_end": 12},
                },
            ),
            rrf_score=0.92,
            rank=1,
        ),
        CitationRef(2, "chunk-7", "doc-2", "https://edu.org/bolsas.md", "Bolsas", 0.81, 12),
    ]
    ans = (
        "A matrícula abre em março [1, 1] e bolsas seguem edital [2][99]. "
        "No código use `items[1]` e:\n```python\narr = vals[2]\n```"
    )
    out = annotate_citations(ans, sources, config=CitationConfig(drop_invalid_markers=True))
    assert "[Fonte: matricula.md #chunk-3]" in out.text
    assert "[Fonte: bolsas.md #chunk-7]" in out.text
    assert "[99]" not in out.text
    assert "`items[1]`" in out.text and "vals[2]" in out.text
    assert (
        "Fontes:\n- [1] [Fonte: matricula.md #chunk-3] — file:///guias/matricula.md L10-L12"
        in out.text
    )
    assert out.invalid_indices == (99,) and out.uncited_indices == ()
    assert out.citation_coverage == 1.0 and out.cited[0].occurrences == 2

    br = CitationAnnotator(CitationConfig(inline_style="bracket_only", append_references=False))
    plain = br.annotate("Prazo em março [1].", sources)
    assert plain.text == "Prazo em março [1]." and plain.uncited_indices == (2,)


async def test_generate_rag_answer_annotates_exact_sources_and_preserves_faithfulness() -> None:
    store, embedder = InMemoryVectorStore(), MockEmbeddingClient(dimension=8)
    txt = "A matrícula escolar abre em março na secretaria."
    vec = (await embedder.embed_documents([txt]))[0]
    await store.add_chunks(
        "default",
        [
            Chunk(
                id="chunk-3",
                document_id="d1",
                content=txt,
                embedding=vec,
                metadata={"source_uri": "file:///docs/arquivo.md", "title": "Arquivo"},
            )
        ],
    )
    pipe = HybridSearchPipeline(vector_store=store, text_search=store, embedder=embedder)
    sse = StreamMock(StreamScript(tokens=["A matrícula abre em março [1]."]))
    async with GatewayClient("http://gateway:8080", transport=sse.transport) as gw:
        server = FastMCPServer()
        register_generate_rag_answer(server, search=pipe, llm=gw)
        res = await server.call_tool(
            "generate_rag_answer",
            {"query": "Quando abre a matrícula?", "annotate_citations": True},
        )
        sc = res["structuredContent"]
        assert res["isError"] is False
        assert "[Fonte: arquivo.md #chunk-3]" in sc["answer"]
        assert "Fontes:" in sc["answer"] and sc["cited_indices"] == [1]
        assert sc["citations"][0]["reference"] == "[Fonte: arquivo.md #chunk-3]"

        ev = await FaithfulnessEvaluator().evaluate(
            EvalInput(query=sc["query"], answer=sc["answer"], contexts=[txt, sc["answer"]])
        )
        assert ev.score >= 0.85 and ev.passed is True
