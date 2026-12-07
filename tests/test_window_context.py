"""Testes unitários da janela deslizante para chunks vizinhos (`app.search.window`)."""

from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.chunking import chunk_markdown
from app.clients.interfaces import MockEmbeddingClient
from app.mcp.prompts import format_evidence_blocks
from app.schemas.domain import Chunk, SearchResult
from app.schemas.mcp import HybridSearchInput
from app.search import (
    HybridSearchPipeline,
    WindowConfig,
    WindowContextExpander,
    expand_window_context,
)
from app.search.window import chunk_sort_key, stitch_chunks
from app.storage.interfaces import InMemoryVectorStore
from app.tracing import TracedVectorStore


def _c(
    cid: str,
    doc: str = "d1",
    txt: str = "x",
    tok: int = 2,
    span: tuple[int, int] | None = None,
    **m: Any,
) -> Chunk:
    if span is not None:
        m["position"] = {"start_char": span[0], "end_char": span[1]}
    return Chunk(id=cid, document_id=doc, content=txt, token_count=tok, metadata=m)


def _hit(chunk: Chunk, score: float = 0.8, rank: int = 1) -> SearchResult:
    return SearchResult(chunk=chunk, dense_score=score, rrf_score=score, rank=rank)


def test_window_config_sort_and_stitch() -> None:
    for kw in ({"before": -1}, {"after": 21}, {"before": True}, {"max_window_tokens": 0}):
        with pytest.raises(ValueError):
            WindowConfig(**kw)
    with pytest.raises(ValueError):
        WindowConfig(separator="a\x00b")
    with pytest.raises(TypeError):
        WindowContextExpander("invalido")

    p = _c("p", span=(15, 25))
    chunks = [_c("d1:10"), _c("d1:2"), p, _c("i", chunk_index=1), _c("d1:0"), _c("z")]
    chunks.sort(key=chunk_sort_key)
    assert [c.id for c in chunks] == ["d1:0", "i", "d1:2", "d1:10", "p", "z"]

    a, b = _c("0", txt="Um dois. Três quatro."), _c("1", txt="Três quatro. Cinco seis.")
    assert stitch_chunks([a, _c("e", txt=" "), b]) == "Um dois. Três quatro. Cinco seis."
    assert stitch_chunks([a, b], deduplicate_overlap=False) == f"{a.content}\n\n{b.content}"
    assert stitch_chunks([_c("s1", txt="Eu vi a"), _c("s2", txt="a casa")]) == "Eu vi a\n\na casa"
    m1 = _c("m1", txt="## Guia\n\nParágrafo 1.\n\nParágrafo 2.", headers=["## Guia"])
    m2 = _c("m2", txt="## Guia\n\nParágrafo 2.\n\nParágrafo 3.", headers=["## Guia"])
    assert stitch_chunks([m1, m2]) == "## Guia\n\nParágrafo 1.\n\nParágrafo 2.\n\nParágrafo 3."


async def test_expander_neighbors_budgets_merging_and_tenant_isolation() -> None:
    store = InMemoryVectorStore()
    c0 = _c("d1:0", "d1", "Introdução.", 5, (0, 11), tenant_id="t1")
    c1 = _c("d1:1", "d1", "Matrícula.", 6, (13, 23), tenant_id="t1")
    c2 = _c("d1:2", "d1", "Prazo março.", 5, (25, 37), tenant_id="t1")
    c3 = _c("d1:3", "d1", "Documentos.", 5, (39, 50), tenant_id="t1")
    ot = _c("d1:99", "d1", "Segredo t2.", tenant_id="t2")
    od = _c("d2:0", "d2", "Biblioteca.", tenant_id="t1")
    await store.add_chunks("docs", [c2, c0, ot, c3, c1, od])

    spy = AsyncMock(side_effect=store.fetch_document_chunks)
    store.fetch_document_chunks = spy  # type: ignore[method-assign]
    hits = [_hit(c1, 0.9, 1), _hit(c2, 0.7, 2), _hit(od, 0.5, 3)]
    out = await expand_window_context(
        hits, TracedVectorStore(store), collection="docs", tenant_id="t1"
    )
    assert spy.await_count == 1 and [r.rank for r in out] == [1, 2]
    assert out[0].chunk.metadata["window"]["chunk_ids"] == ["d1:0", "d1:1", "d1:2", "d1:3"]
    pos = out[0].chunk.metadata["position"]
    assert (pos["start_char"], pos["end_char"]) == (0, 50)
    assert "Segredo t2" not in out[0].chunk.content

    cfg_sep = WindowConfig(merge_windows=False, replace_content=False)
    sep = await WindowContextExpander([c0, c1, c2, c3], cfg_sep).expand_results(
        [_hit(c1, 0.9, 1), _hit(c2, 0.7, 2)]
    )
    assert len(sep) == 2 and sep[0].chunk.content == c1.content
    assert "Introdução." in sep[0].chunk.metadata["window"]["content"]

    cap = await expand_window_context(
        [_hit(c1)], [c0, c1, c2, c3], before=2, after=2, max_window_tokens=11
    )
    assert cap[0].chunk.metadata["window"]["chunk_ids"] == ["d1:0", "d1:1"]

    fb = await expand_window_context(
        [_hit(_c("ghost:0", "ghost", "Isolado"))], store, collection="docs"
    )
    assert len(fb) == 1 and fb[0].chunk.content == "Isolado"
    assert await expand_window_context([], store, collection="docs") == []


async def test_hybrid_pipeline_with_window_expander_and_prompts_roundtrip() -> None:
    store, embedder = InMemoryVectorStore(), MockEmbeddingClient(dimension=8)
    md = "# Guia\n\nContexto inicial.\n\nO prazo final é março.\n\nDocumentos entregues no campus."
    chunks = chunk_markdown(md, "doc-guia", max_tokens=8, overlap_tokens=0)
    vecs = await embedder.embed_documents([c.content for c in chunks])
    seeded = [
        c.model_copy(update={"embedding": v, "metadata": {**c.metadata, "source_uri": "f.md"}})
        for c, v in zip(chunks, vecs, strict=True)
    ]
    await store.add_chunks("default", seeded)
    exp = WindowContextExpander(store, WindowConfig(before=1, after=1))
    pipe = HybridSearchPipeline(
        vector_store=store, text_search=store, embedder=embedder, window_expander=exp
    )
    out = await pipe(HybridSearchInput(query="prazo final março", top_k=1, alpha=0.0))
    ctx = out.results[0].chunk.content
    assert "prazo final" in ctx and "Contexto inicial" in ctx and "Documentos entregues" in ctx
    assert "[1]" in format_evidence_blocks(out.results)
