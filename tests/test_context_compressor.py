"""Testes unitários do compressor de contexto semântico (`app.search.compressor`)."""

import pytest

from app.evals.interfaces import EvalInput
from app.evals.metrics import FaithfulnessEvaluator
from app.mcp import PromptSynthesizer, SynthesizerConfig
from app.schemas.domain import Chunk, SearchResult
from app.search import (
    CompressorConfig,
    ContextCompressor,
    compress_results,
    compress_text,
)


def _hit(cid: str, doc: str, txt: str, score: float = 0.8, rank: int = 1) -> SearchResult:
    return SearchResult(
        chunk=Chunk(id=cid, document_id=doc, content=txt), rrf_score=score, rank=rank
    )


def test_compressor_config_validation_and_empty_inputs() -> None:
    for kw in (
        {"min_sentence_words": 0},
        {"min_sentence_words": True},
        {"dedup_threshold": -0.1},
        {"dedup_threshold": 1.1},
        {"max_tokens_per_chunk": 0},
    ):
        with pytest.raises(ValueError):
            CompressorConfig(**kw)

    empty = compress_text("  \u200b  ")
    assert empty.text == "" and empty.stats.original_tokens == 0
    assert compress_results([])[0] == []


def test_strips_fillers_deduplicates_and_preserves_code_headers_and_facts() -> None:
    src = (
        "# Guia de Matrícula\n\n"
        "Neste documento apresentamos detalhes importantes.\n"
        "Vale destacar que a matrícula escolar abre em 10 de março. "
        "Veja mais detalhes abaixo.\n"
        "A matrícula escolar abre em 10 de março.\n"
        "É importante notar que a taxa é R$ 0,00 [1].\n\n"
        "```python\n"
        "def filler():\n"
        "    # Veja mais detalhes abaixo.\n"
        "    return 42\n"
        "```"
    )
    comp = compress_text(src)
    assert "# Guia de Matrícula" in comp.text
    assert "A matrícula escolar abre em 10 de março." in comp.text
    assert comp.text.count("10 de março") == 1
    assert "A taxa é R$ 0,00 [1]." in comp.text
    assert "Veja mais detalhes abaixo." in comp.text  # dentro do bloco de código preservado
    assert "```python\ndef filler():" in comp.text
    assert comp.stats.saved_tokens > 0 and comp.stats.fillers_stripped >= 2
    assert comp.stats.sentences_removed >= 2

    # Se tudo for frase vazia, o compressor nunca apaga a evidência inteira
    only_boiler = "Veja mais detalhes abaixo. Clique aqui para saber mais."
    fb = compress_text(only_boiler)
    assert fb.text == only_boiler and fb.stats.saved_tokens == 0


def test_cross_chunk_dedup_query_budget_and_synthesizer_integration() -> None:
    hits = [
        _hit("d1:0", "d1", "Vale destacar que o prazo final é 10/03. Confira os detalhes abaixo."),
        _hit("d2:0", "d2", "O prazo final é 10/03. Documentos devem ser levados à secretaria."),
    ]
    compressed, stats = compress_results(hits, query="documentos secretaria")
    assert stats.saved_tokens > 0
    assert "O prazo final é 10/03." in compressed[0].chunk.content
    assert "O prazo final é 10/03." not in compressed[1].chunk.content
    assert "Documentos devem ser levados à secretaria." in compressed[1].chunk.content
    assert compressed[0].chunk.metadata["compression"]["saved_tokens"] > 0

    # Orçamento por chunk prioriza parágrafo com termos da consulta + fatos
    multi_para = (
        "Texto introdutório genérico sobre história antiga da instituição.\n\n"
        "O auxílio transporte concede R$ 250 mensais para estudantes do campus."
    )
    trimmed = ContextCompressor(CompressorConfig(max_tokens_per_chunk=14)).compress_text(
        multi_para, query="auxílio transporte"
    )
    assert "R$ 250 mensais" in trimmed.text and "história antiga" not in trimmed.text

    # PromptSynthesizer com ContextCompressor cabe mais evidências no mesmo orçamento
    syn = PromptSynthesizer(
        SynthesizerConfig(max_context_tokens=22),
        compressor=ContextCompressor(),
    )
    prompt = syn.synthesize("Qual o prazo e onde levar documentos?", hits)
    assert len(prompt.citations) == 2
    assert (
        "10/03" in prompt.messages[1]["content"] and "secretaria" in prompt.messages[1]["content"]
    )


async def test_compressed_context_preserves_faithfulness_above_gate() -> None:
    raw = (
        "Vale ressaltar que a biblioteca empresta até 5 livros por 14 dias úteis [1]. "
        "Veja mais detalhes abaixo. Clique aqui para saber mais."
    )
    comp = compress_text(raw, query="livros biblioteca")
    ans = "A biblioteca empresta até 5 livros por 14 dias úteis [1]."
    eval_out = await FaithfulnessEvaluator().evaluate(
        EvalInput(query="Quantos livros a biblioteca empresta?", answer=ans, contexts=[comp.text])
    )
    assert eval_out.score >= 0.85 and eval_out.passed is True
