"""Testes da ponte de telemetria (`app.telemetry_bridge`), redação, W3C e `tracemalloc`."""

import asyncio
import json
from typing import Any

import httpx
import pytest
import structlog
from openinference.instrumentation import OITracer
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import tracing
from app.bench.memleak import MAX_BYTES_PER_CALL, profile
from app.clients.gateway import GatewayClient
from app.clients.interfaces import BaseEmbeddingClient, BaseRerankerClient
from app.errors.exceptions import EmbeddingServiceError
from app.log import REDACTED
from app.schemas.domain import Chunk, SearchResult
from app.schemas.mcp import HybridSearchInput
from app.search.pipeline import HybridSearchPipeline
from app.storage.interfaces import InMemoryVectorStore
from app.telemetry_bridge import (
    GatewayTelemetrySink,
    InMemoryTelemetrySink,
    TelemetryBridge,
    current_correlation,
    redact_payload,
)

SECRET = "sk-or-v1-secreto-nao-pode-vazar"
QUERY = "Qual o prazo da Ana?"
CHUNK_TEXT = "Ana até março."
VECTOR = [0.1234, 0.5678, 0.9012]


class _Emb(BaseEmbeddingClient):
    dimension = 3

    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    async def embed_query(self, text: str) -> list[float]:
        if self._fail:
            raise EmbeddingServiceError(f"falha com {SECRET} e {QUERY}")
        return list(VECTOR)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(VECTOR) for _ in texts]


class _Rerank(BaseRerankerClient):
    async def rerank(self, query: str, chunks: list[Chunk], top_n: int = 5) -> list[SearchResult]:
        return [
            SearchResult(chunk=c, rrf_score=0.95 - i * 0.1, rank=i + 1)
            for i, c in enumerate(chunks[:top_n])
        ]


def _pipe(store: InMemoryVectorStore, bridge: TelemetryBridge, **kw: Any) -> HybridSearchPipeline:
    emb = _Emb(fail=kw.pop("fail", False))
    return HybridSearchPipeline(
        vector_store=store,
        text_search=store,
        embedder=emb,
        collection="docs",
        telemetry=bridge,
        **kw,
    )


def test_redact_payload_outside_loop_and_invalid_configs() -> None:
    raw = {
        "query": QUERY,
        "prompt": "seg",
        "chunk_content": CHUNK_TEXT,
        "user_embedding": VECTOR,
        "nested": {"api_key": SECRET, "ok": f"Bearer {SECRET}"},
        "deep": {"a": {"b": {"c": {"d": {"e": "x"}}}}},
        "long": "x" * 700,
    }
    clean = redact_payload(raw)
    assert all(clean[k] == REDACTED for k in ("query", "prompt", "chunk_content", "user_embedding"))
    assert clean["nested"] == {"api_key": REDACTED, "ok": REDACTED}
    assert clean["deep"]["a"]["b"]["c"]["d"] == REDACTED and len(clean["long"]) == 512
    assert SECRET not in json.dumps(clean) and QUERY not in json.dumps(clean)
    gw_sink = GatewayTelemetrySink(GatewayClient("http://gw:8080"))
    assert gw_sink.emit("rag.search.started", {}) is False
    assert TelemetryBridge(on_event=lambda _e, _d: False).emit("rag.search.started", {}) == 0
    for bad in (lambda: InMemoryTelemetrySink(max_events=0), lambda: TelemetryBridge(max_chunks=0)):
        with pytest.raises(ValueError):
            bad()


async def test_pipeline_emits_redacted_events_with_traceparent_and_request_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    oi = OITracer(provider.get_tracer("t"), tracing.trace_config())
    monkeypatch.setattr(tracing, "_tracer", oi)

    store = InMemoryVectorStore()
    c0 = Chunk(
        id="doc-1:0", document_id="doc-1", content=CHUNK_TEXT, embedding=VECTOR, token_count=7
    )
    await store.add_chunks("docs", [c0])
    sink, seen_http = InMemoryTelemetrySink(max_events=4), list[dict[str, Any]]()

    def gw_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/events":
            seen_http.append(json.loads(req.content))
        return httpx.Response(200, json={})

    def broken(_ev: str, _data: dict[str, Any]) -> None:
        raise RuntimeError("sink off")

    async with GatewayClient("http://gw:8080", transport=httpx.MockTransport(gw_handler)) as gw:
        br = TelemetryBridge(sinks=[sink], gateway=gw, on_event=broken)
        pipe = _pipe(store, br, reranker=_Rerank())
        with (
            structlog.contextvars.bound_contextvars(request_id="req-79-abc"),
            provider.get_tracer("api").start_as_current_span("POST /api/v1/search"),
        ):
            assert len((await pipe.search(HybridSearchInput(query=QUERY, top_k=3))).results) == 1
            await pipe.search(HybridSearchInput(query="  \x00 ", top_k=3))
        with structlog.contextvars.bound_contextvars(request_id="bad\nheader"):
            assert "request_id" not in current_correlation()

    provider.force_flush()
    provider.shutdown()

    assert len(sink.events) == 4
    expected = ["started", "retrieval", "rerank", "completed", "started", "completed"]
    assert [e["event"] for e in seen_http] == [f"rag.search.{s}" for s in expected]
    completed = seen_http[3]["data"]
    assert completed["request_id"] == "req-79-abc" and completed["traceparent"].startswith("00-")
    (c_info,) = completed["chunks"]
    assert c_info["chunk_id"] == "doc-1:0" and c_info["rank"] == 1 and c_info["token_count"] == 7
    assert "content" not in c_info and "embedding" not in c_info
    raw_spans = encode_spans(exporter.get_finished_spans()).SerializeToString().decode("latin1")
    wire = json.dumps(seen_http) + raw_spans
    for sensitive in (QUERY, CHUNK_TEXT, SECRET, "0.5678"):
        assert sensitive not in wire


async def test_fallback_failure_and_tracemalloc() -> None:
    store = InMemoryVectorStore()
    c1 = Chunk(id="c1", document_id="d1", content=CHUNK_TEXT, embedding=VECTOR)
    await store.add_chunks("docs", [c1])
    sink = InMemoryTelemetrySink()
    bridge = TelemetryBridge(sinks=[sink], enable_spans=False)

    fb_pipe = _pipe(store, bridge, fail=True, fallback_on_embedding_error=True)
    assert len((await fb_pipe.search(HybridSearchInput(query=QUERY, top_k=2))).results) == 1
    ev_names = [e["event"] for e in sink.events]
    assert ev_names == [
        f"rag.search.{s}" for s in ("started", "fallback", "retrieval", "completed")
    ]
    exp_fb = {"collection": "docs", "mode": "lexical", "reason_code": "EmbeddingServiceError"}
    dumped = json.dumps(sink.events)
    assert sink.events[1]["data"] == exp_fb and SECRET not in dumped and QUERY not in dumped

    sink.clear()
    with pytest.raises(EmbeddingServiceError):
        await _pipe(store, bridge, fail=True).search(HybridSearchInput(query=QUERY, top_k=2))
    last = sink.events[-1]
    assert last["event"] == "rag.search.failed"
    assert last["data"]["error_type"] == "EmbeddingServiceError"
    assert TelemetryBridge().emit("rag.search.started", {}) == 0

    mem_bridge = TelemetryBridge(sinks=[InMemoryTelemetrySink(max_events=4)], enable_spans=False)
    sample_res = [SearchResult(chunk=c1, dense_score=0.9, sparse_score=0.2, rrf_score=0.03, rank=1)]

    async def call(_c: int, _n: int) -> None:
        mem_bridge.stage("started", collection="docs", mode="hybrid", top_k=2, alpha=0.5)
        mem_bridge.stage(
            "completed",
            collection="docs",
            mode="hybrid",
            degraded=False,
            total_found=1,
            results=sample_res,
            duration_ms=1.2,
        )
        await asyncio.sleep(0)

    p = await profile(call, clients=4, seconds=0.9, warmup=0.2, interval=0.05)
    assert p.bytes_per_call() <= MAX_BYTES_PER_CALL
