"""Ponte de telemetria em tempo real para o Studio TS: eventos redigidos e spans OTel."""

import re
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Protocol

import structlog
from opentelemetry.trace import INVALID_SPAN, Span

from app.log import _SENSITIVE_KEYS, _SENSITIVE_SUFFIXES, REDACTED, get_logger
from app.schemas.domain import SearchResult
from app.tracing import search_span as _otel_search_span
from app.tracing import trace_headers

if TYPE_CHECKING:
    from app.clients.gateway import GatewayClient

log = get_logger(__name__)

MAX_BRIDGE_CHUNKS = 25
_MAX_DEPTH, _MAX_STR = 5, 512
_VALID_REQ_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+|(?:postgresql|postgres|https?)://[^:\s]+:[^@\s]+@)",
    re.IGNORECASE,
)
_BLOCKED_KEYS = _SENSITIVE_KEYS | {
    "query",
    "prompt",
    "content",
    "text",
    "chunk_content",
    "embedding",
    "vector",
    "embeddings",
    "vectors",
    "answer",
    "messages",
}
_BLOCKED_SUFFIXES = (*_SENSITIVE_SUFFIXES, "_prompt", "_content", "_embedding", "_vector")


class TelemetrySink(Protocol):
    """Destino de eventos de telemetria em tempo real (não bloqueante)."""

    def emit(self, event: str, data: Mapping[str, Any]) -> Any: ...


class InMemoryTelemetrySink:
    """Buffer circular limitado em memória para inspeção e testes."""

    def __init__(self, *, max_events: int = 256) -> None:
        if type(max_events) is not int or max_events < 1:
            raise ValueError(f"max_events deve ser >= 1, veio {max_events!r}")
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)

    def emit(self, event: str, data: Mapping[str, Any]) -> bool:
        self._events.append({"event": event, "data": dict(data)})
        return True

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def clear(self) -> None:
        self._events.clear()


class GatewayTelemetrySink:
    """Envia eventos ao `flow-gateway-go` via fila assíncrona `GatewayClient.notify`."""

    def __init__(self, gateway: "GatewayClient") -> None:
        self._gw = gateway

    def emit(self, event: str, data: Mapping[str, Any]) -> bool:
        try:
            return bool(self._gw.notify(event, data))
        except RuntimeError:
            return False


class _CallableSink:
    def __init__(self, fn: Callable[[str, dict[str, Any]], Any]) -> None:
        self._fn = fn

    def emit(self, event: str, data: Mapping[str, Any]) -> Any:
        return self._fn(event, dict(data))


def redact_payload(value: Any, *, depth: int = 0) -> Any:
    """Remove prompts, queries, textos de chunks, vetores e segredos do payload."""
    if depth >= _MAX_DEPTH:
        return REDACTED
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks, low = str(k), str(k).lower()
            blocked = low in _BLOCKED_KEYS or low.endswith(_BLOCKED_SUFFIXES)
            out[ks] = REDACTED if blocked else redact_payload(v, depth=depth + 1)
        return out
    if isinstance(value, list | tuple):
        return [redact_payload(item, depth=depth + 1) for item in value]
    if isinstance(value, str):
        masked = _SECRET_RE.sub(REDACTED, value)
        return masked[:_MAX_STR] if len(masked) > _MAX_STR else masked
    return value


def current_correlation() -> dict[str, str]:
    """Extrai `request_id` (structlog) e `traceparent`/`tracestate` W3C ativos."""
    corr = trace_headers()
    req_id = structlog.contextvars.get_contextvars().get("request_id")
    if isinstance(req_id, str) and _VALID_REQ_ID.fullmatch(req_id):
        corr["request_id"] = req_id
    return corr


def summarize_results(
    results: Sequence[SearchResult], *, max_items: int = MAX_BRIDGE_CHUNKS
) -> list[dict[str, Any]]:
    """Extrai somente IDs, ranks e scores calculados dos chunks (sem conteúdo ou vetor)."""
    return [
        {
            "chunk_id": r.chunk.id,
            "document_id": r.chunk.document_id,
            "rank": r.rank,
            "dense_score": None if r.dense_score is None else round(r.dense_score, 4),
            "sparse_score": None if r.sparse_score is None else round(r.sparse_score, 4),
            "rrf_score": round(r.rrf_score, 6),
            "token_count": r.chunk.token_count,
        }
        for r in results[:max_items]
    ]


class TelemetryBridge:
    """Emite eventos de estágios de busca para Studio TS preservando redação e correlação W3C."""

    def __init__(
        self,
        *,
        sinks: Sequence[TelemetrySink] = (),
        gateway: "GatewayClient | None" = None,
        on_event: Callable[[str, dict[str, Any]], Any] | None = None,
        max_chunks: int = MAX_BRIDGE_CHUNKS,
        enable_spans: bool = True,
    ) -> None:
        if type(max_chunks) is not int or max_chunks < 1:
            raise ValueError(f"max_chunks deve ser >= 1, veio {max_chunks!r}")
        all_sinks: list[TelemetrySink] = list(sinks)
        if gateway is not None:
            all_sinks.append(GatewayTelemetrySink(gateway))
        if on_event is not None:
            all_sinks.append(_CallableSink(on_event))
        self._sinks: tuple[TelemetrySink, ...] = tuple(all_sinks)
        self._max_chunks, self._enable_spans = max_chunks, bool(enable_spans)

    @contextmanager
    def span(self, collection: str, *, mode: str, top_k: int, alpha: float) -> Iterator[Span]:
        if not self._enable_spans:
            with nullcontext(INVALID_SPAN) as sp:
                yield sp
            return
        with _otel_search_span(collection, mode=mode, top_k=top_k, alpha=alpha) as sp:
            yield sp

    def emit(self, event: str, data: Mapping[str, Any]) -> int:
        if not self._sinks:
            return 0
        payload = current_correlation() | redact_payload(dict(data))
        sent = 0
        for sink in self._sinks:
            try:
                if sink.emit(event, payload) is not False:
                    sent += 1
            except Exception as exc:
                log.warning(
                    "telemetry_bridge.sink_error",
                    bridge_event=event,
                    error_type=type(exc).__name__,
                )
        return sent

    def stage(self, name: str, **fields: Any) -> int:
        """Emite evento `rag.search.<name>` com duração e resumo seguro de `results`."""
        if "duration_ms" in fields:
            fields["duration_ms"] = round(float(fields["duration_ms"]), 3)
        if "results" in fields:
            res: Sequence[SearchResult] = fields.pop("results")
            fields["returned_count"] = len(res)
            fields["chunks"] = summarize_results(res, max_items=self._max_chunks)
        return self.emit(f"rag.search.{name}", fields)
