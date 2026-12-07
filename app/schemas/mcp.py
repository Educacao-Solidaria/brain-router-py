from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.schemas.domain import SearchResult


class HybridSearchInput(BaseModel):
    """Parâmetros de entrada da MCP Tool `hybrid_search`."""

    query: str = Field(..., min_length=1, description="Texto da consulta do usuário")
    top_k: int = Field(5, ge=1, le=50, description="Número de resultados a retornar")
    alpha: float = Field(
        0.5, ge=0.0, le=1.0, description="Ponderação entre busca densa (1.0) e esparsa (0.0)"
    )
    tenant_id: str | None = Field(None, description="Filtro opcional por tenant específico")
    filter_metadata: dict[str, Any] | None = Field(
        None, description="Filtros adicionais por metadados"
    )


class HybridSearchOutput(BaseModel):
    """Retorno estruturado da MCP Tool `hybrid_search`."""

    query: str
    results: list[SearchResult]
    total_found: int
    execution_time_ms: float


class IndexDocumentInput(BaseModel):
    """Parâmetros de entrada da MCP Tool `index_document`."""

    title: str = Field(..., min_length=1, description="Título do documento")
    content: str = Field(..., min_length=1, description="Conteúdo textual completo")
    source_uri: str = Field(..., description="Caminho ou URL de origem")
    tenant_id: str = Field(default="default", description="Identificador do tenant")
    chunk_size: int = Field(500, ge=50, le=4000, description="Tamanho médio de tokens por chunk")
    chunk_overlap: int = Field(50, ge=0, le=500, description="Sobreposição entre chunks")


class IndexDocumentOutput(BaseModel):
    """Retorno estruturado da MCP Tool `index_document`."""

    document_id: str
    chunks_created: int
    success: bool
    message: str


class DeleteDocumentInput(BaseModel):
    """Parâmetros de entrada da MCP Tool `delete_document`."""

    document_id: str | None = Field(None, description="ID do documento a remover")
    source_uri: str | None = Field(None, description="URI de origem do documento a remover")
    tenant_id: str = Field(default="default", description="Identificador do tenant")
    collection_id: str = Field(default="default", description="Coleção alvo")

    @model_validator(mode="after")
    def _require_identifier(self) -> Self:
        if not (self.document_id and self.document_id.strip()) and not (
            self.source_uri and self.source_uri.strip()
        ):
            raise ValueError("informe document_id ou source_uri não vazios")
        return self


class DeleteDocumentOutput(BaseModel):
    """Retorno estruturado da MCP Tool `delete_document`."""

    document_id: str | None = None
    source_uri: str | None = None
    documents_deleted: int = Field(0, ge=0)
    chunks_deleted: int = Field(0, ge=0)
    success: bool
    message: str


EvalMetricName = Literal["faithfulness", "relevance", "context_precision", "context_recall"]


class EvalMetric(BaseModel):
    """Métrica individual de avaliação de qualidade."""

    name: str = Field(..., description="Nome da métrica (ex: faithfulness, relevance)")
    score: float = Field(..., ge=0.0, le=1.0, description="Pontuação normalizada entre 0 e 1")
    passed: bool = Field(..., description="Indica se atingiu o limiar mínimo acordado")
    reasoning: str | None = Field(None, description="Justificativa emitida pelo LLM judge")


class EvalRunInput(BaseModel):
    """Parâmetros de entrada da MCP Tool `run_eval`."""

    query: str = Field("", description="Pergunta enviada ao modelo")
    response: str = Field("", description="Resposta gerada pelo pipeline")
    contexts: list[str] = Field(default_factory=list, description="Trechos recuperados pelo RAG")
    ground_truth: str | None = Field(None, description="Resposta ideal de referência")
    suite: Literal["single", "dataset_gate"] = Field(
        "single",
        description="Modo de execução: pontual (`single`) ou suíte sintética (`dataset_gate`)",
    )
    metrics: list[EvalMetricName] | None = Field(
        None, description="Métricas selecionadas (padrão: todas)"
    )
    threshold: float | None = Field(
        None, ge=0.0, le=1.0, description="Limiar opcional de aprovação"
    )
    sample_size: int = Field(20, ge=1, le=200, description="Amostras na suíte `dataset_gate`")

    @model_validator(mode="after")
    def _validate_single_query(self) -> "EvalRunInput":
        if self.suite == "single" and not self.query.strip():
            raise ValueError("query não pode ser vazia no modo single")
        if self.metrics is not None and not self.metrics:
            raise ValueError("metrics não pode ser lista vazia")
        return self


class EvalRunOutput(BaseModel):
    """Retorno estruturado da MCP Tool `run_eval`."""

    metrics: list[EvalMetric]
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed_all: bool
    evaluation_id: str
    suite: str = "single"
    sample_count: int = Field(1, ge=1)
    duration_ms: float = Field(0.0, ge=0.0)
    summary: str = ""


class RouteQueryInput(BaseModel):
    """Parâmetros de entrada da MCP Tool `route_query`."""

    query: str = Field(..., min_length=1, description="Consulta do usuário a ser roteada")
    rag_threshold: float | None = Field(
        None, ge=0.0, le=1.0, description="Limiar opcional para exigir busca RAG"
    )
    domain_keywords: list[str] | None = Field(
        None, description="Palavras-chave extras de domínio aplicadas ao roteamento"
    )


class RouteQueryOutput(BaseModel):
    """Retorno estruturado da MCP Tool `route_query`."""

    query: str
    route: str
    needs_rag: bool
    intent: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    rag_score: float = Field(..., ge=0.0, le=1.0)
    reason: str
    matched_signals: list[str] = Field(default_factory=list)
    suggested_top_k: int | None = None


class GenerateRagAnswerInput(BaseModel):
    """Parâmetros de entrada da MCP Tool `generate_rag_answer`."""

    query: str = Field(..., min_length=1, description="Pergunta do usuário")
    top_k: int = Field(5, ge=1, le=50, description="Máximo de trechos recuperados")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Peso denso vs esparso na busca")
    tenant_id: str | None = Field(None, description="Filtro opcional de tenant")
    filter_metadata: dict[str, Any] | None = Field(None, description="Filtros de metadados")
    model: str = Field("openai/gpt-4o-mini", min_length=1, description="Modelo de geração")
    max_context_tokens: int = Field(3000, ge=50, le=32000, description="Teto de tokens de contexto")
    use_router: bool = Field(True, description="Avalia via SemanticRouter se a pergunta exige RAG")
    compress_context: bool = Field(True, description="Comprime contexto antes de gerar")
    stream: bool = Field(True, description="Usa chamada SSE direta para streaming de geração")
    annotate_citations: bool = Field(
        False, description="Substitui [N] por [Fonte: arquivo #chunk] e anexa rodapé Fontes"
    )


class AnswerCitation(BaseModel):
    """Citação `[index]` referenciada na resposta gerada."""

    index: int = Field(..., ge=1)
    chunk_id: str
    document_id: str
    source_uri: str | None = None
    title: str | None = None
    score: float
    reference: str | None = None


class GenerateRagAnswerOutput(BaseModel):
    """Retorno estruturado da MCP Tool `generate_rag_answer`."""

    query: str
    answer: str
    annotated_answer: str | None = None
    route: str
    used_rag: bool
    model: str
    citations: list[AnswerCitation] = Field(default_factory=list)
    cited_indices: list[int] = Field(default_factory=list)
    tokens_streamed: int = Field(0, ge=0)
    context_tokens: int = Field(0, ge=0)
    total_found: int = Field(0, ge=0)
    execution_time_ms: float = Field(..., ge=0.0)
