# Changelog

Todas as mudanças relevantes do `brain-router-py` ficam registradas aqui. O formato segue o
[Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o projeto adota o
[Versionamento Semântico](https://semver.org/lang/pt-BR/). A estrutura deste arquivo (ordem das
versões, datas, seções e links) é conferida por `tests/test_release.py`.

## [1.0.0] - 2026-12-15

Primeira versão estável: fecha o roadmap de 100 PRs do RAG híbrido com servidor MCP. A partir
daqui, o contrato da API HTTP v1 (`docs/api-v1.md`), os schemas de `app/schemas/mcp.py` e os
nomes e rótulos das métricas Prometheus seguem o SemVer: quebra só numa versão major.

### Adicionado

- **Busca híbrida:** cliente pgvector com índice HNSW cosine e afinamento de `m`,
  `ef_construction` e `ef_search` por perfil; busca textual do PostgreSQL com pesos de título e
  corpo (`ts_rank_cd`); motor RRF ponderado por `alpha`; pipeline integrado dense + sparse + RRF
  com deduplicação, normalização de scores, filtros por metadados, limiares de corte por etapa,
  expansão de consulta, janela de chunks vizinhos e reranking via OpenRouter.
- **Ingestão:** sanitizador de texto, contador de tokens com tiktoken, chunking semântico com
  sobreposição e suporte a Markdown e tabelas, parsers de Markdown, texto e JSON, inserção em lote
  (`executemany`/`COPY`), ingestor de diretórios idempotente (`brain-router ingest`) e cache de
  embeddings de consultas frequentes.
- **Servidor MCP (FastMCP, stdio e SSE):** tools `hybrid_search`, `index_document`,
  `delete_document`, `route_query`, `generate_rag_answer` e `run_eval`; prompts especializados
  em síntese de contexto e recursos com índices e coleções.
- **API HTTP v1 (FastAPI):** `POST /api/v1/search`, `/search/stream` (SSE) e `/index`,
  `GET /healthz` com detalhe por dependência, envelope de erro único, middlewares de CORS, GZip,
  rate limiting e `X-Request-Id`, e Swagger/ReDoc interativos.
- **Inteligência de contexto:** roteador semântico de intenção, sintetizador de prompts,
  compressor de contexto, anotador de citações com referências exatas, isolamento multitenant
  rígido, armazenamento de feedback e ponte de telemetria para o studio.
- **Qualidade:** métricas de fidelidade, relevância e precisão/recall de contexto, detector de
  alucinações, relatórios de auditoria em Markdown, calculador de custo por consulta e quality
  gate no CI (score médio ≥ 0,85).
- **Operação:** exportador Prometheus e rota `/metrics`, dashboard Grafana, tracing
  OpenTelemetry correlacionado com o `flow-gateway-go`, fallback léxico quando os embeddings caem,
  reconexão automática ao banco, monitor do pool, auditoria de vetores órfãos
  (`check-integrity`), relatório de uso, tarefas em background, seed e migração na partida.
- **Entrega:** Dockerfile multi-stage com uv e usuário não root, docker-compose com PostgreSQL e
  pgvector, smoke test da imagem final, auditoria de segurança (pip-audit e bandit), testes de
  carga (locust), benchmarks de busca vetorial e profiler de memória (tracemalloc) no CI.
- **Documentação:** contrato da API v1, observabilidade, matemática do RRF e da busca vetorial,
  guia de ingestão e guia de calibração, com tabelas verificadas em CI.

### Alterado

- Versão do pacote, da API (OpenAPI `info.version`) e do servidor MCP passa de `0.1.0` para
  `1.0.0`; o `FastMCPServer` usa `app.__version__` como padrão, em vez de um literal.

### Corrigido

- Chunking sem retenção do scanner de `re.finditer` em textos grandes.
- Falso positivo do profiler de memória causado pelo crescimento da tabela de `sys.intern`.

### Segurança

- Imagem do pgvector do CI fixada por digest, para que uma build nova da tag flutuante não mude
  o comportamento dos testes de integração sem revisão.

## [0.1.0] - 2026-10-19

### Adicionado

- Base do roadmap (Fase 1, importada no primeiro commit do repositório): pacote `app` e CLI
  `brain-router`, configuração por ambiente, schemas de domínio e das tools MCP, migrações
  Alembic, log estruturado, RRF inicial, cliente de embeddings da OpenRouter com batching e mock
  sem custo, e as ferramentas de qualidade (ruff, mypy, pytest).

[1.0.0]: https://github.com/Educacao-Solidaria/brain-router-py/compare/95853ec...v1.0.0
[0.1.0]: https://github.com/Educacao-Solidaria/brain-router-py/tree/95853ec
