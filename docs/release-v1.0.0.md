# brain-router-py v1.0.0 — notas de versão e checklist de publicação

> 🎉 **v1.0.0: o roadmap de 100 PRs está fechado.** O `brain-router-py` sai da fase de construção
> com busca híbrida (pgvector HNSW + full-text do PostgreSQL + RRF), servidor MCP, API HTTP v1,
> avaliação de qualidade no CI e operação observável. A lista completa do que entrou está no
> [`CHANGELOG.md`](../CHANGELOG.md#100---2026-12-15).

## 1. Destaques

- **RAG híbrido calibrável:** `alpha`, `k` do RRF, cortes por score e perfis de recall do HNSW,
  com o [guia de calibração](tuning-guide.md) e a [matemática](architecture-math.md) verificados
  em CI.
- **Duas portas de entrada com o mesmo contrato:** tools MCP (stdio e SSE) e a API HTTP v1
  ([`api-v1.md`](api-v1.md)) usada pelo `flow-gateway-go` e pelo `agent-studio-ts`.
- **Ingestão idempotente:** por HTTP, MCP ou `brain-router ingest`, com o
  [guia de ingestão](ingestion-guide.md).
- **Qualidade medida, não suposta:** quality gate (≥ 0,85), detector de alucinações, métricas de
  fidelidade, relevância e contexto, profiler de memória e testes de carga no CI.
- **Operação:** `/healthz`, `/metrics`, dashboard Grafana, tracing OpenTelemetry correlacionado
  com o gateway e fallback léxico quando os embeddings caem.

## 2. Compatibilidade

A partir da 1.0.0, valem as regras do SemVer para:

- o contrato da seção 2 de [`api-v1.md`](api-v1.md) (rotas, schemas e envelope de erro);
- os schemas de entrada e saída das tools MCP (`app/schemas/mcp.py`);
- os nomes e rótulos das métricas de [`observability.md`](observability.md).

Quem já integrava com a `0.1.0` não precisa mudar nada: a release não altera nenhum desses
contratos. Só mudam os números de versão (pacote, OpenAPI `info.version` e `serverInfo` do MCP).

## 3. Checklist de publicação

A tag **só é criada depois do merge do PR da release** na `main` e com o aval do coordenador.
Antes, confira:

1. A versão é a mesma em todo lugar (`tests/test_release.py` garante): `pyproject.toml`,
   `app.__version__`, `uv.lock`, o OpenAPI e o servidor MCP.
2. O `CHANGELOG.md` tem a seção `[1.0.0]` com a data do dia e o link de comparação.
3. Os workflows da `main` estão verdes no commit do merge — verificada em CI:

| workflow | arquivo |
|---|---|
| CI | `ci.yml` |
| Docker | `docker.yml` |
| Compose | `compose.yml` |
| Auditoria | `audit.yml` |
| Memória | `memleak.yml` |

4. Publique a tag anotada e a release, a partir do commit do merge:

```bash
git checkout main && git pull --ff-only
git tag -a v1.0.0 -m "brain-router-py v1.0.0"
git push origin v1.0.0
gh release create v1.0.0 --title "brain-router-py v1.0.0" --notes-file docs/release-v1.0.0.md
```

5. Avise os repositórios vizinhos (`flow-gateway-go`, `agent-studio-ts`) de que o contrato v1 do
   RAG está congelado na tag `v1.0.0`.

Se algo der errado depois do push da tag, não a mova: corrija na `main` e publique a `1.0.1`.
