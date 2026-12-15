# Guia de ingestão de novos dados (brain-router-py)

> Passo a passo para colocar documentos novos na base do RAG: o `POST /api/v1/index`, o schema
> `IndexDocumentInput`, o chunking com sobreposição, tenant e metadados, os erros e o que fazer com
> cada um. O contrato da rota é o da seção 2 de [`api-v1.md`](api-v1.md); este guia não o muda.
>
> As tabelas e o exemplo marcados **"verificada em CI"** são lidos por
> `tests/test_docs_ingestion_guide.py` e comparados com o código (schema, constantes e a própria
> API rodando com um backend em memória). Mudou o código sem atualizar o texto: o teste quebra.

## 1. Os caminhos de ingestão

| caminho | quando usar | código |
|---|---|---|
| `POST /api/v1/index` | um documento por pedido, vindo de outro serviço (o upload do studio, o gateway) | `app/api/app.py` → `app/ingest.py:index_handler` |
| tool MCP `index_document` | um agente indexando pelo servidor MCP (`brain-router mcp`) | `app/mcp/tools.py:register_index_document` |
| `brain-router ingest <pasta>` | carga em lote de uma pasta de `.md`/`.txt`/`.json` | `app/ingest.py:ingest_directory` |
| `brain-router migrate --seed <pasta>` | carga inicial no container, logo depois das migrações | `app/__main__.py` |

Os quatro passam pela mesma limpeza (`sanitize_text`), pelo mesmo chunker (`chunk_text`) e pelos
mesmos limites de `chunk_size`/`chunk_overlap`. A diferença é a origem do texto e do `source_uri`.

> **Atenção:** a fábrica do container (`app/api/server.py`) ainda sobe sem backend de indexação:
> ali o `/api/v1/index` responde **503 `backend_unavailable`** até a composição com embeddings e
> Postgres. Quem monta o app com `create_app(index=index_handler(db, embedder, model=...))` (como
> `app/bench/ingest_server.py`) tem a rota completa.

## 2. Pré-requisitos

1. Postgres com pgvector migrado: `uv run brain-router migrate` (espera o banco e aplica as
   migrações).
2. `DATABASE_URL` e `OPENROUTER_API_KEY` no ambiente: sem eles o `Settings` recusa a partida (e o
   erro não ecoa o valor). Os embeddings saem da OpenRouter; o modelo padrão é o da tabela 7.
3. Texto em UTF-8. O backend **não extrai texto de PDF**: converta antes e mande o texto.

## 3. Passo a passo pelo HTTP

**Passo 1 — monte o corpo.** Só `title`, `content` e `source_uri` são obrigatórios. Exemplo de
pedido — verificada em CI:

```json
{
  "title": "Calendário escolar 2027",
  "content": "A matrícula abre em março. Traga RG e CPF.\n\nAs aulas começam em abril.",
  "source_uri": "file:///docs/calendario-2027.md",
  "tenant_id": "escola-a",
  "chunk_size": 500,
  "chunk_overlap": 50
}
```

**Passo 2 — envie com `Content-Type: application/json`** (sem ele o corpo não é lido como JSON e
a resposta é 422; o `curl -d` sozinho manda form):

```bash
curl -sS -X POST http://localhost:8000/api/v1/index \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: carga-2027-001' \
  --data @calendario.json
```

**Passo 3 — leia a resposta.** Sucesso é **201** com `IndexDocumentOutput`:

```json
{"document_id": "<32 hex>", "chunks_created": 1, "success": true, "message": "indexado"}
```

**Passo 4 — confira na busca.** `POST /api/v1/search` com `{"query": "matrícula", "tenant_id":
"escola-a"}` deve trazer os chunks novos; `chunk.metadata.source_uri` aponta para a origem.

### Campos de `IndexDocumentInput` — verificada em CI

| campo | tipo | obrigatório | padrão | limites |
|---|---|---|---|---|
| `title` | `str` | sim | — | mínimo 1 caractere; vazio depois da limpeza = 422 |
| `content` | `str` | sim | — | mínimo 1 caractere; vazio depois da limpeza = 422 |
| `source_uri` | `str` | sim | — | sem caractere de controle ou invisível |
| `tenant_id` | `str` | não | `default` | sem caractere de controle ou invisível |
| `chunk_size` | `int` | não | `500` | 50–4000 |
| `chunk_overlap` | `int` | não | `50` | 0–500 |

### Campos de `IndexDocumentOutput` — verificada em CI

| campo | tipo | significado |
|---|---|---|
| `document_id` | `str` | id determinístico da versão (seção 5) |
| `chunks_created` | `int` | chunks gravados neste pedido; `0` = a versão já estava lá |
| `success` | `bool` | `true` em todo 201 |
| `message` | `str` | `indexado` ou o motivo de não gravar nada |

## 4. Chunking e sobreposição

O `content` limpo é dividido por `chunk_text` (`app/chunking/semantic.py`) em parágrafos, depois
em frases; as frases são empacotadas em chunks de até `chunk_size` tokens. Cada chunk novo repete
o fim do anterior, até `chunk_overlap` tokens, **sem cortar frase**: a sobreposição é sempre de
frases inteiras (só a frase maior que `chunk_size` é partida entre palavras). Uma palavra sozinha
maior que `chunk_size` sai num chunk acima do teto (cortá-la seria pior). `chunk_overlap >=
chunk_size` é aceito e vale como "o máximo que couber".

- **Tokens:** no `/api/v1/index` e no `ingest`, os tokens são os do tokenizer do modelo de
  embedding (`token_counter(model)`, tiktoken); o `chunk_text` chamado direto conta palavras.
- **Ids dos chunks:** `"{document_id}:{n}"`, com `n` a partir de 0 — o mesmo texto gera os mesmos
  ids. Cada chunk guarda `metadata.position` (`start_char`, `end_char`, `line_start`,
  `line_end`) para a citação.

Exemplo em escala pequena (`chunk_text(EXEMPLO, "doc", max_tokens=12, overlap_tokens=4)`,
contando palavras; o texto tem três parágrafos) — verificada em CI:

| id | tokens | conteúdo |
|---|---|---|
| `doc:0` | 9 | A matrícula abre em março. Traga RG e CPF. |
| `doc:1` | 9 | As aulas começam em abril. O material é gratuito. |
| `doc:2` | 9 | O material é gratuito. ⏎⏎ Dúvidas vão para a secretaria. |

O `doc:2` repete "O material é gratuito." (4 palavras = o `overlap_tokens`): uma pergunta que cai
na fronteira dos parágrafos ainda acha o contexto inteiro num chunk só. Já o `doc:1` não repete
"Traga RG e CPF." (4 palavras): a sobreposição nunca estoura o teto do chunk seguinte — o
orçamento é `min(overlap_tokens, max_tokens - tokens que entram)`, aqui `min(4, 12 - 9) = 3`.

Como escolher:

| tipo de texto | `chunk_size` | `chunk_overlap` |
|---|---|---|
| FAQ, avisos curtos | 200–300 | 20–30 |
| regimentos, manuais (padrão) | 500 | 50 |
| textos longos e corridos | 800–1200 | 100–150 |

Chunk maior = menos vetores e mais contexto por resultado, mas busca menos precisa e prompt mais
caro. Overlap acima de ~20% do `chunk_size` só multiplica embedding pago.

## 5. Tenant, coleção, metadados e idempotência

- **`tenant_id`** isola os dados: a busca com `tenant_id` só vê os chunks daquele tenant. Omitido,
  vale `default`. Use um id estável por escola/cliente (ex.: `escola-a`), nunca dado pessoal.
- **Coleção:** não vem no corpo; é a do servidor (`index_handler(..., collection_id=...)`,
  padrão `default`). No `ingest`, `--collection-id`.
- **Metadados dos chunks:** `source_uri` (como veio no pedido) e `position`. O pedido não aceita
  metadados livres: o que precisar filtrar, codifique no `source_uri` ou no tenant.
- **`document_id`** é o SHA-256 (32 hex) de `FORMAT_VERSION`, tenant, coleção, `source_uri`,
  `chunk_size`, `chunk_overlap`, modelo, dimensão e do texto limpo. Consequências:
  - reenviar o mesmo documento não paga embedding: 201 com `chunks_created: 0` e a mensagem
    `sem mudança: esta versão já estava indexada`;
  - texto novo no mesmo `source_uri` (mesmo tenant e coleção) **substitui** a versão anterior,
    numa transação com trava — duas cargas simultâneas não deixam duas versões;
  - mudar `chunk_size`/`chunk_overlap` gera outra versão (reindexa o documento).

## 6. Carga em lote: `brain-router ingest`

```bash
uv run brain-router ingest ./docs-escola --tenant-id escola-a --dry-run   # só relata
uv run brain-router ingest ./docs-escola --tenant-id escola-a             # grava
```

Lê recursivamente os arquivos com extensão da tabela abaixo; ocultos (`.git`, `.obsidian`) ficam
de fora, symlinks e arquivos ilegíveis, acima do teto ou fora de UTF-8 vão para o relatório como
pulados (`-`). O `source_uri` é o `file://` absoluto do arquivo. Sai com código 1 se parou no
meio: rodar de novo retoma (o que já estava gravado vira "sem mudança").

## 7. Limites e padrões — verificada em CI

| nome | valor | onde |
|---|---|---|
| `DEFAULT_MAX_BODY_BYTES` | 2097152 | `app/api/app.py` |
| `DEFAULT_MAX_BYTES` | 2097152 | `app/ingest.py` |
| `SUFFIXES` | .json .md .txt | `app/ingest.py` |
| `FORMAT_VERSION` | 1 | `app/ingest.py` |
| `DEFAULT_MODEL` | openai/text-embedding-3-small | `app/tokens.py` |
| `INDEX_DOCUMENT_TOOL` | index_document | `app/mcp/tools.py` |

## 8. Erros e solução de problemas

Todo erro vem no envelope `{"error": {"code": str, "message": str}}`, com o `X-Request-Id` ecoado:
procure-o no log do servidor (campo `request_id`). A mensagem de validação diz campo e regra,
nunca o valor enviado.

### Erros da ingestão — verificada em CI

| status | `code` | `message` | o que fazer |
|---|---|---|---|
| 422 | `validation_error` | source_uri: Field required | inclua `source_uri` (caminho ou URL da origem) |
| 422 | `validation_error` | content: String should have at least 1 character | não envie documento vazio |
| 422 | `validation_error` | chunk_size: Input should be greater than or equal to 50 | use `chunk_size` entre 50 e 4000 |
| 422 | `validation_error` | chunk_overlap: Input should be less than or equal to 500 | use `chunk_overlap` entre 0 e 500 |
| 422 | `validation_error` | title vazio depois da limpeza | o título só tinha espaço ou caractere invisível |
| 422 | `validation_error` | content vazio depois da limpeza | o texto só tinha espaço ou caractere invisível (ex.: PDF lido como texto) |
| 422 | `validation_error` | source_uri vazio ou com caractere de controle ou invisível | normalize a URI; ela entra na identidade da versão e não é limpa |
| 422 | `validation_error` | corpo: Input should be a valid dictionary or object to extract fields from | faltou `Content-Type: application/json` |
| 413 | `payload_too_large` | corpo do pedido acima de 2097152 bytes | divida o documento em partes com `source_uri` próprios |
| 503 | `backend_unavailable` | a indexação não está configurada neste servidor | o app subiu sem `index=` (seção 1) |

Outros sintomas:

- **502 `embedding_service_error`** — a OpenRouter falhou ou recusou a chave: confira
  `OPENROUTER_API_KEY` e o saldo; o pedido pode ser repetido (é idempotente).
- **429 `rate_limited`** — respeite o `Retry-After` antes de reenviar.
- **`chunks_created: 0` sem erro** — a mesma versão já estava gravada (seção 5); nada a fazer.
- **Documento não aparece na busca** — confira se a busca usa o mesmo `tenant_id` da ingestão e se
  o servidor de busca aponta para a mesma coleção.
- **500 `internal_error`** — o detalhe fica só no log; procure pelo `X-Request-Id`.

## 9. Checklist antes de uma carga grande

1. `--dry-run` do `ingest` (ou um documento pelo HTTP) para ver chunks e tokens previstos.
2. Mesmo `chunk_size`/`chunk_overlap` das cargas anteriores, salvo reindexação intencional.
3. `tenant_id` e coleção corretos; `source_uri` estável (é a chave de substituição).
4. Depois da carga: `uv run brain-router report` (chunks sem embedding) e uma busca de conferência.
