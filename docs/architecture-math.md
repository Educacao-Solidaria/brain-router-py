# Matemática da busca híbrida: RRF, similaridade vetorial e ranking léxico

Este artigo descreve, com as constantes **reais** do código, a teoria por trás da busca híbrida do
`brain-router-py` (`POST /api/v1/search`, tool MCP `hybrid_search`). As tabelas marcadas com
"verificada em CI" são lidas por `tests/test_docs_architecture_math.py`: se o código mudar e o
texto não, o teste quebra.

## 1. Visão geral do fluxo

```mermaid
flowchart LR
    Q["consulta + alpha + top_k"] --> E["embed_query"]
    Q --> S["full-text: ts_rank_cd"]
    E --> D["pgvector HNSW: 1 - cos_dist"]
    D --> F["RRF ponderado por alpha"]
    S --> F
    F --> X["dedup + corte min_rrf_score"]
    X --> R["rerank opcional"]
    R --> O["top_k resultados"]
```

1. Cada motor busca `fetch_k = min(MAX_CANDIDATES, max(top_k, top_k · candidate_multiplier))`
   candidatos (`app/search/pipeline.py`): pedir mais que `top_k` dá ao RRF documentos que só um
   motor viu.
2. Os dois rankings são fundidos por RRF (`app/search/rrf.py`, `app/search/engine.py`).
3. Duplicatas são removidas, o corte opcional `min_rrf_score` é aplicado e o reranker (se houver)
   reordena.

## 2. Busca vetorial (densa)

Dado o embedding da consulta $q$ e o de um chunk $d$, o pgvector calcula a **distância de
cosseno** (`<=>`) e o código devolve a similaridade:

$$
\operatorname{sim}(q, d) = 1 - \operatorname{dist}_{\cos}(q, d) = \frac{q \cdot d}{\lVert q\rVert\,\lVert d\rVert} \in [-1, 1]
$$

- `ORDER BY embedding <=> :query` ascendente preserva o índice HNSW; o filtro `<= 2.0` descarta o
  `NaN` gerado por vetores nulos ($\lVert d\rVert = 0$).
- `min_vector_score` (padrão `0.0`) corta por $\operatorname{sim} \ge$ limiar.
- O score vai para `dense_score`; para o RRF importa só a **posição** (rank 1-based).

### 2.1 HNSW: custo e recall

O HNSW (Hierarchical Navigable Small World) é um grafo em camadas: a busca desce de camada em
camada mantendo uma lista de `ef_search` candidatos. Custo típico $O(\log N)$ por consulta (contra
$O(N \cdot \dim)$ da varredura exata), em troca de recall aproximado.

- `m` (ligações por nó) e `ef_construction = 4·m` valem na construção do índice.
- Por consulta, `ef_search_for(limit, recall, filtered)` em `app/storage/hnsw.py`:

$$
\text{ef\_search} = \min\Big(\max\big(\max(\text{limit}\cdot f,\ \text{piso}) \cdot (2 \text{ se filtrado}),\ \text{limit}\big),\ 1000\Big)
$$

Perfis $(m, f, \text{piso})$ — verificada em CI:

| perfil | m | f | piso |
|---|---:|---:|---:|
| `fast` | 12 | 1 | 20 |
| `balanced` | 16 | 2 | 40 |
| `high` | 32 | 4 | 100 |

Exemplos — verificada em CI:

| chamada | ef_search |
|---|---:|
| `ef_search_for(10)` | 40 |
| `ef_search_for(50, recall="high", filtered=True)` | 400 |
| `ef_search_for(900, recall="high")` | 1000 |

O HNSW devolve no máximo `ef_search` linhas; por isso o valor nunca fica abaixo do `limit`.

## 3. Ranking léxico (esparso): `ts_rank_cd`, não BM25

O motor textual (`app/storage/fulltext.py`) usa o full-text do PostgreSQL com dicionário
`portuguese` (stemming + stopwords) e ranqueia por **cover density** (`ts_rank_cd`). Diferente do
BM25, não há IDF (raridade do termo) nem saturação $k_1$; o score cresce com a proximidade e a
quantidade dos termos da consulta no texto.

- Documento indexado: `setweight(title_tsv, 'A') || setweight(content_tsv, 'B')`.
- Pesos `{D, C, B, A}` = `{0.1, 0.2, content_weight, title_weight}`, com
  `title_weight = 1.0` e `content_weight = 0.4`: termo no título vale 2,5× termo no corpo.
- Normalização `33 = 1 | 32`: divide por $1 + \log(\text{len})$ (documento longo não ganha só
  por ser longo) e depois aplica $r / (r + 1)$, levando o score a $[0, 1)$.
- Modo `websearch`: casa a consulta exata (`websearch_to_tsquery`, AND), buscando candidatos com
  qualquer termo (OR) no conteúdo ou título; modo `any`: OR puro.

O score vai para `sparse_score`; como na densa, o RRF usa só o rank.

## 4. Reciprocal Rank Fusion (RRF)

Para um conjunto de motores $M$, peso $w_m \ge 0$ e posição 1-based $r_m(d)$ do documento $d$ no
motor $m$ (termo ausente se $d$ não aparece em $m$):

$$
\operatorname{RRF}(d) = \sum_{m \in M,\ d \in m} \frac{w_m}{k + r_m(d)}
$$

No `RRFEngine.fuse`, os pesos vêm do `alpha` do pedido:

$$
w_{\text{dense}} = \alpha, \qquad w_{\text{sparse}} = 1 - \alpha
$$

`alpha = 1.0` desliga o esparso e `alpha = 0.0` desliga o denso (o motor com peso 0 nem entra).

**Por que RRF.** Os scores dos motores vivem em escalas incomparáveis (cosseno em $[-1, 1]$,
`ts_rank_cd` em $[0, 1)$ com outra distribuição). O RRF usa só posições, então não precisa
calibrar escalas. A constante $k$ amortece o topo: com $k = 60$, a diferença entre o 1º e o 2º
lugar é $\frac{1}{61} - \frac{1}{62} \approx 2{,}6 \cdot 10^{-4}$, pequena frente ao ganho de
aparecer nos dois motores — consenso vence um pico isolado.

**Limites.** Com $|M|$ motores e peso total $W = \sum w_m$:

$$
0 < \operatorname{RRF}(d) \le \frac{W}{k + 1}
$$

Com `alpha` qualquer, $W = 1$ e o máximo é $\frac{1}{61} \approx 0{,}016393$ (1º lugar nos dois
motores). Desempate: `rrf_score` decrescente e, no empate, `chunk.id` crescente (determinístico).
O score é arredondado em 6 casas.

Constantes — verificada em CI:

| constante | valor | onde |
|---|---:|---|
| `DEFAULT_RRF_K` | 60 | `app/search/engine.py` |
| `DEFAULT_CANDIDATE_MULTIPLIER` | 2 | `app/search/pipeline.py` |
| `MAX_CANDIDATES` | 100 | `app/search/pipeline.py` |
| `DEFAULT_RERANK_CANDIDATES` | 20 | `app/search/pipeline.py` |
| `DEFAULT_TITLE_WEIGHT` | 1.0 | `app/storage/fulltext.py` |
| `DEFAULT_CONTENT_WEIGHT` | 0.4 | `app/storage/fulltext.py` |
| `DEFAULT_NORMALIZATION` | 33 | `app/storage/fulltext.py` |

### 4.1 Exemplo resolvido

Densa (por cosseno): `a` (0,91), `b` (0,85), `c` (0,80). Esparsa (por `ts_rank_cd`): `c` (0,42),
`a` (0,30), `d` (0,12). Com $k = 60$ e $\alpha = 0{,}5$:

$$
\begin{aligned}
\operatorname{RRF}(a) &= \tfrac{0{,}5}{61} + \tfrac{0{,}5}{62} = 0{,}016261 \\
\operatorname{RRF}(c) &= \tfrac{0{,}5}{63} + \tfrac{0{,}5}{61} = 0{,}016133 \\
\operatorname{RRF}(b) &= \tfrac{0{,}5}{62} = 0{,}008065 \\
\operatorname{RRF}(d) &= \tfrac{0{,}5}{63} = 0{,}007937
\end{aligned}
$$

Resultado de `fuse_results(dense, sparse, alpha=0.5)` — verificada em CI:

| chunk | rrf_score | rank |
|---|---:|---:|
| a | 0.016261 | 1 |
| c | 0.016133 | 2 |
| b | 0.008065 | 3 |
| d | 0.007937 | 4 |

`c`, 3º na densa, sobe para 2º por aparecer bem nos dois motores; `b` e `d`, vistos por um só,
ficam com cerca de metade do score.

## 5. Normalização e limiares

- `min_max_normalize` (`app/search/dedup.py`), usada com `normalize_rrf=True`:

$$
\hat{s}_i = \frac{s_i - \min_j s_j}{\max_j s_j - \min_j s_j}
$$

  Lista com todos iguais (inclusive um só) vira `1.0`; `None`/NaN/±inf viram `0.0` e ficam fora
  do mínimo e do máximo. No exemplo acima: `a` → 1.0, `c` → 0.984623, `b` → 0.015377, `d` → 0.0.
- Limiares (`ScoreThresholdConfig`, `app/search/threshold.py`): `min_vector_score`,
  `min_sparse_score` e `min_rrf_score` (`0.0` = desligado) e `min_rerank_score` (`None` =
  desligado), com `min_keep` garantindo um mínimo de resultados. O corte do RRF roda **depois** da fusão, para
  que `total_found` reflita o que sobreviveu.
- Deduplicação (`deduplicate`, `min_overlap = 0.5`): mesmo `chunk.id`, mesmo texto (sem caixa e
  espaços) ou, no mesmo documento, contenção/sobreposição de spans $\ge$ 50% do menor; fica o de
  maior `rrf_score`.

## 6. Modo degradado (fallback léxico)

Se o provedor de embeddings falha (`EmbeddingServiceError`, disjuntor aberto ou prazo estourado),
a densa devolve vazio e o pipeline usa $\alpha_{\text{efetivo}} = 0$:

$$
\operatorname{RRF}(d) = \frac{1}{k + r_{\text{sparse}}(d)}
$$

isto é, a ordem é exatamente a do `ts_rank_cd`. A resposta sai com `X-Search-Degraded: lexical`
(`app/search/fallback.py`), sem mudar o schema. O disjuntor abre após `threshold = 3` falhas
seguidas e tenta de novo após `reset_seconds = 30`.

## 7. Complexidade

Com $n_d, n_s \le$ `fetch_k` candidatos por motor ($\le$ `MAX_CANDIDATES` = 100):

| etapa | custo |
|---|---|
| densa (HNSW) | $O(\text{ef\_search} \cdot \log N)$ distâncias de dimensão $\dim$ |
| esparsa (GIN + `ts_rank_cd`) | proporcional às listas de postings dos termos |
| RRF | $O((n_d + n_s)\log(n_d + n_s))$: soma em dicionário + ordenação |
| dedup | $O(n^2)$ no pior caso, com $n \le n_d + n_s \le 200$ |

O custo dominante é o I/O dos dois motores (em paralelo via `asyncio.gather`); a fusão é
desprezível.
