# Guia de calibração: pesos do RRF, limiares de corte e `ef_search`

> Como ajustar a relevância da busca híbrida (`POST /api/v1/search`, tool MCP `hybrid_search`)
> para um acervo novo: o `alpha` e o `k` do RRF, os cortes por score e o recall do HNSW. A teoria
> (fórmulas, provas, complexidade) está em [`architecture-math.md`](architecture-math.md); aqui fica
> o **como calibrar**, com os números que o código produz.
>
> Tabelas marcadas **"verificada em CI"** são lidas por `tests/test_docs_tuning_guide.py` e
> recalculadas com as funções e constantes reais. Mudou o código sem atualizar o texto: o teste
> quebra.

## 1. Os botões e seus padrões — verificada em CI

| botão | padrão | faixa | onde se ajusta |
|---|---|---|---|
| `alpha` | 0.5 | 0–1 | por pedido (`HybridSearchInput`) |
| `top_k` | 5 | 1–50 | por pedido (`HybridSearchInput`) |
| `k` | 60 | ≥ 1 | `RRFEngine(k=...)` na composição |
| `candidate_multiplier` | 2 | ≥ 1 | `HybridSearchPipeline(candidate_multiplier=...)` |
| `expansion_weight` | 0.5 | 0–1 | `HybridSearchPipeline(expansion_weight=...)` |
| `min_vector_score` | 0.0 | ≥ 0 | env `MIN_VECTOR_SCORE` (`ScoreThresholdConfig`) |
| `min_sparse_score` | 0.0 | ≥ 0 | env `MIN_SPARSE_SCORE` (`ScoreThresholdConfig`) |
| `min_rrf_score` | 0.0 | ≥ 0 | env `MIN_RRF_SCORE` (`ScoreThresholdConfig`) |
| `min_rerank_score` | None | 0–1 | env `MIN_RERANK_SCORE` (`ScoreThresholdConfig`) |
| `min_keep` | 0 | ≥ 0 | `ScoreThresholdConfig(min_keep=...)` |
| `rerank_weight` | 1.0 | 0–1 | `RerankConfig(rerank_weight=...)` |
| `recall` | balanced | fast, balanced, high | `PgVectorStore(recall=...)` |

Regra de ouro: **mude um botão por vez** e meça (seção 6). Corte `0.0` e `None` significam
desligado.

## 2. `alpha`: quanto pesa cada motor

O RRF dá a cada documento $\sum_m w_m / (k + r_m)$, com $w_{\text{dense}} = \alpha$ e
$w_{\text{sparse}} = 1 - \alpha$. Só as **posições** contam, não os scores brutos. Os extremos
são exatos: `alpha = 1.0` nem roda a busca textual (modo `dense`), `alpha = 0.0` nem chama o
embedding (modo `lexical`); qualquer valor entre eles é `hybrid` (é o rótulo `mode` das métricas).

Exemplo: a densa acha `conceito`, `sinonimo`, `artigo-12` (nesta ordem); a textual acha
`artigo-12`, `sigla`, `conceito`. Ordem fundida por `alpha` (`fuse_results`, $k = 60$) —
verificada em CI:

| alpha | ordem | `rrf_score` do 1º |
|---|---|---|
| 0.0 | artigo-12, sigla, conceito | 0.016393 |
| 0.3 | artigo-12, conceito, sigla, sinonimo | 0.016237 |
| 0.5 | artigo-12, conceito, sigla, sinonimo | 0.016133 |
| 0.7 | conceito, artigo-12, sinonimo, sigla | 0.016237 |
| 1.0 | conceito, sinonimo, artigo-12 | 0.016393 |

Leituras:

- Os dois documentos vistos pelos **dois** motores (`artigo-12`, `conceito`) ficam no topo em
  todo `alpha` intermediário: o consenso é o que o RRF premia.
- Em `0.5` os dois empatam (0.016133) e o desempate é `chunk.id` crescente — determinístico, mas
  arbitrário. Se o empate acontece muito no seu acervo, saia do `0.5`.
- `sinonimo` (só na densa) e `sigla` (só na textual) trocam de lugar quando `alpha` cruza `0.5`.

Pontos de partida por cenário:

| cenário | `alpha` | por quê |
|---|---|---|
| perguntas em linguagem natural, paráfrases | 0.7 | a densa acha o sentido sem a palavra exata |
| uso geral (padrão) | 0.5 | equilíbrio; consenso decide |
| siglas, códigos, números de artigo, nomes próprios | 0.3 | o léxico acerta o termo exato que o embedding dilui |
| busca por identificador exato | 0.0 | sem custo de embedding |

O gateway e o studio mandam o `alpha` por pedido: dá para usar valores diferentes por tela ou
por intenção, sem reiniciar nada.

## 3. `k`: o amortecimento do topo

`k` grande achata as diferenças entre posições (o consenso pesa mais que a posição); `k` pequeno
dá mais valor a quem ficou em 1º num motor só. Efeito para um motor com peso 1 — verificada em
CI:

| k | teto $1/(k+1)$ | 1º − 2º | 1º ÷ 10º |
|---|---|---|---|
| 10 | 0.090909 | 0.007576 | 1.818 |
| 30 | 0.032258 | 0.001008 | 1.290 |
| 60 | 0.016393 | 0.000264 | 1.148 |
| 120 | 0.008264 | 0.000068 | 1.074 |

Com o padrão 60, o 1º lugar vale só 14,8% mais que o 10º: estar nos dois motores (dobra o score)
vence qualquer posição isolada. Baixe para 20–30 só se a avaliação mostrar que o 1º de um motor
costuma ser a resposta certa e o outro motor erra muito. Mudar `k` muda a escala de todos os
`rrf_score`: **recalibre o `min_rrf_score` junto**.

## 4. Limiares de corte

Ordem no pipeline: `min_vector_score` (cosseno, na densa) e `min_sparse_score` (`ts_rank_cd`, na
textual) cortam **antes** da fusão; `min_rrf_score` corta **depois** da fusão (e o `total_found`
já reflete o corte); `min_rerank_score` corta depois do reranker. `min_keep` garante um mínimo de
resultados mesmo abaixo do corte. As variáveis de ambiente são lidas na partida
(`ScoreThresholdConfig.from_settings`); `min_keep` não tem variável.

O `rrf_score` é pequeno e depende de `alpha` e `k`. Para escolher o corte, pense em **quem deve
passar**: um documento na posição $r$ de um motor só, com peso $w$, vale $w/(k+r)$. Referências
com $k = 60$ e `alpha = 0.5` — verificada em CI:

| situação do documento | `rrf_score` |
|---|---|
| 1º nos dois motores (teto) | 0.016393 |
| 10º nos dois motores | 0.014286 |
| 1º num motor só | 0.008197 |
| 10º num motor só | 0.007143 |
| 40º num motor só | 0.005 |

Consequências práticas:

- `min_rrf_score = 0.0082` deixa passar só quem os **dois** motores viram (com `alpha = 0.5`):
  bom para respostas que precisam de precisão, ruim para paráfrases sem palavra em comum.
- Para cortar ruído do fundo da lista sem perder o "visto por um motor só", use algo como `0.006`
  (passa até a posição 23 de um motor: $0{,}5/(60+23) \approx 0{,}00602$).
- Com `RRFEngine(normalize_rrf=True)` os scores fundidos vão para $[0, 1]$ (min-max) e o
  `min_rrf_score` passa a valer nessa escala.
- `min_vector_score` depende do modelo de embedding (o cosseno de um acerto costuma ficar bem
  abaixo de 1 e varia por modelo): meça a distribuição antes, comece baixo e suba devagar.
- `min_rerank_score` (0–1) é o corte mais confiável quando há reranker: o score do cross-encoder
  é comparável entre consultas, o do RRF não. Com `rerank_weight < 1` a ordem final mistura o
  rerank normalizado com o RRF normalizado: $w \cdot \text{rerank} + (1 - w) \cdot \text{rrf}$.

## 5. `ef_search`: recall contra latência

Cada motor busca `fetch_k = min(100, max(top_k, top_k · candidate_multiplier))` candidatos, e o
`PgVectorStore` pede ao HNSW `ef_search_for(fetch_k, recall=..., filtered=...)`. O perfil também
fixa o índice (`m`, `ef_construction = 4·m`, que só mudam com REINDEX). `ef_search` por `top_k`
com o `candidate_multiplier` padrão — verificada em CI:

| `top_k` | `fetch_k` | fast | balanced | high | balanced filtrado |
|---|---|---|---|---|---|
| 5 | 10 | 20 | 40 | 100 | 80 |
| 10 | 20 | 20 | 40 | 100 | 80 |
| 20 | 40 | 40 | 80 | 160 | 160 |
| 50 | 100 | 100 | 200 | 400 | 400 |

Perfis do índice — verificada em CI:

| perfil | m | ef_construction |
|---|---|---|
| fast | 12 | 48 |
| balanced | 16 | 64 |
| high | 32 | 128 |

Como escolher:

- **balanced** (padrão) serve à maioria: com `top_k` até 10 o `ef_search` fica no piso 40, o
  padrão do pgvector.
- **high** quando a avaliação mostra resposta certa fora do top-k só na densa (recall baixo) e há
  folga de latência: ~2,5× mais candidatos por consulta e o dobro de ligações por nó (`m`).
- **fast** para acervos pequenos ou latência apertada; perde recall primeiro nos filtros.
- Filtro (tenant, metadados) dobra o `ef_search`, porque o Postgres filtra depois do índice. Filtro
  muito seletivo pode exigir a varredura iterativa do pgvector (veja o `hnsw.py`).
- Meça com `uv run python -m app.bench.vector_search --vectors 50000 --queries 300`: o relatório
  dá recall@10 e latência de cada perfil contra a busca exata.

## 6. Procedimento de calibração

1. **Monte o gabarito:** 50–200 perguntas reais com o trecho que as responde (o formato do
   dataset de `app/evals`).
2. **Linha de base:** padrões da seção 1; meça o acerto no top-k e a latência p95.
3. **`alpha`:** varra 0.3, 0.5 e 0.7 por pedido (sem reiniciar); fique com o melhor, separado por
   tipo de pergunta se o acervo misturar siglas e texto corrido.
4. **Cortes:** com o `alpha` escolhido, olhe o `rrf_score` do último acerto e do primeiro erro em
   cada pergunta; ponha o `min_rrf_score` entre os dois (tabela da seção 4) e um `min_keep` de 1–3
   se a interface não pode voltar vazia.
5. **Recall:** se o acerto ficou fora do top-k e só a densa o acharia, suba o perfil para `high`
   (ou o `candidate_multiplier`); confira a latência.
6. **Trave no CI:** o `quality-gate` (`uv run python -m app.evals.gate`) falha abaixo de 0,85;
   rode-o antes de mudar o padrão em produção.

Sintomas comuns:

| sintoma | ajuste |
|---|---|
| sigla ou código exato não aparece | baixe o `alpha` (0.3) |
| paráfrase sem palavra em comum não aparece | suba o `alpha` (0.7); confira `min_rrf_score` |
| resposta vazia em pergunta válida | corte alto demais: baixe `min_rrf_score`/`min_vector_score` ou use `min_keep` |
| muito resultado irrelevante no fim | `min_rrf_score` ~0.006 ou `min_rerank_score` |
| resultado certo some com filtro de tenant | perfil `high` ou varredura iterativa |
| latência alta na densa | perfil `fast` ou `top_k` menor |
