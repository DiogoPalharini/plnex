# 🛰️ Busca Semântica de Imagens — Word2Vec vs Transformers

Aplicação Web **Single Page** (Flask) que realiza **busca semântica** em linguagem
natural sobre uma base de imagens de sensoriamento remoto. Esta é a **evolução** do
projeto anterior (baseado em *Bag of Words*): aqui o mecanismo principal de busca
usa **embeddings semânticos**, comparando **duas abordagens modernas** lado a lado:

1. **Word2Vec** (biblioteca *Gensim*)
2. **Transformers / LLM** (*Sentence Transformers*, modelo `all-MiniLM-L6-v2`)

> A base de dados é um arquivo **CSV** lido com **Pandas**. Não há banco de dados.

---

## 1. Introdução

Sistemas de busca tradicionais por palavra-chave falham quando o usuário escreve a
mesma ideia com palavras diferentes (*"corpos d'água"* vs *"imagens de água"*). A
**busca semântica** resolve isso representando frases como **vetores numéricos
(embeddings)** posicionados de modo que textos com significado parecido fiquem
próximos no espaço vetorial. A proximidade é medida pela **similaridade de
cosseno**.

Este projeto demonstra, de forma didática, **duas gerações** dessa técnica:
o **Word2Vec** (2013, embeddings de palavras) e os **Transformers** (2017+,
embeddings contextuais de frases inteiras).

## 2. Objetivos

- Interpretar consultas em **linguagem natural** e mapeá-las para uma **intenção**.
- Implementar e **comparar** Word2Vec e Transformers (intenção, similaridade e
  **tempo de execução**).
- Ser **robusto a erros de digitação** (*"droni"*, *"imagems"*, *"vegetaçao"*).
- Executar as consultas correspondentes com **Pandas** e exibir as imagens.
- Entregar uma **SPA** moderna e um relatório acadêmico reprodutível.

## 3. Conceitos de PLN (pipeline de pré-processamento)

Implementado em [`nlp/preprocessing.py`](nlp/preprocessing.py) e
[`nlp/spell_checker.py`](nlp/spell_checker.py). A função
`preprocessar(texto, verbose=True)` executa **7 etapas** e imprime cada uma no
console:

| # | Etapa | Exemplo |
|---|-------|---------|
| 1 | Minúsculas | `"Quantas"` → `"quantas"` |
| 2 | Remoção de acentos (NFKD) | `"vegetação"` → `"vegetacao"` |
| 3 | Remoção de pontuação | `"existem?"` → `"existem"` |
| 4 | Tokenização (NLTK, fallback `split`) | `["quantas","imagens"]` |
| 5 | Remoção de stopwords PT (NLTK, fallback embutido) | remove `de`, `por`, … |
| 6 | **Correção ortográfica** (`difflib`) | `"droni"` → `"drone"` |
| 7 | Normalização final (singularização) | `"imagens"` → `"imagem"` |

O **mesmo** pipeline é aplicado às consultas de referência e à consulta do usuário,
garantindo coerência na comparação.

## 4. Correção Ortográfica

[`nlp/spell_checker.py`](nlp/spell_checker.py) compara cada token com um
**vocabulário de domínio** usando `difflib.get_close_matches(token, vocab, n=1,
cutoff=0.72)`. Se houver um termo suficientemente parecido, substitui o token.
Assim, consultas com erros são compreendidas:

```
"quantas imgens existem"      -> quantas imagens existem
"mostre vegetaçao"            -> mostre vegetacao
"quero ver fotos de droni"    -> ver fotos drone
"liste imagems de agua"       -> listar imagem agua
```

> Optou-se por `difflib` (biblioteca padrão, 100% offline). A interface é
> compatível com `pyspellchecker`, caso se queira trocar.

## 5. Embeddings

Um **embedding** é um vetor de números reais que representa o significado de uma
palavra ou frase. Palavras/frases semanticamente próximas têm vetores próximos.
Aqui usamos embeddings de **duas formas**:

- **Word2Vec**: cada *palavra* vira um vetor; o vetor de uma *frase* é a **média**
  dos vetores das palavras (dimensão configurável, padrão **100**).
- **Transformers**: a *frase inteira* vira um único vetor contextual de **384**
  dimensões.

## 6. Abordagem 1 — Word2Vec (Gensim)

[`nlp/word2vec_engine.py`](nlp/word2vec_engine.py):

1. Treina um `Word2Vec` (Gensim) sobre um pequeno **corpus de domínio**: consultas
   de referência pré-processadas + frases de categorias/origens/descrições.
2. Representa cada frase pela **média dos vetores** das suas palavras.
3. Compara o embedding da consulta com o de cada **consulta de referência** via
   **similaridade de cosseno** e escolhe a intenção da mais próxima.

A interface mostra a *consulta original*, a *consulta processada*, uma **amostra do
embedding** gerado e a **similaridade** encontrada.

> Por treinar num corpus pequeno, o Word2Vec é leve e quase instantâneo, mas
> menos robusto a paráfrases do que os Transformers — o que fica evidente na
> comparação.

## 7. Abordagem 2 — Transformers (Sentence Transformers)

[`nlp/transformer_engine.py`](nlp/transformer_engine.py):

1. Carrega o modelo pré-treinado `sentence-transformers/all-MiniLM-L6-v2`.
2. Codifica (encode) as **consultas de referência** → matriz de embeddings.
3. Codifica a **consulta do usuário** e calcula a **similaridade de cosseno**
   contra as referências; a intenção da mais próxima é a resposta.

Por ser um modelo pré-treinado em milhões de frases, captura **paráfrases** muito
melhor (ex.: *"registros de corpos d'água"* → intenção `agua`).

> **Robustez:** se o modelo não puder ser carregado (sem internet **e** sem cache),
> o motor entra em modo *indisponível* e a aplicação continua funcionando **apenas
> com o Word2Vec** (a interface sinaliza isso).

## 8. Similaridade de Cosseno

Mede o cosseno do ângulo entre dois vetores `A` e `B`:

```
cos(A, B) = (A · B) / (||A|| · ||B||)
```

Vale **1** quando os vetores apontam na mesma direção (significado idêntico) e
**0** quando são ortogonais (sem relação). É a métrica usada nas duas abordagens.

## 9. Intenções e consultas com Pandas

A intenção identificada é mapeada para uma consulta no DataFrame
([`nlp/semantic_search.py`](nlp/semantic_search.py)):

| Intenção | Consulta Pandas | Resposta |
|----------|-----------------|----------|
| `contagem` | `len(df)` | “Existem N imagens cadastradas.” |
| `vegetacao` | `df[df["categoria"] == "vegetacao"]` | lista filtrada |
| `agua` | `df[df["categoria"] == "agua"]` | lista filtrada |
| `solo_exposto` | `df[df["categoria"] == "solo_exposto"]` | lista filtrada |
| `drone` | `df[df["origem"] == "drone"]` | lista filtrada |
| `satelite` | `df[df["origem"] == "satelite"]` | lista filtrada |

Há **limiares** de similaridade (Word2Vec ≥ 0.60; Transformer ≥ 0.35). Abaixo
deles a consulta é tratada como *não reconhecida*. A **intenção final** prioriza o
Transformer (quando disponível e confiante) e recorre ao Word2Vec caso contrário.

## 10. Estrutura do CSV

[`data/metadata.csv`](data/metadata.csv):

| Coluna | Descrição | Valores |
|--------|-----------|---------|
| `id` | identificador único | `1, 2, 3, …` |
| `categoria` | categoria da imagem | `vegetacao`, `agua`, `solo_exposto` |
| `data_imagem` | data de captura | `dd/mm/aaaa` |
| `origem` | origem da captura | `drone`, `satelite` |
| `caminho_imagem` | caminho relativo do arquivo | `images/vegetacao1.png` |

As imagens em `images/` são **fotos aéreas reais** (licença livre) baixadas do
**Wikimedia Commons** por [`tools/baixar_imagens.py`](tools/baixar_imagens.py),
escolhidas de forma coerente com cada categoria:

- **vegetacao** → categoria *Aerial photographs of forests* (florestas/campos)
- **agua** → categorias *Aerial photographs of rivers/lakes* (rios/lagos)
- **solo_exposto** → busca por *sand dunes / desert* (dunas/deserto)

Para regenerar/atualizar as imagens (requer internet):

```bash
python tools/baixar_imagens.py
```

> O script usa **categorias curadas** do Commons (classificadas por humanos) para
> vegetação e água — isso evita falsos positivos de busca textual (ex.: a busca
> "aerial forest" trazia fotos da cidade *Forest Grove*). Respeita o limite de
> requisições do Commons com pausas e *backoff* em respostas HTTP 429.
> Também há [`tools/gerar_imagens.py`](tools/gerar_imagens.py), que cria
> placeholders coloridos offline (somente biblioteca padrão), caso você não tenha
> internet.

## 11. Fluxo da aplicação

```
┌──────────────┐  POST /buscar   ┌──────────────────────────────────────────────┐
│  Interface   │ ──────────────► │  Flask (app.py)                               │
│  (SPA, JS)   │                 │   └─ MotorBuscaSemantica.buscar()             │
│              │                 │        1. preprocessar()        [PLN, 7 etapas]│
│              │                 │        2. Word2Vec.classificar()  [Abordagem 1]│
│              │                 │        3. Transformer.classificar()[Abordagem 2]│
│              │                 │        4. intenção final → consulta Pandas     │
│              │ ◄────────────── │   JSON: tokens, word2vec{}, transformer{},    │
│  comparação  │   resposta JSON │         resposta, imagens[]                   │
└──────────────┘                 └──────────────────────────────────────────────┘
```

### Estrutura do projeto

```
word2vec_transformers/
├── app.py                     # Flask: / , /buscar , /images/<arquivo>
├── requirements.txt
├── README.md
├── data/metadata.csv          # base de metadados (Pandas)
├── nlp/
│   ├── preprocessing.py       # pipeline de PLN (7 etapas)
│   ├── spell_checker.py       # correção ortográfica (difflib)
│   ├── referencias.py         # consultas de referência + intenções
│   ├── word2vec_engine.py     # Abordagem 1 (Gensim)
│   ├── transformer_engine.py  # Abordagem 2 (Sentence Transformers)
│   └── semantic_search.py     # orquestração + comparação + Pandas
├── templates/index.html       # SPA
├── static/style.css
├── static/script.js
├── images/                    # miniaturas (placeholders)
└── tools/gerar_imagens.py     # gerador de placeholders (stdlib)
```

## 12. Comparação entre Word2Vec e Transformers

| Critério | Word2Vec (Gensim) | Transformers (MiniLM) |
|----------|-------------------|------------------------|
| Unidade do embedding | palavra (frase = média) | frase inteira (contextual) |
| Treino | aqui, no corpus do domínio | pré-treinado (milhões de frases) |
| Dimensões | 100 (configurável) | 384 |
| Paráfrases / sinônimos | limitado | muito bom |
| Velocidade | muito rápido | rápido (CPU), mais pesado |
| Tamanho | minúsculo | ~90 MB (baixado 1x) |
| Offline | sim | após o 1º download |

A SPA exibe, para cada consulta, **intenção**, **similaridade** e **tempo de
execução** das duas abordagens, permitindo a comparação direta exigida pelo
enunciado.

## 13. Como executar

Pré-requisito: **Python 3.9+**.

```bash
# 1) (opcional) ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# 2) instalar dependências (inclui torch; pode levar alguns minutos)
pip install -r requirements.txt

# 3) executar
python app.py
```

Acesse **http://localhost:5000**.

> Na **primeira** execução, o Sentence Transformer baixa o modelo
> `all-MiniLM-L6-v2` (~90 MB) do Hugging Face e o NLTK pode baixar as *stopwords*.
> Com internet, isso ocorre automaticamente; depois, tudo roda a partir do cache.
> Sem internet no primeiro uso, a aplicação ainda funciona **com o Word2Vec**.

Cada módulo pode ser executado isoladamente para demonstração:

```bash
python -m nlp.preprocessing        # 7 etapas do pipeline (com erros de digitação)
python -m nlp.spell_checker        # correção ortográfica
python -m nlp.word2vec_engine      # embeddings Word2Vec + similaridade
python -m nlp.transformer_engine   # embeddings Transformer + similaridade
python -m nlp.semantic_search      # comparação completa
```

## 14. Exemplos de consultas

| Consulta | Intenção esperada | Observação |
|----------|-------------------|------------|
| `Quantas imagens estão catalogadas?` | `contagem` | “Existem 22 imagens cadastradas.” |
| `Há quantas imagens?` | `contagem` | — |
| `mostre imagens de vegetação` | `vegetacao` | grade filtrada |
| `quero ver fotos de vegetação` | `vegetacao` | **paráfrase** (Transformer brilha) |
| `registros de corpos d'água` | `agua` | **paráfrase** |
| `imagens capturadas por drone` | `drone` | filtro por origem |
| `liste imagens de satélite` | `satelite` | filtro por origem |
| `quantas imgens existem` | `contagem` | **erro de digitação** |
| `quero ver fotos de droni` | `drone` | **erro de digitação** |
| `liste imagems de agua` | `agua` | **erro de digitação** |

No **console do servidor**, cada consulta imprime as 7 etapas do PLN e os
resultados das duas abordagens (intenção, similaridade, tempo) — úteis para a
apresentação acadêmica.
