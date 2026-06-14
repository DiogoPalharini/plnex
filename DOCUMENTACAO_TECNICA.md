# Documentação Técnica Completa — Motor de Busca Semântica (Word2Vec vs Transformers)

> Auditoria técnica e documentação geral do sistema, baseada **exclusivamente no
> código real** do projeto em `word2vec_transformers/`. Cada arquivo foi lido e
> descrito individualmente. Onde um item solicitado (banco de dados, autenticação,
> mensageria, etc.) **não existe**, isso é declarado explicitamente em vez de
> suposto.

Ambiente auditado: **Python 3.13.14**, Windows. Servidor de desenvolvimento Flask.

---

## 1. VISÃO GERAL DO SISTEMA

### 1.1 Objetivo
Aplicação Web **Single Page (SPA)** que permite buscar imagens de **sensoriamento
remoto** digitando perguntas em **linguagem natural** (ex.: *"quero ver fotos de
vegetação"*). O sistema interpreta semanticamente a consulta, identifica a
**intenção**, executa a consulta correspondente sobre uma base de metadados e
devolve a resposta textual + as miniaturas das imagens.

### 1.2 Problemas que resolve
- **Busca por significado, não por palavra exata**: entende paráfrases
  (*"registros de corpos d'água"* → categoria `agua`) e sinônimos.
- **Tolerância a erros de digitação** (*"droni"* → `drone`, *"imagems"* → `imagem`).
- **Comparação didática de duas gerações de embeddings**: Word2Vec (2013) vs
  Transformers (2017+), exibindo intenção, similaridade e tempo de cada um.

### 1.3 Organização da arquitetura
Arquitetura em camadas, monólito Flask:

```
┌──────────────────────────────────────────────────────────────┐
│ FRONTEND (SPA)   templates/index.html + static/{style.css,    │
│                  script.js}  — fetch() para /buscar           │
├──────────────────────────────────────────────────────────────┤
│ CAMADA WEB       app.py  (Flask: rotas / , /buscar, /images)  │
├──────────────────────────────────────────────────────────────┤
│ ORQUESTRAÇÃO     nlp/semantic_search.py (MotorBuscaSemantica) │
├──────────────────────────────────────────────────────────────┤
│ PLN / MODELOS    nlp/preprocessing.py  nlp/spell_checker.py   │
│                  nlp/word2vec_engine.py nlp/transformer_engine│
│                  nlp/referencias.py                            │
├──────────────────────────────────────────────────────────────┤
│ DADOS            data/metadata.csv (Pandas)  +  images/*.jpg  │
├──────────────────────────────────────────────────────────────┤
│ FERRAMENTAS      tools/baixar_imagens.py  tools/gerar_imagens │
│ (offline)        (não fazem parte do runtime web)             │
└──────────────────────────────────────────────────────────────┘
```

### 1.4 Tecnologias utilizadas
- **Python 3** — linguagem.
- **Flask** — servidor web / rotas / templates.
- **Pandas** — base de dados em CSV carregada como DataFrame.
- **NLTK** — tokenização e stopwords em português (com *fallback* interno).
- **Gensim** — treino do modelo **Word2Vec** (Abordagem 1).
- **Sentence Transformers** (sobre **transformers** + **PyTorch** + **Hugging
  Face Hub**) — embeddings de frase com `all-MiniLM-L6-v2` (Abordagem 2).
- **NumPy** — álgebra vetorial (similaridade de cosseno do Word2Vec).
- **difflib** (stdlib) — correção ortográfica.
- **HTML/CSS/JavaScript** (vanilla, sem framework) — interface.
- **urllib / zlib / struct** (stdlib) — ferramentas de imagem offline.

### 1.5 Estrutura geral (resumo)
`app.py` (entrada) → `nlp/` (pacote de PLN e modelos) → `data/metadata.csv` +
`images/`. Frontend em `templates/` + `static/`. Scripts utilitários em `tools/`.

### 1.6 Fluxo principal
```
Usuário digita consulta na SPA
   → POST /buscar {consulta}
      → preprocessar() [pipeline PLN de 7 etapas]
      → Word2Vec.classificar()      (intenção, similaridade, tempo)
      → Transformer.classificar()   (intenção, similaridade, tempo)
      → escolhe intenção final (Transformer tem prioridade)
      → executa consulta Pandas (len / filtro categoria / filtro origem)
      → devolve JSON {tokens, word2vec, transformer, resposta, imagens[]}
   → SPA renderiza comparação + resposta + grade de imagens (lightbox ao clicar)
```

---

## 2. ESTRUTURA DE PASTAS E ARQUIVOS

```
word2vec_transformers/
├── app.py                     # Entrada Flask: rotas, carga do CSV e dos motores
├── requirements.txt           # Dependências de runtime
├── README.md                  # Relatório acadêmico (uso/conceitos)
├── DOCUMENTACAO_TECNICA.md     # (este arquivo) auditoria técnica
│
├── data/
│   └── metadata.csv           # Base de metadados (22 imagens) lida pelo Pandas
│
├── nlp/                       # Pacote de PLN + modelos semânticos
│   ├── __init__.py            # Marca o pacote; docstring descritiva
│   ├── preprocessing.py       # Pipeline de pré-processamento (7 etapas)
│   ├── spell_checker.py       # Correção ortográfica (difflib) — etapa 6
│   ├── referencias.py         # Consultas de referência + intenções + rótulos
│   ├── word2vec_engine.py     # Abordagem 1: Word2Vec (Gensim)
│   ├── transformer_engine.py  # Abordagem 2: Sentence Transformers
│   └── semantic_search.py     # Orquestrador: junta tudo + consultas Pandas
│
├── templates/
│   └── index.html             # Shell da SPA (servido por GET /)
│
├── static/
│   ├── style.css              # Estilo (tema escuro, cards, lightbox)
│   └── script.js              # Lógica da SPA (fetch, render, lightbox)
│
├── images/                    # 22 imagens .jpg (servidas por GET /images/<arq>)
│
└── tools/                     # Scripts offline (NÃO usados pelo servidor)
    ├── gerar_imagens.py       # Cria placeholders PNG (stdlib) por categoria
    └── baixar_imagens.py      # Baixa imagens reais do Wikimedia Commons
```

### 2.1 Finalidade / responsabilidade / relações

| Caminho | Finalidade | Responsabilidade | Relações |
|---|---|---|---|
| `app.py` | Servidor web | Define rotas, carrega `DF` e `MOTOR` no startup | Importa `nlp.semantic_search`; lê `data/metadata.csv`; serve `images/`, `templates/`, `static/` |
| `data/metadata.csv` | Persistência | Catálogo de 22 imagens | Lido em `app.carregar_base`; filtrado em `semantic_search` |
| `nlp/__init__.py` | Pacote | Torna `nlp` importável | — |
| `nlp/preprocessing.py` | PLN | Normaliza texto em tokens | Usa `spell_checker`; usado por `word2vec_engine`, `semantic_search` |
| `nlp/spell_checker.py` | PLN | Corrige erros de digitação | Usado por `preprocessing` |
| `nlp/referencias.py` | Configuração | Frases-modelo + intenções + rótulos | Usado por ambos os motores e pelo orquestrador |
| `nlp/word2vec_engine.py` | Modelo 1 | Treina Word2Vec e classifica | Usa `gensim`, `numpy`, `preprocessing`, `referencias` |
| `nlp/transformer_engine.py` | Modelo 2 | Carrega Transformer e classifica | Usa `sentence_transformers`, `numpy`, `referencias` |
| `nlp/semantic_search.py` | Orquestração + regras | Pipeline completo + consultas Pandas | Usa os dois motores + `preprocessing` + `referencias`; usado por `app.py` |
| `templates/index.html` | Frontend | Estrutura da SPA | Referencia `static/*`; consome `/buscar` via `script.js` |
| `static/style.css` | Frontend | Aparência | Referenciado por `index.html` |
| `static/script.js` | Frontend | Interação/render | Chama `/buscar` e `/images/*` |
| `images/*.jpg` | Mídia | Miniaturas reais | Caminhos no CSV; servidas por `/images/<arquivo>` |
| `tools/gerar_imagens.py` | Utilitário offline | Gerar placeholders | Lê/escreve `data/metadata.csv` e `images/` |
| `tools/baixar_imagens.py` | Utilitário offline | Baixar imagens reais | Atualiza `data/metadata.csv` e `images/` |

> **Observação de arquitetura:** não existem pastas `/services`, `/models`,
> `/routes`, `/config` separadas. O padrão adotado é **pacote único `nlp/`** com
> separação por responsabilidade, e **rotas inline** em `app.py`. É adequado ao
> tamanho do projeto.

---

## 3. FLUXO DE INICIALIZAÇÃO

**Arquivo principal:** `app.py`. Iniciado por `python app.py`.

Sequência cronológica exata (ordem das linhas em `app.py`):

1. **Imports** (`app.py:18-23`): `os`, `pandas as pd`, `flask` (`Flask`,
   `render_template`, `request`, `jsonify`, `send_from_directory`) e
   `from nlp.semantic_search import MotorBuscaSemantica`.
   - Importar `nlp.semantic_search` dispara, em cascata, o import de
     `preprocessing` (→ `spell_checker`, `nltk` opcional), `word2vec_engine`
     (→ `gensim`, `numpy`) e `transformer_engine` (→ `sentence_transformers`,
     que carrega `torch`/`transformers`). É aqui que o custo de importação pesado
     acontece.
2. **Constantes de caminho** (`app.py:26-28`): `RAIZ` = pasta do `app.py`;
   `CSV_PATH` = `RAIZ/data/metadata.csv`; `IMAGES_DIR` = `RAIZ/images`.
   Caminhos **absolutos** via `__file__` → independem do diretório de execução.
3. **Criação do app** (`app.py:30`): `app = Flask(__name__)`. Isso já configura
   as pastas padrão `templates/` e `static/`.
4. **Carga da base** (`app.py:50` chama `carregar_base`, `app.py:33-40`):
   `pd.read_csv(CSV_PATH, dtype=str).fillna("")` → DataFrame global `DF`. Imprime
   `[APP] Base carregada: N imagens ...`.
5. **Inicialização dos motores** (`app.py:51`): `MOTOR = MotorBuscaSemantica()`:
   - imprime `[MOTOR] Treinando Word2Vec (Gensim)...`;
   - **treina** o Word2Vec (`MotorWord2Vec.__init__`);
   - imprime `[MOTOR] Carregando Sentence Transformer ...`;
   - **carrega** o modelo Transformer (`MotorTransformer.__init__`) — na primeira
     execução **baixa ~90 MB** do Hugging Face; depois usa cache;
   - imprime `[MOTOR] Transformer disponível: True/False`.
6. **Registro de rotas** (`app.py:54-72`): os decoradores `@app.route(...)`
   executam ao definir `index`, `rota_buscar` e `servir_imagem`, registrando-as
   no `app`.
7. **Subida do servidor** (`app.py:75-77`, só sob `__main__`):
   `app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)`.

**Configurações carregadas:** nenhuma via arquivo de config ou variável de
ambiente. Tudo é constante no código (host, porta, modelo, limiares).

**Serviços inicializados:** Word2Vec (treinado em memória) e Sentence Transformer
(carregado em memória). Ambos **uma única vez** (daí `use_reloader=False`, para o
reloader do Flask não reinicializá-los).

**Banco de dados:** não há SGBD. A "persistência" é o CSV carregado em memória.

**Middlewares:** nenhum middleware customizado. Apenas o stack padrão do
Werkzeug/Flask.

```
[startup]
 python app.py
   │
   ├─ import nlp.semantic_search ─┬─ preprocessing (+ spell_checker, nltk?)
   │                              ├─ word2vec_engine (+ gensim, numpy)
   │                              └─ transformer_engine (+ torch/transformers)
   ├─ DF = read_csv(metadata.csv)
   ├─ MOTOR = MotorBuscaSemantica()
   │     ├─ MotorWord2Vec()  → treina e pré-computa embeddings de referência
   │     └─ MotorTransformer() → baixa/carrega modelo + encode das referências
   ├─ registra rotas / , /buscar , /images/<arquivo>
   └─ app.run(0.0.0.0:5000, debug=True, use_reloader=False)
```

---

## 4. MAPEAMENTO DE ROTAS

Todas as rotas estão em `app.py`.

### 4.1 `GET /`
- **Função:** `index()` (`app.py:55-57`).
- **Parâmetros:** nenhum.
- **Validações:** nenhuma.
- **Fluxo interno:** `return render_template("index.html")`.
- **Resposta:** HTML da SPA (200, `text/html`).

### 4.2 `POST /buscar`
- **Função:** `rota_buscar()` (`app.py:60-69`).
- **Parâmetros (body JSON):** `{"consulta": "<texto>"}`.
- **Validações:**
  - `request.get_json(silent=True) or {}` — não quebra se o corpo não for JSON;
  - `consulta = (dados.get("consulta") or "").strip()`;
  - se vazio → `jsonify({"erro": "..."}), 400`.
- **Fluxo interno:** `MOTOR.buscar(consulta, DF, verbose=True)` → `jsonify(...)`.
- **Resposta (200, JSON):** dicionário com `consulta_original`, `tokens`,
  `texto_normalizado`, `intencao_final`, `intencao_final_rotulo`, `metodo_final`,
  `resposta`, `imagens[]`, `word2vec{}`, `transformer{}` (estrutura detalhada na
  seção 7).
- **Resposta de erro:** 400 com `{"erro": "Consulta vazia..."}`.

### 4.3 `GET /images/<path:arquivo>`
- **Função:** `servir_imagem(arquivo)` (`app.py:72-74`).
- **Parâmetros (URL):** `arquivo` (conversor `path`, aceita subcaminhos).
- **Validações:** delegadas ao `send_from_directory`, que **bloqueia path
  traversal** (`../`).
- **Fluxo interno:** `return send_from_directory(IMAGES_DIR, arquivo)`.
- **Resposta:** arquivo de imagem (200, `image/jpeg`) ou 404 se inexistente.

> Os recursos estáticos `static/style.css` e `static/script.js` são servidos
> automaticamente pela rota interna `/static/<path>` do Flask (não declarada
> manualmente).

### 4.4 Caminho percorrido por uma requisição de busca
```
Browser (script.js: fetch POST /buscar)
  → Werkzeug roteia para rota_buscar()
    → valida corpo JSON
    → MOTOR.buscar(consulta, DF)
        → preprocessar() → tokens
        → word2vec.classificar(tokens)
        → transformer.classificar(texto_norm)
        → intenção final → _executar_intencao() → filtra DF
    → jsonify(resultado)
  → script.js: renderizar() pinta a tela
  → para cada imagem, o browser faz GET /images/<arquivo> → servir_imagem()
```

---

## 5. DOCUMENTAÇÃO DE CLASSES

O projeto tem **duas classes principais** (os motores) e **uma classe
orquestradora**.

### 5.1 `MotorWord2Vec` — `nlp/word2vec_engine.py`
- **Responsabilidade:** treinar um modelo Word2Vec de domínio e classificar
  consultas por similaridade de cosseno entre embeddings de frase.
- **Construtor:** `__init__(self, vector_size=100, window=5, epochs=200, seed=42)`.
- **Atributos:**
  - `frases_ref` — lista das frases de referência (`referencias.frases()`).
  - `intencoes_ref` — intenções na mesma ordem.
  - `model` — instância `gensim.models.Word2Vec` treinada.
  - `vector_size` — dimensão dos vetores (padrão 100).
  - `embeddings_ref` — matriz NumPy (uma linha por referência), pré-computada.
- **Métodos:**
  - `embedding_frase(frase)` — média dos vetores das palavras conhecidas; aceita
    string ou lista de tokens; devolve vetor zero se nenhum token estiver no
    vocabulário.
  - `classificar(tokens)` — calcula similaridade contra todas as referências;
    devolve dict `{intencao, similaridade, ranking, embedding_amostra,
    embedding_dim}`.
- **Dependências:** `gensim`, `numpy`, `nlp.preprocessing`, `nlp.referencias`.
- **Relacionamentos:** instanciada por `MotorBuscaSemantica`.

### 5.2 `MotorTransformer` — `nlp/transformer_engine.py`
- **Responsabilidade:** carregar um Sentence Transformer pré-treinado e
  classificar consultas por similaridade de cosseno entre embeddings de frase.
- **Construtor:** `__init__(self, nome_modelo="sentence-transformers/all-MiniLM-L6-v2")`.
- **Atributos:**
  - `nome_modelo` — id do modelo no Hugging Face.
  - `frases_ref`, `intencoes_ref` — referências (como acima).
  - `model` — instância `SentenceTransformer` (ou `None` se falhar).
  - `disponivel` — `bool`: indica se o modelo carregou.
  - `erro` — mensagem de erro (ou `None`).
  - `embeddings_ref` — matriz de embeddings das referências (normalizada).
  - `embedding_dim` — dimensão (384 para o MiniLM).
- **Métodos:**
  - `classificar(texto)` — recebe **string normalizada**, gera embedding,
    calcula produto interno (= cosseno em vetores normalizados) contra as
    referências; devolve dict `{disponivel, erro, intencao, similaridade,
    ranking, embedding_amostra, embedding_dim}`. Se indisponível, devolve um
    resultado neutro com `intencao="indisponivel"`.
- **Dependências:** `sentence_transformers` (importado de forma tolerante a
  falhas), `numpy`, `nlp.referencias`.
- **Relacionamentos:** instanciada por `MotorBuscaSemantica`.
- **Resiliência:** o `import` e o carregamento são protegidos por `try/except`;
  se falharem (ex.: sem internet/sem cache), `disponivel=False` e a aplicação
  segue funcionando só com Word2Vec.

### 5.3 `MotorBuscaSemantica` — `nlp/semantic_search.py`
- **Responsabilidade:** orquestrar o pipeline completo (PLN → dois motores →
  decisão de intenção → consulta Pandas → montagem da resposta).
- **Construtor:** `__init__(self)` — cria `self.word2vec = MotorWord2Vec()` e
  `self.transformer = MotorTransformer()` (imprime status).
- **Atributos:** `word2vec`, `transformer`.
- **Métodos:**
  - `_linha_para_dict(linha)` (estático) — converte uma linha do DataFrame em
    dict serializável (`id, categoria, data_imagem, origem, caminho_imagem`).
  - `_executar_intencao(intencao, df)` — executa a consulta Pandas da intenção e
    devolve `(resposta_textual, lista_de_imagens)`.
  - `buscar(consulta, df, verbose=True)` — método público; ver seção 6.4.
- **Dependências:** `nlp.preprocessing`, `nlp.word2vec_engine`,
  `nlp.transformer_engine`, `nlp.referencias`, `time`.
- **Relacionamentos:** instanciada uma vez em `app.py` (`MOTOR`).

> **Não há** classes de modelo de dados (ORM/entidades), pois não há banco. Os
> dados são linhas de um DataFrame Pandas.

---

## 6. DOCUMENTAÇÃO DE FUNÇÕES

### 6.1 `app.py`
- **`carregar_base()`** — sem parâmetros. Lê o CSV (`dtype=str`, `fillna("")`),
  imprime o total e devolve o DataFrame. Chamada uma vez no startup.
- **`index()`** — renderiza `index.html`.
- **`rota_buscar()`** — lê JSON, valida, chama `MOTOR.buscar`, devolve JSON.
- **`servir_imagem(arquivo)`** — `send_from_directory(IMAGES_DIR, arquivo)`.

### 6.2 `nlp/preprocessing.py`
- **`_carregar_stopwords()`** — devolve `set` de stopwords PT **sem acento**.
  Estratégia: tenta NLTK → tenta baixar → usa `STOPWORDS_PT_FALLBACK`. Chama
  `remover_acentos` em cada palavra.
- **`remover_acentos(texto)`** — Etapa 2. `unicodedata.normalize("NFKD", ...)` +
  remoção de marcas combinantes. Ex.: `"vegetação"` → `"vegetacao"`.
- **`remover_pontuacao(texto)`** — Etapa 3. `re.sub(r"[^\w\s]", " ", texto)`.
- **`tokenizar(texto)`** — Etapa 4. Usa `nltk.word_tokenize` (tenta baixar
  `punkt`/`punkt_tab` se faltar); *fallback* `texto.split()`.
- **`normalizar_token(token)`** — Etapa 7. Singularização leve por regras:
  `ns→m` (imagens→imagem), `is→il`, `s→∅` (com `len(token) > 3`).
- **`preprocessar(texto, verbose=False)`** — executa as 7 etapas em ordem;
  imprime cada etapa se `verbose`. Chama `corrigir_tokens` (etapa 6). **Retorna**
  `(tokens: list[str], texto_normalizado: str)`. É o ponto de entrada do PLN,
  usado tanto nas referências quanto na consulta do usuário (consistência).

Fluxo interno de `preprocessar`:
```
lower → remover_acentos → remover_pontuacao → tokenizar
      → remove stopwords → corrigir_tokens → normalizar_token (por token)
```

### 6.3 `nlp/spell_checker.py`
- **`corrigir_token(token, vocabulario=None, cutoff=0.72)`** — se o token já está
  no vocabulário, devolve-o; senão usa `difflib.get_close_matches(token, vocab,
  n=1, cutoff)` e devolve o melhor candidato (ou o token original). Ex.:
  `"imgens"→"imagens"`, `"droni"→"drone"`.
- **`corrigir_tokens(tokens, ...)`** — aplica `corrigir_token` a uma lista.

### 6.4 `nlp/semantic_search.py`
- **`MotorBuscaSemantica.buscar(consulta, df, verbose=True)`** — função central:
  1. `tokens, texto_norm = preprocessar(consulta, verbose)`.
  2. **Word2Vec** com cronômetro (`time.perf_counter`): `word2vec.classificar(tokens)`;
     adiciona `tempo_ms` e `acima_limiar = sim >= LIMIAR_WORD2VEC (0.60)`.
  3. **Transformer** com cronômetro: `transformer.classificar(texto_norm)`;
     adiciona `tempo_ms` e `acima_limiar = disponivel and sim >= LIMIAR_TRANSFORMER (0.35)`.
  4. **Decisão da intenção final:** se o Transformer está acima do limiar →
     usa-o (`metodo_final="transformer"`); senão, se o Word2Vec está acima →
     usa-o (`"word2vec"`); senão → `intencao_final="desconhecida"` (`"nenhum"`).
  5. Se desconhecida → resposta padrão de "não entendi" e `imagens=[]`; senão
     `_executar_intencao(intencao_final, df)`.
  6. Monta e devolve o dicionário de resultado (seção 7).
- **`_executar_intencao(intencao, df)`** — `contagem` → `len(df)`; `categoria` →
  `df[df["categoria"] == valor]`; `origem` → `df[df["origem"] == valor]`. Monta a
  frase de resposta e a lista de imagens.

### 6.5 `nlp/word2vec_engine.py`
- **`cosseno(a, b)`** — similaridade de cosseno; devolve 0.0 se algum vetor for
  nulo (evita divisão por zero).
- **`MotorWord2Vec.embedding_frase(frase)`** e **`.classificar(tokens)`** — ver 5.1.

### 6.6 `nlp/transformer_engine.py`
- **`MotorTransformer.classificar(texto)`** — ver 5.2.

### 6.7 `nlp/referencias.py`
- **`frases()`** — devolve só as frases de `CONSULTAS_REFERENCIA`.
- **`intencoes()`** — devolve só as intenções (mesma ordem).

### 6.8 `tools/` (offline) — ver seção 8.

---

## 7. FLUXO DE DADOS

### 7.1 Origem dos dados
- **Metadados:** `data/metadata.csv` (22 linhas) — colunas `id, categoria,
  data_imagem, origem, caminho_imagem`.
- **Consulta do usuário:** texto livre vindo da SPA.
- **Conhecimento semântico:** `nlp/referencias.py` (19 frases-modelo) + corpus de
  domínio do Word2Vec + pesos pré-treinados do MiniLM.

### 7.2 Processamentos / transformações
1. CSV → DataFrame (`carregar_base`, uma vez no startup).
2. Consulta → tokens normalizados (`preprocessar`).
3. Tokens → vetor Word2Vec (média) e string → vetor Transformer (encode).
4. Vetores → similaridades de cosseno → ranking → intenção.
5. Intenção → filtro Pandas → subconjunto de linhas → lista de dicts.

### 7.3 Validações
- `/buscar`: corpo JSON tolerante + consulta não-vazia.
- Limiares de similaridade por método (0.60 / 0.35) para descartar consultas sem
  relação (intenção `desconhecida`).
- `_executar_intencao` trata categoria/origem sem resultados ("Não há imagens...").

### 7.4 Persistência
- Apenas **leitura** em runtime (CSV em memória). **Escrita** ocorre só nos
  scripts offline `tools/*` (que atualizam o CSV e a pasta `images/`). O servidor
  web nunca escreve dados.

### 7.5 Retorno ao usuário (contrato JSON de `/buscar`)
```jsonc
{
  "consulta_original": "quero ver fotos de vegetação",
  "tokens": ["quero","ver","foto","vegetacao"],
  "texto_normalizado": "quero ver foto vegetacao",
  "intencao_final": "vegetacao",
  "intencao_final_rotulo": "vegetação",
  "metodo_final": "transformer",          // transformer | word2vec | nenhum
  "resposta": "Encontrei 8 imagem(ns) de vegetação.",
  "imagens": [
    {"id":"1","categoria":"vegetacao","data_imagem":"10/01/2025",
     "origem":"drone","caminho_imagem":"images/vegetacao1.jpg"}
  ],
  "word2vec":   {"intencao","intencao_rotulo","similaridade","tempo_ms",
                 "embedding_amostra":[8 floats],"embedding_dim":100,"ranking":[top5]},
  "transformer":{"disponivel":true,"erro":null,"intencao","intencao_rotulo",
                 "similaridade","tempo_ms","embedding_amostra":[8 floats],
                 "embedding_dim":384,"ranking":[top5]}
}
```
A SPA (`script.js: renderizar`) consome esse JSON; as imagens viram `<img src="/"
+ caminho_imagem>` → dispara `GET /images/...`.

---

## 8. PROCESSAMENTO DE IMAGENS E ARQUIVOS

### 8.1 No runtime web (`app.py`)
- **Leitura de arquivo:** `pd.read_csv(CSV_PATH)` (uma vez).
- **Download/serviço de imagem:** `GET /images/<arquivo>` →
  `send_from_directory(IMAGES_DIR, arquivo)`. **Não há upload** de imagens pelo
  usuário, nem manipulação/processamento de imagem no servidor.

### 8.2 `tools/gerar_imagens.py` (offline, stdlib)
- **Finalidade:** criar **placeholders PNG** coloridos por categoria, com o `id`
  desenhado por uma fonte bitmap 5×7.
- **Bibliotecas:** apenas `os`, `csv`, `zlib`, `struct` (codificação manual de
  PNG: assinatura + chunks IHDR/IDAT/IEND, scanlines com filtro 0, `zlib.compress`).
- **Funções:** `nova_imagem`, `set_pixel`, `desenhar_borda`, `desenhar_texto`,
  `salvar_png`, `main`. Lê o CSV e escreve um PNG por linha em `images/`.
- **Sem dependência de runtime** (não entra no `requirements.txt`).

### 8.3 `tools/baixar_imagens.py` (offline, urllib)
- **Finalidade:** baixar **imagens reais** (licença livre) do **Wikimedia
  Commons** e atualizar o CSV (`.png`→`.jpg`).
- **Bibliotecas:** `urllib.request/parse/error`, `json`, `csv`, `os`, `time`, `sys`.
- **Fontes (`FONTES`):** por categoria, lista ordenada de `("cat", "Category:...")`
  (membros de categoria curada) e/ou `("busca", "texto")` (busca textual). Veg →
  *Aerial photographs of forests*; água → *Aerial photographs of lakes* (+ buscas);
  solo → buscas por dunas/deserto.
- **Funções principais:**
  - `_req_json(url)` — GET JSON com `User-Agent` descritivo (exigência da API).
  - `_extrair_thumbs(dados)` — extrai `thumburl` de imagens `jpeg/png`.
  - `buscar_por_texto(consulta)` / `buscar_por_categoria(categoria)` — duas formas
    de obter candidatos via API do Commons.
  - `coletar_candidatos(categoria, quantidade)` — agrega candidatos das fontes,
    sem duplicar, até atingir a quantidade.
  - `baixar(url, destino)` — baixa com **User-Agent de navegador** (o host
    `upload.wikimedia.org` recusa UA não-navegador com 403), valida tamanho e
    *magic bytes* (`FF D8` JPEG / `89 50` PNG), e trata **HTTP 429** com
    *backoff* progressivo (`15 * tentativa` s, até `TENTATIVAS=5`).
  - `main(categorias_alvo=None)` — lê o CSV, conta quantas imagens por categoria,
    coleta candidatos, baixa (pausa `PAUSA_ENTRE_DOWNLOADS=3 s` entre downloads),
    atualiza `caminho_imagem` e reescreve o CSV; remove arquivos antigos
    substituídos por outro nome (comparação **normalizada** de caminhos para não
    apagar o mesmo arquivo por diferença `/` vs `\` no Windows).
  - **CLI:** `python tools/baixar_imagens.py [categoria ...]` re-baixa só as
    categorias informadas (ex.: `agua`).

**Fluxo completo do download:**
```
main → para cada categoria-alvo:
  coletar_candidatos → buscar_por_categoria/texto (API Commons, UA descritivo)
para cada linha do CSV (na categoria):
  baixar(thumburl) [UA navegador, valida bytes, backoff 429]
  → grava images/<stem>.jpg, atualiza CSV
reescreve metadata.csv; remove placeholders antigos
```

---

## 9. BANCO DE DADOS

**Não há banco de dados nem ORM.** A base é o arquivo **CSV** `data/metadata.csv`,
lido pelo **Pandas** como DataFrame em memória.

### 9.1 "Tabela" lógica: `metadata` (CSV)
| Campo | Tipo (lido) | Descrição | Chave |
|---|---|---|---|
| `id` | string | Identificador único | Chave lógica (não imposta) |
| `categoria` | string | `vegetacao` \| `agua` \| `solo_exposto` | — |
| `data_imagem` | string | Data `dd/mm/aaaa` | — |
| `origem` | string | `drone` \| `satelite` | — |
| `caminho_imagem` | string | Caminho relativo `images/<arquivo>.jpg` | — |

- **Registros:** 22 (8 vegetação, 7 água, 7 solo exposto).
- **Tipagem:** tudo lido como **texto** (`dtype=str`) — inclusive `id` — para
  saída JSON previsível; `fillna("")` evita `NaN`.
- **Relacionamentos:** nenhum (tabela única, sem chaves estrangeiras).
- **Como é recuperado:** filtros Pandas em `_executar_intencao`
  (`df[df["categoria"]==v]`, `df[df["origem"]==v]`, `len(df)`).
- **Como é armazenado:** somente pelos scripts `tools/*` (reescrita do CSV).

---

## 10. AUTENTICAÇÃO E AUTORIZAÇÃO

**Não existe.** O sistema **não possui** login, logout, cadastro, recuperação de
senha, perfis, permissões, tokens ou sessões. Todas as rotas são **públicas e
anônimas**. Não há armazenamento de credenciais.

> Implicação: qualquer pessoa com acesso de rede ao servidor pode usar todas as
> rotas. Para um projeto acadêmico local isso é aceitável; ver seção 14.

---

## 11. INTEGRAÇÕES EXTERNAS

Não há integrações em **runtime web** (o servidor é autossuficiente após o
startup). Existem **duas integrações**:

### 11.1 Hugging Face Hub (runtime, no startup)
- **Finalidade:** baixar/carregar o modelo `sentence-transformers/all-MiniLM-L6-v2`.
- **Quando:** na 1ª inicialização (`MotorTransformer.__init__`); depois, cache local.
- **Dados enviados:** requisição de download do modelo (sem dados do usuário).
- **Dados recebidos:** pesos do modelo (~90 MB).
- **Resiliência:** falha → `disponivel=False` (app segue com Word2Vec).

### 11.2 Wikimedia Commons API (offline, ferramenta)
- **Finalidade:** obter imagens reais para a base (`tools/baixar_imagens.py`).
- **Dados enviados:** consultas de busca/categoria (sem dados do usuário).
- **Dados recebidos:** JSON com URLs de miniatura + os bytes das imagens.
- **Fluxo:** API (`commons.wikimedia.org/w/api.php`) → `upload.wikimedia.org`
  (download), respeitando UA e limite (429/backoff).

> Não há mensageria, bancos externos, serviços de auth ou storage em nuvem.

---

## 12. DEPENDÊNCIAS

### 12.1 Declaradas em `requirements.txt`
| Pacote | Restrição | Finalidade | Onde é usado |
|---|---|---|---|
| `flask` | `>=3.0` | Servidor web/rotas/templates | `app.py` |
| `pandas` | `>=2.0` | Base CSV → DataFrame, filtros | `app.py`, `semantic_search.py` |
| `nltk` | `>=3.8` | Tokenização + stopwords PT | `preprocessing.py` |
| `gensim` | `>=4.3` | Word2Vec | `word2vec_engine.py` |
| `sentence-transformers` | `>=2.2` | Embeddings de frase (Transformer) | `transformer_engine.py` |
| `numpy` | `>=1.24` | Álgebra vetorial / cosseno | `word2vec_engine.py`, `transformer_engine.py` |

### 12.2 Versões efetivamente instaladas (ambiente auditado)
| Pacote | Versão | Observação |
|---|---|---|
| flask | 3.1.3 | |
| pandas | 2.3.3 | |
| numpy | 2.4.2 | |
| nltk | 3.9.3 | |
| gensim | 4.4.0 | compatível com scipy 1.17 |
| scikit-learn | 1.8.0 | **instalado, mas não importado pelo código** |
| scipy | 1.17.1 | dependência transitiva (gensim) |
| sentence-transformers | 5.5.1 | |
| transformers | 5.11.0 | transitiva (sentence-transformers) |
| torch | 2.12.0 (+cpu) | transitiva; backend dos Transformers |
| huggingface-hub | 1.19.0 | download/cache do modelo |
| tokenizers | 0.22.2 | transitiva |
| safetensors | 0.8.0 | transitiva |
| werkzeug | 3.1.8 | servidor WSGI do Flask |
| jinja2 | 3.1.6 | templates |
| click | 8.4.1 | CLI do Flask |

### 12.3 Bibliotecas padrão usadas
`os`, `re`, `time`, `difflib`, `unicodedata`, `csv`, `json`, `zlib`, `struct`,
`urllib`, `sys`.

> **Nota:** `scikit-learn` está no ambiente (provavelmente herdado), mas o código
> deste projeto **não o utiliza** — a similaridade de cosseno do Word2Vec é feita
> com NumPy puro e a do Transformer com vetores normalizados. Não está no
> `requirements.txt`. (Ver seção 17.)

---

## 13. REGRAS DE NEGÓCIO

| # | Regra | Onde | Como funciona |
|---|---|---|---|
| RN1 | **Normalização consistente** do texto (7 etapas) | `preprocessing.preprocessar` | Mesmo pipeline para referências e consulta — pré-requisito para comparar embeddings. |
| RN2 | **Tolerância a erros de digitação** | `spell_checker.corrigir_token` (cutoff 0.72) | Aproxima tokens ao vocabulário de domínio. |
| RN3 | **Classificação por intenção** | `*_engine.classificar` + `referencias` | Maior similaridade de cosseno contra 19 frases-modelo define a intenção. |
| RN4 | **Limiar de confiança por método** | `semantic_search` (W2V≥0.60, TR≥0.35) | Abaixo do limiar a consulta vira `desconhecida` (evita resposta errada). |
| RN5 | **Prioridade do Transformer** na decisão final | `semantic_search.buscar` | Transformer (mais robusto) decide quando confiante; senão Word2Vec; senão desconhecida. |
| RN6 | **Mapeamento intenção→consulta Pandas** | `INTENCOES` + `_executar_intencao` | `contagem`=`len(df)`; categorias/origens = filtro por coluna. |
| RN7 | **Mensagens de resposta** | `_executar_intencao` | "Existem N imagens..."; "Encontrei N imagem(ns) de X."; "Não há imagens de X.". |
| RN8 | **Degradação graciosa do Transformer** | `transformer_engine` | Sem modelo → app funciona só com Word2Vec. |

---

## 14. SEGURANÇA

| Item | Situação | Risco |
|---|---|---|
| **Autenticação/Autorização** | Inexistente; rotas públicas | Médio (aceitável p/ uso local) |
| **`debug=True`** em `app.run` | Ativa o **debugger interativo** do Werkzeug | **Alto** se exposto fora do localhost (execução de código via console/PIN) |
| **`host="0.0.0.0"`** | Servidor escuta em **todas** as interfaces | Médio (exposto na rede local) |
| **Validação de entrada** | `/buscar` valida só "não-vazio"; consulta passa por PLN, sem `eval`/SQL | Baixo (sem vetor de injeção: não há SQL nem `eval`) |
| **Path traversal em `/images`** | `send_from_directory` protege contra `../` | Baixo |
| **XSS** | `script.js` usa `textContent` na maioria; **`criarCard` usa `innerHTML`** com campos do CSV (`categoria`, `data_imagem`, `origem`, `id`, `caminho_imagem`) | Baixo hoje (CSV é controlado pelo dev); **seria Médio** se o CSV viesse de fonte não confiável → XSS armazenado |
| **Uploads** | Não há | N/A |
| **Senhas/Tokens** | Não há | N/A |
| **Variáveis de ambiente / segredos** | Não há segredos no código | OK |
| **Servidor de produção** | Usa o dev server do Flask | Não usar em produção (sem WSGI/HTTPS) |
| **Download de terceiros** | Modelo do HF e imagens do Commons | Baixo (origens confiáveis; imagens validadas por magic bytes) |

**Recomendações de segurança:**
1. `debug=False` e não usar `0.0.0.0` fora de ambiente controlado; em produção,
   usar WSGI (gunicorn/waitress) atrás de proxy.
2. Em `criarCard`, escapar os campos ou montar nós via `textContent`/atributos
   (eliminar `innerHTML` com dados) para blindar contra XSS caso o CSV mude de origem.
3. Adicionar limites de tamanho/taxa em `/buscar` se exposto publicamente.

---

## 15. FLUXOGRAMAS (texto)

### 15.1 Inicialização
```
python app.py
  → import nlp.semantic_search (carrega preprocessing/engines + libs pesadas)
  → DF = read_csv(metadata.csv)
  → MOTOR = MotorBuscaSemantica()
        → treina Word2Vec → embeddings de referência
        → carrega Transformer (baixa modelo 1x) → embeddings de referência
  → registra rotas
  → app.run(0.0.0.0:5000, debug=True, use_reloader=False)
```

### 15.2 Login / Cadastro
```
(NÃO EXISTE no sistema — sem autenticação)
```

### 15.3 Busca semântica (funcionalidade principal)
```
[SPA] usuário digita → submit/chip
  → fetch POST /buscar {consulta}
[Flask] rota_buscar
  → consulta vazia? → SIM → 400 {erro}
                     → NÃO ↓
  → MOTOR.buscar:
      preprocessar (7 etapas) → tokens, texto_norm
      Word2Vec.classificar(tokens)      → (intencao, sim, tempo)
      Transformer.classificar(texto)    → (intencao, sim, tempo)
      TR acima do limiar? → SIM → intenção = TR
                            → NÃO → W2V acima? → SIM → intenção = W2V
                                                 → NÃO → "desconhecida"
      intenção == desconhecida? → SIM → resposta padrão, imagens=[]
                                  → NÃO → filtro Pandas → resposta + imagens
  → jsonify(resultado)
[SPA] renderizar: tokens, comparação W2V x TR, resposta, grade de imagens
  → cada imagem: GET /images/<arquivo>
```

### 15.4 Lightbox (abrir imagem)
```
clique no card → abrirModal(img)
  → modalImg.src = "/"+caminho_imagem ; legenda ; modal visível ; trava scroll
fechar: botão "×" | clique no fundo | tecla Esc → fecharModal()
```

### 15.5 Processamento de dados (PLN)
```
texto → lower → sem acentos → sem pontuação → tokens
      → sem stopwords → correção (difflib) → singularização → tokens normalizados
```

### 15.6 Fluxo de requisições (visão macro)
```
Browser ── GET / ─────────────► index.html
Browser ── GET /static/* ─────► style.css / script.js
Browser ── POST /buscar ──────► JSON (intenções, resposta, imagens)
Browser ── GET /images/* ─────► binário JPEG
```

---

## 16. MAPA DE DEPENDÊNCIAS (árvore de módulos)

```
app.py
└── nlp/semantic_search.py  (MotorBuscaSemantica)
    ├── nlp/preprocessing.py  (preprocessar)
    │   ├── nlp/spell_checker.py  (corrigir_tokens)  └── difflib
    │   └── nltk            [opcional, com fallback]
    ├── nlp/word2vec_engine.py  (MotorWord2Vec)
    │   ├── gensim.models.Word2Vec
    │   ├── numpy
    │   ├── nlp/preprocessing.py
    │   └── nlp/referencias.py
    ├── nlp/transformer_engine.py  (MotorTransformer)
    │   ├── sentence_transformers → transformers → torch → huggingface_hub
    │   ├── numpy
    │   └── nlp/referencias.py
    └── nlp/referencias.py

app.py também usa:  flask, pandas, os

Frontend (sem dependência de import Python):
  templates/index.html ── static/style.css
                       └─ static/script.js ──(HTTP)──► /buscar, /images/*

Ferramentas offline (independentes do app):
  tools/gerar_imagens.py  → os, csv, zlib, struct → images/, data/metadata.csv
  tools/baixar_imagens.py → urllib, json, csv, os, time, sys → images/, metadata.csv
```

**Quem depende de quem (resumo):**
- `app.py` depende de `semantic_search` (e indiretamente de tudo no `nlp/`).
- `semantic_search` depende dos dois motores + `preprocessing` + `referencias`.
- `word2vec_engine` depende de `preprocessing` e `referencias`.
- `transformer_engine` depende de `referencias` (e não de `preprocessing` — recebe
  a string já normalizada do orquestrador).
- `preprocessing` depende de `spell_checker`.
- `referencias` não depende de nada interno (folha da árvore).

---

## 17. PONTOS CRÍTICOS

### 17.1 Gargalos / desempenho
- **Startup pesado:** treino do Word2Vec + carga do Transformer (e download de
  ~90 MB na 1ª vez). Mitigado por inicializar **uma vez** e `use_reloader=False`.
- **Latência por requisição:** Word2Vec ~0.3 ms; Transformer ~10–20 ms (CPU).
  Aceitável; o Transformer domina o custo.
- **Sem cache de resultados:** consultas repetidas recomputam embeddings (custo
  baixo, mas existente).

### 17.2 Duplicação de código
- Os métodos `classificar` de `MotorWord2Vec` e `MotorTransformer` repetem a
  lógica de **montar o ranking** (lista ordenada de `{frase, intencao,
  similaridade}`). Poderia ser extraída para um utilitário comum.
- `tools/gerar_imagens.py` e `tools/baixar_imagens.py` repetem o cabeçalho de
  caminhos (`RAIZ`, `CSV_PATH`, `IMAGES_DIR`).

### 17.3 Problemas arquiteturais / inconsistências
- **Pipeline assimétrico entre motores:** o Word2Vec classifica a partir de
  **tokens** (`preprocessar(...)[0]`) e o Transformer a partir da **string
  normalizada** (`...[1]`). É intencional (o Transformer prefere texto), mas é uma
  sutileza que merece atenção em manutenção.
- **Limiares fixos no código** (0.60 / 0.72 / 0.35): não configuráveis por env/arquivo.
- **`debug=True`** versionado (ver seção 14).

### 17.4 Código morto / não utilizado
- **`scikit-learn` instalado mas não usado** pelo projeto (provável herança do
  ambiente). Não está no `requirements.txt`.
- **`tools/gerar_imagens.py`** é redundante agora que as imagens reais foram
  baixadas — permanece como alternativa offline (documentado no README).
- Blocos `if __name__ == "__main__"` em cada módulo `nlp/*` são para demonstração
  acadêmica (não são código morto; são utilitários de teste manual).

### 17.5 Melhorias possíveis / refatorações recomendadas
1. **Extrair `montar_ranking(frases, intencoes, sims)`** para um módulo comum.
2. **Externalizar configuração** (limiares, modelo, porta, debug) via variáveis de
   ambiente ou arquivo `config`.
3. **Eliminar `innerHTML`** em `criarCard` (segurança/robustez).
4. **Testes automatizados** (pytest) para `preprocessar`, `spell_checker` e o
   contrato de `/buscar` (hoje a verificação é manual/`__main__`).
5. **Cache (LRU)** de embeddings/respostas por consulta normalizada.
6. **Servidor de produção** (waitress/gunicorn) + `debug=False`.
7. **Tratar `id` como inteiro** se for necessário ordenar numericamente (hoje é
   string; ordenação seria lexicográfica).

---

## 18. DOCUMENTAÇÃO FINAL (consolidada)

### 18.1 Resumo executivo
SPA Flask de **busca semântica** para imagens de sensoriamento remoto. O usuário
pergunta em linguagem natural; o sistema normaliza o texto (PLN de 7 etapas, com
correção ortográfica), classifica a **intenção** comparando embeddings por
**similaridade de cosseno** com **duas abordagens** (Word2Vec/Gensim e
Transformers/Sentence-Transformers), executa a consulta correspondente sobre um
**CSV via Pandas** e devolve resposta + imagens, exibindo lado a lado a
**comparação** entre os dois métodos (intenção, similaridade, tempo).

### 18.2 Arquitetura
Monólito Flask em camadas: Frontend (SPA vanilla) → Web (`app.py`) → Orquestração
(`semantic_search`) → Modelos/PLN (`nlp/*`) → Dados (CSV + imagens). Sem banco,
sem auth, sem mensageria. Integrações: Hugging Face (modelo, no startup) e
Wikimedia Commons (imagens, offline).

### 18.3 Estrutura do projeto
Ver seção 2 (árvore + tabela de responsabilidades).

### 18.4 Fluxos de execução
Startup (seção 3/15.1) e busca (seção 4.4/15.3).

### 18.5 Fluxos de dados
Seção 7 (origem → PLN → embeddings → cosseno → filtro Pandas → JSON → SPA).

### 18.6 Rotas
`GET /` (SPA), `POST /buscar` (JSON), `GET /images/<arquivo>` (mídia), `/static/*`
(implícita). Detalhes na seção 4.

### 18.7 Classes
`MotorWord2Vec`, `MotorTransformer`, `MotorBuscaSemantica` (seção 5).

### 18.8 Funções
Seção 6 (por arquivo).

### 18.9 Banco de dados
Inexistente; CSV `data/metadata.csv` via Pandas (seção 9).

### 18.10 Segurança
Sem auth; `debug=True` e `0.0.0.0` são os principais riscos; `innerHTML` é um
ponto de atenção de XSS; sem vetor de injeção (sem SQL/eval). Seção 14.

### 18.11 Dependências
Flask, Pandas, NLTK, Gensim, Sentence-Transformers (+ torch/transformers/HF),
NumPy. Versões na seção 12. `scikit-learn` instalado mas não usado.

### 18.12 Integrações
Hugging Face Hub (runtime/startup) e Wikimedia Commons API (offline). Seção 11.

### 18.13 Pontos críticos
Startup pesado, limiares fixos, duplicação de ranking, `debug=True`, `innerHTML`,
ausência de testes. Seção 17.

### 18.14 Melhorias sugeridas
Config externa, extração de utilitários, testes automatizados, cache, servidor de
produção, blindagem de XSS. Seção 17.5.

---

### Apêndice A — Consultas de referência e intenções (`nlp/referencias.py`)
`contagem` (4 frases), `vegetacao` (3), `agua` (3), `solo_exposto` (3),
`drone` (3), `satelite` (3) — total **19 frases**. Rótulos amigáveis em `ROTULOS`.

### Apêndice B — Mapeamento de intenção → consulta Pandas (`semantic_search.INTENCOES`)
| Intenção | Tipo | Consulta |
|---|---|---|
| `contagem` | contagem | `len(df)` |
| `vegetacao` | categoria | `df[df["categoria"]=="vegetacao"]` |
| `agua` | categoria | `df[df["categoria"]=="agua"]` |
| `solo_exposto` | categoria | `df[df["categoria"]=="solo_exposto"]` |
| `drone` | origem | `df[df["origem"]=="drone"]` |
| `satelite` | origem | `df[df["origem"]=="satelite"]` |

### Apêndice C — Como executar
```bash
pip install -r requirements.txt
python app.py            # http://localhost:5000
# (opcional, requer internet)
python tools/baixar_imagens.py [categoria ...]
python tools/gerar_imagens.py
# demonstrações de módulos:
python -m nlp.preprocessing | nlp.spell_checker | nlp.word2vec_engine \
       | nlp.transformer_engine | nlp.semantic_search
```
