"""
nlp/transformer_engine.py
=========================

Abordagem 2 — Busca semântica com **Transformers / LLM** (Sentence Transformers).

Diferente do Word2Vec (que faz a média de vetores de palavras), um modelo
Transformer lê a frase inteira de uma vez, com mecanismo de atenção, e produz
um único embedding contextual para a frase. Isso captura melhor o significado:
"quero ver fotos de vegetação" fica próximo de "mostre imagens de vegetacao"
mesmo sem compartilhar muitas palavras.

Modelo: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensões) — pequeno,
rápido e multilíngue o suficiente para o domínio.

Fluxo:
    1. No startup, codificamos (encode) todas as consultas de referência -> matriz
       de embeddings de referência.
    2. Para a consulta do usuário, geramos o embedding e calculamos a
       similaridade de cosseno contra as referências; a intenção da mais próxima
       é a resposta.

Robustez: se o modelo não puder ser carregado (ex.: sem internet na primeira
execução e sem cache), o motor entra em modo "indisponível" e a aplicação
continua funcionando apenas com o Word2Vec.
"""

import numpy as np

from . import referencias

# Importação tolerante a falhas (caso a biblioteca não esteja instalada).
try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers import util as st_util
except Exception:
    SentenceTransformer = None
    st_util = None


MODELO_PADRAO = "sentence-transformers/all-MiniLM-L6-v2"


class MotorTransformer:
    """
    Classifica consultas usando embeddings de um Sentence Transformer.

    O atributo `disponivel` indica se o modelo foi carregado com sucesso.
    """

    def __init__(self, nome_modelo=MODELO_PADRAO):
        self.nome_modelo = nome_modelo
        self.frases_ref = referencias.frases()
        self.intencoes_ref = referencias.intencoes()
        self.model = None
        self.disponivel = False
        self.erro = None

        if SentenceTransformer is None:
            self.erro = "Biblioteca sentence-transformers não instalada."
            return

        try:
            # Primeira execução baixa o modelo (~90 MB) do Hugging Face e o
            # mantém em cache; execuções seguintes carregam do cache local.
            self.model = SentenceTransformer(nome_modelo)
            # Embeddings de referência (normalizados para usar produto interno).
            self.embeddings_ref = self.model.encode(
                self.frases_ref,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            self.embedding_dim = int(self.embeddings_ref.shape[1])
            self.disponivel = True
        except Exception as exc:  # sem internet / sem cache / etc.
            self.erro = f"Falha ao carregar o modelo Transformer: {exc}"
            self.disponivel = False

    def classificar(self, texto):
        """
        Classifica `texto` (string já normalizada pelo pipeline) e devolve um
        dicionário com intenção, similaridade, ranking e amostra do embedding.

        Se o modelo estiver indisponível, devolve um resultado neutro indicando
        a indisponibilidade.
        """
        if not self.disponivel:
            return {
                "disponivel": False,
                "erro": self.erro,
                "intencao": "indisponivel",
                "similaridade": 0.0,
                "ranking": [],
                "embedding_amostra": [],
                "embedding_dim": 0,
            }

        emb = self.model.encode(
            [texto], convert_to_numpy=True, normalize_embeddings=True
        )[0]

        # Como os vetores estão normalizados, o produto interno = cosseno.
        sims = self.embeddings_ref @ emb

        ranking = sorted(
            [
                {
                    "frase": self.frases_ref[i],
                    "intencao": self.intencoes_ref[i],
                    "similaridade": round(float(sims[i]), 4),
                }
                for i in range(len(sims))
            ],
            key=lambda item: item["similaridade"],
            reverse=True,
        )

        melhor = ranking[0]
        return {
            "disponivel": True,
            "erro": None,
            "intencao": melhor["intencao"],
            "similaridade": melhor["similaridade"],
            "ranking": ranking,
            "embedding_amostra": [round(float(x), 4) for x in emb[:8]],
            "embedding_dim": self.embedding_dim,
        }


if __name__ == "__main__":
    from .preprocessing import preprocessar

    motor = MotorTransformer()
    print(f"Transformer disponível: {motor.disponivel} ({motor.nome_modelo})")
    if motor.disponivel:
        for consulta in [
            "quantas imagens existem",
            "quero ver fotos de vegetacao",
            "fotografias feitas por drone",
            "registros de corpos d'agua",
        ]:
            _, texto_norm = preprocessar(consulta, verbose=True)
            r = motor.classificar(texto_norm)
            print(f">> intencao={r['intencao']} sim={r['similaridade']}\n")
