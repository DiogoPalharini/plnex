"""
nlp/word2vec_engine.py
======================

Abordagem 1 — Busca semântica com **Word2Vec** (biblioteca Gensim).

Ideia:
    1. Treinamos um modelo Word2Vec com um pequeno corpus de domínio (consultas
       de referência + categorias + origens + descrições dos metadados). O
       Word2Vec aprende um vetor (embedding) para cada palavra de modo que
       palavras usadas em contextos parecidos fiquem próximas no espaço vetorial.
    2. O embedding de uma FRASE é a **média** dos vetores das suas palavras.
    3. Para classificar uma consulta, comparamos o embedding dela com o embedding
       de cada consulta de referência usando **similaridade de cosseno** e
       escolhemos a intenção da referência mais próxima.

Observação acadêmica: com um corpus pequeno, o Word2Vec não captura nuances
semânticas profundas (ao contrário dos Transformers), mas é leve, treina em
milissegundos e ilustra muito bem o conceito de embeddings.
"""

import numpy as np
from gensim.models import Word2Vec

from .preprocessing import preprocessar
from . import referencias


# Frases extras (categorias/origens/descrições) para enriquecer o corpus de
# treino do Word2Vec, ajudando o modelo a relacionar termos do domínio.
FRASES_DOMINIO = [
    "vegetacao floresta mata verde planta",
    "agua rio lago mar oceano represa",
    "solo exposto terra seca areia",
    "drone aeronave voo baixa altitude",
    "satelite orbita espaco imageamento",
    "imagem foto sensoriamento remoto",
    "mostrar listar exibir ver imagens",
    "quantas quantidade total contagem imagens",
]


def cosseno(a, b):
    """Similaridade de cosseno entre dois vetores (0 se algum for nulo)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class MotorWord2Vec:
    """
    Treina o Word2Vec e classifica consultas por similaridade de embeddings.
    """

    def __init__(self, vector_size=100, window=5, epochs=200, seed=42):
        self.frases_ref = referencias.frases()
        self.intencoes_ref = referencias.intencoes()

        # Corpus de treino: referências pré-processadas + frases de domínio.
        corpus = [preprocessar(frase)[0] for frase in self.frases_ref]
        corpus += [frase.split() for frase in FRASES_DOMINIO]

        # min_count=1 porque o corpus é pequeno (não queremos descartar palavras).
        # workers=1 + seed fixo => resultado reprodutível.
        self.model = Word2Vec(
            sentences=corpus,
            vector_size=vector_size,
            window=window,
            min_count=1,
            workers=1,
            seed=seed,
            epochs=epochs,
        )
        self.vector_size = vector_size

        # Pré-computa o embedding de cada consulta de referência.
        self.embeddings_ref = np.vstack(
            [self.embedding_frase(frase) for frase in self.frases_ref]
        )

    def embedding_frase(self, frase):
        """
        Embedding de uma frase = média dos vetores das palavras conhecidas.

        Aceita uma string ou uma lista de tokens já normalizados.
        """
        tokens = frase if isinstance(frase, list) else preprocessar(frase)[0]
        vetores = [self.model.wv[t] for t in tokens if t in self.model.wv]
        if not vetores:
            return np.zeros(self.vector_size, dtype=np.float32)
        return np.mean(vetores, axis=0)

    def classificar(self, tokens):
        """
        Classifica a consulta (lista de tokens) e devolve um dicionário com:
            intencao, similaridade, similaridades (ranking) e um trecho do
            embedding gerado (para demonstração).
        """
        emb = self.embedding_frase(tokens)

        # Similaridade de cosseno contra todas as referências.
        sims = np.array([cosseno(emb, ref) for ref in self.embeddings_ref])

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
            "intencao": melhor["intencao"],
            "similaridade": melhor["similaridade"],
            "ranking": ranking,
            # Apenas os 8 primeiros valores do embedding, para exibir na interface.
            "embedding_amostra": [round(float(x), 4) for x in emb[:8]],
            "embedding_dim": int(self.vector_size),
        }


if __name__ == "__main__":
    motor = MotorWord2Vec()
    print(f"Vocabulário Word2Vec: {len(motor.model.wv)} palavras")
    for consulta in [
        "quantas imagens existem",
        "quero ver fotos de droni",
        "liste imagems de agua",
        "mostre solo exposto",
    ]:
        tokens, _ = preprocessar(consulta, verbose=True)
        r = motor.classificar(tokens)
        print(f">> intencao={r['intencao']} sim={r['similaridade']} "
              f"emb[:8]={r['embedding_amostra']}\n")
