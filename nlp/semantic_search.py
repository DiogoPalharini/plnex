"""
nlp/semantic_search.py
======================

Orquestra o motor de busca semântica, combinando as duas abordagens:

    consulta (texto livre)
        -> pré-processamento (PLN, 7 etapas)
        -> Abordagem 1: Word2Vec     (intenção, similaridade, tempo)
        -> Abordagem 2: Transformers (intenção, similaridade, tempo)
        -> intenção final -> consulta no DataFrame (Pandas)
        -> resposta textual + lista de imagens

A interface usa este módulo para exibir, lado a lado, o resultado de cada técnica
(comparação Word2Vec x Transformer) e a resposta final.
"""

import time

from .preprocessing import preprocessar
from .word2vec_engine import MotorWord2Vec
from .transformer_engine import MotorTransformer
from . import referencias


# --------------------------------------------------------------------------- #
# Mapeamento de intenção -> ação sobre o DataFrame (consultas Pandas).
# --------------------------------------------------------------------------- #
INTENCOES = {
    "contagem":     {"tipo": "contagem"},                       # len(df)
    "vegetacao":    {"tipo": "categoria", "valor": "vegetacao"},
    "agua":         {"tipo": "categoria", "valor": "agua"},
    "solo_exposto": {"tipo": "categoria", "valor": "solo_exposto"},
    "drone":        {"tipo": "origem", "valor": "drone"},
    "satelite":     {"tipo": "origem", "valor": "satelite"},
}

# Limiares mínimos de similaridade por método (abaixo => intenção desconhecida).
# O Transformer trabalha numa faixa de similaridade diferente do Word2Vec, por
# isso usamos limiares distintos.
LIMIAR_WORD2VEC = 0.60
LIMIAR_TRANSFORMER = 0.35


class MotorBuscaSemantica:
    """
    Carrega as duas abordagens uma única vez e responde às consultas.
    """

    def __init__(self):
        print("[MOTOR] Treinando Word2Vec (Gensim)...")
        self.word2vec = MotorWord2Vec()
        print("[MOTOR] Carregando Sentence Transformer (pode baixar o modelo "
              "na primeira vez)...")
        self.transformer = MotorTransformer()
        print(f"[MOTOR] Transformer disponível: {self.transformer.disponivel}")

    # ----------------------------------------------------------------- #
    # Consultas Pandas
    # ----------------------------------------------------------------- #
    @staticmethod
    def _linha_para_dict(linha):
        return {
            "id": linha["id"],
            "categoria": linha["categoria"],
            "data_imagem": linha["data_imagem"],
            "origem": linha["origem"],
            "caminho_imagem": linha["caminho_imagem"],
        }

    def _executar_intencao(self, intencao, df):
        """Executa a consulta Pandas da intenção; devolve (resposta, imagens)."""
        acao = INTENCOES[intencao]

        if acao["tipo"] == "contagem":
            return f"Existem {len(df)} imagens cadastradas.", []

        if acao["tipo"] == "categoria":
            filtrado = df[df["categoria"] == acao["valor"]]   # df[df["categoria"]==v]
        else:
            filtrado = df[df["origem"] == acao["valor"]]       # df[df["origem"]==v]

        imagens = [self._linha_para_dict(l) for _, l in filtrado.iterrows()]
        rotulo = referencias.ROTULOS.get(intencao, intencao)
        if imagens:
            resposta = f"Encontrei {len(imagens)} imagem(ns) de {rotulo}."
        else:
            resposta = f"Não há imagens de {rotulo} cadastradas."
        return resposta, imagens

    # ----------------------------------------------------------------- #
    # Busca principal
    # ----------------------------------------------------------------- #
    def buscar(self, consulta, df, verbose=True):
        """
        Processa a consulta com as duas abordagens e devolve o resultado completo.
        """
        # 1) Pré-processamento (PLN, etapas impressas se verbose).
        tokens, texto_norm = preprocessar(consulta, verbose=verbose)

        # 2) Abordagem 1 — Word2Vec (com cronometragem).
        t0 = time.perf_counter()
        res_w2v = self.word2vec.classificar(tokens)
        res_w2v["tempo_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        res_w2v["acima_limiar"] = res_w2v["similaridade"] >= LIMIAR_WORD2VEC

        # 3) Abordagem 2 — Transformer (com cronometragem).
        t0 = time.perf_counter()
        res_tr = self.transformer.classificar(texto_norm)
        res_tr["tempo_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        res_tr["acima_limiar"] = (
            res_tr["disponivel"] and res_tr["similaridade"] >= LIMIAR_TRANSFORMER
        )

        if verbose:
            print(f"\n[WORD2VEC]   intencao={res_w2v['intencao']:<12} "
                  f"sim={res_w2v['similaridade']:.4f} "
                  f"tempo={res_w2v['tempo_ms']} ms")
            if res_tr["disponivel"]:
                print(f"[TRANSFORMER] intencao={res_tr['intencao']:<12} "
                      f"sim={res_tr['similaridade']:.4f} "
                      f"tempo={res_tr['tempo_ms']} ms")
            else:
                print(f"[TRANSFORMER] indisponível ({res_tr['erro']})")

        # 4) Intenção final: preferimos o Transformer (mais robusto) quando
        #    disponível e confiante; caso contrário, recorremos ao Word2Vec.
        if res_tr["acima_limiar"]:
            intencao_final = res_tr["intencao"]
            metodo_final = "transformer"
        elif res_w2v["acima_limiar"]:
            intencao_final = res_w2v["intencao"]
            metodo_final = "word2vec"
        else:
            intencao_final = "desconhecida"
            metodo_final = "nenhum"

        # 5) Executa a consulta Pandas (ou resposta de "não entendi").
        if intencao_final == "desconhecida":
            resposta = ("Não consegui entender sua consulta. Tente algo como "
                        "\"quantas imagens existem\" ou \"mostre imagens de "
                        "vegetação\".")
            imagens = []
        else:
            resposta, imagens = self._executar_intencao(intencao_final, df)

        if verbose:
            print(f"[FINAL] intencao={intencao_final} (via {metodo_final}) -> "
                  f"{resposta}\n")

        return {
            "consulta_original": consulta,
            "tokens": tokens,
            "texto_normalizado": texto_norm,
            "intencao_final": intencao_final,
            "intencao_final_rotulo": referencias.ROTULOS.get(
                intencao_final, intencao_final),
            "metodo_final": metodo_final,
            "resposta": resposta,
            "imagens": imagens,
            # Blocos de comparação entre as abordagens (para a interface).
            "word2vec": {
                "intencao": res_w2v["intencao"],
                "intencao_rotulo": referencias.ROTULOS.get(
                    res_w2v["intencao"], res_w2v["intencao"]),
                "similaridade": res_w2v["similaridade"],
                "tempo_ms": res_w2v["tempo_ms"],
                "embedding_amostra": res_w2v["embedding_amostra"],
                "embedding_dim": res_w2v["embedding_dim"],
                "ranking": res_w2v["ranking"][:5],
            },
            "transformer": {
                "disponivel": res_tr["disponivel"],
                "erro": res_tr.get("erro"),
                "intencao": res_tr["intencao"],
                "intencao_rotulo": referencias.ROTULOS.get(
                    res_tr["intencao"], res_tr["intencao"]),
                "similaridade": res_tr["similaridade"],
                "tempo_ms": res_tr["tempo_ms"],
                "embedding_amostra": res_tr["embedding_amostra"],
                "embedding_dim": res_tr["embedding_dim"],
                "ranking": res_tr["ranking"][:5],
            },
        }


if __name__ == "__main__":
    import pandas as pd

    motor = MotorBuscaSemantica()
    dados = pd.DataFrame(
        [
            {"id": "1", "categoria": "vegetacao", "data_imagem": "10/01/2025",
             "origem": "drone", "caminho_imagem": "images/vegetacao1.png"},
            {"id": "2", "categoria": "agua", "data_imagem": "15/01/2025",
             "origem": "satelite", "caminho_imagem": "images/agua1.png"},
            {"id": "3", "categoria": "solo_exposto", "data_imagem": "20/01/2025",
             "origem": "drone", "caminho_imagem": "images/solo1.png"},
        ]
    )
    for consulta in [
        "Quantas imagens estão catalogadas?",
        "quero ver fotos de droni",
        "liste imagems de agua",
        "qual a capital da franca",
    ]:
        r = motor.buscar(consulta, dados, verbose=True)
        print(f">> RESPOSTA FINAL: {r['resposta']}  (imgs={len(r['imagens'])})\n")
