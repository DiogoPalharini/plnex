"""
app.py
======

Aplicação Web Single Page (SPA) do motor de busca semântica — versão evoluída
com **Word2Vec** (Gensim) e **Transformers** (Sentence Transformers).

Stack: Python 3 + Flask + Pandas (base CSV) + NLTK + Gensim + Sentence
Transformers (Hugging Face).

Rotas:
    GET  /                  -> página única (interface de busca/comparação)
    POST /buscar            -> recebe {"consulta": "..."} e devolve o resultado
                               das DUAS abordagens + resposta final + imagens
    GET  /images/<arquivo>  -> serve as miniaturas da pasta images/

A base de metadados (data/metadata.csv) é carregada uma vez como DataFrame do
Pandas. Os dois motores (Word2Vec e Transformer) também são inicializados uma vez
no startup.
"""

import os

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory

from nlp.semantic_search import MotorBuscaSemantica


RAIZ = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(RAIZ, "data", "metadata.csv")
IMAGES_DIR = os.path.join(RAIZ, "images")

app = Flask(__name__)


def carregar_base():
    """Carrega o CSV de metadados em um DataFrame (tudo como texto)."""
    df = pd.read_csv(CSV_PATH, dtype=str).fillna("")
    print(f"[APP] Base carregada: {len(df)} imagens de {CSV_PATH}")
    return df


# Inicialização única no startup do servidor.
DF = carregar_base()
MOTOR = MotorBuscaSemantica()


@app.route("/")
def index():
    """Renderiza a página única da aplicação."""
    return render_template("index.html")


@app.route("/buscar", methods=["POST"])
def rota_buscar():
    """Processa a consulta e devolve o resultado comparativo em JSON."""
    dados = request.get_json(silent=True) or {}
    consulta = (dados.get("consulta") or "").strip()

    if not consulta:
        return jsonify({"erro": "Consulta vazia. Digite algo para pesquisar."}), 400

    resultado = MOTOR.buscar(consulta, DF, verbose=True)
    return jsonify(resultado)


@app.route("/images/<path:arquivo>")
def servir_imagem(arquivo):
    """Serve um arquivo da pasta images/ (miniaturas dos resultados)."""
    return send_from_directory(IMAGES_DIR, arquivo)


if __name__ == "__main__":
    # use_reloader=False evita treinar o Word2Vec / carregar o Transformer duas
    # vezes (o reloader do Flask reinicia o processo).
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
