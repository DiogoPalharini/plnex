"""
nlp/referencias.py
==================

Consultas de referência e intenções suportadas pelo motor de busca.

Cada consulta de referência é uma frase-modelo para a qual já conhecemos a
intenção. Tanto o motor Word2Vec quanto o motor Transformer comparam a consulta
do usuário contra estas referências e escolhem a intenção da mais parecida.

As intenções e seus exemplos seguem o enunciado do projeto.
"""

# Lista de (frase_de_referencia, intencao).
CONSULTAS_REFERENCIA = [
    # contagem
    ("quantas imagens existem",            "contagem"),
    ("quantas imagens estao catalogadas",  "contagem"),
    ("ha quantas imagens",                 "contagem"),
    ("total de imagens cadastradas",       "contagem"),
    # vegetacao
    ("mostre imagens de vegetacao",        "vegetacao"),
    ("imagens de vegetacao",               "vegetacao"),
    ("listar imagens de vegetacao",        "vegetacao"),
    # agua
    ("mostre imagens de agua",             "agua"),
    ("imagens de agua",                    "agua"),
    ("listar imagens de agua",             "agua"),
    # solo_exposto
    ("mostre imagens de solo exposto",     "solo_exposto"),
    ("imagens de solo",                    "solo_exposto"),
    ("listar imagens de solo exposto",     "solo_exposto"),
    # drone
    ("imagens de drone",                   "drone"),
    ("imagens capturadas por drone",       "drone"),
    ("mostrar imagens de drone",           "drone"),
    # satelite
    ("imagens de satelite",                "satelite"),
    ("imagens capturadas por satelite",    "satelite"),
    ("mostrar imagens de satelite",        "satelite"),
]

# Rótulos amigáveis para exibição.
ROTULOS = {
    "contagem": "contagem total",
    "vegetacao": "vegetação",
    "agua": "água",
    "solo_exposto": "solo exposto",
    "drone": "capturadas por drone",
    "satelite": "capturadas por satélite",
    "desconhecida": "não reconhecida",
}


def frases():
    """Apenas as frases de referência (sem as intenções)."""
    return [frase for frase, _ in CONSULTAS_REFERENCIA]


def intencoes():
    """Apenas as intenções, na mesma ordem das frases."""
    return [intencao for _, intencao in CONSULTAS_REFERENCIA]
