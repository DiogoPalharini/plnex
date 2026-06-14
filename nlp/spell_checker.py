"""
nlp/spell_checker.py
====================

Correção ortográfica simples para tornar o motor de busca robusto a erros de
digitação (etapa 6 do pipeline de PLN).

Estratégia: comparar cada token com um **vocabulário de domínio** (as palavras
"corretas" que esperamos nas consultas) usando `difflib.get_close_matches`. Se
houver um termo suficientemente parecido, o token é substituído por ele.

Exemplos resolvidos:
    "imgens"   -> "imagens"
    "vegetaçao"-> "vegetacao"   (após a remoção de acentos do pipeline)
    "droni"    -> "drone"
    "imagems"  -> "imagens"

Optou-se por `difflib` (biblioteca padrão) em vez de `pyspellchecker` para manter
o projeto leve e 100% offline; a interface é a mesma e pode ser trocada facilmente.
"""

import difflib


# Vocabulário de domínio: palavras corretas usadas nas consultas de referência,
# categorias e origens. Tudo em minúsculas e SEM acento (o pipeline remove acentos
# antes desta etapa).
VOCABULARIO_DOMINIO = [
    # termos genéricos de consulta
    "quantas", "quantos", "imagens", "imagem", "fotos", "foto",
    "existem", "existe", "catalogadas", "cadastradas", "ha", "total",
    "mostre", "mostrar", "listar", "liste", "exibir", "ver", "quero",
    "buscar", "procurar", "capturadas", "capturada",
    # categorias
    "vegetacao", "agua", "solo", "exposto",
    # origens
    "drone", "satelite",
]

# Limiar de similaridade textual (0..1) para aceitar uma correção.
CUTOFF_PADRAO = 0.72


def corrigir_token(token, vocabulario=None, cutoff=CUTOFF_PADRAO):
    """
    Corrige um único token contra o vocabulário de domínio.

    Devolve a palavra corrigida se encontrar candidato acima do `cutoff`;
    caso contrário, devolve o token original (pode ser uma palavra legítima).
    """
    if vocabulario is None:
        vocabulario = VOCABULARIO_DOMINIO

    # Já está correto.
    if token in vocabulario:
        return token

    candidatos = difflib.get_close_matches(token, vocabulario, n=1, cutoff=cutoff)
    return candidatos[0] if candidatos else token


def corrigir_tokens(tokens, vocabulario=None, cutoff=CUTOFF_PADRAO):
    """Aplica `corrigir_token` a uma lista de tokens."""
    return [corrigir_token(t, vocabulario, cutoff) for t in tokens]


if __name__ == "__main__":
    # Demonstração da correção ortográfica.
    exemplos = ["imgens", "vegetacao", "droni", "imagems", "agua", "xyz"]
    for tok in exemplos:
        print(f"{tok:12} -> {corrigir_token(tok)}")
