"""
nlp/preprocessing.py
====================

Pipeline de pré-processamento de texto em Português.

Antes de qualquer cálculo de similaridade (Word2Vec ou Transformers), a consulta
em linguagem natural passa por sete etapas que produzem uma lista de tokens
normalizados:

    1. Conversão para minúsculas
    2. Remoção de acentos
    3. Remoção de pontuação
    4. Tokenização
    5. Remoção de stopwords em português
    6. Correção ortográfica  (delegada a nlp.spell_checker)
    7. Normalização final     (singularização leve)

A função `preprocessar(..., verbose=True)` imprime cada etapa no console, para
fins de demonstração acadêmica.

Observação: o MESMO pipeline é aplicado às consultas de referência e à consulta
do usuário, garantindo coerência na comparação semântica.
"""

import re
import unicodedata

from .spell_checker import corrigir_tokens

# --------------------------------------------------------------------------- #
# Dependência opcional: NLTK (tokenizador + stopwords). Há fallback para que a
# aplicação rode mesmo sem o corpus baixado.
# --------------------------------------------------------------------------- #
try:
    import nltk
    from nltk.corpus import stopwords as _nltk_stopwords
    from nltk.tokenize import word_tokenize as _nltk_word_tokenize
except Exception:
    nltk = None
    _nltk_stopwords = None
    _nltk_word_tokenize = None


# Stopwords PT de fallback (sem acento, pois a remoção de acentos ocorre antes).
STOPWORDS_PT_FALLBACK = {
    "a", "as", "o", "os", "um", "uma", "uns", "umas",
    "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas",
    "por", "para", "com", "sem", "sob", "sobre", "ao", "aos",
    "e", "ou", "mas", "que", "se", "como", "quando", "onde",
    "eu", "tu", "ele", "ela", "nos", "vos", "eles", "elas",
    "me", "te", "lhe", "lhes", "meu", "minha", "seu", "sua",
    "este", "esta", "esse", "essa", "isso", "aquele", "aquela",
    "ser", "estar", "ter", "haver", "foi", "sao", "esta", "estao",
    "favor", "voce", "vc", "todas", "todos", "toda", "todo",
}


def _carregar_stopwords():
    """
    Devolve o conjunto de stopwords PT (sem acento), com fallback robusto:
        NLTK -> tenta baixar -> lista embutida.
    """
    palavras = None
    if _nltk_stopwords is not None:
        try:
            palavras = _nltk_stopwords.words("portuguese")
        except Exception:
            try:
                nltk.download("stopwords", quiet=True)
                palavras = _nltk_stopwords.words("portuguese")
            except Exception:
                palavras = None
    if not palavras:
        palavras = STOPWORDS_PT_FALLBACK
    return {remover_acentos(p.lower()) for p in palavras}


def remover_acentos(texto):
    """Etapa 2 — remove acentos via normalização Unicode NFKD."""
    forma_nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in forma_nfkd if not unicodedata.combining(c))


def remover_pontuacao(texto):
    """Etapa 3 — troca tudo que não for letra/número/espaço por espaço."""
    return re.sub(r"[^\w\s]", " ", texto)


def tokenizar(texto):
    """Etapa 4 — tokeniza com NLTK (fallback: split por espaços)."""
    if _nltk_word_tokenize is not None:
        try:
            return _nltk_word_tokenize(texto, language="portuguese")
        except Exception:
            try:
                nltk.download("punkt", quiet=True)
                nltk.download("punkt_tab", quiet=True)
                return _nltk_word_tokenize(texto, language="portuguese")
            except Exception:
                pass
    return texto.split()


def normalizar_token(token):
    """
    Etapa 7 — singularização leve para reduzir variação de número:
        "ns" -> "m"  (imagens -> imagem)
        "is" -> "il" (papeis -> papel)
        "s"  -> ""   (aguas -> agua)
    """
    if len(token) > 3 and token.endswith("ns"):
        return token[:-2] + "m"
    if len(token) > 3 and token.endswith("is"):
        return token[:-2] + "il"
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def preprocessar(texto, verbose=False):
    """
    Executa o pipeline completo de 7 etapas.

    Retorna (tokens, texto_normalizado):
        tokens             -> lista de tokens normalizados
        texto_normalizado  -> os tokens unidos por espaço (útil para os modelos)
    """
    stopwords_pt = _carregar_stopwords()

    if verbose:
        print("\n" + "=" * 60)
        print(f"[PLN] Consulta original: {texto!r}")

    etapa = texto.lower()                      # 1) minúsculas
    if verbose:
        print(f"  1) minusculas        : {etapa!r}")

    etapa = remover_acentos(etapa)             # 2) sem acentos
    if verbose:
        print(f"  2) sem acentos       : {etapa!r}")

    etapa = remover_pontuacao(etapa)           # 3) sem pontuação
    if verbose:
        print(f"  3) sem pontuacao     : {etapa!r}")

    tokens = tokenizar(etapa)                  # 4) tokenização
    if verbose:
        print(f"  4) tokenizacao       : {tokens}")

    tokens = [t for t in tokens if t and t not in stopwords_pt]  # 5) stopwords
    if verbose:
        print(f"  5) sem stopwords     : {tokens}")

    tokens = corrigir_tokens(tokens)           # 6) correção ortográfica
    if verbose:
        print(f"  6) correcao ortog.   : {tokens}")

    tokens = [normalizar_token(t) for t in tokens]  # 7) normalização
    if verbose:
        print(f"  7) normalizacao      : {tokens}")
        print("=" * 60)

    return tokens, " ".join(tokens)


if __name__ == "__main__":
    exemplos = [
        "Quantas imagens estão catalogadas?",
        "Mostre imagens de vegetação",
        "quantas imgens existem",
        "mostre vegetaçao",
        "quero ver fotos de droni",
        "liste imagems de agua",
    ]
    for consulta in exemplos:
        tokens, texto_norm = preprocessar(consulta, verbose=True)
        print(f">> tokens finais: {tokens}")
        print(f">> texto normalizado: {texto_norm!r}\n")
