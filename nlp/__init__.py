"""
Pacote de Processamento de Linguagem Natural (PLN) do motor de busca semântica.

Versão evoluída (Word2Vec + Transformers). Componentes:
    - preprocessing      : pipeline de limpeza/normalização (7 etapas)
    - spell_checker      : correção ortográfica (difflib)
    - word2vec_engine    : busca semântica com embeddings Word2Vec (Gensim)
    - transformer_engine : busca semântica com Sentence Transformers (LLM)
    - semantic_search    : orquestra as duas abordagens, intenções e consultas Pandas
"""
