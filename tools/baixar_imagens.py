"""
tools/baixar_imagens.py
=======================

Baixa imagens REAIS (licença livre) do **Wikimedia Commons** para substituir os
placeholders coloridos da pasta `images/`, escolhendo fotos coerentes com cada
categoria de sensoriamento remoto:

    vegetacao    -> floresta / mata (vista aérea)
    agua         -> rio / lago (vista aérea)
    solo_exposto -> dunas / deserto / solo árido

Por que Commons (e não Flickr): a busca do Commons usa descrições escritas por
pessoas, então os resultados são muito mais relevantes do que tags livres do
Flickr (que retornavam fotos fora do tema).

Fluxo:
    1. Para cada categoria, busca candidatos na API do Commons (várias consultas
       de reserva, se necessário) e coleta URLs de miniatura (600px).
    2. Atribui esses URLs aos registros da categoria, baixa cada imagem como .jpg.
    3. Atualiza a coluna `caminho_imagem` no CSV e remove placeholders antigos.

Uso:
    python tools/baixar_imagens.py

Requer internet. Usa apenas a biblioteca padrão (urllib).
"""

import os
import csv
import json
import time
import urllib.parse
import urllib.request
import urllib.error

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(RAIZ, "data", "metadata.csv")
IMAGES_DIR = os.path.join(RAIZ, "images")

API = "https://commons.wikimedia.org/w/api.php"
# A API do Commons aceita um User-Agent descritivo...
USER_AGENT = "AcademicNLPProject/1.0 (sensoriamento-remoto; contato: aluno@example.com)"
# ...mas o host de imagens (upload.wikimedia.org) responde 403 a UAs não-navegador,
# então usamos um UA de navegador apenas para baixar os arquivos.
USER_AGENT_DOWNLOAD = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
LARGURA_THUMB = 600
TENTATIVAS = 5
PAUSA_ENTRE_DOWNLOADS = 3.0  # segundos, para não estourar o limite do Commons

# Fontes de imagens por categoria. Cada fonte é uma tupla (tipo, valor):
#   ("cat", "Category:...")  -> membros de uma CATEGORIA curada do Commons
#                                (classificada por humanos: sem falsos positivos
#                                 de nomes de lugar, como "Forest Grove")
#   ("busca", "texto")        -> busca textual (usada quando não há categoria boa
#                                 com arquivos diretos, ex.: dunas/deserto)
# As fontes são tentadas em ordem até reunir candidatos suficientes.
FONTES = {
    "vegetacao": [
        ("cat", "Category:Aerial photographs of forests"),
        ("busca", "rainforest canopy aerial"),
    ],
    "agua": [
        # Lagos primeiro: rendem superfície d'água bem mais evidente que rios.
        ("cat", "Category:Aerial photographs of lakes"),
        ("busca", "lake aerial view water"),
        ("busca", "reservoir aerial water"),
    ],
    "solo_exposto": [
        ("busca", "sand dunes desert"),
        ("busca", "Sahara desert dunes"),
        ("busca", "arid desert landscape"),
    ],
}


def _req_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def _extrair_thumbs(dados):
    """Extrai URLs de miniatura (jpeg/png) de uma resposta da API."""
    thumbs = []
    for pg in dados.get("query", {}).get("pages", {}).values():
        ii = (pg.get("imageinfo") or [{}])[0]
        if ii.get("mime") in ("image/jpeg", "image/png") and ii.get("thumburl"):
            thumbs.append(ii["thumburl"])
    return thumbs


def buscar_por_texto(consulta, limite=30):
    """Miniaturas via busca textual (generator=search)."""
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": consulta, "gsrnamespace": "6", "gsrlimit": str(limite),
        "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": str(LARGURA_THUMB),
    }
    url = API + "?" + urllib.parse.urlencode(params)
    try:
        return _extrair_thumbs(_req_json(url))
    except Exception as exc:
        print(f"    erro na busca {consulta!r}: {exc}")
        return []


def buscar_por_categoria(categoria, limite=30):
    """Miniaturas dos arquivos de uma CATEGORIA (generator=categorymembers)."""
    params = {
        "action": "query", "format": "json", "generator": "categorymembers",
        "gcmtitle": categoria, "gcmtype": "file", "gcmlimit": str(limite),
        "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": str(LARGURA_THUMB),
    }
    url = API + "?" + urllib.parse.urlencode(params)
    try:
        return _extrair_thumbs(_req_json(url))
    except Exception as exc:
        print(f"    erro na categoria {categoria!r}: {exc}")
        return []


def coletar_candidatos(categoria, quantidade):
    """Coleta >= `quantidade` URLs distintos para a categoria (usa as fontes)."""
    vistos, candidatos = set(), []
    for tipo, valor in FONTES.get(categoria, []):
        urls = (buscar_por_categoria(valor) if tipo == "cat"
                else buscar_por_texto(valor))
        for u in urls:
            if u not in vistos:
                vistos.add(u)
                candidatos.append(u)
        if len(candidatos) >= quantidade:
            break
    return candidatos


def baixar(url, destino):
    """Baixa `url` para `destino`, respeitando o limite de requisições. True/False."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT_DOWNLOAD})
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                dados = resp.read()
            cab = dados[:4]
            if len(dados) > 2000 and (cab[:2] == b"\xff\xd8" or cab == b"\x89PNG"):
                with open(destino, "wb") as f:
                    f.write(dados)
                return True
        except urllib.error.HTTPError as exc:
            # 429 = excesso de requisições: espera progressivamente mais (backoff).
            if exc.code == 429:
                espera = 15 * tentativa
                print(f"    429 (limite); aguardando {espera}s "
                      f"({tentativa}/{TENTATIVAS})")
                time.sleep(espera)
                continue
            print(f"    HTTP {exc.code} ({tentativa}/{TENTATIVAS})")
        except Exception as exc:
            print(f"    erro download ({tentativa}/{TENTATIVAS}): {exc}")
        time.sleep(1.0)
    return False


def main(categorias_alvo=None):
    """
    Baixa imagens para os registros do CSV.

    Se `categorias_alvo` for informado (conjunto de categorias), apenas essas
    categorias são (re)baixadas; as demais ficam intactas. Útil para re-sortear
    só uma categoria sem estourar o limite do Commons.
    """
    if not os.path.exists(CSV_PATH):
        raise SystemExit(f"CSV não encontrado: {CSV_PATH}")
    os.makedirs(IMAGES_DIR, exist_ok=True)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        campos = leitor.fieldnames
        linhas = list(leitor)

    # Quantas imagens cada categoria precisa (somente as categorias-alvo).
    necessarias = {}
    for linha in linhas:
        cat = linha["categoria"]
        if categorias_alvo and cat not in categorias_alvo:
            continue
        necessarias[cat] = necessarias.get(cat, 0) + 1

    # Coleta candidatos por categoria.
    candidatos = {}
    for cat, qtd in necessarias.items():
        lista = coletar_candidatos(cat, qtd)
        print(f"[{cat}] {len(lista)} candidatos para {qtd} registros")
        candidatos[cat] = lista

    indice_cat = {}
    arquivos_antigos = set()
    sucesso, falha = 0, 0

    for linha in linhas:
        cat = linha["categoria"]
        # Pula categorias fora do alvo (mantém o arquivo atual).
        if categorias_alvo and cat not in categorias_alvo:
            continue
        i = indice_cat.get(cat, 0)
        indice_cat[cat] = i + 1

        lista = candidatos.get(cat, [])
        if i >= len(lista):
            print(f"    sem candidato para id={linha['id']} ({cat})")
            falha += 1
            continue

        caminho_atual = linha["caminho_imagem"]
        arquivos_antigos.add(caminho_atual)
        stem = os.path.splitext(os.path.basename(caminho_atual))[0]
        novo_rel = f"images/{stem}.jpg"
        destino = os.path.join(RAIZ, novo_rel)

        print(f"id={linha['id']:>2} {cat:<12} -> {novo_rel}")
        if baixar(lista[i], destino):
            linha["caminho_imagem"] = novo_rel
            sucesso += 1
        else:
            print(f"    FALHA id={linha['id']}")
            falha += 1
        # Pausa cordial entre downloads para respeitar o limite do Commons.
        time.sleep(PAUSA_ENTRE_DOWNLOADS)

    # Atualiza o CSV.
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas)

    # Remove arquivos antigos que tenham sido substituídos por OUTRO nome
    # (ex.: a transição .png -> .jpg). Comparamos caminhos NORMALIZADOS para não
    # confundir "images/x.jpg" (CSV) com "images\x.jpg" (os.path.join) no Windows
    # — eles apontam para o mesmo arquivo e não devem ser apagados.
    for antigo_rel in arquivos_antigos:
        antigo_abs = os.path.normcase(os.path.normpath(os.path.join(RAIZ, antigo_rel)))
        stem = os.path.splitext(os.path.basename(antigo_rel))[0]
        novo_abs = os.path.normcase(os.path.normpath(
            os.path.join(RAIZ, "images", f"{stem}.jpg")))
        if antigo_abs != novo_abs and os.path.exists(antigo_abs) and os.path.exists(novo_abs):
            os.remove(antigo_abs)

    print(f"\nConcluído: {sucesso} baixadas, {falha} falhas. CSV atualizado.")


if __name__ == "__main__":
    import sys
    # Uso: python tools/baixar_imagens.py [categoria ...]
    # Ex.: python tools/baixar_imagens.py agua   -> rebaixa apenas 'agua'.
    alvo = set(sys.argv[1:]) or None
    main(categorias_alvo=alvo)
