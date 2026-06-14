"""
tools/gerar_imagens.py
======================

Gerador de imagens-placeholder para a base de sensoriamento remoto (PC.6).

Cada registro do `data/metadata.csv` referencia um arquivo de imagem em
`images/`. Para que a interface exiba miniaturas reais já no primeiro uso — sem
exigir que você forneça suas próprias imagens — este script cria um PNG colorido
por registro:

    - verde  -> vegetação
    - azul   -> água
    - marrom -> solo exposto

O número do `id` é desenhado no centro com uma pequena fonte de bitmap 5x7.

Importante: o script usa SOMENTE a biblioteca padrão (zlib + struct), portanto
NÃO adiciona nenhuma dependência de runtime ao projeto. Ele é executado uma única
vez para popular a pasta `images/`.

Uso:
    python tools/gerar_imagens.py
"""

import os
import csv
import zlib
import struct

# Diretório raiz do projeto (pai da pasta 'tools').
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(RAIZ, "data", "metadata.csv")

LARGURA = 240
ALTURA = 200

# Cor de fundo por categoria.
CORES = {
    "vegetacao": (46, 125, 50),     # verde
    "agua": (21, 101, 192),         # azul
    "solo_exposto": (121, 85, 72),  # marrom
}
COR_PADRAO = (96, 96, 96)
COR_TEXTO = (255, 255, 255)

# Fonte de bitmap 5x7 para os dígitos 0-9 (cada string é uma linha; '1' = aceso).
FONTE = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def nova_imagem(cor_fundo):
    """Cria um buffer RGB (bytearray) preenchido com a cor de fundo."""
    r, g, b = cor_fundo
    buf = bytearray()
    for _ in range(LARGURA * ALTURA):
        buf += bytes((r, g, b))
    return buf


def set_pixel(buf, x, y, cor):
    """Pinta o pixel (x, y) com `cor` (ignora coordenadas fora da imagem)."""
    if 0 <= x < LARGURA and 0 <= y < ALTURA:
        i = (y * LARGURA + x) * 3
        buf[i:i + 3] = bytes(cor)


def desenhar_borda(buf, cor, espessura=6):
    """Desenha uma borda retangular de `espessura` pixels."""
    for y in range(ALTURA):
        for x in range(LARGURA):
            if (x < espessura or x >= LARGURA - espessura or
                    y < espessura or y >= ALTURA - espessura):
                set_pixel(buf, x, y, cor)


def desenhar_texto(buf, texto, cor, escala=14):
    """Desenha `texto` (apenas dígitos) centralizado no buffer."""
    largura_digito = 5 * escala
    altura_digito = 7 * escala
    espaco = escala  # espaço entre dígitos
    largura_total = len(texto) * largura_digito + (len(texto) - 1) * espaco

    origem_x = (LARGURA - largura_total) // 2
    origem_y = (ALTURA - altura_digito) // 2

    cursor_x = origem_x
    for caractere in texto:
        padrao = FONTE.get(caractere)
        if padrao:
            for linha_idx, linha in enumerate(padrao):
                for col_idx, bit in enumerate(linha):
                    if bit == "1":
                        # Cada "pixel" da fonte vira um bloco escala x escala.
                        for dy in range(escala):
                            for dx in range(escala):
                                set_pixel(
                                    buf,
                                    cursor_x + col_idx * escala + dx,
                                    origem_y + linha_idx * escala + dy,
                                    cor,
                                )
        cursor_x += largura_digito + espaco


def salvar_png(caminho, buf):
    """Codifica o buffer RGB como PNG (truecolor 8 bits) e grava em disco."""
    def chunk(tag, data):
        bloco = struct.pack(">I", len(data)) + tag + data
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return bloco + struct.pack(">I", crc)

    assinatura = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", LARGURA, ALTURA, 8, 2, 0, 0, 0)

    # Monta as scanlines, cada uma prefixada com o byte de filtro 0 ("None").
    bruto = bytearray()
    largura_bytes = LARGURA * 3
    for y in range(ALTURA):
        bruto.append(0)
        inicio = y * largura_bytes
        bruto += buf[inicio:inicio + largura_bytes]

    idat = zlib.compress(bytes(bruto), 9)
    png = assinatura + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")

    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, "wb") as f:
        f.write(png)


def main():
    if not os.path.exists(CSV_PATH):
        raise SystemExit(f"CSV não encontrado: {CSV_PATH}")

    gerados = 0
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            categoria = linha["categoria"]
            caminho_rel = linha["caminho_imagem"]
            caminho_abs = os.path.join(RAIZ, caminho_rel)

            cor_fundo = CORES.get(categoria, COR_PADRAO)
            # Borda em um tom mais escuro da cor de fundo.
            cor_borda = tuple(max(0, c - 40) for c in cor_fundo)

            buf = nova_imagem(cor_fundo)
            desenhar_borda(buf, cor_borda)
            desenhar_texto(buf, str(linha["id"]), COR_TEXTO)
            salvar_png(caminho_abs, buf)
            gerados += 1
            print(f"  gerado: {caminho_rel}  (id={linha['id']}, {categoria})")

    print(f"\nConcluído: {gerados} imagens geradas em images/.")


if __name__ == "__main__":
    main()
