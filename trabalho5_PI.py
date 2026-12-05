import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO: NOME DO ARQUIVO DE IMAGEM
# =========================================================
NOME_IMAGEM_ENTRADA = "image1.png"


# -------------------------
# Algoritmo de Equalização de Histograma (completo)
# -------------------------

def equalizar_histograma_completo(imagem_gray: np.ndarray) -> np.ndarray:
    """
    Aplica o algoritmo completo de equalização de histograma em uma imagem
    em escala de cinza, sem usar funções prontas de bibliotecas.
    """
    # Passo 1: Calcular o histograma da imagem
    hist = np.zeros(256, dtype=int)
    altura, largura = imagem_gray.shape
    for y in range(altura):
        for x in range(largura):
            pixel_value = imagem_gray[y, x]
            hist[pixel_value] += 1

    # Passo 2: Calcular a Função de Distribuição Acumulada (CDF)
    cdf = np.zeros(256, dtype=float)
    cdf[0] = hist[0]
    for i in range(1, 256):
        cdf[i] = cdf[i - 1] + hist[i]

    # Passo 3: Normalizar a CDF para o intervalo [0, 255]
    total_pixels = altura * largura
    if total_pixels == 0:
        raise ValueError("A imagem de entrada está vazia.")
    cdf_normalizada = np.round((cdf / total_pixels) * 255)

    # Passo 4: Mapear os pixels da imagem original para os novos valores
    imagem_equalizada = np.zeros_like(imagem_gray, dtype=np.uint8)
    for y in range(altura):
        for x in range(largura):
            pixel_value = imagem_gray[y, x]
            imagem_equalizada[y, x] = cdf_normalizada[pixel_value]

    return imagem_equalizada


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagem_teste(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem de teste de baixo contraste quando não há arquivo de entrada."""
    print(f"Arquivo '{caminho_arquivo.name}' não encontrado. Gerando imagem de teste...")
    img_teste = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(img_teste, (0, 0), (256, 256), 50, -1)
    cv2.rectangle(img_teste, (50, 50), (200, 200), 120, -1)
    cv2.circle(img_teste, (128, 128), 50, 180, -1)

    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho_arquivo), img_teste)
    img = cv2.imread(str(caminho_arquivo), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Falha ao ler a imagem de teste gerada: {caminho_arquivo}")
    return img


def carregar_ou_gerar_imagem(caminho_arquivo: Path) -> np.ndarray:
    """Carrega a imagem em tons de cinza se existir; caso contrário, gera uma de teste."""
    if caminho_arquivo.exists():
        img = cv2.imread(str(caminho_arquivo), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
        print(f"Aviso: falha ao ler '{caminho_arquivo}'. Gerando imagem de teste.")

    return gerar_imagem_teste(caminho_arquivo)


# -------------------------
# Ponto de Entrada Padronizado
# -------------------------

def executar(
    caminho_imagem: str | Path | None = None,
    pasta_saida: str | Path | None = None,
    mostrar_grafico: bool = True,
) -> dict:
    """Executa a equalização de histograma na imagem informada ou na imagem padrão."""
    pasta_base = Path(__file__).resolve().parent
    dir_saida = (
        Path(pasta_saida).expanduser().resolve() if pasta_saida else pasta_base
    )
    dir_saida.mkdir(parents=True, exist_ok=True)

    if caminho_imagem:
        arq_entrada = Path(caminho_imagem).expanduser().resolve()
        if not arq_entrada.exists():
            raise FileNotFoundError(f"Imagem de entrada não encontrada: {arq_entrada}")
        img_gray = cv2.imread(str(arq_entrada), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            raise ValueError(f"Não foi possível carregar a imagem: {arq_entrada}")
    else:
        arq_entrada = dir_saida / NOME_IMAGEM_ENTRADA
        img_gray = carregar_ou_gerar_imagem(arq_entrada)

    start_time = time.time()
    img_equalizada = equalizar_histograma_completo(img_gray)
    tempo_processamento = time.time() - start_time

    if mostrar_grafico:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        fig.suptitle(
            f"Equalização de Histograma\nTempo de Processamento: {tempo_processamento:.4f}s",
            fontsize=16,
        )

        axes[0].imshow(img_gray, cmap="gray")
        axes[0].set_title("Original (Baixo Contraste)")
        axes[0].axis("off")

        axes[1].imshow(img_equalizada, cmap="gray")
        axes[1].set_title("Equalizada (Alto Contraste)")
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "tempo_processamento": tempo_processamento,
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()