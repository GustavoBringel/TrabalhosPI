import os
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
NOME_IMAGEM_ENTRADA = "imagem_limiarizacao.png"
NOME_IMAGEM_SAIDA = "resultado_segmentacao_vale.png"


# --- Funções Auxiliares de Carregamento e Geração ---

def gerar_imagem_com_vale(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem de teste com um histograma bimodal (dois picos/um vale)."""
    print("Gerando imagem de teste bimodal para o Método do Vale...")
    img_teste = np.zeros((300, 300), dtype=np.uint8)

    # Fundo: nível de cinza baixo (Pico 1)
    img_teste.fill(60)

    # Objeto: nível de cinza alto (Pico 2)
    cv2.circle(img_teste, (150, 150), 100, 180, -1)

    # Adiciona ruído gaussiano com clip para evitar wrap-around em uint8
    ruido = np.random.normal(0, 5, (300, 300))
    img_teste = np.clip(img_teste.astype(np.int16) + np.round(ruido), 0, 255).astype(np.uint8)

    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho_arquivo), img_teste)
    return img_teste


def carregar_ou_gerar_imagem(caminho_arquivo: Path) -> np.ndarray | None:
    """Carrega a imagem em tons de cinza se existir; caso contrário, gera e salva."""
    if caminho_arquivo.exists():
        print(f"Carregando imagem existente: {caminho_arquivo}")
        img = cv2.imread(str(caminho_arquivo), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
        print(f"Aviso: falha ao ler '{caminho_arquivo}'. Gerando nova imagem de teste.")

    return gerar_imagem_com_vale(caminho_arquivo)


# ----------------------------------------------------
# ALGORITMO COMPLETO: Método do Vale para Limiarização
# ----------------------------------------------------

def _calcular_histograma(imagem_gray: np.ndarray) -> np.ndarray:
    """Calcula o histograma manualmente."""
    hist = np.zeros(256, dtype=int)
    for pixel in imagem_gray.flatten():
        hist[pixel] += 1
    return hist


def encontrar_limiar_metodo_vale(hist: np.ndarray) -> int:
    """
    Encontra o limiar pelo método do vale.
    O algoritmo busca o ponto mais baixo (o vale) entre os dois picos mais altos.
    """
    hist_suave = np.convolve(hist, np.ones(5) / 5, mode="same")

    # 1. Encontrar picos candidatos
    picos_candidatos = []
    for i in range(1, 255):
        if (
            hist_suave[i] > hist_suave[i - 1]
            and hist_suave[i] > hist_suave[i + 1]
            and hist_suave[i] > 100
        ):
            picos_candidatos.append((hist_suave[i], i))

    if len(picos_candidatos) < 2:
        print("Aviso: Menos de dois picos detectados. Retornando 127 como padrão.")
        return 127

    pico1_idx = picos_candidatos[0][1]
    pico2_idx = picos_candidatos[-1][1]

    if pico1_idx > pico2_idx:
        pico1_idx, pico2_idx = pico2_idx, pico1_idx

    # 2. Encontrar o vale (mínimo) entre os dois picos
    vale_min_val = np.inf
    limiar_vale = -1

    for i in range(pico1_idx, pico2_idx):
        if hist_suave[i] < vale_min_val:
            vale_min_val = hist_suave[i]
            limiar_vale = i

    return int(limiar_vale)


def aplicar_limiarizacao_manual(imagem_gray: np.ndarray, limiar: int) -> np.ndarray:
    """
    Pixels > Limiar = 255 (Objeto)
    Pixels <= Limiar = 0 (Fundo)
    """
    imagem_segmentada = np.zeros_like(imagem_gray, dtype=np.uint8)

    for y in range(imagem_gray.shape[0]):
        for x in range(imagem_gray.shape[1]):
            if imagem_gray[y, x] > limiar:
                imagem_segmentada[y, x] = 255
            else:
                imagem_segmentada[y, x] = 0

    return imagem_segmentada


# ----------------------------------------------------
# Ponto de Entrada Padronizado
# ----------------------------------------------------

def executar(
    caminho_imagem: str | Path | None = None,
    pasta_saida: str | Path | None = None,
    mostrar_grafico: bool = True,
) -> dict:
    """Executa a segmentação por limiarização usando o Método do Vale."""
    pasta_base = Path(__file__).resolve().parent
    dir_saida = Path(pasta_saida).expanduser().resolve() if pasta_saida else pasta_base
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
        if img_gray is None:
            raise RuntimeError("Falha ao obter a imagem de entrada.")

    hist = _calcular_histograma(img_gray)

    start_time_limiar = time.time()
    limiar_encontrado = encontrar_limiar_metodo_vale(hist)
    tempo_limiar = time.time() - start_time_limiar

    start_time_segmentacao = time.time()
    img_segmentada = aplicar_limiarizacao_manual(img_gray, limiar_encontrado)
    tempo_segmentacao = time.time() - start_time_segmentacao

    arq_saida = dir_saida / NOME_IMAGEM_SAIDA
    cv2.imwrite(str(arq_saida), img_segmentada)

    tempo_total = tempo_limiar + tempo_segmentacao
    print(f"\nLimiar Encontrado (Método do Vale): {limiar_encontrado}")
    print(f"Tempo para encontrar o Limiar: {tempo_limiar:.4f}s")
    print(f"Tempo para aplicar a Segmentação: {tempo_segmentacao:.4f}s")
    print(f"Imagem segmentada salva em '{arq_saida}'")

    if mostrar_grafico:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(img_gray, cmap="gray")
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].plot(hist, color="black")
        axes[1].axvline(
            x=limiar_encontrado,
            color="red",
            linestyle="--",
            label=f"Limiar = {limiar_encontrado}",
        )
        axes[1].set_title("Histograma e Limiar do Vale")
        axes[1].set_xlabel("Nível de Cinza")
        axes[1].set_ylabel("Frequência de Pixels")
        axes[1].legend()

        axes[2].imshow(img_segmentada, cmap="gray")
        axes[2].set_title(
            f"Segmentação Binária (Limiar: {limiar_encontrado})\nTempo Total: {tempo_total:.4f}s"
        )
        axes[2].axis("off")

        plt.suptitle(
            "Implementação Completa: Segmentação por Limiarização (Método do Vale)",
            fontsize=16,
        )
        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "limiar": limiar_encontrado,
        "tempo_limiar": tempo_limiar,
        "tempo_segmentacao": tempo_segmentacao,
        "tempo_total": tempo_total,
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [str(arq_saida)],
    }


if __name__ == "__main__":
    executar()