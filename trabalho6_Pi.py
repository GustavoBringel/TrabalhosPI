import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
NOME_IMAGEM_ENTRADA = "image1.png"
TAMANHO_KERNEL = 9  # Tamanho da máscara do filtro (deve ser ímpar: 3, 5, 9, 15, 35)


# -------------------------
# Implementação do Filtro da Média
# -------------------------

def filtro_da_media(imagem_gray: np.ndarray, tamanho_kernel: int) -> np.ndarray:
    """
    Aplica o filtro da média em uma imagem em escala de cinza.
    A função trata as bordas com padding de zeros.
    """
    if tamanho_kernel % 2 == 0 or tamanho_kernel <= 0:
        raise ValueError("O tamanho do kernel deve ser um número inteiro ímpar positivo.")

    altura, largura = imagem_gray.shape
    borda = tamanho_kernel // 2

    imagem_padded = np.zeros(
        (altura + 2 * borda, largura + 2 * borda), dtype=np.float32
    )
    imagem_padded[borda : borda + altura, borda : borda + largura] = (
        imagem_gray.astype(np.float32)
    )

    imagem_suavizada = np.zeros_like(imagem_gray, dtype=np.float32)
    area_kernel = float(tamanho_kernel * tamanho_kernel)

    for y in range(altura):
        for x in range(largura):
            roi = imagem_padded[y : y + tamanho_kernel, x : x + tamanho_kernel]
            imagem_suavizada[y, x] = np.sum(roi) / area_kernel

    return imagem_suavizada.astype(np.uint8)


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagem_teste(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem sintética com quadrados, letra e ruído para teste."""
    print(f"Arquivo '{caminho_arquivo.name}' não encontrado. Gerando imagem de teste...")
    largura, altura = 500, 500
    img_teste = np.zeros((altura, largura), dtype=np.uint8)

    quadrados = [3, 5, 9, 15, 25, 35]
    pos_x = 20
    for tamanho in quadrados:
        cv2.rectangle(
            img_teste, (pos_x, 20), (pos_x + tamanho, 20 + tamanho), 255, -1
        )
        pos_x += tamanho + 25

    rng = np.random.default_rng()
    ruido = np.clip(np.round(rng.normal(0, 20, (50, 120))), 0, 255).astype(np.uint8)
    img_teste[400:450, 50:170] = ruido

    cv2.putText(img_teste, "a", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 5)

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
    tamanho_kernel: int = TAMANHO_KERNEL,
) -> dict:
    """Executa o filtro da média na imagem informada ou na imagem padrão."""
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
    img_suavizada = filtro_da_media(img_gray, tamanho_kernel)
    tempo_processamento = time.time() - start_time

    print(f"Tempo de processamento: {tempo_processamento:.4f} segundos")

    if mostrar_grafico:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        fig.suptitle(
            f"Filtro da Média (Kernel {tamanho_kernel}x{tamanho_kernel})\n"
            f"Tempo: {tempo_processamento:.4f}s",
            fontsize=16,
        )

        axes[0].imshow(img_gray, cmap="gray")
        axes[0].set_title("Imagem Original")
        axes[0].axis("off")

        axes[1].imshow(img_suavizada, cmap="gray")
        axes[1].set_title("Imagem Suavizada")
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "tamanho_kernel": tamanho_kernel,
        "tempo_processamento": tempo_processamento,
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()