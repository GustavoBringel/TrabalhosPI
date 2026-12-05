import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO: APENAS MUDAR ESTE NOME DE ARQUIVO
# =========================================================
NOME_IMAGEM_ENTRADA = "image4.png"


# -------------------------
# Interpolação - Vizinho Mais Próximo
# -------------------------

def nearest_neighbor_resize(
    img: np.ndarray, new_width: int, new_height: int
) -> np.ndarray:
    """Redimensiona uma imagem 3D usando interpolação por vizinho mais próximo."""
    height, width = img.shape[:2]
    canais = img.shape[2] if img.ndim == 3 else 1
    if new_width <= 0 or new_height <= 0:
        return np.zeros((max(1, new_height), max(1, new_width), canais), dtype=img.dtype)

    resized = np.zeros((new_height, new_width, canais), dtype=img.dtype)
    x_ratio = width / new_width
    y_ratio = height / new_height

    for y in range(new_height):
        for x in range(new_width):
            orig_x = min(int(round(x * x_ratio)), width - 1)
            orig_y = min(int(round(y * y_ratio)), height - 1)
            resized[y, x] = img[orig_y, orig_x]

    return resized


# -------------------------
# Interpolação - Bilinear
# -------------------------

def bilinear_resize(
    img: np.ndarray, new_width: int, new_height: int
) -> np.ndarray:
    """Redimensiona uma imagem 3D usando interpolação bilinear."""
    height, width = img.shape[:2]
    canais = img.shape[2] if img.ndim == 3 else 1
    if new_width <= 0 or new_height <= 0:
        return np.zeros((max(1, new_height), max(1, new_width), canais), dtype=img.dtype)

    resized = np.zeros((new_height, new_width, canais), dtype=img.dtype)
    x_ratio = (width - 1) / (new_width - 1) if new_width > 1 else 0.0
    y_ratio = (height - 1) / (new_height - 1) if new_height > 1 else 0.0

    for y in range(new_height):
        for x in range(new_width):
            x_orig_float = x * x_ratio
            y_orig_float = y * y_ratio
            x_l = int(np.floor(x_orig_float))
            y_l = int(np.floor(y_orig_float))
            x_h = min(x_l + 1, width - 1)
            y_h = min(y_l + 1, height - 1)
            x_weight = x_orig_float - x_l
            y_weight = y_orig_float - y_l

            a = img[y_l, x_l].astype(np.float32)
            b = img[y_l, x_h].astype(np.float32)
            c = img[y_h, x_l].astype(np.float32)
            d = img[y_h, x_h].astype(np.float32)

            pixel = (
                a * (1.0 - x_weight) * (1.0 - y_weight)
                + b * x_weight * (1.0 - y_weight)
                + c * (1.0 - x_weight) * y_weight
                + d * x_weight * y_weight
            )
            resized[y, x] = np.clip(np.round(pixel), 0, 255).astype(img.dtype)

    return resized


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagem_teste(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem sintética com gradiente e formas geométricas para teste."""
    print(f"Arquivo '{caminho_arquivo.name}' não encontrado. Gerando imagem de teste...")
    largura_amostra, altura_amostra = 200, 200
    img_teste = np.zeros((altura_amostra, largura_amostra, 3), dtype=np.uint8)

    for y in range(altura_amostra):
        for x in range(largura_amostra):
            img_teste[y, x, 0] = int(
                (x + y) / (largura_amostra + altura_amostra) * 255
            )
            img_teste[y, x, 1] = int(x / largura_amostra * 255)
            img_teste[y, x, 2] = int(y / altura_amostra * 255)

    cv2.line(img_teste, (10, 10), (190, 190), (255, 255, 255), 2)
    cv2.circle(img_teste, (100, 100), 40, (255, 0, 255), 3)
    cv2.rectangle(img_teste, (20, 160), (60, 180), (0, 255, 255), -1)

    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho_arquivo), img_teste)
    img = cv2.imread(str(caminho_arquivo))
    if img is None:
        raise RuntimeError(f"Falha ao ler a imagem de teste gerada: {caminho_arquivo}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def carregar_ou_gerar_imagem(caminho_arquivo: Path) -> np.ndarray:
    """Carrega a imagem em RGB se existir; caso contrário, gera uma de teste."""
    if caminho_arquivo.exists():
        img = cv2.imread(str(caminho_arquivo))
        if img is not None:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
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
    """Executa comparação de reamostragem entre vizinho mais próximo e bilinear."""
    pasta_base = Path(__file__).resolve().parent
    dir_saida = (
        Path(pasta_saida).expanduser().resolve() if pasta_saida else pasta_base
    )
    dir_saida.mkdir(parents=True, exist_ok=True)

    if caminho_imagem:
        arq_entrada = Path(caminho_imagem).expanduser().resolve()
        if not arq_entrada.exists():
            raise FileNotFoundError(f"Imagem de entrada não encontrada: {arq_entrada}")
        img_bgr = cv2.imread(str(arq_entrada))
        if img_bgr is None:
            raise ValueError(f"Não foi possível carregar a imagem: {arq_entrada}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        arq_entrada = dir_saida / NOME_IMAGEM_ENTRADA
        img = carregar_ou_gerar_imagem(arq_entrada)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    original_height, original_width = img.shape[:2]
    divisores = [2, 4, 8, 16, 32]
    tamanhos_amostragem = [max(1, original_width // d) for d in divisores]

    resultados_nn: list[np.ndarray] = []
    tempos_nn: list[float] = []
    resultados_bl: list[np.ndarray] = []
    tempos_bl: list[float] = []

    for tamanho in tamanhos_amostragem:
        start_time_nn = time.time()
        img_reduzida_nn = nearest_neighbor_resize(img, tamanho, tamanho)
        img_ampliada_nn = nearest_neighbor_resize(
            img_reduzida_nn, original_width, original_height
        )
        tempos_nn.append(time.time() - start_time_nn)
        resultados_nn.append(img_ampliada_nn)

        start_time_bl = time.time()
        img_reduzida_bl = bilinear_resize(img, tamanho, tamanho)
        img_ampliada_bl = bilinear_resize(
            img_reduzida_bl, original_width, original_height
        )
        tempos_bl.append(time.time() - start_time_bl)
        resultados_bl.append(img_ampliada_bl)

    if mostrar_grafico:
        fig, axes = plt.subplots(3, 5, figsize=(20, 12))
        fig.suptitle("Comparação de Interpolação", fontsize=18)

        for i in range(5):
            if i == 2:
                axes[0, i].imshow(img)
                axes[0, i].set_title(
                    f"Original ({original_width}x{original_height})", fontsize=14
                )
            axes[0, i].axis("off")

        for i in range(5):
            axes[1, i].imshow(resultados_nn[i])
            axes[1, i].set_title(
                f"Vizinho\n{tamanhos_amostragem[i]}px\nTempo: {tempos_nn[i]:.4f}s",
                fontsize=10,
            )
            axes[1, i].axis("off")

        for i in range(5):
            axes[2, i].imshow(resultados_bl[i])
            axes[2, i].set_title(
                f"Bilinear\n{tamanhos_amostragem[i]}px\nTempo: {tempos_bl[i]:.4f}s",
                fontsize=10,
            )
            axes[2, i].axis("off")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "tamanhos_amostragem": tamanhos_amostragem,
        "tempos_nn": tempos_nn,
        "tempos_bilinear": tempos_bl,
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()