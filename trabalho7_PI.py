import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
NOME_IMAGEM_ENTRADA = "image1.png"
# Opção para lidar com valores negativos:
# 1 = Atribuir 0
# 2 = Reescalar para [0, 255]
OPCAO_VALORES_NEGATIVOS = 2

MASCARAS_LAPLACIANAS: dict[str, np.ndarray] = {
    "Máscara 1": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32),
    "Máscara 2": np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32),
    "Máscara 3": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
    "Máscara 4": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32),
}


# -------------------------
# Filtros de Detecção de Borda
# -------------------------

def filtro_laplaciano(
    imagem_gray: np.ndarray, mascara: np.ndarray, opcao_negativos: int
) -> np.ndarray:
    """Aplica o Filtro Laplaciano para detecção de bordas."""
    altura, largura = imagem_gray.shape
    borda = mascara.shape[0] // 2

    imagem_padded = np.zeros(
        (altura + 2 * borda, largura + 2 * borda), dtype=np.float32
    )
    imagem_padded[borda : borda + altura, borda : borda + largura] = (
        imagem_gray.astype(np.float32)
    )

    imagem_filtrada = np.zeros_like(imagem_gray, dtype=np.float32)

    for y in range(altura):
        for x in range(largura):
            roi = imagem_padded[y : y + mascara.shape[0], x : x + mascara.shape[1]]
            imagem_filtrada[y, x] = np.sum(roi * mascara)

    if opcao_negativos == 1:
        imagem_filtrada[imagem_filtrada < 0] = 0
    elif opcao_negativos == 2:
        imagem_filtrada = cv2.normalize(
            imagem_filtrada, None, 0, 255, cv2.NORM_MINMAX
        )
    else:
        raise ValueError(f"Opção de valores negativos inválida: {opcao_negativos}")

    return imagem_filtrada.astype(np.uint8)


def filtro_sobel(imagem_gray: np.ndarray, opcao_negativos: int) -> np.ndarray:
    """Aplica o Filtro Gradiente (Sobel) para detecção de bordas."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    altura, largura = imagem_gray.shape
    borda = 1

    imagem_padded = np.zeros(
        (altura + 2 * borda, largura + 2 * borda), dtype=np.float32
    )
    imagem_padded[borda : borda + altura, borda : borda + largura] = (
        imagem_gray.astype(np.float32)
    )

    gradiente_x = np.zeros_like(imagem_gray, dtype=np.float32)
    gradiente_y = np.zeros_like(imagem_gray, dtype=np.float32)

    for y in range(altura):
        for x in range(largura):
            roi = imagem_padded[y : y + 3, x : x + 3]
            gradiente_x[y, x] = np.sum(roi * sobel_x)
            gradiente_y[y, x] = np.sum(roi * sobel_y)

    gradiente_magnitude = np.sqrt(
        np.square(gradiente_x) + np.square(gradiente_y)
    )

    if opcao_negativos == 1:
        gradiente_magnitude[gradiente_magnitude < 0] = 0
    elif opcao_negativos == 2:
        gradiente_magnitude = cv2.normalize(
            gradiente_magnitude, None, 0, 255, cv2.NORM_MINMAX
        )
    else:
        raise ValueError(f"Opção de valores negativos inválida: {opcao_negativos}")

    return gradiente_magnitude.astype(np.uint8)


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagem_teste(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem geométrica simples para teste quando não há entrada."""
    print(f"Arquivo '{caminho_arquivo.name}' não encontrado. Gerando imagem de teste...")
    img_teste = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(img_teste, (200, 200), 100, 255, -1)
    cv2.rectangle(img_teste, (50, 50), (150, 150), 100, -1)
    cv2.putText(
        img_teste, "Teste", (250, 350), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2
    )
    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho_arquivo), img_teste)
    img = cv2.imread(str(caminho_arquivo), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Falha ao ler a imagem de teste gerada: {caminho_arquivo}")
    return img


def carregar_ou_gerar_imagem(caminho_arquivo: Path) -> np.ndarray:
    """Carrega a imagem em tons de cinza ou gera uma imagem geométrica de teste."""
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
    opcao_negativos: int = OPCAO_VALORES_NEGATIVOS,
) -> dict:
    """Executa detecção de bordas com Sobel e quatro máscaras Laplacianas."""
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

    start_time_sobel = time.time()
    img_sobel = filtro_sobel(img_gray, opcao_negativos)
    tempo_sobel = time.time() - start_time_sobel

    resultados_laplacianos: dict[str, tuple[np.ndarray, float]] = {}
    for nome, mascara in MASCARAS_LAPLACIANAS.items():
        start_time_lap = time.time()
        img_lap = filtro_laplaciano(img_gray, mascara, opcao_negativos)
        tempo_lap = time.time() - start_time_lap
        resultados_laplacianos[nome] = (img_lap, tempo_lap)

    if mostrar_grafico:
        fig, axes = plt.subplots(3, 2, figsize=(10, 15))
        axes = axes.flatten()

        axes[0].imshow(img_gray, cmap="gray")
        axes[0].set_title("Imagem Original")
        axes[0].axis("off")

        axes[1].imshow(img_sobel, cmap="gray")
        axes[1].set_title(f"Filtro de Sobel\nTempo: {tempo_sobel:.4f}s")
        axes[1].axis("off")

        for idx, (nome, (img_lap, tempo_lap)) in enumerate(
            resultados_laplacianos.items(), start=2
        ):
            axes[idx].imshow(img_lap, cmap="gray")
            axes[idx].set_title(f"{nome}\nTempo: {tempo_lap:.4f}s")
            axes[idx].axis("off")

        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "opcao_negativos": opcao_negativos,
        "tempo_sobel": tempo_sobel,
        "tempos_laplacianos": {
            nome: tempo for nome, (_, tempo) in resultados_laplacianos.items()
        },
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()