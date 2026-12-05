import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO: APENAS MUDAR ESTE NOME DE ARQUIVO
# =========================================================
NOME_IMAGEM_ENTRADA = "image4.png"
CONECTIVIDADE_PADRAO = 8


# -------------------------
# Implementação do Algoritmo de Rotulação
# -------------------------

def rotular_componentes_conectados(
    imagem_binaria: np.ndarray, conectividade: int = CONECTIVIDADE_PADRAO
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Identifica e rotula componentes conectados em uma imagem binária.

    Args:
        imagem_binaria: Uma imagem binária (0s e 255s).
        conectividade: Tipo de conectividade a ser usado (4 ou 8).

    Returns:
        Tupla (num_labels, labels, stats, centroids).
    """
    if conectividade not in (4, 8):
        raise ValueError("A conectividade deve ser 4 ou 8.")

    if imagem_binaria.dtype != np.uint8:
        imagem_binaria = imagem_binaria.astype(np.uint8)

    return cv2.connectedComponentsWithStats(
        imagem_binaria, connectivity=conectividade, ltype=cv2.CV_32S
    )


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagem_binaria_teste(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem binária com formas geométricas para testar conectividade."""
    print(f"Arquivo '{caminho_arquivo.name}' não encontrado. Gerando imagem de teste...")
    largura, altura = 400, 300
    img_teste = np.zeros((altura, largura), dtype=np.uint8)

    cv2.circle(img_teste, (100, 100), 50, 255, -1)
    cv2.rectangle(img_teste, (250, 50), (350, 150), 255, -1)
    cv2.line(img_teste, (50, 200), (150, 250), 255, 5)

    cv2.circle(img_teste, (200, 200), 20, 255, -1)
    cv2.circle(img_teste, (230, 200), 20, 255, -1)

    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho_arquivo), img_teste)
    return img_teste


def carregar_ou_gerar_imagem_binaria(caminho_arquivo: Path) -> np.ndarray:
    """Carrega a imagem se existir e binariza; caso contrário, gera uma de teste."""
    if caminho_arquivo.exists():
        img_colorida = cv2.imread(str(caminho_arquivo))
        if img_colorida is not None:
            img_gray = cv2.cvtColor(img_colorida, cv2.COLOR_BGR2GRAY)
            _, img_binaria = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
            return img_binaria
        print(f"Aviso: falha ao ler '{caminho_arquivo}'. Gerando imagem de teste.")

    return gerar_imagem_binaria_teste(caminho_arquivo)


# -------------------------
# Ponto de Entrada Padronizado
# -------------------------

def executar(
    caminho_imagem: str | Path | None = None,
    pasta_saida: str | Path | None = None,
    mostrar_grafico: bool = True,
    conectividade: int = CONECTIVIDADE_PADRAO,
) -> dict:
    """Executa a rotulação de componentes conectados na imagem informada ou padrão."""
    pasta_base = Path(__file__).resolve().parent
    dir_saida = (
        Path(pasta_saida).expanduser().resolve() if pasta_saida else pasta_base
    )
    dir_saida.mkdir(parents=True, exist_ok=True)

    if caminho_imagem:
        arq_entrada = Path(caminho_imagem).expanduser().resolve()
        if not arq_entrada.exists():
            raise FileNotFoundError(f"Imagem de entrada não encontrada: {arq_entrada}")
        img_colorida = cv2.imread(str(arq_entrada))
        if img_colorida is None:
            raise ValueError(f"Não foi possível carregar a imagem: {arq_entrada}")
        img_gray = cv2.cvtColor(img_colorida, cv2.COLOR_BGR2GRAY)
        _, img_binaria = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
    else:
        arq_entrada = dir_saida / NOME_IMAGEM_ENTRADA
        img_binaria = carregar_ou_gerar_imagem_binaria(arq_entrada)

    start_time = time.time()
    num_labels, labels, _, _ = rotular_componentes_conectados(
        img_binaria, conectividade=conectividade
    )
    tempo_processamento = time.time() - start_time

    total_objetos = max(0, num_labels - 1)
    print(f"Tempo de processamento: {tempo_processamento:.4f}s")
    print(f"Número total de rótulos (incluindo o background): {num_labels}")
    print(f"Número de objetos/componentes conectados: {total_objetos}")

    rng = np.random.default_rng()
    output_image = np.zeros(
        (img_binaria.shape[0], img_binaria.shape[1], 3), dtype=np.uint8
    )
    for label_id in range(1, num_labels):
        cor = rng.integers(0, 256, size=3, dtype=np.uint8)
        output_image[labels == label_id] = cor

    if mostrar_grafico:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        axes[0].imshow(img_binaria, cmap="gray")
        axes[0].set_title("Imagem Binária Original")
        axes[0].axis("off")

        axes[1].imshow(output_image)
        axes[1].set_title(
            f"Componentes Rotulados\nTempo: {tempo_processamento:.4f}s"
        )
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "conectividade": conectividade,
        "num_labels": int(num_labels),
        "num_componentes": int(total_objetos),
        "tempo_processamento": tempo_processamento,
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()