import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO: NOME DO ARQUIVO DE IMAGEM
# =========================================================
NOME_IMAGEM_ENTRADA = "image4.png"
GAMMA_PADRAO = 1.5


# -------------------------
# Funções de Transformação de Intensidade
# -------------------------

def transformacao_negativa(img: np.ndarray) -> np.ndarray:
    """Calcula o negativo da imagem: P_neg = 255 - P."""
    return (255 - img).astype(np.uint8)


def transformacao_logaritmica(img: np.ndarray, c: float = 1.0) -> np.ndarray:
    """
    Aplica a transformação logarítmica para expandir valores escuros.
    f(P) = c * log(1 + P)
    """
    img_float = img.astype(np.float32) + 1.0
    log_transformed = c * np.log(img_float)
    max_val = float(np.max(log_transformed))
    if max_val <= 0.0:
        return np.zeros_like(img, dtype=np.uint8)
    normalized = (log_transformed / max_val) * 255.0
    return np.clip(np.round(normalized), 0, 255).astype(np.uint8)


def transformacao_potencia(img: np.ndarray, gamma: float = GAMMA_PADRAO) -> np.ndarray:
    """
    Aplica a transformação de potência (correção gama).
    f(P) = P^gamma
    """
    normalized_img = img.astype(np.float32) / 255.0
    gamma_corrected = np.power(normalized_img, gamma)
    return np.clip(np.round(gamma_corrected * 255.0), 0, 255).astype(np.uint8)


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagem_teste(caminho_arquivo: Path) -> np.ndarray:
    """Gera um gradiente de tons de cinza em RGB quando a imagem não existe."""
    print(f"Arquivo '{caminho_arquivo.name}' não encontrado. Gerando imagem de teste...")
    largura, altura = 256, 256
    img_teste = np.zeros((altura, largura, 3), dtype=np.uint8)

    for y in range(altura):
        img_teste[y, :, :] = y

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
    gamma: float = GAMMA_PADRAO,
) -> dict:
    """Executa transformações negativa, logarítmica e de potência."""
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

    start_time_neg = time.time()
    img_neg = transformacao_negativa(img)
    tempo_neg = time.time() - start_time_neg

    start_time_log = time.time()
    img_log = transformacao_logaritmica(img)
    tempo_log = time.time() - start_time_log

    start_time_pot = time.time()
    img_pot = transformacao_potencia(img, gamma=gamma)
    tempo_pot = time.time() - start_time_pot

    if mostrar_grafico:
        fig, axes = plt.subplots(1, 4, figsize=(15, 5))
        axes = axes.flatten()

        axes[0].imshow(img)
        axes[0].set_title("Imagem Original")
        axes[0].axis("off")

        axes[1].imshow(img_neg)
        axes[1].set_title(f"Negativa\nTempo: {tempo_neg:.4f}s")
        axes[1].axis("off")

        axes[2].imshow(img_log)
        axes[2].set_title(f"Logarítmica\nTempo: {tempo_log:.4f}s")
        axes[2].axis("off")

        axes[3].imshow(img_pot)
        axes[3].set_title(f"Potência (γ={gamma})\nTempo: {tempo_pot:.4f}s")
        axes[3].axis("off")

        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "gamma": gamma,
        "tempos": {
            "negativa": tempo_neg,
            "logaritmica": tempo_log,
            "potencia": tempo_pot,
        },
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()