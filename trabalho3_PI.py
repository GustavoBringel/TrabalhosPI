from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO: Nomes de arquivos de imagem
# =========================================================
NOME_IMAGEM_1 = "image1.png"
NOME_IMAGEM_2 = "image4.png"
ANGULO_ROTACAO = 45.0
TRANSLACAO_DX = 50
TRANSLACAO_DY = 30


# -------------------------
# Operações Aritméticas
# -------------------------

def adicao_imagens(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Soma os valores de pixel de duas imagens, com saturação."""
    img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.add(img1, img2_resized)


def subtracao_imagens(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Subtrai os valores de pixel, com saturação em zero."""
    img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.subtract(img1, img2_resized)


def multiplicacao_imagens(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Multiplica os valores de pixel de duas imagens, saturando em [0, 255]."""
    img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    multiplicacao = cv2.multiply(
        img1.astype(np.float32), img2_resized.astype(np.float32)
    )
    return np.clip(multiplicacao, 0, 255).astype(np.uint8)


def divisao_imagens(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Divide os valores de pixel da primeira imagem pela segunda."""
    img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    img2_segura = np.where(img2_resized == 0, 1, img2_resized)
    return cv2.divide(img1, img2_segura, scale=255)


# -------------------------
# Operações Geométricas
# -------------------------

def rotacao_imagem(img: np.ndarray, angulo: float, escala: float = 1.0) -> np.ndarray:
    """Rotaciona a imagem por um determinado ângulo."""
    h, w = img.shape[:2]
    centro = (w // 2, h // 2)
    matriz = cv2.getRotationMatrix2D(centro, angulo, escala)
    return cv2.warpAffine(img, matriz, (w, h))


def translacao_imagem(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translada (move) a imagem por (dx, dy) pixels."""
    matriz = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, matriz, (img.shape[1], img.shape[0]))


def espelhamento_horizontal(img: np.ndarray) -> np.ndarray:
    """Espelha a imagem no eixo vertical (reflexão horizontal)."""
    return cv2.flip(img, 1)


def espelhamento_vertical(img: np.ndarray) -> np.ndarray:
    """Espelha a imagem no eixo horizontal (reflexão vertical)."""
    return cv2.flip(img, 0)


# -------------------------
# Funções Auxiliares
# -------------------------

def gerar_imagens_teste(caminho1: Path, caminho2: Path) -> tuple[np.ndarray, np.ndarray]:
    """Gera duas imagens sintéticas de teste quando os arquivos não existem."""
    print(f"Arquivos '{caminho1.name}' e/ou '{caminho2.name}' não encontrados. Gerando imagens de teste...")

    img_teste1 = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img_teste1, (100, 100), 50, (255, 0, 0), -1)
    cv2.putText(img_teste1, "Img 1", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    img_teste2 = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(img_teste2, (75, 75), (150, 150), (0, 255, 0), -1)
    cv2.putText(img_teste2, "Img 2", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    caminho1.parent.mkdir(parents=True, exist_ok=True)
    caminho2.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho1), img_teste1)
    cv2.imwrite(str(caminho2), img_teste2)

    return img_teste1, img_teste2


def _carregar_imagem_bgr(caminho: Path) -> np.ndarray:
    if not caminho.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")
    img = cv2.imread(str(caminho))
    if img is None:
        raise ValueError(f"Não foi possível carregar a imagem: {caminho}")
    return img


def carregar_ou_gerar_imagens(
    caminho1: Path, caminho2: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Carrega duas imagens em BGR se existirem; caso contrário, gera imagens de teste."""
    if caminho1.exists() and caminho2.exists():
        img1 = cv2.imread(str(caminho1))
        img2 = cv2.imread(str(caminho2))
        if img1 is not None and img2 is not None:
            return img1, img2
        print("Aviso: falha ao ler uma das imagens. Gerando imagens de teste.")

    return gerar_imagens_teste(caminho1, caminho2)


# -------------------------
# Ponto de Entrada Padronizado
# -------------------------

def executar(
    caminho_imagem: str | Path | None = None,
    pasta_saida: str | Path | None = None,
    mostrar_grafico: bool = True,
    caminho_imagem_2: str | Path | None = None,
    angulo: float = ANGULO_ROTACAO,
    dx: int = TRANSLACAO_DX,
    dy: int = TRANSLACAO_DY,
) -> dict:
    """Executa operações aritméticas e geométricas entre duas imagens."""
    pasta_base = Path(__file__).resolve().parent
    dir_saida = (
        Path(pasta_saida).expanduser().resolve() if pasta_saida else pasta_base
    )
    dir_saida.mkdir(parents=True, exist_ok=True)

    if caminho_imagem or caminho_imagem_2:
        arq1 = (
            Path(caminho_imagem).expanduser().resolve()
            if caminho_imagem
            else (dir_saida / NOME_IMAGEM_1)
        )
        arq2 = (
            Path(caminho_imagem_2).expanduser().resolve()
            if caminho_imagem_2
            else (dir_saida / NOME_IMAGEM_2)
        )
        img_orig1 = _carregar_imagem_bgr(arq1)
        img_orig2 = _carregar_imagem_bgr(arq2)
    else:
        arq1 = dir_saida / NOME_IMAGEM_1
        arq2 = dir_saida / NOME_IMAGEM_2
        img_orig1, img_orig2 = carregar_ou_gerar_imagens(arq1, arq2)

    img1_rgb = cv2.cvtColor(img_orig1, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img_orig2, cv2.COLOR_BGR2RGB)

    img_adicao = adicao_imagens(img_orig1, img_orig2)
    img_subtracao = subtracao_imagens(img_orig1, img_orig2)
    img_multiplicacao = multiplicacao_imagens(img_orig1, img_orig2)
    img_divisao = divisao_imagens(img_orig1, img_orig2)

    img_rotacao = rotacao_imagem(img_orig1, angulo)
    img_translacao = translacao_imagem(img_orig1, dx, dy)
    img_esp_horiz = espelhamento_horizontal(img_orig1)
    img_esp_vert = espelhamento_vertical(img_orig1)

    if mostrar_grafico:
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle("Operações Aritméticas e Geométricas em Imagens", fontsize=18)

        axes[0, 0].imshow(img1_rgb)
        axes[0, 0].set_title("Original (Imagem 1)")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(img2_rgb)
        axes[0, 1].set_title("Original (Imagem 2)")
        axes[0, 1].axis("off")

        axes[0, 2].imshow(cv2.cvtColor(img_adicao, cv2.COLOR_BGR2RGB))
        axes[0, 2].set_title("Adição")
        axes[0, 2].axis("off")

        axes[0, 3].imshow(cv2.cvtColor(img_subtracao, cv2.COLOR_BGR2RGB))
        axes[0, 3].set_title("Subtração")
        axes[0, 3].axis("off")

        axes[1, 0].imshow(cv2.cvtColor(img_multiplicacao, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title("Multiplicação")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(cv2.cvtColor(img_divisao, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title("Divisão")
        axes[1, 1].axis("off")

        axes[1, 2].imshow(cv2.cvtColor(img_rotacao, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title(f"Rotação ({angulo:g}°)")
        axes[1, 2].axis("off")

        axes[1, 3].imshow(cv2.cvtColor(img_translacao, cv2.COLOR_BGR2RGB))
        axes[1, 3].set_title(f"Translação ({dx:+d}, {dy:+d})")
        axes[1, 3].axis("off")

        axes[2, 0].imshow(cv2.cvtColor(img_esp_horiz, cv2.COLOR_BGR2RGB))
        axes[2, 0].set_title("Espelhamento Horizontal")
        axes[2, 0].axis("off")

        axes[2, 1].imshow(cv2.cvtColor(img_esp_vert, cv2.COLOR_BGR2RGB))
        axes[2, 1].set_title("Espelhamento Vertical")
        axes[2, 1].axis("off")

        for i in range(2, 4):
            axes[2, i].axis("off")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "imagens_entrada": [str(arq1), str(arq2)],
        "angulo": angulo,
        "translacao": {"dx": dx, "dy": dy},
        "arquivos_gerados": [],
    }


if __name__ == "__main__":
    executar()