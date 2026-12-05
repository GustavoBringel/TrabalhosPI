import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
NOME_IMAGEM_BINARIA = "img2.png"
TAMANHO_KERNEL = 5
TAMANHO_IMG = 300


# --- Funções Auxiliares de Carregamento e Geração ---

def gerar_imagem_binaria_aleatoria(caminho_arquivo: Path) -> np.ndarray:
    """Gera uma imagem de teste binária com formas aleatórias, buraco e ruído."""
    print("Gerando imagem de teste binária aleatória...")
    rng = np.random.default_rng()

    img_teste = np.zeros((TAMANHO_IMG, TAMANHO_IMG), dtype=np.uint8)
    centros_formas: list[tuple[int, int, int]] = []

    # 1. Desenha formas aleatórias (Objetos Principais)
    num_formas = int(rng.integers(3, 7))
    for _ in range(num_formas):
        tipo_forma = rng.choice(["circle", "rectangle"])
        x = int(rng.integers(60, TAMANHO_IMG - 60))
        y = int(rng.integers(60, TAMANHO_IMG - 60))

        if tipo_forma == "circle":
            raio = int(rng.integers(20, 45))
            cv2.circle(img_teste, (x, y), raio, 255, -1)
            centros_formas.append((x, y, raio))
        else:
            w = int(rng.integers(40, 85))
            h = int(rng.integers(40, 85))
            cv2.rectangle(img_teste, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), 255, -1)
            centros_formas.append((x, y, min(w, h) // 2))

    # 2. Cria um buraco interno dentro de uma forma existente para o teste de Preenchimento
    if centros_formas:
        bx, by, limite = centros_formas[0]
        raio_buraco = max(5, min(15, limite // 2))
        cv2.circle(img_teste, (bx, by), raio_buraco, 0, -1)

    # 3. Adiciona Ruído (Salt and Pepper) de forma vetorizada
    ruido_prob = 0.05
    mascara_aleatoria = rng.random((TAMANHO_IMG, TAMANHO_IMG))
    img_teste[mascara_aleatoria < ruido_prob / 2] = 0
    img_teste[
        (mascara_aleatoria >= ruido_prob / 2) & (mascara_aleatoria < ruido_prob)
    ] = 255

    _, img_binaria = cv2.threshold(img_teste, 127, 255, cv2.THRESH_BINARY)
    caminho_arquivo.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(caminho_arquivo), img_binaria)

    return img_binaria


def carregar_ou_gerar_imagem_binaria(caminho_arquivo: Path) -> np.ndarray:
    """Carrega a imagem binária se existir; caso contrário, gera e salva uma nova."""
    if caminho_arquivo.exists():
        print(f"Carregando imagem existente: {caminho_arquivo}")
        img = cv2.imread(str(caminho_arquivo), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            _, img_binaria = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
            return img_binaria
        print(f"Aviso: falha ao ler '{caminho_arquivo}'. Gerando nova imagem de teste.")

    return gerar_imagem_binaria_aleatoria(caminho_arquivo)


# ----------------------------------------------------
# ALGORITMO COMPLETO: Erosão e Dilatação (IMPLEMENTAÇÃO MANUAL)
# ----------------------------------------------------

def _aplicar_operacao_morfologica(
    img_binaria: np.ndarray, kernel_size: int, operacao: str
) -> np.ndarray:
    """Implementação manual da Erosão (min) ou Dilatação (max)."""
    altura, largura = img_binaria.shape
    borda = kernel_size // 2

    imagem_padded = np.pad(img_binaria, borda, mode="constant", constant_values=0)
    imagem_result = np.zeros_like(img_binaria, dtype=np.uint8)

    for y in range(altura):
        for x in range(largura):
            roi = imagem_padded[y : y + kernel_size, x : x + kernel_size]

            if operacao == "Erosao":
                valor_saida = np.min(roi)
            elif operacao == "Dilatacao":
                valor_saida = np.max(roi)
            else:
                raise ValueError(f"Operação morfológica inválida: {operacao}")

            imagem_result[y, x] = valor_saida

    return imagem_result


def aplicar_erosao_completo(img_binaria: np.ndarray, kernel_size: int) -> np.ndarray:
    return _aplicar_operacao_morfologica(img_binaria, kernel_size, "Erosao")


def aplicar_dilatacao_completo(img_binaria: np.ndarray, kernel_size: int) -> np.ndarray:
    return _aplicar_operacao_morfologica(img_binaria, kernel_size, "Dilatacao")


# ----------------------------------------------------
# ALGORITMO COMPLETO: Preenchimento de Regiões (Hole Filling)
# ----------------------------------------------------

def preenchimento_de_regioes_completo(img_binaria: np.ndarray) -> np.ndarray:
    """
    Implementa o Preenchimento de Regiões (Hole Filling)
    usando inversão e preenchimento por inundação (Flood Fill).
    """
    altura, largura = img_binaria.shape

    # 1. Imagem invertida (buracos internos = 255)
    img_inv = cv2.bitwise_not(img_binaria)

    # 2. Máscara para o Flood Fill (H+2, W+2)
    mask = np.zeros((altura + 2, largura + 2), np.uint8)

    # 3. Aplica o Flood Fill partindo da borda (0, 0) na imagem invertida
    cv2.floodFill(img_inv, mask, (0, 0), 0)

    # 4. Inverte o resultado do Flood Fill para isolar buracos fechados
    img_buracos = cv2.bitwise_not(img_inv)

    # 5. Combina (OR) a imagem original com os buracos preenchidos
    img_preenchida = cv2.bitwise_or(img_binaria, img_buracos)

    return img_preenchida


# ----------------------------------------------------
# Ponto de Entrada Padronizado
# ----------------------------------------------------

def executar(
    caminho_imagem: str | Path | None = None,
    pasta_saida: str | Path | None = None,
    mostrar_grafico: bool = True,
    tamanho_kernel: int = TAMANHO_KERNEL,
) -> dict:
    """Executa erosão, dilatação e preenchimento de regiões em uma imagem binária."""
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
        _, img_original = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
    else:
        arq_entrada = dir_saida / NOME_IMAGEM_BINARIA
        img_original = carregar_ou_gerar_imagem_binaria(arq_entrada)

    resultados: dict[str, np.ndarray] = {}

    # 1. Erosão
    start_time = time.time()
    img_erosao = aplicar_erosao_completo(img_original, tamanho_kernel)
    tempo_erosao = time.time() - start_time
    resultados[f"1. Erosão (T: {tempo_erosao:.4f}s)"] = img_erosao

    # 2. Dilatação
    start_time = time.time()
    img_dilatacao = aplicar_dilatacao_completo(img_original, tamanho_kernel)
    tempo_dilatacao = time.time() - start_time
    resultados[f"1. Dilatação (T: {tempo_dilatacao:.4f}s)"] = img_dilatacao

    # 3. Preenchimento de Regiões
    start_time = time.time()
    img_preenchida = preenchimento_de_regioes_completo(img_original)
    tempo_preenchimento = time.time() - start_time
    resultados[f"4. Preenchimento (T: {tempo_preenchimento:.4f}s)"] = img_preenchida

    # Salvamento das imagens
    arq_erosao = dir_saida / "resultado_erosao.png"
    arq_dilatacao = dir_saida / "resultado_dilatacao.png"
    arq_preenchida = dir_saida / "resultado_preenchimento.png"

    cv2.imwrite(str(arq_erosao), img_erosao)
    cv2.imwrite(str(arq_dilatacao), img_dilatacao)
    cv2.imwrite(str(arq_preenchida), img_preenchida)

    print("\nNovas imagens salvas:")
    print(f" - {arq_erosao}")
    print(f" - {arq_dilatacao}")
    print(f" - {arq_preenchida}")

    if mostrar_grafico:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes = axes.flatten()

        axes[0].imshow(img_original, cmap="gray")
        axes[0].set_title("Original")
        axes[0].axis("off")

        for i, (titulo, img_result) in enumerate(resultados.items()):
            ax = axes[i + 1]
            ax.imshow(img_result, cmap="gray")
            ax.set_title(titulo)
            ax.axis("off")

        plt.suptitle(
            "Implementação Completa: Erosão, Dilatação e Preenchimento de Regiões",
            fontsize=16,
        )
        plt.tight_layout()
        plt.show()
    else:
        plt.close("all")

    return {
        "modulo": Path(__file__).stem,
        "tamanho_kernel": tamanho_kernel,
        "tempo_erosao": tempo_erosao,
        "tempo_dilatacao": tempo_dilatacao,
        "tempo_preenchimento": tempo_preenchimento,
        "imagem_entrada": str(arq_entrada),
        "arquivos_gerados": [str(arq_erosao), str(arq_dilatacao), str(arq_preenchida)],
    }


if __name__ == "__main__":
    executar()