# Trabalhos de Processamento de Imagens (PI)

Repositório com implementações práticas de algoritmos clássicos de Processamento de Imagens em Python, padronizadas para execução individual ou via interface unificada de linha de comando (`main.py`).

## Tecnologias Utilizadas

* **Python 3**
* **OpenCV (`opencv-python`)** — leitura/escrita de imagens, operações morfológicas, transformações geométricas e rotulação de componentes
* **NumPy (`numpy`)** — manipulação de matrizes, convolução, histogramas e geração de imagens sintéticas
* **Matplotlib (`matplotlib`)** — visualização comparativa de imagens originais, intermediárias e resultados

## Estrutura do Projeto

* `main.py` — Interface única em terminal para listar, executar um ou todos os trabalhos, gerenciar a pasta de saída (`resultados/`), limpar resultados e informar uma imagem de entrada específica.
* `resultados/` — Diretório padrão onde o `main.py` concentra arquivos gerados e imagens sintéticas/saídas durante a execução.
* `trabalho1_PI.py` — Reamostragem e interpolação (Vizinho Mais Próximo e Bilinear).
* `trabalho2_PI.py` — Rotulação de componentes conectados em imagens binárias.
* `trabalho3_PI.py` — Operações aritméticas (adição, subtração, multiplicação e divisão) e geométricas (rotação, translação e espelhamentos).
* `trabalho4_PI.py` — Transformações de intensidade (negativa, logarítmica e potência/gama).
* `trabalho5_PI.py` — Equalização de histograma implementada manualmente via CDF.
* `trabalho6_PI.py` — Filtro espacial da média com *padding* de zeros.
* `trabalho7_PI.py` — Detecção de bordas com Sobel e máscaras Laplacianas.
* `trabalho8_PI.py` — Morfologia matemática: erosão, dilatação e preenchimento de regiões (*hole filling*).
* `trabalho9_PI.py` — Segmentação por limiarização automática usando o Método do Vale.

## Como Executar

### 1. Clonar e preparar o ambiente

```bash
git clone https://github.com/GustavoBringel/TrabalhosPI.git
cd TrabalhosPI
python -m venv .venv
```

No Windows (CMD):

```cmd
.venv\Scripts\activate
pip install opencv-python numpy matplotlib
```

No Linux/macOS:

```bash
source .venv/bin/activate
pip install opencv-python numpy matplotlib
```

### 2. Usar a interface única

```bash
python main.py
```

No menu interativo você pode:
* Escolher o número de um trabalho (`1` a `9`) para executá-lo.
* Executar todos os módulos em sequência (`T`).
* Definir uma imagem de entrada específica (`I`) ou voltar ao comportamento padrão do módulo (que carrega o arquivo configurado ou gera uma imagem sintética de teste, sem usar fotos de pessoas).
* Alternar a exibição das janelas do `matplotlib` (`G`) para rodadas rápidas em lote.
* Alterar o diretório de resultados (`P`), que por padrão usa `resultados/`.
* Limpar os arquivos gerados no diretório de resultados (`L`), com confirmação e bloqueio de segurança para não apagar a pasta raiz do projeto.
* Recarregar a lista de scripts (`R`).

### 3. Executar um módulo isoladamente

Cada script também pode ser rodado de forma independente:

```bash
python trabalho9_PI.py
```

## Módulos Implementados

| Módulo | Tema | Principais Funções / Operações |
| :--- | :--- | :--- |
| `trabalho1_PI.py` | Interpolação | `nearest_neighbor_resize`, `bilinear_resize` |
| `trabalho2_PI.py` | Componentes Conectados | `rotular_componentes_conectados` (conectividade 4 ou 8) |
| `trabalho3_PI.py` | Aritmética e Geometria | `adicao_imagens`, `subtracao_imagens`, `multiplicacao_imagens`, `divisao_imagens`, `rotacao_imagem`, `translacao_imagem`, `espelhamento_horizontal`, `espelhamento_vertical` |
| `trabalho4_PI.py` | Intensidade | `transformacao_negativa`, `transformacao_logaritmica`, `transformacao_potencia` |
| `trabalho5_PI.py` | Histograma | `equalizar_histograma_completo` |
| `trabalho6_PI.py` | Suavização | `filtro_da_media` |
| `trabalho7_PI.py` | Bordas | `filtro_sobel`, `filtro_laplaciano` |
| `trabalho8_PI.py` | Morfologia | `aplicar_erosao_completo`, `aplicar_dilatacao_completo`, `preenchimento_de_regioes_completo` |
| `trabalho9_PI.py` | Limiarização | `encontrar_limiar_metodo_vale`, `aplicar_limiarizacao_manual` |

## Imagens de Teste e Privacidade

Os módulos utilizam imagens geométricas/sintéticas geradas automaticamente quando o arquivo de entrada não está presente, evitando o uso de fotografias de pessoas no repositório. Se você adicionar imagens próprias para testes locais, evite subir fotos com terceiros sem autorização.