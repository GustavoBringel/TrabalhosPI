import importlib.util
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

NOME_PASTA_RESULTADOS = "resultados"


def descobrir_trabalhos(pasta_scripts: Path) -> list[tuple[int, Path]]:
    """Localiza arquivos no padrão trabalho<N>_PI.py ordenados numericamente."""
    padrao = re.compile(r"^trabalho(\d+)_PI\.py$", re.IGNORECASE)
    encontrados: list[tuple[int, Path]] = []

    for arquivo in pasta_scripts.iterdir():
        if arquivo.is_file():
            match = padrao.match(arquivo.name)
            if match:
                numero = int(match.group(1))
                encontrados.append((numero, arquivo))

    encontrados.sort(key=lambda item: item[0])
    return encontrados


def carregar_modulo(caminho_script: Path):
    """Importa dinamicamente um script Python pelo caminho."""
    nome_modulo = f"_modulo_{caminho_script.stem}_{abs(hash(caminho_script))}"
    spec = importlib.util.spec_from_file_location(nome_modulo, str(caminho_script))
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar o módulo: {caminho_script}")

    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nome_modulo] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def executar_trabalho(
    caminho_script: Path,
    pasta_resultados: Path,
    caminho_imagem: Path | None = None,
    mostrar_grafico: bool = True,
) -> bool:
    """
    Executa a função padronizada executar() do módulo, salvando saídas em pasta_resultados.
    Caso o script ainda não tenha executar(), usa subprocess como fallback.
    """
    pasta_resultados.mkdir(parents=True, exist_ok=True)
    print(f"\n--- Executando {caminho_script.name} ---")

    try:
        modulo = carregar_modulo(caminho_script)
        func_executar = getattr(modulo, "executar", None)

        if callable(func_executar):
            resultado = func_executar(
                caminho_imagem=caminho_imagem,
                pasta_saida=pasta_resultados,
                mostrar_grafico=mostrar_grafico,
            )
            if isinstance(resultado, dict):
                gerados = resultado.get("arquivos_gerados") or []
                if gerados:
                    print("Arquivos registrados:")
                    for arq in gerados:
                        print(f" - {arq}")
            print(f"--- Finalizado {caminho_script.name} com sucesso ---")
            return True

        print("Aviso: função executar() não encontrada. Rodando via subprocesso...")
        proc = subprocess.run(
            [sys.executable, str(caminho_script)],
            cwd=str(pasta_resultados),
        )
        ok = proc.returncode == 0
        print(f"--- Finalizado {caminho_script.name} (código {proc.returncode}) ---")
        return ok

    except Exception as erro:
        print(f"[ERRO] Falha ao executar {caminho_script.name}: {erro}")
        traceback.print_exc()
        return False


def limpar_resultados(pasta_resultados: Path, pasta_scripts: Path) -> None:
    """Remove todos os arquivos e subpastas dentro do diretório de resultados."""
    alvo = pasta_resultados.resolve()
    raiz = pasta_scripts.resolve()

    # Proteção para nunca apagar a raiz do projeto ou um diretório pai
    if alvo == raiz or alvo in raiz.parents:
        print(
            "[BLOQUEADO] Por segurança, não é permitido limpar a pasta raiz dos scripts "
            "ou um diretório pai dela."
        )
        return

    if not alvo.exists():
        print("A pasta de resultados ainda não existe; nada para limpar.")
        return

    itens = list(alvo.iterdir())
    if not itens:
        print("A pasta de resultados já está vazia.")
        return

    confirmacao = input(
        f"Tem certeza que deseja apagar {len(itens)} item(ns) em '{alvo}'? [s/N]: "
    ).strip().lower()

    if confirmacao != "s":
        print("Limpeza cancelada.")
        return

    removidos = 0
    for item in itens:
        try:
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item)
            else:
                item.unlink()
            removidos += 1
        except Exception as erro:
            print(f"Não foi possível remover '{item.name}': {erro}")

    print(f"Limpeza concluída: {removidos} item(ns) removido(s) de '{alvo}'.")


def exibir_menu(
    trabalhos: list[tuple[int, Path]],
    pasta_resultados: Path,
    caminho_imagem: Path | None,
    mostrar_grafico: bool,
) -> None:
    print("\n====================================================")
    print("   TRABALHOS PI - INTERFACE UNIFICADA")
    print(f"   Diretório de resultados : {pasta_resultados}")
    print(
        f"   Imagem de entrada       : {caminho_imagem if caminho_imagem else 'Padrão / Sintética'}"
    )
    print(
        f"   Exibir gráficos         : {'Sim' if mostrar_grafico else 'Não (modo lote)'}"
    )
    print("====================================================")

    if not trabalhos:
        print("Nenhum arquivo 'trabalho<N>_PI.py' encontrado na raiz.")
    else:
        for numero, caminho in trabalhos:
            print(f"  [{numero}] {caminho.name}")

    print("\n  [T] Executar todos em sequência")
    print("  [I] Definir imagem de entrada (ou Enter para padrão)")
    print("  [G] Alternar exibição de gráficos (Sim/Não)")
    print("  [P] Alterar diretório de resultados")
    print("  [L] Limpar diretório de resultados")
    print("  [R] Recarregar lista de módulos")
    print("  [0] Sair")
    print("====================================================")


def main() -> None:
    pasta_scripts = Path(__file__).resolve().parent
    pasta_resultados = (pasta_scripts / NOME_PASTA_RESULTADOS).resolve()
    pasta_resultados.mkdir(parents=True, exist_ok=True)

    caminho_imagem: Path | None = None
    mostrar_grafico = True

    while True:
        trabalhos = descobrir_trabalhos(pasta_scripts)
        exibir_menu(trabalhos, pasta_resultados, caminho_imagem, mostrar_grafico)
        escolha = input("Escolha uma opção: ").strip()

        if escolha == "0":
            print("Encerrando.")
            break

        if escolha.lower() == "r":
            continue

        if escolha.lower() == "g":
            mostrar_grafico = not mostrar_grafico
            continue

        if escolha.lower() == "i":
            entrada = input(
                "Caminho da imagem de entrada (ou Enter para voltar ao padrão): "
            ).strip().strip('"')
            if not entrada:
                caminho_imagem = None
                print("Usando imagem padrão/sintética de cada módulo.")
            else:
                candidata = Path(entrada).expanduser().resolve()
                if candidata.is_file():
                    caminho_imagem = candidata
                else:
                    print("Arquivo não encontrado. Mantendo configuração atual.")
            continue

        if escolha.lower() == "p":
            nova_pasta = input(
                f"Novo diretório de resultados (ou Enter para '{NOME_PASTA_RESULTADOS}/'): "
            ).strip().strip('"')
            if not nova_pasta:
                pasta_resultados = (pasta_scripts / NOME_PASTA_RESULTADOS).resolve()
            else:
                pasta_resultados = Path(nova_pasta).expanduser().resolve()
            pasta_resultados.mkdir(parents=True, exist_ok=True)
            continue

        if escolha.lower() == "l":
            limpar_resultados(pasta_resultados, pasta_scripts)
            continue

        if escolha.lower() == "t":
            if not trabalhos:
                print("Nenhum trabalho disponível para executar.")
                continue
            sucessos = 0
            for _, caminho in trabalhos:
                if executar_trabalho(
                    caminho,
                    pasta_resultados=pasta_resultados,
                    caminho_imagem=caminho_imagem,
                    mostrar_grafico=mostrar_grafico,
                ):
                    sucessos += 1
            print(f"\nResumo: {sucessos}/{len(trabalhos)} módulos executados com sucesso.")
            continue

        if escolha.isdigit():
            num_escolhido = int(escolha)
            mapa = {num: caminho for num, caminho in trabalhos}
            if num_escolhido in mapa:
                executar_trabalho(
                    mapa[num_escolhido],
                    pasta_resultados=pasta_resultados,
                    caminho_imagem=caminho_imagem,
                    mostrar_grafico=mostrar_grafico,
                )
            else:
                print(f"Trabalho {num_escolhido} não encontrado.")
            continue

        print("Opção inválida.")


if __name__ == "__main__":
    main()