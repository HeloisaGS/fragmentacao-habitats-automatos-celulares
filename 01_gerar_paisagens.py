
"""
01_gerar_paisagens.py

Gera três configurações espaciais de paisagens florestais:
A - Floresta contínua
B - Floresta fragmentada
C - Fragmentação intensa

As três paisagens possuem exatamente a mesma área florestal.
Os fragmentos são separados para evitar conexões entre eles.

Estados:
    0 = Matriz não florestal
    1 = Vegetação florestal saudável
"""

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================

TAMANHO = 100
COBERTURA = 0.30

TOTAL_CELULAS = TAMANHO * TAMANHO
TOTAL_FLORESTA = round(TOTAL_CELULAS * COBERTURA)

MATRIZ = 0
FLORESTA = 1

EXPERIMENTOS = {
    "A": ("Floresta contínua", 1),
    "B": ("Floresta fragmentada", 6),
    "C": ("Fragmentação intensa", 40),
}


# ==========================================
# 2. GERAR UM FRAGMENTO CIRCULAR
# ==========================================

def criar_fragmento(tamanho, quantidade, rng, paisagem):
    """
    Cria um fragmento aproximadamente circular,
    com exatamente a quantidade solicitada de células.

    O fragmento não pode sobrepor nem encostar nos
    fragmentos já existentes, inclusive diagonalmente.
    """

    yy, xx = np.indices((tamanho, tamanho))

    raio = np.sqrt(quantidade / np.pi)
    margem = int(np.ceil(raio)) + 2

    for tentativa in range(10000):

        cy = rng.integers(margem, tamanho - margem)
        cx = rng.integers(margem, tamanho - margem)

        distancias = (yy - cy) ** 2 + (xx - cx) ** 2

        # Selecionar exatamente a quantidade de células
        # mais próximas do centro.
        indices = np.argpartition(
            distancias.ravel(),
            quantidade - 1
        )[:quantidade]

        mascara = np.zeros((tamanho, tamanho), dtype=bool)
        mascara.ravel()[indices] = True

        # Criar uma região de proteção ao redor do fragmento.
        # Isso impede contato lateral e diagonal com outros.
        expandida = np.zeros_like(mascara)

        mascara_preenchida = np.pad(
            mascara,
            pad_width=1,
            mode="constant",
            constant_values=False
        )

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):

                expandida |= mascara_preenchida[
                    1 + dy: 1 + dy + tamanho,
                    1 + dx: 1 + dx + tamanho
                ]

        # Aceitar somente se não houver floresta na região
        # ocupada pelo fragmento nem na sua vizinhança.
        if not np.any(expandida & (paisagem == FLORESTA)):
            return mascara

    raise RuntimeError(
        "Não foi possível posicionar todos os fragmentos "
        "sem contato entre eles. Tente reduzir o número "
        "de fragmentos ou aumentar o tamanho da paisagem."
    )


# ==========================================
# 3. GERAR UMA PAISAGEM
# ==========================================

def gerar_paisagem(
    tamanho=TAMANHO,
    cobertura=COBERTURA,
    n_fragmentos=1,
    rng=None
):
    """
    Gera uma paisagem com quantidade fixa de células
    florestais, distribuídas entre os fragmentos.
    """

    if tamanho < 1:
        raise ValueError("O tamanho deve ser positivo.")

    if n_fragmentos < 1:
        raise ValueError("O número de fragmentos deve ser positivo.")

    if not 0 < cobertura <= 1:
        raise ValueError("A cobertura deve estar entre 0 e 1.")

    total = round(tamanho * tamanho * cobertura)

    if n_fragmentos > total:
        raise ValueError(
            "O número de fragmentos não pode superar "
            "o número de células florestais."
        )

    rng = np.random.default_rng(rng)

    paisagem = np.zeros(
        (tamanho, tamanho),
        dtype=np.int8
    )

    # Distribuir a área total igualmente entre os fragmentos.
    area_base = total // n_fragmentos
    resto = total % n_fragmentos

    areas = [
        area_base + (1 if i < resto else 0)
        for i in range(n_fragmentos)
    ]

    # Posicionar cada fragmento sem encostar nos anteriores.
    for quantidade in areas:

        fragmento = criar_fragmento(
            tamanho,
            quantidade,
            rng,
            paisagem
        )

        paisagem[fragmento] = FLORESTA

    return paisagem


# ==========================================
# 4. GERAR EXPERIMENTOS A, B E C
# ==========================================

def gerar_experimento(nome, rng=None, **kwargs):
    """Gera a paisagem correspondente ao experimento escolhido."""

    if nome not in EXPERIMENTOS:
        raise ValueError(f"Experimento desconhecido: {nome}")

    _, n_fragmentos = EXPERIMENTOS[nome]

    return gerar_paisagem(
        n_fragmentos=n_fragmentos,
        rng=rng,
        **kwargs
    )


# ==========================================
# 5. CALCULAR COBERTURA FLORESTAL
# ==========================================

def calcular_cobertura(paisagem):
    """Calcula a quantidade e o percentual de células florestais."""

    quantidade = np.sum(paisagem == FLORESTA)
    percentual = (quantidade / paisagem.size) * 100

    return quantidade, percentual


# ==========================================
# 6. VISUALIZAR PAISAGENS
# ==========================================

def visualizar_paisagens(paisagens):
    """Exibe e salva as três paisagens geradas."""

    fig, eixos = plt.subplots(
        1, 3,
        figsize=(13, 5)
    )

    for eixo, (nome, paisagem) in zip(eixos, paisagens.items()):

        descricao, n_fragmentos = EXPERIMENTOS[nome]

        quantidade, percentual = calcular_cobertura(paisagem)

        eixo.imshow(
            paisagem,
            cmap="Greens",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        eixo.set_title(
            f"{nome} - {descricao}\n"
            f"{n_fragmentos} fragmentos | {percentual:.1f}%"
        )

        eixo.axis("off")

    fig.suptitle(
        "Configurações iniciais das paisagens florestais",
        fontsize=13
    )

    plt.tight_layout()

    pasta_resultados = Path("resultados")
    pasta_resultados.mkdir(exist_ok=True)

    caminho = pasta_resultados / "paisagens_iniciais.png"

    plt.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"\nFigura salva em: {caminho}")


# ==========================================
# 7. EXECUÇÃO PRINCIPAL
# ==========================================

if __name__ == "__main__":

    print("GERAÇÃO DAS PAISAGENS")
    print("=" * 45)

    paisagens = {}

    for nome in EXPERIMENTOS:

        paisagem = gerar_experimento(
            nome,
            rng=42
        )

        paisagens[nome] = paisagem

        quantidade, percentual = calcular_cobertura(paisagem)

        print(f"\nExperimento {nome}: {EXPERIMENTOS[nome][0]}")
        print(f"  Células florestais: {quantidade}")
        print(f"  Cobertura florestal: {percentual:.2f}%")

    # Verificar se todas possuem a mesma cobertura.
    coberturas = [
        np.sum(p == FLORESTA)
        for p in paisagens.values()
    ]

    assert len(set(coberturas)) == 1, (
        "Erro: as paisagens possuem coberturas diferentes."
    )

    assert all(
        quantidade == TOTAL_FLORESTA
        for quantidade in coberturas
    ), "Erro: a cobertura florestal não corresponde ao valor esperado."

    print("\n" + "=" * 45)
    print("VERIFICAÇÃO: todas as paisagens possuem")
    print("a mesma quantidade de células florestais.")
    print("=" * 45)

    visualizar_paisagens(paisagens)
