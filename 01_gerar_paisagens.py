"""
01_gerar_paisagens.py

Gera três configurações espaciais de paisagens florestais:
A - Floresta contínua
B - Floresta fragmentada
C - Fragmentação intensa

Objetivo:
Manter exatamente a mesma quantidade de células florestais
nas três paisagens, variando sua configuração espacial.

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

    O fragmento não pode sobrepor áreas florestais existentes.
    """

    yy, xx = np.indices((tamanho, tamanho))

    raio = np.sqrt(quantidade / np.pi)

    margem = int(np.ceil(raio)) + 2

    for tentativa in range(10000):

        cy = rng.integers(margem, tamanho - margem)
        cx = rng.integers(margem, tamanho - margem)

        distancias = (yy - cy) ** 2 + (xx - cx) ** 2

        # Ordenar as células pela distância ao centro.
        indices = np.argsort(distancias.ravel())[:quantidade]

        mascara = np.zeros((tamanho, tamanho), dtype=bool)
        mascara.ravel()[indices] = True

        # Impedir sobreposição com outros fragmentos.
        if not np.any(mascara & (paisagem == FLORESTA)):

            return mascara

    raise RuntimeError(
        "Não foi possível posicionar o fragmento. "
        "Tente reduzir o número de fragmentos."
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
    Gera uma paisagem com a mesma quantidade total
    de células florestais, independentemente do
    número de fragmentos.

    Os fragmentos possuem formato aproximadamente circular.
    """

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

    # Dividir a quantidade total igualmente entre fragmentos.
    area_base = total // n_fragmentos
    resto = total % n_fragmentos

    areas = [
        area_base + (1 if i < resto else 0)
        for i in range(n_fragmentos)
    ]

    # Posicionar os fragmentos na paisagem.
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
    """
    Gera a paisagem correspondente ao experimento escolhido.
    """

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
    """
    Calcula a quantidade e o percentual de células florestais.
    """

    quantidade = np.sum(paisagem == FLORESTA)

    percentual = (quantidade / paisagem.size) * 100

    return quantidade, percentual

# ==========================================
# 6. VISUALIZAR PAISAGENS
# ==========================================

def visualizar_paisagens(paisagens):
    """
    Exibe e salva as três paisagens geradas.
    """

    fig, eixos = plt.subplots(
        1, 3,
        figsize=(13, 5)
    )

    for eixo, (nome, paisagem) in zip(
        eixos,
        paisagens.items()
    ):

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

    caminho = pasta_resultados / "paisagens_exemplo.png"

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

    print("\n" + "=" * 45)
    print("VERIFICAÇÃO: todas as paisagens possuem")
    print("a mesma quantidade de células florestais.")
    print("=" * 45)

    visualizar_paisagens(paisagens)