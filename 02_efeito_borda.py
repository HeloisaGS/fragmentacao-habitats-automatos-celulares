"""
02_efeito_borda.py

Calcula métricas da paisagem relacionadas à fragmentação
e ao efeito de borda.

Todas as funções recebem uma máscara booleana:
True = floresta
False = matriz (área não florestal).
"""

import numpy as np
from scipy import ndimage


# Profundidade da zona de borda, em células.
PROFUNDIDADE_BORDA = 3

# Conectividade por quatro vizinhos:
# cima, baixo, esquerda e direita.
CONECTIVIDADE = ndimage.generate_binary_structure(2, 1)


def validar_paisagem(floresta):
    """Converte a entrada para matriz booleana e verifica suas dimensões."""
    floresta = np.asarray(floresta, dtype=bool)

    if floresta.ndim != 2:
        raise ValueError("A paisagem deve ser uma matriz bidimensional.")

    return floresta


def distancia_da_borda(floresta):
    """
    Calcula a distância de cada célula florestal até a matriz
    mais próxima.

    Células da matriz recebem distância zero.
    """
    floresta = validar_paisagem(floresta)

    return ndimage.distance_transform_edt(floresta)


def mascara_borda(floresta, profundidade=PROFUNDIDADE_BORDA):
    """
    Identifica as células florestais que estão a até determinada
    distância da matriz.
    """
    floresta = validar_paisagem(floresta)

    if profundidade < 0:
        raise ValueError("A profundidade da borda não pode ser negativa.")

    distancia = distancia_da_borda(floresta)

    return floresta & (distancia <= profundidade)


def mascara_nucleo(floresta, profundidade=PROFUNDIDADE_BORDA):
    """
    Identifica as células mais internas da floresta,
    localizadas além da zona de borda.
    """
    floresta = validar_paisagem(floresta)

    if profundidade < 0:
        raise ValueError("A profundidade da borda não pode ser negativa.")

    distancia = distancia_da_borda(floresta)

    return floresta & (distancia > profundidade)


def perimetro(floresta):
    """
    Calcula o perímetro da floresta em número de faces de células
    que estão em contato com a matriz ou com o limite da grade.
    """
    floresta = validar_paisagem(floresta)

    # Contatos horizontais entre células vizinhas.
    contatos = np.count_nonzero(
        floresta[:, :-1] != floresta[:, 1:]
    )

    # Contatos verticais entre células vizinhas.
    contatos += np.count_nonzero(
        floresta[:-1, :] != floresta[1:, :]
    )

    # Faces de floresta que encostam no limite externo da grade.
    contatos += np.count_nonzero(floresta[0, :])
    contatos += np.count_nonzero(floresta[-1, :])
    contatos += np.count_nonzero(floresta[:, 0])
    contatos += np.count_nonzero(floresta[:, -1])

    return int(contatos)


def metricas_paisagem(floresta, profundidade=PROFUNDIDADE_BORDA):
    """
    Calcula as principais métricas da configuração espacial
    da paisagem florestal.
    """
    floresta = validar_paisagem(floresta)

    if profundidade < 0:
        raise ValueError("A profundidade da borda não pode ser negativa.")

    # Área total de floresta, em número de células.
    area = int(floresta.sum())

    # Identifica os fragmentos usando conectividade por quatro vizinhos.
    rotulos, n_fragmentos = ndimage.label(
        floresta,
        structure=CONECTIVIDADE
    )

    # Calcula o tamanho de cada fragmento.
    tamanhos = np.bincount(rotulos.ravel())[1:]

    if len(tamanhos) > 0:
        tamanho_medio = float(tamanhos.mean())
        maior_fragmento = int(tamanhos.max())
    else:
        tamanho_medio = 0.0
        maior_fragmento = 0

    # Calcula as áreas de borda e de núcleo.
    borda = int(mascara_borda(floresta, profundidade).sum())
    nucleo = int(mascara_nucleo(floresta, profundidade).sum())

    # Calcula o perímetro.
    perim = perimetro(floresta)

    # Calcula as proporções em relação à área florestal.
    fracao_borda = borda / area if area > 0 else np.nan
    fracao_nucleo = nucleo / area if area > 0 else np.nan

    return {
        "area_floresta": area,
        "n_fragmentos": int(n_fragmentos),
        "tamanho_medio_fragmento": tamanho_medio,
        "maior_fragmento": maior_fragmento,
        "perimetro": perim,
        "razao_perimetro_area": perim / area if area > 0 else np.nan,
        "area_borda": borda,
        "area_nucleo": nucleo,
        "fracao_borda": fracao_borda,
        "fracao_nucleo": fracao_nucleo,
    }


def imprimir_metricas(nome, descricao, metricas):
    """Exibe as métricas de uma paisagem de forma organizada."""

    print(f"\n{nome} - {descricao}")
    print("-" * 45)

    print(f"  Área florestal:             {metricas['area_floresta']}")
    print(f"  Número de fragmentos:       {metricas['n_fragmentos']}")
    print(f"  Tamanho médio:              {metricas['tamanho_medio_fragmento']:.2f}")
    print(f"  Maior fragmento:            {metricas['maior_fragmento']}")
    print(f"  Perímetro:                  {metricas['perimetro']}")
    print(f"  Razão perímetro/área:       {metricas['razao_perimetro_area']:.3f}")
    print(f"  Área de borda:              {metricas['area_borda']}")
    print(f"  Área de núcleo:             {metricas['area_nucleo']}")
    print(f"  Fração de borda:            {metricas['fracao_borda']:.1%}")
    print(f"  Fração de núcleo:           {metricas['fracao_nucleo']:.1%}")


if __name__ == "__main__":

    import importlib

    # Importa o script que gera as paisagens.
    gp = importlib.import_module("01_gerar_paisagens")

    print("ANÁLISE DAS MÉTRICAS DE PAISAGEM")
    print("=" * 45)
    print(f"Profundidade da borda: {PROFUNDIDADE_BORDA} células")
    print("Conectividade: quatro vizinhos")

    # Analisa os três experimentos.
    for nome, (descricao, _) in gp.EXPERIMENTOS.items():

        paisagem = gp.gerar_experimento(nome, rng=42)

        # Converte a paisagem para máscara booleana.
        floresta = paisagem == 1

        metricas = metricas_paisagem(floresta)

        imprimir_metricas(nome, descricao, metricas)

    print("\n" + "=" * 45)
    print("ANÁLISE CONCLUÍDA")
    print("=" * 45)
