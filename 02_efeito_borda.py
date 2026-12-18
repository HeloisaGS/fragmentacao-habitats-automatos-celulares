"""
02_efeito_borda.py
Métricas de paisagem ligadas ao efeito de borda.

Todas as funções recebem uma máscara booleana `floresta` (True = floresta).
"""
import numpy as np
from scipy import ndimage

PROFUNDIDADE_BORDA = 3   # células a partir da matriz consideradas "borda"


def distancia_da_borda(floresta):
    """Para cada célula de floresta, distância (em células) até a matriz mais
    próxima. Células de matriz recebem 0. Borda = distância pequena."""
    return ndimage.distance_transform_edt(floresta)


def mascara_borda(floresta, profundidade=PROFUNDIDADE_BORDA):
    """Floresta a até `profundidade` células da matriz (zona de borda)."""
    return floresta & (distancia_da_borda(floresta) <= profundidade)


def mascara_nucleo(floresta, profundidade=PROFUNDIDADE_BORDA):
    """Floresta mais interna que `profundidade` (hábitat de interior)."""
    return floresta & (distancia_da_borda(floresta) > profundidade)


def perimetro(floresta):
    """Número de faces de células de floresta em contato com a matriz."""
    f = floresta.astype(int)
    contatos = 0
    for eixo in (0, 1):
        contatos += np.abs(np.diff(f, axis=eixo)).sum()
    # bordas da grade contam se houver floresta ali
    contatos += f[0].sum() + f[-1].sum() + f[:, 0].sum() + f[:, -1].sum()
    return int(contatos)


def metricas_paisagem(floresta, profundidade=PROFUNDIDADE_BORDA):
    """Dicionário com as principais métricas de configuração espacial."""
    area = int(floresta.sum())
    _, n_frag = ndimage.label(floresta)  # conectividade 4
    rotulos, _ = ndimage.label(floresta)
    tamanhos = np.bincount(rotulos.ravel())[1:] if n_frag else np.array([0])
    borda = int(mascara_borda(floresta, profundidade).sum())
    nucleo = int(mascara_nucleo(floresta, profundidade).sum())
    perim = perimetro(floresta)
    return {
        "area_floresta": area,
        "n_fragmentos": int(n_frag),
        "tamanho_medio_fragmento": float(tamanhos.mean()),
        "maior_fragmento": int(tamanhos.max()),
        "perimetro": perim,
        "razao_perimetro_area": perim / area if area else np.nan,
        "area_borda": borda,
        "area_nucleo": nucleo,
        "fracao_borda": borda / area if area else np.nan,
        "fracao_nucleo": nucleo / area if area else np.nan,
    }


if __name__ == "__main__":
    import importlib
    gp = importlib.import_module("01_gerar_paisagens")
    for nome, (desc, _) in gp.EXPERIMENTOS.items():
        m = metricas_paisagem(gp.gerar_experimento(nome, rng=42) == 1)
        print(f"\n{nome} - {desc}")
        for k, v in m.items():
            print(f"  {k:26s} {v:.3f}" if isinstance(v, float) else f"  {k:26s} {v}")