"""
03_simulacao.py
Autômato celular de degradação florestal com efeito de borda.

Estados:
    0 = matriz
    1 = floresta saudável
    2 = floresta degradada
    3 = floresta perdida (convertida em área aberta; passa a agir como matriz)

Vizinhança de Moore (8 vizinhos). Atualização síncrona.

Regras (probabilidades por passo de tempo):
    saudável -> degradada : p_base + p_borda*f_matriz + p_contagio*f_degradada
    degradada -> perdida  : q_base + q_borda*f_matriz + q_contagio*f_degradada
    degradada -> saudável : recuperacao, só se NÃO houver matriz vizinha
onde f_matriz e f_degradada são as frações de vizinhos naquele estado
(f_matriz inclui floresta perdida). O termo f_matriz é o EFEITO DE BORDA:
células encostadas na matriz degradam mais rápido, e a perda de floresta
empurra a borda para dentro, propagando o dano.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage

MATRIZ, SAUDAVEL, DEGRADADA, PERDIDA = 0, 1, 2, 3
KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=float) / 8.0


@dataclass
class Parametros:
    p_base: float = 0.0005       # degradação espontânea (sem borda)
    p_borda: float = 0.05        # intensidade do efeito de borda
    p_contagio: float = 0.10     # contágio vindo de vizinhos degradados
    q_base: float = 0.001        # perda espontânea
    q_borda: float = 0.03
    q_contagio: float = 0.06
    recuperacao: float = 0.02    # regeneração em áreas protegidas da borda


def _fracao_vizinhos(mascara):
    return ndimage.convolve(mascara.astype(float), KERNEL, mode="constant", cval=0.0)


def passo(grade, par, rng):
    """Um passo de tempo do autômato."""
    f_mat = _fracao_vizinhos((grade == MATRIZ) | (grade == PERDIDA))
    f_deg = _fracao_vizinhos(grade == DEGRADADA)

    p_deg = np.clip(par.p_base + par.p_borda * f_mat + par.p_contagio * f_deg, 0, 1)
    p_per = np.clip(par.q_base + par.q_borda * f_mat + par.q_contagio * f_deg, 0, 1)
    p_rec = par.recuperacao * (f_mat == 0)

    u1, u2 = rng.random(grade.shape), rng.random(grade.shape)
    saudavel, degradada = grade == SAUDAVEL, grade == DEGRADADA

    nova = grade.copy()
    nova[saudavel & (u1 < p_deg)] = DEGRADADA
    perdeu = degradada & (u1 < p_per)
    nova[perdeu] = PERDIDA
    nova[degradada & ~perdeu & (u2 < p_rec)] = SAUDAVEL
    return nova


def simular(grade_inicial, par=None, n_passos=200, rng=None):
    """Roda a simulação.

    Retorna (grade_final, serie) onde `serie` é um dict com a fração das
    células de floresta INICIAL em cada estado ao longo do tempo.
    """
    par = par or Parametros()
    rng = np.random.default_rng(rng)
    grade = grade_inicial.copy()
    n0 = (grade_inicial == SAUDAVEL).sum()

    serie = {"saudavel": [], "degradada": [], "perdida": []}
    for _ in range(n_passos + 1):
        serie["saudavel"].append((grade == SAUDAVEL).sum() / n0)
        serie["degradada"].append((grade == DEGRADADA).sum() / n0)
        serie["perdida"].append((grade == PERDIDA).sum() / n0)
        grade = passo(grade, par, rng)
    return grade, {k: np.array(v) for k, v in serie.items()}


def perfil_dano(grade_final, distancia_inicial, max_dist=12):
    """Fração de células danificadas (degradadas + perdidas) em função da
    distância inicial até a borda. Mostra até onde o efeito de borda penetra."""
    danificada = (grade_final == DEGRADADA) | (grade_final == PERDIDA)
    dist_bin = np.ceil(distancia_inicial).astype(int)
    perfil = []
    for d in range(1, max_dist + 1):
        sel = dist_bin == d
        perfil.append(danificada[sel].mean() if sel.any() else np.nan)
    return np.array(perfil)


if __name__ == "__main__":
    import importlib
    gp = importlib.import_module("01_gerar_paisagens")
    g0 = gp.gerar_experimento("B", rng=1)
    gf, s = simular(g0, n_passos=100, rng=1)
    print("Fração final (saudável/degradada/perdida):",
          s["saudavel"][-1].round(3), s["degradada"][-1].round(3), s["perdida"][-1].round(3))