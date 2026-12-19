"""
05_sensibilidade.py

Análise de sensibilidade do modelo de degradação florestal.

Pergunta: a conclusão "quanto mais fragmentada a paisagem, maior a
degradação" depende dos valores escolhidos para os parâmetros?

Estratégia:
    1. Varia UM parâmetro por vez (baixo / base / alto), mantendo os demais.
    2. Varia dois parâmetros juntos (alcance_borda x recuperacao).
    3. Em cada configuração, verifica se a ordem A > B > C na fração de
       floresta saudável final se mantém.

Uso:
    python 05_sensibilidade.py            # completo (5 réplicas)
    python 05_sensibilidade.py --rapido   # teste (3 réplicas, 100 passos)
"""

import sys
import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

gp = importlib.import_module("01_gerar_paisagens")
sim = importlib.import_module("03_simulacao")


# ==========================================
# 1. CONFIGURAÇÕES
# ==========================================

RAPIDO = "--rapido" in sys.argv
N_REPLICAS = 3 if RAPIDO else 5
N_PASSOS = 100 if RAPIDO else 200
SEMENTE = 2026

SAIDA = Path("resultados")
SAIDA.mkdir(exist_ok=True)

CORES = {"A": "#1b7837", "B": "#e08214", "C": "#b2182b"}

BASE = sim.Parametros()

# Valores testados para cada parâmetro (baixo, base, alto).
VARIACOES = {
    "alcance_borda": [1.5, BASE.alcance_borda, 5.0],
    "recuperacao": [0.05, BASE.recuperacao, 0.20],
    "p_borda": [0.03, BASE.p_borda, 0.12],
    "p_contagio": [0.025, BASE.p_contagio, 0.10],
}

# Grade 2D: alcance da borda x recuperação.
GRADE_ALCANCE = [1.5, 3.0, 5.0]
GRADE_RECUPERACAO = [0.05, 0.10, 0.20]


# ==========================================
# 2. RODAR UMA CONFIGURAÇÃO
# ==========================================

def rodar_configuracao(par, rotulo):
    """Roda A, B e C com N_REPLICAS e devolve a fração saudável final."""

    ss = np.random.SeedSequence(SEMENTE)
    linhas = []

    for nome in gp.EXPERIMENTOS:
        for r, semente in enumerate(ss.spawn(N_REPLICAS)):
            rng = np.random.default_rng(semente)
            g0 = gp.gerar_experimento(nome, rng=rng)
            _, serie = sim.simular(g0, par=par, n_passos=N_PASSOS, rng=rng)

            linhas.append({
                "configuracao": rotulo,
                "experimento": nome,
                "replica": r,
                "saudavel": serie["saudavel"][-1],
                "degradada": serie["degradada"][-1],
                "perdida": serie["perdida"][-1],
            })

    return linhas


# ==========================================
# 3. VARIAR UM PARÂMETRO POR VEZ
# ==========================================

def varrer_um_a_um():
    linhas = []

    for parametro, valores in VARIACOES.items():
        for valor in valores:
            par = replace(BASE, **{parametro: valor})
            rotulo = f"{parametro}={valor}"
            print(f"  {rotulo}")

            for linha in rodar_configuracao(par, rotulo):
                linha["parametro"] = parametro
                linha["valor"] = valor
                linhas.append(linha)

    return pd.DataFrame(linhas)


# ==========================================
# 4. VARIAR DOIS PARÂMETROS JUNTOS
# ==========================================

def varrer_grade():
    linhas = []

    for alcance in GRADE_ALCANCE:
        for rec in GRADE_RECUPERACAO:
            par = replace(BASE, alcance_borda=alcance, recuperacao=rec)
            rotulo = f"alcance={alcance}, rec={rec}"
            print(f"  {rotulo}")

            for linha in rodar_configuracao(par, rotulo):
                linha["alcance_borda"] = alcance
                linha["recuperacao"] = rec
                linhas.append(linha)

    return pd.DataFrame(linhas)


# ==========================================
# 5. VERIFICAR A ORDEM A > B > C
# ==========================================

def verificar_ordem(df, colunas_chave):
    """Para cada configuração, confere se saudável(A) > saudável(B) > saudável(C)."""

    medias = (
        df.groupby(colunas_chave + ["experimento"])["saudavel"]
        .mean()
        .unstack("experimento")
        .reset_index()
    )

    medias["ordem_mantida"] = (medias["A"] > medias["B"]) & (medias["B"] > medias["C"])
    medias["diferenca_A_C"] = medias["A"] - medias["C"]

    return medias


# ==========================================
# 6. FIGURAS
# ==========================================

def fig_um_a_um(df):
    fig, eixos = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

    for ax, parametro in zip(eixos, VARIACOES):
        sub = df[df.parametro == parametro]

        for nome in gp.EXPERIMENTOS:
            g = sub[sub.experimento == nome].groupby("valor")["saudavel"]
            ax.errorbar(
                g.mean().index, g.mean(), yerr=g.std(),
                marker="o", capsize=3, color=CORES[nome],
                label=f"{nome} - {gp.EXPERIMENTOS[nome][0]}"
            )

        ax.axvline(getattr(BASE, parametro), color="gray", ls="--", lw=0.8)
        ax.set_xlabel(parametro)
        ax.set_title(parametro)

    eixos[0].set_ylabel(f"Fração saudável em t = {N_PASSOS}")
    eixos[0].legend(fontsize=8)
    fig.suptitle("Sensibilidade (um parâmetro por vez; linha tracejada = valor base)")
    plt.tight_layout()
    plt.savefig(SAIDA / "fig5_sensibilidade_um_a_um.png", dpi=150)
    plt.close()


def fig_grade(df):
    fig, eixos = plt.subplots(1, 3, figsize=(14, 4))

    for ax, nome in zip(eixos, gp.EXPERIMENTOS):
        tab = (
            df[df.experimento == nome]
            .groupby(["alcance_borda", "recuperacao"])["saudavel"]
            .mean()
            .unstack("recuperacao")
        )

        im = ax.imshow(tab.values, origin="lower", vmin=0, vmax=1, cmap="Greens")
        ax.set_xticks(range(len(tab.columns)), tab.columns)
        ax.set_yticks(range(len(tab.index)), tab.index)
        ax.set_xlabel("recuperacao")
        ax.set_ylabel("alcance_borda")
        ax.set_title(f"{nome} - {gp.EXPERIMENTOS[nome][0]}")

        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                ax.text(j, i, f"{tab.values[i, j]:.2f}", ha="center", va="center",
                        color="white" if tab.values[i, j] > 0.5 else "black")

    fig.colorbar(im, ax=eixos, label="Fração saudável final", shrink=0.8)
    plt.savefig(SAIDA / "fig6_sensibilidade_grade.png", dpi=150, bbox_inches="tight")
    plt.close()


# ==========================================
# 7. EXECUÇÃO PRINCIPAL
# ==========================================

if __name__ == "__main__":

    print("SENSIBILIDADE: um parâmetro por vez")
    df1 = varrer_um_a_um()
    df1.to_csv(SAIDA / "sensibilidade_um_a_um.csv", index=False)

    print("\nSENSIBILIDADE: alcance_borda x recuperacao")
    df2 = varrer_grade()
    df2.to_csv(SAIDA / "sensibilidade_grade.csv", index=False)

    fig_um_a_um(df1)
    fig_grade(df2)

    ordem1 = verificar_ordem(df1, ["parametro", "valor"])
    ordem2 = verificar_ordem(df2, ["alcance_borda", "recuperacao"])
    ordem1.to_csv(SAIDA / "sensibilidade_ordem_um_a_um.csv", index=False)
    ordem2.to_csv(SAIDA / "sensibilidade_ordem_grade.csv", index=False)

    print("\n" + "=" * 50)
    print("A ordem A > B > C se manteve?")
    print("=" * 50)
    print(f"  Um a um:  {ordem1.ordem_mantida.sum()} de {len(ordem1)} configurações")
    print(f"  Grade 2D: {ordem2.ordem_mantida.sum()} de {len(ordem2)} configurações")

    pior = pd.concat([ordem1, ordem2]).sort_values("diferenca_A_C").iloc[0]
    print(f"\nMenor diferença entre A e C: {pior.diferenca_A_C:.3f}")

    nao_mantidas = pd.concat([ordem1, ordem2])
    nao_mantidas = nao_mantidas[~nao_mantidas.ordem_mantida]
    if len(nao_mantidas):
        print("\nConfigurações em que a ordem NÃO se manteve:")
        print(nao_mantidas.round(3).to_string(index=False))
        