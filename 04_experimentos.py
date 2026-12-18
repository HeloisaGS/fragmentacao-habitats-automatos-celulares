"""
04_experimentos.py
Roda os experimentos A, B e C com várias réplicas, salva tabelas (CSV)
e figuras em resultados/.

Uso:
    python 04_experimentos.py            # completo (30 réplicas, 200 passos)
    python 04_experimentos.py --rapido   # teste (5 réplicas, 80 passos)
"""
import sys
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

gp = importlib.import_module("01_gerar_paisagens")
eb = importlib.import_module("02_efeito_borda")
sim = importlib.import_module("03_simulacao")

RAPIDO = "--rapido" in sys.argv
N_REPLICAS = 5 if RAPIDO else 30
N_PASSOS = 80 if RAPIDO else 200
MAX_DIST = 12
SEMENTE = 2026
SAIDA = Path("resultados")
SAIDA.mkdir(exist_ok=True)

CORES = {"A": "#1b7837", "B": "#e08214", "C": "#b2182b"}
CMAP_ESTADOS = plt.matplotlib.colors.ListedColormap(
    ["#f0e6c8", "#1b7837", "#e6b800", "#7f3b08"])  # matriz, saudável, degradada, perdida


def rodar():
    ss = np.random.SeedSequence(SEMENTE)
    metricas, series, perfis, exemplos = [], [], [], {}

    for nome, (desc, _) in gp.EXPERIMENTOS.items():
        for r, semente in enumerate(ss.spawn(N_REPLICAS)):
            rng = np.random.default_rng(semente)
            g0 = gp.gerar_experimento(nome, rng=rng)
            floresta = g0 == 1
            dist0 = eb.distancia_da_borda(floresta)

            metricas.append({"experimento": nome, "replica": r,
                             **eb.metricas_paisagem(floresta)})

            gf, s = sim.simular(g0, n_passos=N_PASSOS, rng=rng)
            for t in range(N_PASSOS + 1):
                series.append({"experimento": nome, "replica": r, "t": t,
                               "saudavel": s["saudavel"][t],
                               "degradada": s["degradada"][t],
                               "perdida": s["perdida"][t]})
            for d, v in enumerate(sim.perfil_dano(gf, dist0, MAX_DIST), start=1):
                perfis.append({"experimento": nome, "replica": r,
                               "distancia": d, "dano": v})
            if r == 0:
                exemplos[nome] = (g0, gf)
        print(f"Experimento {nome} ({desc}) concluído.")

    return (pd.DataFrame(metricas), pd.DataFrame(series),
            pd.DataFrame(perfis), exemplos)


def fig_paisagens(exemplos):
    fig, eixos = plt.subplots(2, 3, figsize=(12, 8))
    for j, nome in enumerate(gp.EXPERIMENTOS):
        g0, gf = exemplos[nome]
        eixos[0, j].imshow(g0, cmap=CMAP_ESTADOS, vmin=0, vmax=3)
        eixos[0, j].set_title(f"{nome} - {gp.EXPERIMENTOS[nome][0]}\n(t = 0)")
        eixos[1, j].imshow(gf, cmap=CMAP_ESTADOS, vmin=0, vmax=3)
        eixos[1, j].set_title(f"(t = {N_PASSOS})")
        for ax in eixos[:, j]:
            ax.axis("off")
    from matplotlib.patches import Patch
    legenda = [Patch(color=c, label=l) for c, l in
               zip(["#f0e6c8", "#1b7837", "#e6b800", "#7f3b08"],
                   ["Matriz", "Saudável", "Degradada", "Perdida"])]
    fig.legend(handles=legenda, loc="lower center", ncol=4)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(SAIDA / "fig1_paisagens_antes_depois.png", dpi=150)
    plt.close()


def fig_series(series):
    fig, eixos = plt.subplots(1, 3, figsize=(14, 4), sharex=True)
    for ax, var, titulo in zip(eixos, ["saudavel", "degradada", "perdida"],
                               ["Floresta saudável", "Floresta degradada",
                                "Floresta perdida"]):
        for nome in gp.EXPERIMENTOS:
            d = series[series.experimento == nome].groupby("t")[var]
            m, sd = d.mean(), d.std()
            ax.plot(m.index, m, color=CORES[nome], label=f"{nome} - {gp.EXPERIMENTOS[nome][0]}")
            ax.fill_between(m.index, m - sd, m + sd, color=CORES[nome], alpha=0.2)
        ax.set_title(titulo)
        ax.set_xlabel("Tempo (passos)")
        ax.set_ylabel("Fração da floresta inicial")
    eixos[0].legend()
    plt.tight_layout()
    plt.savefig(SAIDA / "fig2_series_temporais.png", dpi=150)
    plt.close()


def fig_perfil(perfis):
    plt.figure(figsize=(6, 4.5))
    for nome in gp.EXPERIMENTOS:
        d = perfis[perfis.experimento == nome].groupby("distancia")["dano"]
        m, sd = d.mean(), d.std()
        plt.plot(m.index, m, "o-", color=CORES[nome], label=f"{nome} - {gp.EXPERIMENTOS[nome][0]}")
        plt.fill_between(m.index, m - sd, m + sd, color=CORES[nome], alpha=0.2)
    plt.xlabel("Distância inicial até a borda (células)")
    plt.ylabel(f"Fração danificada em t = {N_PASSOS}")
    plt.title("Penetração do efeito de borda")
    plt.legend()
    plt.tight_layout()
    plt.savefig(SAIDA / "fig3_perfil_dano_por_distancia.png", dpi=150)
    plt.close()


def fig_metricas(metricas):
    cols = ["fracao_borda", "razao_perimetro_area", "n_fragmentos"]
    nomes = ["Fração de borda", "Perímetro / área", "Nº de fragmentos"]
    fig, eixos = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, c, n in zip(eixos, cols, nomes):
        g = metricas.groupby("experimento")[c]
        ax.bar(g.mean().index, g.mean(), yerr=g.std(),
               color=[CORES[k] for k in g.mean().index], capsize=4)
        ax.set_title(n)
    plt.tight_layout()
    plt.savefig(SAIDA / "fig4_metricas_paisagem.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    metricas, series, perfis, exemplos = rodar()

    metricas.to_csv(SAIDA / "metricas_paisagens.csv", index=False)
    series.to_csv(SAIDA / "series_temporais.csv", index=False)
    perfis.to_csv(SAIDA / "perfil_dano.csv", index=False)

    fig_paisagens(exemplos)
    fig_series(series)
    fig_perfil(perfis)
    fig_metricas(metricas)

    final = series[series.t == N_PASSOS].groupby("experimento")[
        ["saudavel", "degradada", "perdida"]].agg(["mean", "std"]).round(3)
    final.to_csv(SAIDA / "resumo_final.csv")
    print("\nResumo em t =", N_PASSOS)
    print(final)
    print("\nMétricas médias das paisagens:")
    print(metricas.groupby("experimento")[
        ["n_fragmentos", "fracao_borda", "fracao_nucleo", "razao_perimetro_area"]].mean().round(3))