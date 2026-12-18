"""
01_gerar_paisagens.py
Gera as paisagens dos três experimentos (A, B, C).

Ideia central: manter a MESMA cobertura florestal total nas três paisagens
e variar apenas a CONFIGURAÇÃO ESPACIAL (quantos fragmentos). Assim, qualquer
diferença na degradação vem da fragmentação, e não da quantidade de floresta.

Estados da célula:
    0 = matriz (pasto, agricultura, área aberta)
    1 = floresta saudável
"""
import numpy as np

TAMANHO = 100          # grade 100 x 100
COBERTURA = 0.30       # 30% da paisagem é floresta

# nome -> (descrição, número de fragmentos)
EXPERIMENTOS = {
    "A": ("Floresta contínua", 1),
    "B": ("Floresta fragmentada", 6),
    "C": ("Fragmentação intensa", 40),
}


def gerar_paisagem(tamanho=TAMANHO, cobertura=COBERTURA, n_fragmentos=1,
                   distancia_min=1, rng=None):
    """Cria uma grade com `n_fragmentos` fragmentos circulares sem sobreposição.

    A área total de floresta é dividida igualmente entre os fragmentos,
    então cobertura total é (aproximadamente) a mesma em qualquer experimento.
    As posições são sorteadas, por isso cada réplica tem um arranjo diferente.
    """
    rng = np.random.default_rng(rng)
    area_por_fragmento = cobertura * tamanho**2 / n_fragmentos
    raio = np.sqrt(area_por_fragmento / np.pi)

    yy, xx = np.ogrid[:tamanho, :tamanho]

    # Sorteio sequencial; se a paisagem "trava" (sem espaço para o próximo
    # fragmento), recomeça do zero com novos sorteios.
    for _ in range(500):
        centros = []
        falhas = 0
        while len(centros) < n_fragmentos and falhas < 3000:
            cy, cx = rng.uniform(raio + 1, tamanho - raio - 1, size=2)
            if all(np.hypot(cy - y, cx - x) >= 2 * raio + distancia_min
                   for y, x in centros):
                centros.append((cy, cx))
                falhas = 0
            else:
                falhas += 1
        if len(centros) == n_fragmentos:
            grade = np.zeros((tamanho, tamanho), dtype=np.int8)
            for cy, cx in centros:
                grade[(yy - cy) ** 2 + (xx - cx) ** 2 <= raio ** 2] = 1
            return grade
    raise RuntimeError("Não coube todos os fragmentos; reduza n_fragmentos "
                       "ou distancia_min.")


def gerar_experimento(nome, rng=None, **kwargs):
    """Atalho: gera a paisagem do experimento 'A', 'B' ou 'C'."""
    _, n = EXPERIMENTOS[nome]
    return gerar_paisagem(n_fragmentos=n, rng=rng, **kwargs)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (nome, (desc, _)) in zip(eixos, EXPERIMENTOS.items()):
        g = gerar_experimento(nome, rng=42)
        ax.imshow(g, cmap="Greens", vmin=0, vmax=1.3)
        ax.set_title(f"{nome} - {desc}\ncobertura = {g.mean():.1%}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("resultados/paisagens_exemplo.png", dpi=150)
    print("Figura salva em resultados/paisagens_exemplo.png")