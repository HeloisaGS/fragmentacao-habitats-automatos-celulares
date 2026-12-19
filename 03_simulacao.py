"""
03_simulacao.py

Autômato celular de degradação florestal com efeito de borda.

Estados:
    0 = matriz não florestal
    1 = floresta saudável
    2 = floresta degradada
    3 = floresta perdida

Vizinhança de Moore (8 vizinhos) para o contágio.
Atualização síncrona: todas as transições são calculadas
com base no estado da grade no início de cada passo.

EFEITO DE BORDA
    A exposição à borda de cada célula é a soma ponderada das células de
    matriz em um raio de alguns vizinhos, com peso decaindo exponencialmente
    com a distância (alcance_borda). Só a matriz ORIGINAL conta: floresta
    perdida é mortalidade de árvores, não vira área aberta. Assim, o dano
    fica concentrado nas bordas e o interior das florestas grandes se
    mantém preservado, enquanto fragmentos pequenos (onde todo ponto está
    perto de uma borda) são degradados por inteiro.

    saudável -> degradada : p_base + p_borda*exposição + p_contagio*f_degradada
    degradada -> perdida  : q_base + q_borda*exposição + q_contagio*f_degradada
    degradada -> saudável : recuperacao * (1 - exposição)
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import ndimage


# ==========================================
# 1. ESTADOS E VIZINHANÇA
# ==========================================

MATRIZ = 0
SAUDAVEL = 1
DEGRADADA = 2
PERDIDA = 3

# Vizinhança de Moore: oito células ao redor.
KERNEL = np.array([
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1]
], dtype=float) / 8.0


# ==========================================
# 2. PARÂMETROS DO MODELO
# ==========================================

@dataclass
class Parametros:
    # Transição de floresta saudável para degradada.
    p_base: float = 0.0005
    p_borda: float = 0.06
    p_contagio: float = 0.05

    # Transição de floresta degradada para perdida.
    q_base: float = 0.0005
    q_borda: float = 0.03
    q_contagio: float = 0.03

    # Recuperação da floresta degradada (reduzida pela exposição à borda).
    # Precisa ser alta o bastante para que o contágio não se sustente
    # sozinho no interior da floresta.
    recuperacao: float = 0.10

    # Distância característica (em células) da penetração do efeito de borda.
    alcance_borda: float = 3.0


def validar_parametros(par):
    """Verifica se as probabilidades estão no intervalo válido."""

    valores = [
        par.p_base,
        par.p_borda,
        par.p_contagio,
        par.q_base,
        par.q_borda,
        par.q_contagio,
        par.recuperacao
    ]

    if any(not 0 <= valor <= 1 for valor in valores):
        raise ValueError(
            "Todos os parâmetros de probabilidade devem estar "
            "entre 0 e 1."
        )

    if par.alcance_borda <= 0:
        raise ValueError("O alcance da borda deve ser positivo.")


# ==========================================
# 3. FRAÇÃO DE VIZINHOS E EXPOSIÇÃO À BORDA
# ==========================================

@lru_cache(maxsize=None)
def kernel_borda(alcance):
    """
    Kernel circular com peso exp(-distância / alcance).
    Normalizado pela metade do peso total: uma célula junto a uma
    borda reta (matriz ocupando metade da vizinhança) tem exposição
    próxima de 0,7; no interior profundo, próxima de 0.
    """
    raio = int(np.ceil(3 * alcance))
    y, x = np.mgrid[-raio:raio + 1, -raio:raio + 1]
    dist = np.hypot(y, x)
    pesos = np.where((dist > 0) & (dist <= raio), np.exp(-dist / alcance), 0.0)
    return pesos / (pesos.sum() / 2)


def exposicao_borda(mascara_matriz, alcance):
    """
    Exposição de cada célula à matriz (0 a 1), com decaimento exponencial
    com a distância. O exterior da grade é tratado como matriz.
    """
    exposicao = ndimage.convolve(
        mascara_matriz.astype(float),
        kernel_borda(alcance),
        mode="constant",
        cval=1.0
    )
    return np.clip(exposicao, 0, 1)


def fracao_vizinhos(mascara, valor_externo=0):
    """
    Calcula a fração de vizinhos que pertencem a determinado estado.

    O exterior da grade pode ser tratado como matriz ou como
    ausência de vizinhos, conforme o estado analisado.
    """

    return ndimage.convolve(
        mascara.astype(float),
        KERNEL,
        mode="constant",
        cval=valor_externo
    )


# ==========================================
# 4. UM PASSO DO AUTÔMATO
# ==========================================

def passo(grade, par, rng):
    """
    Executa um passo de tempo do autômato celular.

    As probabilidades são calculadas com base na grade atual.
    As alterações são aplicadas simultaneamente na nova grade.
    """

    # Só a matriz original gera efeito de borda. Floresta perdida
    # não avança a borda para o interior.
    exposicao = exposicao_borda(
        grade == MATRIZ,
        par.alcance_borda
    )

    # Fração de vizinhos degradados (contágio local).
    f_deg = fracao_vizinhos(
        grade == DEGRADADA,
        valor_externo=0
    )

    # Probabilidade de degradação.
    p_deg = np.clip(
        par.p_base
        + par.p_borda * exposicao
        + par.p_contagio * f_deg,
        0,
        1
    )

    # Probabilidade de perda florestal.
    p_per = np.clip(
        par.q_base
        + par.q_borda * exposicao
        + par.q_contagio * f_deg,
        0,
        1
    )

    # A recuperação é menor quanto maior a exposição à borda.
    p_rec = par.recuperacao * (1 - exposicao)

    # Estados da grade atual.
    saudavel = grade == SAUDAVEL
    degradada = grade == DEGRADADA

    # Números aleatórios independentes para cada transição.
    u_deg = rng.random(grade.shape)
    u_per = rng.random(grade.shape)
    u_rec = rng.random(grade.shape)

    # Nova grade: as alterações não afetam os cálculos
    # das demais células neste mesmo passo.
    nova = grade.copy()

    # Saudável -> degradada.
    nova[saudavel & (u_deg < p_deg)] = DEGRADADA

    # Degradada -> perdida.
    perdeu = degradada & (u_per < p_per)
    nova[perdeu] = PERDIDA

    # Degradada -> saudável, se não tiver sido perdida.
    recuperou = degradada & ~perdeu & (u_rec < p_rec)
    nova[recuperou] = SAUDAVEL

    return nova


# ==========================================
# 5. SIMULAR AO LONGO DO TEMPO
# ==========================================

def simular(grade_inicial, par=None, n_passos=200, rng=None):
    """
    Executa a simulação por determinado número de passos.

    Retorna:
        grade_final: matriz com os estados após a simulação.
        serie: proporção de células da floresta inicial em
               cada estado, desde o tempo zero até o último passo.
    """

    grade_inicial = np.asarray(grade_inicial)

    if grade_inicial.ndim != 2:
        raise ValueError("A grade inicial deve ser bidimensional.")

    if not np.isin(
        grade_inicial,
        [MATRIZ, SAUDAVEL, DEGRADADA, PERDIDA]
    ).all():
        raise ValueError("A grade contém estados inválidos.")

    if not isinstance(n_passos, (int, np.integer)) or n_passos < 0:
        raise ValueError("O número de passos deve ser um inteiro não negativo.")

    par = par or Parametros()
    validar_parametros(par)

    rng = np.random.default_rng(rng)

    grade = grade_inicial.copy()

    # Quantidade inicial de células florestais.
    n0 = np.count_nonzero(grade_inicial == SAUDAVEL)

    if n0 == 0:
        raise ValueError(
            "A paisagem inicial não possui células florestais saudáveis."
        )

    serie = {
        "saudavel": [],
        "degradada": [],
        "perdida": []
    }

    def registrar_estado():
        """Registra a proporção de cada estado em relação à floresta inicial."""

        serie["saudavel"].append(
            np.count_nonzero(grade == SAUDAVEL) / n0
        )

        serie["degradada"].append(
            np.count_nonzero(grade == DEGRADADA) / n0
        )

        serie["perdida"].append(
            np.count_nonzero(grade == PERDIDA) / n0
        )

    # Registrar o estado inicial (tempo zero).
    registrar_estado()

    # Executar exatamente n_passos atualizações.
    for _ in range(n_passos):
        grade = passo(grade, par, rng)
        registrar_estado()

    return grade, {
        chave: np.array(valores)
        for chave, valores in serie.items()
    }


# ==========================================
# 6. PERFIL DE DANO POR DISTÂNCIA DA BORDA
# ==========================================

def perfil_dano(grade_final, distancia_inicial, max_dist=12):
    """
    Calcula a fração de células danificadas em função
    da distância inicial até a matriz.

    Considera danificadas as células degradadas ou perdidas.

    A distância é calculada na paisagem inicial.
    """

    grade_final = np.asarray(grade_final)
    distancia_inicial = np.asarray(distancia_inicial)

    if grade_final.shape != distancia_inicial.shape:
        raise ValueError(
            "A grade final e a matriz de distâncias devem "
            "ter as mesmas dimensões."
        )

    if max_dist < 1:
        raise ValueError("A distância máxima deve ser positiva.")

    danificada = (
        (grade_final == DEGRADADA)
        | (grade_final == PERDIDA)
    )

    dist_bin = np.ceil(distancia_inicial).astype(int)

    perfil = []

    for distancia in range(1, max_dist + 1):

        selecionadas = dist_bin == distancia

        if selecionadas.any():
            proporcao = danificada[selecionadas].mean()
        else:
            proporcao = np.nan

        perfil.append(proporcao)

    return np.array(perfil)


# ==========================================
# 7. EXECUÇÃO PRINCIPAL
# ==========================================

if __name__ == "__main__":

    import importlib

    gp = importlib.import_module("01_gerar_paisagens")

    # Gerar a paisagem inicial B.
    g0 = gp.gerar_experimento("B", rng=1)

    # Executar a simulação.
    gf, serie = simular(
        g0,
        par=Parametros(),
        n_passos=100,
        rng=1
    )

    print("SIMULAÇÃO DE DEGRADAÇÃO FLORESTAL")
    print("=" * 45)

    print("Cenário: B - Floresta fragmentada")
    print("Passos simulados: 100")

    print("\nFração final da floresta inicial:")
    print(f"  Saudável:  {serie['saudavel'][-1]:.3f}")
    print(f"  Degradada: {serie['degradada'][-1]:.3f}")
    print(f"  Perdida:   {serie['perdida'][-1]:.3f}")

    print("\nVerificação:")
    print(
        "  Soma das frações:",
        round(
            serie["saudavel"][-1]
            + serie["degradada"][-1]
            + serie["perdida"][-1],
            3
        )
    )

    print(
        "  Registros na série:",
        len(serie["saudavel"])
    )

    print("=" * 45)
    print("SIMULAÇÃO CONCLUÍDA")