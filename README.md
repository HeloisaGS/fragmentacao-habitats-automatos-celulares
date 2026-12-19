# Fragmentação de habitats e efeitos de borda na degradação florestal: uma abordagem por autômatos celulares

**Disciplina:** Autômatos Celulares

## Objetivo

Investigar, por meio de uma simulação baseada em autômatos celulares, como a configuração espacial de fragmentos florestais influencia a exposição aos efeitos de borda e a degradação da vegetação.

A pergunta central é: **se a quantidade total de floresta é a mesma, o modo como ela está distribuída na paisagem muda o quanto ela se degrada?**

---

## Estrutura do projeto

| Arquivo | Função |
|---|---|
| `01_gerar_paisagens.py` | Gera as paisagens A, B e C (mesma cobertura, números diferentes de fragmentos) |
| `02_efeito_borda.py` | Métricas de paisagem: fração de borda e de núcleo, perímetro/área, nº de fragmentos |
| `03_simulacao.py` | Autômato celular de degradação (regras e parâmetros) |
| `04_experimentos.py` | Roda as réplicas dos experimentos e gera figuras e tabelas |
| `05_sensibilidade.py` | Análise de sensibilidade dos parâmetros do modelo |
| `resultados/` | Figuras (.png) e dados (.csv) gerados |

## Como executar

```bash
pip install numpy scipy matplotlib pandas

python 01_gerar_paisagens.py     # gera e mostra as três paisagens
python 02_efeito_borda.py        # imprime as métricas de borda
python 03_simulacao.py           # simulação de teste
python 04_experimentos.py        # experimentos completos 
python 05_sensibilidade.py       # sensibilidade 
```

Todas as simulações usam sementes fixas, então os resultados são reproduzíveis.

---

## Experimentos

Todas as paisagens têm grade de 100 × 100 células e **exatamente a mesma área florestal (30%, ou 3000 células)**. O que muda é apenas a configuração espacial, de modo que qualquer diferença nos resultados vem da fragmentação, e não da quantidade de floresta.

| Experimento | Descrição | Fragmentos | Tamanho de cada fragmento |
|---|---|---|---|
| **A** | Floresta contínua | 1 | ~3000 células |
| **B** | Floresta fragmentada | 6 | ~500 células |
| **C** | Fragmentação intensa | 40 | ~75 células |

Os fragmentos são aproximadamente circulares e posicionados aleatoriamente, sem contato entre si. Cada experimento é repetido 30 vezes com arranjosdiferentes.

![Paisagens iniciais](resultados/paisagens_iniciais.png)

---

## O modelo

Cada célula da grade está em um de quatro estados:

| Estado | Significado |
|---|---|
| 0 | Matriz (área não florestal) |
| 1 | Floresta saudável |
| 2 | Floresta degradada |
| 3 | Floresta perdida (mortalidade da vegetação) |

A atualização é síncrona e a cada passo de tempo valem as regras abaixo:

```
saudável  -> degradada : p_base + p_borda * exposição + p_contagio * f_degradada
degradada -> perdida   : q_base + q_borda * exposição + q_contagio * f_degradada
degradada -> saudável  : recuperacao * (1 - exposição)
```

- **Exposição à borda** (0 a 1): soma ponderada das células de matriz ao redor,   com peso decaindo exponencialmente com a distância. O parâmetro   `alcance_borda` define até onde o efeito de borda penetra na floresta.  Só a matriz original gera borda.
- **f_degradada**: fração dos 8 vizinhos (vizinhança de Moore) que já estão degradados, representando o contágio local.
- **Recuperação**: células protegidas da borda se regeneram; células expostas, não.

O dano nasce na borda e só penetra o interior de forma limitada, porque no interior a recuperação supera o contágio.

---

## Resultados

### 1. A fragmentação concentra o dano

![Paisagens antes e depois](resultados/fig1_paisagens_antes_depois.png)

Após 200 passos de tempo, na floresta contínua (A) o interior permanece saudável e o dano forma um anel nas bordas. Na floresta fragmentada (B) cada fragmento mantém um núcleo bem menor. Na fragmentação intensa (C) não sobra núcleo em nenhum fragmento.

| Experimento | Saudável | Degradada | Perdida |
|---|---|---|---|
| **A** – Contínua | 72,0% | 3,6% | 24,4% |
| **B** – Fragmentada | 38,9% | 5,8% | 55,3% |
| **C** – Intensa | 0,4% | 0,9% | 98,7% |

*(fração da floresta inicial, média de 30 réplicas, t = 200)*

### 2. Evolução no tempo

![Séries temporais](resultados/fig2_series_temporais.png)

A degradação avança mais rápido quanto mais fragmentada é a paisagem. Em C a
floresta saudável cai para cerca de 20% já em t = 25 e para 7% em t = 50. Em A
a perda é bem mais lenta e vai desacelerando (a floresta saudável passa de 79%
em t = 50 para 72% em t = 200), porque o dano só ocorre na faixa de borda e o
interior permanece protegido.

### 3. Até onde o efeito de borda penetra

![Perfil de dano por distância](resultados/fig3_perfil_dano_por_distancia.png)

Em todos os cenários as células a 1–2 células da borda são praticamente todas
danificadas. Em A e B o dano diminui rapidamente com a profundidade e some por
volta de 9–10 células. Em C, porém, mesmo as células mais "internas" (5 células
da borda) estão 98% danificadas: **num fragmento pequeno, todo ponto está
perto de alguma borda**. Além disso, em uma mesma profundidade, B sofre um pouco
mais dano que A, pois fragmentos menores têm borda mais curva e recebem exposição
de vários lados.

### 4. Métricas de paisagem

![Métricas de paisagem](resultados/fig4_metricas_paisagem.png)

Com a mesma área florestal, a fragmentação aumenta muito a exposição à borda:

| Experimento | Fração de borda | Fração de núcleo | Perímetro / área |
|---|---|---|---|
| A | 17,7% | 82,3% | 0,083 |
| B | 40,8% | 59,2% | 0,200 |
| C | 85,4% | 14,6% | 0,533 |

A razão perímetro/área é um bom preditor do dano: ela cresce junto com a fragmentação, e a floresta saudável remanescente cai na mesma ordem.

---

## Análise de sensibilidade

Como os parâmetros do modelo são ilustrativos, testamos se a conclusão depende deles. Variamos cada parâmetro (`alcance_borda`, `recuperacao`, `p_borda`, `p_contagio`) um de cada vez, e também `alcance_borda` × `recuperacao` em conjunto.

![Sensibilidade um a um](resultados/fig5_sensibilidade_um_a_um.png)

![Sensibilidade em grade](resultados/fig6_sensibilidade_grade.png)

**A ordem A > B > C na floresta saudável se manteve em todas as 21 configurações testadas** (12 de 12 no teste um a um; 9 de 9 na grade). A menor diferença entre A e C foi de 0,46 em fração de floresta saudável.

O parâmetro que mais altera os valores é o `alcance_borda`: com alcance pequeno (1,5) a fragmentação intensa ainda preserva cerca de 19% da floresta, e com alcance grande (5) ela perde tudo, enquanto A preserva entre 56% e 84%.
Já `p_borda` e `p_contagio` têm efeito moderado, e `recuperacao` desloca todas as curvas para cima ou para baixo sem trocar a ordem.

---

## Interpretação

1. **Configuração importa, não só quantidade.** Com 30% de cobertura em todos  os cenários, a floresta contínua preservou 72% da vegetação saudável, a  fragmentada 39% e a intensamente fragmentada praticamente nada.
2. **O mecanismo é geométrico.** Dividir a mesma área em fragmentos menores  aumenta o perímetro total e reduz o núcleo (de 82% para 15% da floresta). Como o dano nasce nas bordas, mais borda significa mais degradação.
3. **Existe um tamanho abaixo do qual não há refúgio.** Em C, a profundidade  de penetração da borda é maior que o raio dos fragmentos, então nenhuma célula escapa. Isso sugere um limiar de tamanho de fragmento que depende do  alcance do efeito de borda.
4. **O resultado qualitativo é robusto.** A conclusão se manteve ao variar os  parâmetros; o que depende deles é a intensidade do efeito, principalmente do alcance da borda.

Do ponto de vista da conservação, o resultado reforça que preservar fragmentos grandes e contínuos tende a proteger mais biodiversidade e função ecológica do que preservar muitos fragmentos pequenos de mesma área total.

## Limitações

- Os parâmetros não foram calibrados com dados  empíricos; o modelo é   qualitativo e ilustrativo.
- O tempo é medido em passos arbitrários e a célula não tem escala espacial definida. Na floresta real, o efeito de borda costuma penetrar dezenas a centenas de metros.
- Os fragmentos são circulares e a matriz é homogênea e estática.
- Não há dispersão de sementes, fogo, relevo, corredores ecológicos nem regeneração da matriz.

## Possíveis extensões

- Calibrar `alcance_borda` com valores da literatura de efeito de borda em florestas tropicais.
- Testar fragmentos de formas irregulares e conectados por corredores.
- Variar a cobertura total (10% a 60%) para procurar um limiar de percolação.
- Incluir fogo ou desmatamento progressivo na matriz.
