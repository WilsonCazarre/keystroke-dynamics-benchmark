"""Testes estatísticos pareados (por usuário) sobre resultados/eer_por_usuario.csv.

Salva em resultados/:
  - wilcoxon.csv     : testes de Wilcoxon entre modelos e entre cenários
  - equivalencia.csv : Isolation Forest − Manhattan por cenário (e, no hold time,
                       os pares com o One-Class SVM), com IC por bootstrap e
                       teste de equivalência TOST (margem ±1 p.p.)
"""

import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import t as dist_t
from scipy.stats import wilcoxon

PASTA = "resultados"
MARGEM_PP = 1.0  # margem de equivalência (p.p.), definida após a análise inicial
N_BOOTSTRAP = 10_000
SEMENTE = 42


def bootstrap_ic(d, nivel, rng_semente=SEMENTE, n=N_BOOTSTRAP):
    """IC percentil da média de d, reamostrando usuários com reposição."""
    rng = np.random.default_rng(rng_semente)
    medias = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    alfa = (1 - nivel) / 2
    return np.quantile(medias, [alfa, 1 - alfa])


def tost_pareado(d, margem=MARGEM_PP):
    """TOST com teste t pareado: H0 é |média| >= margem. Retorna (p_inf, p_sup)."""
    n = len(d)
    ep = d.std(ddof=1) / np.sqrt(n)
    p_inf = dist_t.sf((d.mean() + margem) / ep, n - 1)   # H0: média <= −margem
    p_sup = dist_t.cdf((d.mean() - margem) / ep, n - 1)  # H0: média >= +margem
    return p_inf, p_sup


def equivalencia(tab):
    """IF − MAN em todos os cenários; no hold time, também os pares com o OC-SVM."""
    pares = []
    for c in tab:
        pares.append((c, "IsolationForest", "Manhattan"))
    hold = [c for c in tab if c.startswith("3.")][0]
    pares += [(hold, "Manhattan", "OneClassSVM"), (hold, "IsolationForest", "OneClassSVM")]

    linhas = []
    for c, a, b in pares:
        q = tab[c]
        d = (q[a] - q[b]).values
        ic95 = bootstrap_ic(d, 0.95)
        ic90 = bootstrap_ic(d, 0.90)
        p_inf, p_sup = tost_pareado(d)
        linhas.append({
            "Cenário": c,
            "Par (A − B)": f"{a} − {b}",
            "Δ médio A−B (p.p.)": d.mean(),
            "IC95% inf": ic95[0], "IC95% sup": ic95[1],
            "IC90% inf": ic90[0], "IC90% sup": ic90[1],
            "TOST p (H0: Δ<=−1)": p_inf,
            "TOST p (H0: Δ>=+1)": p_sup,
            "TOST p": max(p_inf, p_sup),
            "Equivalente (±1 p.p.)": bool(max(p_inf, p_sup) < 0.05),
            "IC90% dentro da margem": bool(ic90[0] > -MARGEM_PP and ic90[1] < MARGEM_PP),
        })
    return pd.DataFrame(linhas)


def main():
    pu = pd.read_csv(os.path.join(PASTA, "eer_por_usuario.csv"))
    tab = {
        c: pu[pu["Cenário"] == c].pivot(index="Usuário", columns="Modelo", values="EER (%)")
        for c in pu["Cenário"].unique()
    }
    cenarios = list(tab)
    linhas = []

    # Modelo contra modelo, dentro de cada cenário
    for c, q in tab.items():
        for a, b in itertools.combinations(q.columns, 2):
            linhas.append({
                "Comparação": "entre modelos", "Cenário": c, "A": a, "B": b,
                "Δ médio B−A (p.p.)": (q[b] - q[a]).mean(),
                "p-valor": wilcoxon(q[a], q[b]).pvalue,
            })

    # Baseline contra os outros cenários, para cada modelo
    base = tab[cenarios[0]]
    for c in cenarios[1:]:
        for m in base.columns:
            linhas.append({
                "Comparação": "entre cenários", "Cenário": f"{cenarios[0]} → {c}",
                "A": m, "B": m,
                "Δ médio B−A (p.p.)": (tab[c][m] - base[m]).mean(),
                "p-valor": wilcoxon(base[m], tab[c][m]).pvalue,
                "Usuários que pioraram": int((tab[c][m] > base[m]).sum()),
            })

    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(PASTA, "wilcoxon.csv"), index=False)
    eq = equivalencia(tab)
    eq.to_csv(os.path.join(PASTA, "equivalencia.csv"), index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(df.round(4).to_string(index=False))
        print("\n=== Equivalência (TOST, margem ±1 p.p.) ===")
        print(eq.round(4).T.to_string(header=False))


if __name__ == "__main__":
    main()
