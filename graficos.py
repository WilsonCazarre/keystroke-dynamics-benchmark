"""Gera as figuras do relatório a partir de resultados/ (rode main.py antes).

Saída em latex/figuras/ (PNG, 300 DPI):
  grafico1_comparacao_cenarios.png  EER médio ± desvio por cenário e modelo
  grafico2_boxplot_usuarios.png     distribuição do EER entre os 51 usuários
  grafico3_det_e_tradeoff.png       curva DET média (baseline) e EER × latência
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PASTA_RESULTADOS = "resultados"
PASTA_FIGURAS = os.path.join("latex", "figuras")
DPI = 300

MODELOS = ["Manhattan", "OneClassSVM", "IsolationForest", "Autoencoder (MLP)"]
ROTULOS = {
    "Manhattan": "Manhattan Escalada",
    "OneClassSVM": "One-Class SVM",
    "IsolationForest": "Isolation Forest",
    "Autoencoder (MLP)": "Autoencoder (MLP)",
}
# Paleta Okabe-Ito (segura para daltonismo)
CORES = {
    "Manhattan": "#0072B2",
    "OneClassSVM": "#E69F00",
    "IsolationForest": "#009E73",
    "Autoencoder (MLP)": "#CC79A7",
}
ROTULO_CENARIO = {
    "1. Baseline (200 treino | 31 feats)": "Baseline\n(200 amostras, 31 atrib.)",
    "2. Poucos Dados (50 treino | 31 feats)": "Poucos dados\n(50 amostras, 31 atrib.)",
    "3. Apenas Hold-Time (200 treino | 11 feats)": "Apenas Hold-Time\n(200 amostras, 11 atrib.)",
}
CENARIO_BASE = "1. Baseline (200 treino | 31 feats)"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
})


def grafico1(pu):
    cenarios = list(ROTULO_CENARIO)
    largura = 0.2
    x = np.arange(len(cenarios))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for i, m in enumerate(MODELOS):
        sub = pu[pu["Modelo"] == m].groupby("Cenário")["EER (%)"]
        medias = sub.mean().reindex(cenarios).values
        desvios = sub.std(ddof=0).reindex(cenarios).values
        pos = x + (i - 1.5) * largura
        ax.bar(pos, medias, largura, yerr=desvios, capsize=2, color=CORES[m],
               label=ROTULOS[m], error_kw={"linewidth": 0.7, "alpha": 0.6})
        for p, v in zip(pos, medias):
            ax.text(p, 0.8, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=6, color="white", fontweight="bold")
    ax.set_xticks(x, [ROTULO_CENARIO[c] for c in cenarios])
    ax.set_ylabel("EER médio (%)")
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIGURAS, "grafico1_comparacao_cenarios.png"), dpi=DPI)
    plt.close(fig)


def grafico2(pu):
    cenarios = list(ROTULO_CENARIO)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    for ax, c in zip(axes, cenarios):
        dados = [pu[(pu["Cenário"] == c) & (pu["Modelo"] == m)]["EER (%)"].values
                 for m in MODELOS]
        bp = ax.boxplot(dados, patch_artist=True, widths=0.6,
                        medianprops={"color": "black", "linewidth": 1},
                        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.6})
        for patch, m in zip(bp["boxes"], MODELOS):
            patch.set_facecolor(CORES[m])
            patch.set_alpha(0.8)
        ax.set_title(ROTULO_CENARIO[c], fontsize=8)
        ax.set_xticks(range(1, 5), ["MAN", "OCSVM", "IF", "AE"], fontsize=7.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("EER por usuário (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIGURAS, "grafico2_boxplot_usuarios.png"), dpi=DPI)
    plt.close(fig)


def grafico3(pu, det):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1))

    # (a) Curva DET média no cenário baseline
    base = det[det["Cenário"] == CENARIO_BASE]
    for m in MODELOS:
        d = base[base["Modelo"] == m]
        ax1.plot(d["FAR (%)"], d["FRR (%)"], color=CORES[m], linewidth=1.3,
                 label=ROTULOS[m])
    ax1.plot([0, 40], [0, 40], "k--", linewidth=0.8, label="FAR = FRR")
    ax1.set_xlim(0, 40)
    ax1.set_ylim(0, 40)
    ax1.set_aspect("equal")
    ax1.set_xlabel("FAR (%)")
    ax1.set_ylabel("FRR (%)")
    ax1.set_title("(a) Curva DET média, baseline", fontsize=8.5)
    ax1.legend(fontsize=6.5, loc="upper right", frameon=True, facecolor="white",
               edgecolor="none", framealpha=0.95)

    # (b) EER × latência no baseline
    pb = pu[pu["Cenário"] == CENARIO_BASE].groupby("Modelo")
    eer = pb["EER (%)"].mean()
    lat_us = pb["Latência (ms/login)"].mean() * 1000  # microssegundos
    for m in MODELOS:
        ax2.scatter(lat_us[m], eer[m], s=60, color=CORES[m], zorder=3,
                    edgecolor="black", linewidth=0.5)
        ax2.annotate(ROTULOS[m], (lat_us[m], eer[m]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=7)
    ax2.set_xscale("log")
    ax2.set_xlabel("Latência de inferência (µs/login, escala log)")
    ax2.set_ylabel("EER médio (%)")
    ax2.set_ylim(eer.min() - 1, eer.max() + 1.2)
    ax2.set_xlim(lat_us.min() / 3, lat_us.max() * 3)
    ax2.set_title("(b) Precisão × custo, baseline", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIGURAS, "grafico3_det_e_tradeoff.png"), dpi=DPI)
    plt.close(fig)


def main():
    pu = pd.read_csv(os.path.join(PASTA_RESULTADOS, "eer_por_usuario.csv"))
    det = pd.read_csv(os.path.join(PASTA_RESULTADOS, "det_media.csv"))
    os.makedirs(PASTA_FIGURAS, exist_ok=True)
    grafico1(pu)
    grafico2(pu)
    grafico3(pu, det)
    print(f"Figuras salvas em {PASTA_FIGURAS}/")


if __name__ == "__main__":
    main()
