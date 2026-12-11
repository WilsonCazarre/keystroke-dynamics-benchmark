"""Benchmark de Keystroke Dynamics (CMU DSL-StrongPasswordData).

Executa os 3 cenários experimentais e salva em resultados/:
  - tabela_consolidada.csv : EER médio, desvio padrão e latência por cenário/modelo
  - eer_por_usuario.csv    : EER e latência de cada usuário (base dos boxplots)
  - det_media.csv          : curva DET média (FRR média por FAR) por cenário/modelo
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

ARQUIVO_DADOS = "DSL-StrongPasswordData.csv"
PASTA_RESULTADOS = "resultados"
GRADE_FAR = np.linspace(0.0, 1.0, 1001)  # grade comum para a média das curvas DET

MODELOS = ["Manhattan", "OneClassSVM", "IsolationForest", "Autoencoder (MLP)"]

CENARIOS = [
    {"nome": "1. Baseline (200 treino | 31 feats)", "qtd_treino": 200, "filtro": None},
    {"nome": "2. Poucos Dados (50 treino | 31 feats)", "qtd_treino": 50, "filtro": None},
    {"nome": "3. Apenas Hold-Time (200 treino | 11 feats)", "qtd_treino": 200, "filtro": "H."},
]


def carregar_dados(caminho=ARQUIVO_DADOS):
    if not os.path.exists(caminho):
        raise FileNotFoundError(
            f"Coloque o arquivo {caminho} na pasta do projeto."
        )
    return pd.read_csv(caminho)


def calcular_eer(y_true, y_scores):
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    try:
        eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    except ValueError:
        fnr = 1 - tpr
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    return eer * 100


def curva_frr(y_true, y_scores):
    """FRR interpolada na grade comum de FAR (para média vertical das curvas DET)."""
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    return 1.0 - np.interp(GRADE_FAR, fpr, tpr)


def pontuar_modelos(X_train_sc, X_test, n_feats):
    """Retorna {modelo: (scores, tempo_ms_por_amostra)}. Score maior = mais genuíno."""
    n = len(X_test)
    saida = {}

    # 1. Distância de Manhattan Escalada
    t0 = time.perf_counter()
    media = np.mean(X_train_sc, axis=0)
    scores = -np.sum(np.abs(X_test - media), axis=1)
    saida["Manhattan"] = (scores, (time.perf_counter() - t0) / n * 1000)

    # 2. One-Class SVM
    ocsvm = OneClassSVM(kernel="rbf", gamma="auto", nu=0.1).fit(X_train_sc)
    t0 = time.perf_counter()
    scores = ocsvm.decision_function(X_test)
    saida["OneClassSVM"] = (scores, (time.perf_counter() - t0) / n * 1000)

    # 3. Isolation Forest
    iso = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
    iso.fit(X_train_sc)
    t0 = time.perf_counter()
    scores = iso.decision_function(X_test)
    saida["IsolationForest"] = (scores, (time.perf_counter() - t0) / n * 1000)

    # 4. Autoencoder (MLP)
    ae = MLPRegressor(
        hidden_layer_sizes=(max(4, n_feats // 2),), max_iter=300, random_state=42
    ).fit(X_train_sc, X_train_sc)
    t0 = time.perf_counter()
    rec = ae.predict(X_test)
    scores = -np.mean((X_test - rec) ** 2, axis=1)
    saida["Autoencoder (MLP)"] = (scores, (time.perf_counter() - t0) / n * 1000)

    return saida


def executar_experimento(df, nome_cenario, qtd_treino=200, filtro_colunas=None):
    todas = df.columns[3:]
    cols = [c for c in todas if c.startswith(filtro_colunas)] if filtro_colunas else list(todas)

    linhas = []
    frr_acum = {m: [] for m in MODELOS}

    barra = tqdm(df["subject"].unique(), desc=nome_cenario, unit="usuário")
    for alvo in barra:
        dados_alvo = df[df["subject"] == alvo][cols].values

        # Split temporal e simulação de ataques
        X_train = dados_alvo[:qtd_treino]
        X_test_gen = dados_alvo[200:]
        X_test_imp = df[df["subject"] != alvo].groupby("subject").head(5)[cols].values

        # Normalização sem vazamento
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test = scaler.transform(np.vstack([X_test_gen, X_test_imp]))
        y_test = np.concatenate([np.ones(len(X_test_gen)), np.zeros(len(X_test_imp))])

        for modelo, (scores, t_ms) in pontuar_modelos(X_train_sc, X_test, len(cols)).items():
            linhas.append({
                "Cenário": nome_cenario,
                "Modelo": modelo,
                "Usuário": alvo,
                "EER (%)": calcular_eer(y_test, scores),
                "Latência (ms/login)": t_ms,
            })
            frr_acum[modelo].append(curva_frr(y_test, scores))

        barra.set_postfix({"Atual": alvo})

    por_usuario = pd.DataFrame(linhas)
    det = pd.concat(
        [
            pd.DataFrame({
                "Cenário": nome_cenario,
                "Modelo": m,
                "FAR (%)": GRADE_FAR * 100,
                "FRR (%)": np.mean(frr_acum[m], axis=0) * 100,
            })
            for m in MODELOS
        ],
        ignore_index=True,
    )
    return por_usuario, det


def resumir(por_usuario):
    resumo = (
        por_usuario.groupby(["Cenário", "Modelo"], sort=False)
        .agg(
            **{
                "EER Médio (%)": ("EER (%)", "mean"),
                # ddof=0 mantém o mesmo critério de np.std usado na versão original
                "Desvio Padrão (%)": ("EER (%)", lambda s: np.std(s)),
                "Latência (ms/login)": ("Latência (ms/login)", "mean"),
            }
        )
        .reset_index()
    )
    resumo["EER Médio (%)"] = resumo["EER Médio (%)"].round(2)
    resumo["Desvio Padrão (%)"] = resumo["Desvio Padrão (%)"].round(2)
    resumo["Latência (ms/login)"] = resumo["Latência (ms/login)"].round(4)
    return resumo


def main():
    df = carregar_dados()
    print(f"Dataset carregado: {df['subject'].nunique()} usuários | {len(df)} amostras\n")

    todos_usuarios, todas_det = [], []
    for c in CENARIOS:
        pu, det = executar_experimento(df, c["nome"], c["qtd_treino"], c["filtro"])
        todos_usuarios.append(pu)
        todas_det.append(det)

    por_usuario = pd.concat(todos_usuarios, ignore_index=True)
    det = pd.concat(todas_det, ignore_index=True)
    tabela = resumir(por_usuario)

    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    por_usuario.to_csv(os.path.join(PASTA_RESULTADOS, "eer_por_usuario.csv"), index=False)
    det.to_csv(os.path.join(PASTA_RESULTADOS, "det_media.csv"), index=False)
    tabela.to_csv(os.path.join(PASTA_RESULTADOS, "tabela_consolidada.csv"), index=False)

    print("\n================ RESULTADOS CONSOLIDADOS ================")
    print(tabela.to_string(index=False))
    print(f"\nResultados salvos em {PASTA_RESULTADOS}/")


if __name__ == "__main__":
    main()
