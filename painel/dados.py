"""Leitura dos resultados já salvos. O painel NÃO treina nem executa modelos."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from textos import REFERENCIAS, REF_HORAS_CHUVA, REF_HORAS_TOTAL, TOLERANCIA

# Pasta raiz do projeto (uma acima de painel/)
RAIZ = Path(__file__).resolve().parent.parent

# Nome que aparece na tela -> arquivo de previsões
MODELOS = {
    "MLP base": "mlp_saida/previsoes_base.npz",
    "MLP sem radiação": "mlp_saida/previsoes_sem_radiacao.npz",
    "MLP log(1+y)": "mlp_saida/previsoes_log1p.npz",
}
N_SEMENTES = 5


@st.cache_data
def carregar_persistencia():
    """Chuva da hora anterior (persistência), alinhada com o teste."""
    c = np.load(RAIZ / "preprocessamento_saida/conjuntos.npz", allow_pickle=True)
    return pd.Series(c["persist_teste"], index=pd.to_datetime(c["datas_teste"].astype(str)))


@st.cache_data
def carregar_previsoes(nome_modelo):
    """Tabela horária: observado, previsões de cada semente, média, mín., máx. e persistência."""
    d = np.load(RAIZ / MODELOS[nome_modelo], allow_pickle=True)
    df = pd.DataFrame({"data": pd.to_datetime(d["datas_teste"].astype(str)),
                       "observado": d["y_teste"]})
    sementes = [f"prev_semente_{i}" for i in range(N_SEMENTES)]
    for s in sementes:
        df[s] = d[s]
    df["media"] = df[sementes].mean(axis=1)
    df["minimo"] = df[sementes].min(axis=1)
    df["maximo"] = df[sementes].max(axis=1)
    persist = carregar_persistencia()
    if not (persist.index == df["data"]).all():
        raise ValueError("Datas da persistência não batem com as previsões.")
    df["persistencia"] = persist.values
    return df


@st.cache_data
def carregar_tabela_comparacao():
    return pd.read_csv(RAIZ / "resultados_tc/tabela_comparacao_teste.csv", encoding="utf-8-sig")


@st.cache_data
def carregar_curvas():
    return pd.read_csv(RAIZ / "mlp_saida/curvas_base.csv", encoding="utf-8-sig")


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def conferir_referencias():
    """Recalcula os valores do texto a partir dos arquivos.
    Devolve lista de (descrição, valor calculado, valor esperado, ok)."""
    base = carregar_previsoes("MLP base")
    tab = carregar_tabela_comparacao().set_index("modelo")
    # RMSE da MLP: calculado de cada semente e depois a média
    rmse_mlp = np.mean([rmse(base[f"prev_semente_{i}"], base["observado"])
                        for i in range(N_SEMENTES)])
    calculados = {
        "RMSE da MLP base (média de 5 sementes)": rmse_mlp,
        "RMSE da regressão linear": float(tab.loc["Regressão linear", "RMSE"]),
        # persistência recalculada direto da série, não copiada da tabela
        "RMSE da persistência": rmse(base["persistencia"], base["observado"]),
    }
    res = [(k, v, REFERENCIAS[k], abs(v - REFERENCIAS[k]) <= TOLERANCIA)
           for k, v in calculados.items()]
    n_chuva = int((base["observado"] > 0).sum())
    n_total = len(base)
    res.append(("Horas com chuva / total no teste", f"{n_chuva} / {n_total}",
                f"{REF_HORAS_CHUVA} / {REF_HORAS_TOTAL}",
                n_chuva == REF_HORAS_CHUVA and n_total == REF_HORAS_TOTAL))
    return res
