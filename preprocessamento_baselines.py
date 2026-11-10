"""
Pré-processamento e modelos de referência (baselines) para a previsão
horária de chuva da ESTAÇÃO UNISC (Plataforma +Vales / Demetra).

Entrada: o arquivo dados_pivotados.csv gerado pelo inspecionar_demetra.py
para a exportação horária (1 h, "apenas média") com os sensores:
    Pluviometria, Temperatura do ar, Umidade do ar, Pressão ATM,
    Velocidade do vento, Direção do vento, Radiação Solar

Etapas:
    1. Reindexa a série em uma grade horária completa (horas ausentes = vazio).
    2. Exclui episódios de falha conhecidos (todas as variáveis).
    3. Invalida artefatos de pressão (saltos > LIMIAR_SALTO_PRESSAO hPa em 1 h
       em relação ao último valor válido) e valores fora de faixas físicas.
    4. Cria atributos: seno e cosseno da direção do vento, variação da pressão
       em 3 h e, opcionalmente, codificação cíclica da hora do dia e do mês.
    5. Monta janelas de entrada com as JANELA horas anteriores (t-JANELA+1 ... t)
       para prever a chuva da hora t+HORIZONTE. Amostras com qualquer valor
       ausente na janela ou no alvo são descartadas (nada é preenchido com zero).
    6. Divide as amostras cronologicamente pela data do alvo (sem embaralhar).
    7. Normaliza as entradas com média e desvio do conjunto de TREINO apenas.
    8. Avalia baselines: zero, persistência, média do treino e regressão linear,
       nos conjuntos de validação e teste, em todas as horas e só nas horas
       com chuva.

Convenção de tempo verificada: o carimbo marca o INÍCIO do intervalo
(o valor de 12:00 resume 12:00 a 12:55). Logo, usar dados até a hora t
para prever t+1 não vaza informação do alvo.

Uso:
    python preprocessamento_baselines.py dados_pivotados.csv
    python preprocessamento_baselines.py dados_pivotados.csv --janela 12 --com-umidade
    python preprocessamento_baselines.py dados_pivotados.csv --sem-radiacao --saida resultados

Saídas (na pasta --saida, padrão: preprocessamento_saida/):
    - relatorio_preprocessamento.txt  (o que foi excluído, amostras por conjunto)
    - resultados_baselines.csv        (métricas de cada baseline)
    - conjuntos.npz                   (X e y de treino/validação/teste já
                                       normalizados, nomes dos atributos e datas;
                                       é a entrada do script do MLP)
    - serie_limpa.csv                 (série horária após a limpeza, para conferência)

Dependências:
    pip install pandas numpy scikit-learn
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuração (ajuste aqui se as decisões mudarem)
# ---------------------------------------------------------------------------

# Nomes das colunas no dados_pivotados.csv -> nomes curtos usados no script
COLUNAS = {
    "Pluviometria (mm)": "chuva",
    "Temperatura do ar (°C)": "temp",
    "Umidade do ar (%)": "umid",
    "Pressão ATM (mBar)": "pres",
    "Velocidade do vento (km/h)": "vel",
    "Direção do vento (°)": "dir",
    "Radiação Solar (w/m²)": "rad",
}

# Episódios de falha identificados na inspeção (Seção 4.3.2): todas as
# variáveis dessas horas são descartadas. Intervalos fechados [início, fim].
EPISODIOS_FALHA = [
    ("2025-05-08 18:00", "2025-05-10 08:00"),  # pressão sem sentido físico + lacuna de 18 h
]

# Faixas físicas plausíveis (valores fora viram ausentes)
FAIXAS = {
    "chuva": (0.0, 100.0),   # mm/h; acima disso, conferir no dado bruto
    "temp": (-15.0, 50.0),   # °C
    "umid": (0.0, 100.0),    # %
    "pres": (900.0, 1100.0), # hPa (mBar)
    "vel": (0.0, 150.0),     # km/h
    "dir": (0.0, 360.0),     # graus
    "rad": (0.0, 1500.0),    # W/m²
}

LIMIAR_SALTO_PRESSAO = 10.0   # hPa em 1 h em relação ao último valor válido
REINICIO_PRESSAO_HORAS = 24   # após 24 h seguidas inválidas, aceita o novo patamar
LACUNA_REINICIO_HORAS = 3     # depois de uma lacuna maior que isso, a referência é reiniciada

# Divisão cronológica pela data do ALVO (decidida em 23/10/2026)
DIVISAO = {
    "treino": ("2024-10-01 00:00", "2026-03-31 23:00"),
    "validacao": ("2026-04-01 00:00", "2026-06-30 23:00"),
    "teste": ("2026-07-01 00:00", "2026-10-01 23:00"),
}


# ---------------------------------------------------------------------------
# Funções
# ---------------------------------------------------------------------------

def carregar(caminho):
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    if "Data" not in df.columns:
        sys.exit("Coluna 'Data' não encontrada. Use o dados_pivotados.csv do script de inspeção.")
    df["Data"] = pd.to_datetime(df["Data"])
    df = df.set_index("Data").sort_index()
    faltando = [c for c in COLUNAS if c not in df.columns]
    if faltando:
        sys.exit(f"Colunas ausentes no arquivo: {faltando}")
    df = df[list(COLUNAS)].rename(columns=COLUNAS).astype(float)
    grade = pd.date_range(df.index.min().floor("h"), df.index.max().floor("h"), freq="h")
    return df.reindex(grade)


def limpar_pressao(serie):
    """Invalida saltos > LIMIAR em relação ao último valor válido."""
    p = serie.copy()
    ultimo_valido, t_anterior = None, None
    seguidas_invalidas = 0
    invalidas = []
    for t, v in p.items():
        if np.isnan(v):
            continue
        # lacuna = tempo desde a última hora COM leitura (válida ou não)
        lacuna_longa = t_anterior is not None and (t - t_anterior) > pd.Timedelta(hours=LACUNA_REINICIO_HORAS)
        t_anterior = t
        # Reinicia a referência no início da série, depois de uma lacuna longa
        # (a pressão pode ter mudado legitimamente) ou de muitas horas inválidas.
        if ultimo_valido is None or lacuna_longa or seguidas_invalidas >= REINICIO_PRESSAO_HORAS:
            ultimo_valido, seguidas_invalidas = v, 0
            continue
        if abs(v - ultimo_valido) > LIMIAR_SALTO_PRESSAO:
            invalidas.append(t)
            seguidas_invalidas += 1
        else:
            ultimo_valido, seguidas_invalidas = v, 0
    p.loc[invalidas] = np.nan
    return p, invalidas


def limpar(df, log):
    df = df.copy()
    horas = len(df)
    log.append(f"Horas na grade: {horas} ({df.index.min()} a {df.index.max()})")
    log.append("Horas presentes por variável (antes da limpeza):")
    for c in df.columns:
        log.append(f"  - {c}: {df[c].notna().sum()}")

    for ini, fim in EPISODIOS_FALHA:
        m = (df.index >= ini) & (df.index <= fim)
        df.loc[m, :] = np.nan
        log.append(f"Episódio de falha excluído: {ini} a {fim} ({m.sum()} horas)")

    for c, (lo, hi) in FAIXAS.items():
        fora = (df[c] < lo) | (df[c] > hi)
        if fora.any():
            log.append(f"{c}: {int(fora.sum())} valores fora de [{lo}, {hi}] -> ausentes")
            for t in df.index[fora][:10]:
                log.append(f"    {t}  {df.at[t, c]:.2f}")
        df.loc[fora, c] = np.nan

    df["pres"], inval = limpar_pressao(df["pres"])
    log.append(f"Pressão: {len(inval)} horas com salto > {LIMIAR_SALTO_PRESSAO} hPa -> ausentes")
    for t in inval:
        log.append(f"    {t}")
    return df


def criar_atributos(df, usar_umidade, usar_radiacao, codif_temporal):
    f = pd.DataFrame(index=df.index)
    f["chuva"] = df["chuva"]
    f["temp"] = df["temp"]
    f["pres"] = df["pres"]
    f["dpres3"] = df["pres"] - df["pres"].shift(3)
    f["vel"] = df["vel"]
    rad_dir = np.radians(df["dir"])
    f["dir_sen"] = np.sin(rad_dir)
    f["dir_cos"] = np.cos(rad_dir)
    if usar_umidade:
        f["umid"] = df["umid"]
    if usar_radiacao:
        f["rad"] = df["rad"]
    if codif_temporal:
        h = df.index.hour
        m = df.index.month
        f["hora_sen"] = np.sin(2 * np.pi * h / 24)
        f["hora_cos"] = np.cos(2 * np.pi * h / 24)
        f["mes_sen"] = np.sin(2 * np.pi * (m - 1) / 12)
        f["mes_cos"] = np.cos(2 * np.pi * (m - 1) / 12)
    return f


def montar_janelas(f, alvo, janela, horizonte):
    """X[i] = atributos de t-janela+1 ... t (achatados); y[i] = chuva em t+horizonte."""
    valores = f.to_numpy(dtype=float)
    y_full = alvo.to_numpy(dtype=float)
    n, k = valores.shape
    nomes = [f"{c}_t-{lag}" if lag else f"{c}_t" for lag in range(janela - 1, -1, -1) for c in f.columns]
    X, y, datas_alvo, persist = [], [], [], []
    idx_chuva = list(f.columns).index("chuva")
    for t in range(janela - 1, n - horizonte):
        bloco = valores[t - janela + 1: t + 1]
        alvo_t = y_full[t + horizonte]
        if np.isnan(bloco).any() or np.isnan(alvo_t):
            continue
        X.append(bloco.reshape(-1))
        y.append(alvo_t)
        datas_alvo.append(f.index[t + horizonte])
        persist.append(bloco[-1, idx_chuva])
    return (np.array(X), np.array(y), pd.DatetimeIndex(datas_alvo), np.array(persist), nomes)


def metricas(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": r2_score(y, p) if np.var(y) > 0 else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivo", help="dados_pivotados.csv da exportação horária")
    ap.add_argument("--janela", type=int, default=6, help="horas anteriores na entrada (padrão: 6)")
    ap.add_argument("--horizonte", type=int, default=1, help="horas à frente (padrão: 1)")
    ap.add_argument("--com-umidade", action="store_true", help="inclui a umidade (padrão: fora)")
    ap.add_argument("--sem-radiacao", action="store_true", help="exclui a radiação solar")
    ap.add_argument("--sem-codificacao-temporal", action="store_true",
                    help="não inclui seno e cosseno da hora e do mês")
    ap.add_argument("--saida", default="preprocessamento_saida", help="pasta de saída")
    a = ap.parse_args()

    os.makedirs(a.saida, exist_ok=True)
    log = ["RELATÓRIO DE PRÉ-PROCESSAMENTO", "=" * 60, f"Arquivo: {a.arquivo}",
           f"Janela: {a.janela} h | Horizonte: t+{a.horizonte} h | "
           f"Umidade: {'sim' if a.com_umidade else 'não'} | "
           f"Radiação: {'não' if a.sem_radiacao else 'sim'} | "
           f"Codificação temporal: {'não' if a.sem_codificacao_temporal else 'sim'}", ""]

    df = carregar(a.arquivo)
    df = limpar(df, log)
    df.to_csv(os.path.join(a.saida, "serie_limpa.csv"), encoding="utf-8-sig")

    f = criar_atributos(df, a.com_umidade, not a.sem_radiacao, not a.sem_codificacao_temporal)
    X, y, datas, persist, nomes = montar_janelas(f, df["chuva"], a.janela, a.horizonte)
    log += ["", f"Atributos por hora ({f.shape[1]}): {', '.join(f.columns)}",
            f"Entradas por amostra: {X.shape[1]}", f"Amostras válidas: {len(y)}"]

    conj = {}
    for nome, (ini, fim) in DIVISAO.items():
        m = (datas >= ini) & (datas <= fim)
        conj[nome] = dict(X=X[m], y=y[m], datas=datas[m], persist=persist[m])
        zeros = 100 * np.mean(y[m] == 0) if m.any() else float("nan")
        log.append(f"  {nome}: {m.sum()} amostras ({ini} a {fim}) | zeros no alvo: {zeros:.1f}%")

    # Normalização ajustada SOMENTE no treino
    scaler = StandardScaler().fit(conj["treino"]["X"])
    for c in conj.values():
        c["Xn"] = scaler.transform(c["X"]) if len(c["X"]) else c["X"]

    # Baselines
    media_treino = float(conj["treino"]["y"].mean())
    lr = LinearRegression().fit(conj["treino"]["Xn"], conj["treino"]["y"])
    linhas = []
    for nome in ("validacao", "teste"):
        c = conj[nome]
        if len(c["y"]) == 0:
            continue
        previsoes = {
            "zero": np.zeros_like(c["y"]),
            "persistencia": c["persist"],
            "media_treino": np.full_like(c["y"], media_treino),
            "regressao_linear": np.clip(lr.predict(c["Xn"]), 0, None),
        }
        chuva = c["y"] > 0
        for modelo, p in previsoes.items():
            for recorte, m in (("todas_as_horas", slice(None)), ("horas_com_chuva", chuva)):
                r = metricas(c["y"][m], p[m])
                linhas.append({"conjunto": nome, "modelo": modelo, "recorte": recorte,
                               "n": int(np.sum(m) if recorte != "todas_as_horas" else len(c["y"])),
                               **{k: round(v, 4) for k, v in r.items()}})
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(a.saida, "resultados_baselines.csv"), index=False, encoding="utf-8-sig")

    np.savez(os.path.join(a.saida, "conjuntos.npz"),
             X_treino=conj["treino"]["Xn"], y_treino=conj["treino"]["y"],
             X_validacao=conj["validacao"]["Xn"], y_validacao=conj["validacao"]["y"],
             X_teste=conj["teste"]["Xn"], y_teste=conj["teste"]["y"],
             persist_validacao=conj["validacao"]["persist"], persist_teste=conj["teste"]["persist"],
             datas_treino=conj["treino"]["datas"].astype(str), datas_validacao=conj["validacao"]["datas"].astype(str),
             datas_teste=conj["teste"]["datas"].astype(str), nomes_atributos=np.array(nomes),
             scaler_media=scaler.mean_, scaler_desvio=scaler.scale_)

    log += ["", "OBSERVAÇÕES",
            "- A regra de hora válida (>= 10 de 12 registros de 5 min) ainda não é aplicada:",
            "  a exportação horária não informa quantos registros entraram em cada hora.",
            "  Ela depende da exportação de 5 min da chuva em blocos.",
            "- A regressão linear tem as previsões negativas cortadas em zero.",
            "- As janelas das primeiras amostras de validação e teste usam horas do conjunto",
            "  anterior como ENTRADA; o alvo nunca pertence a outro conjunto.",
            "", "RESULTADOS DOS BASELINES", res.to_string(index=False)]
    texto = "\n".join(log)
    with open(os.path.join(a.saida, "relatorio_preprocessamento.txt"), "w", encoding="utf-8") as fh:
        fh.write(texto)
    print(texto)


if __name__ == "__main__":
    main()