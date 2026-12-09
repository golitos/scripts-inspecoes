"""Painel de demonstração do TC: previsão de chuva horária com MLP (estação UNISC).

Rodar a partir da raiz do projeto:  streamlit run painel/app.py
O painel só LÊ resultados já salvos; nenhum modelo é treinado ou executado.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # permite importar os módulos de painel/
from dados import (MODELOS, N_SEMENTES, carregar_curvas, carregar_previsoes,
                   carregar_tabela_comparacao, conferir_referencias)
from textos import AVISO, CLASSES_CHUVA, classe_chuva, descricao_classes, num, pct

st.set_page_config(page_title="Previsão de chuva – TC", layout="wide")

# ---------------------------------------------------------------------------
# Elementos comuns a todas as telas
# ---------------------------------------------------------------------------
st.warning(AVISO, icon="⚠️")  # aviso visível no topo de todas as telas

# Conferência dos valores do texto do TC (feita ao abrir o painel)
conferencia = conferir_referencias()
if not all(ok for *_, ok in conferencia):
    st.error("Atenção: alguns valores calculados a partir dos arquivos não batem com os do texto do TC.")
    for desc, calc, esperado, ok in conferencia:
        if not ok:
            calc_txt = num(calc, 4) if isinstance(calc, float) else calc
            esp_txt = num(esperado, 4) if isinstance(esperado, float) else esperado
            st.write(f"- {desc}: calculado {calc_txt}, esperado {esp_txt}")

TELAS = ["Início", "Replay da chuva", "Quanto dá para confiar", "Desempenho"]
tela = st.sidebar.radio("Navegação", TELAS)
st.sidebar.caption(AVISO)
with st.sidebar.expander("Conferência dos dados"):
    for desc, calc, esperado, ok in conferencia:
        calc_txt = num(calc, 4) if isinstance(calc, float) else calc
        st.write(f"{'✅' if ok else '❌'} {desc}: {calc_txt}")

base = carregar_previsoes("MLP base")
inicio_teste, fim_teste = base["data"].min(), base["data"].max()


def com_quebras(df, coluna_data="data"):
    """Insere uma linha vazia (NaN) onde há lacuna maior que 1 hora,
    para que o gráfico de linha não ligue pontos separados."""
    df = df.sort_values(coluna_data).reset_index(drop=True)
    lacuna = df[coluna_data].diff() > pd.Timedelta(hours=1)
    vazios = df.loc[lacuna, [coluna_data]].copy()
    vazios[coluna_data] = vazios[coluna_data] - pd.Timedelta(minutes=30)
    return pd.concat([df, vazios]).sort_values(coluna_data).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tela 1 – Início
# ---------------------------------------------------------------------------
if tela == "Início":
    st.title("Previsão de chuva para a próxima hora")
    st.markdown(
        "Este trabalho de conclusão de curso testa se um programa de computador consegue "
        "**prever quanta chuva vai cair na próxima hora** usando as medições da hora atual e "
        "das horas anteriores (chuva, temperatura, pressão e sua variação em 3 horas, velocidade "
        "e direção do vento e radiação solar), além da hora do dia e do mês.\n\n"
        "O programa é uma **rede neural** (do tipo MLP), que aprende padrões a partir de exemplos "
        "do passado. Ela foi treinada com dados antigos e depois avaliada em um período que "
        "**nunca viu** durante o treino, para medir se acerta em situações novas.\n\n"
        "Os resultados são comparados com regras simples, como \"vai chover o mesmo que choveu "
        "na última hora\" (persistência), para saber se a rede neural traz algum ganho."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Estação", "UNISC – Santa Cruz do Sul")
    c2.metric("Período de teste",
              f"{inicio_teste:%d/%m/%Y} a {fim_teste:%d/%m/%Y}")
    n_chuva = int((base["observado"] > 0).sum())
    c3.metric("Horas avaliadas", f"{num(len(base), 0)} ({n_chuva} com chuva)")
    st.caption("Dados da estação UNISC da Plataforma +Vales. Chuva medida em mm por hora.")
    st.subheader("Como navegar")
    st.markdown(
        "- **Replay da chuva**: escolha alguns dias do teste e compare, hora a hora, "
        "o que foi previsto com o que choveu.\n"
        "- **Quanto dá para confiar**: frases curtas sobre onde a previsão acerta e onde erra.\n"
        "- **Desempenho**: a tabela de comparação entre os modelos e as curvas de aprendizado.\n\n"
        "Use o menu à esquerda para trocar de tela."
    )

# ---------------------------------------------------------------------------
# Tela 2 – Replay da chuva
# ---------------------------------------------------------------------------
elif tela == "Replay da chuva":
    st.title("Replay da chuva")
    c1, c2, c3 = st.columns([2, 1, 1])
    padrao_ini = max(pd.Timestamp("2026-07-21").date(), inicio_teste.date())
    padrao_fim = min(pd.Timestamp("2026-07-29").date(), fim_teste.date())
    periodo = c1.date_input("Período", value=(padrao_ini, padrao_fim),
                            min_value=inicio_teste.date(), max_value=fim_teste.date(),
                            format="DD/MM/YYYY")
    modelo = c2.selectbox("Modelo", list(MODELOS))
    mostrar_persist = c3.checkbox("Mostrar persistência", value=False,
                                  help="Persistência: prever que vai chover o mesmo que choveu na hora anterior.")

    if not isinstance(periodo, tuple) or len(periodo) != 2:
        st.info("Escolha a data inicial e a data final.")
        st.stop()

    df = carregar_previsoes(modelo)
    ini, fim = pd.Timestamp(periodo[0]), pd.Timestamp(periodo[1]) + pd.Timedelta(hours=23)
    trecho = df[(df["data"] >= ini) & (df["data"] <= fim)]
    if trecho.empty:
        st.info("Não há dados neste período.")
        st.stop()

    linhas = com_quebras(trecho)  # versão com quebras nas lacunas, só para as linhas
    fig = go.Figure()
    fig.add_bar(x=trecho["data"], y=trecho["observado"], name="Chuva observada",
                marker_color="#4a90d9")
    # Faixa mínimo–máximo entre as 5 sementes (preenchida entre as duas linhas)
    fig.add_scatter(x=linhas["data"], y=linhas["maximo"], mode="lines", line_width=0,
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=linhas["data"], y=linhas["minimo"], mode="lines", line_width=0,
                    fill="tonexty", fillcolor="rgba(230,120,30,0.25)",
                    name=f"Faixa entre as {N_SEMENTES} sementes", hoverinfo="skip")
    fig.add_scatter(x=linhas["data"], y=linhas["media"], mode="lines",
                    line=dict(color="#d9620b", width=2), name="Previsão (média das sementes)")
    if mostrar_persist:
        fig.add_scatter(x=linhas["data"], y=linhas["persistencia"], mode="lines",
                        line=dict(color="gray", dash="dot"), name="Persistência")
    fig.update_layout(yaxis_title="Chuva (mm por hora)", xaxis_title="Data e hora",
                      separators=",.", hovermode="x unified", height=450,
                      legend=dict(orientation="h", y=1.1))

    # Controle deslizante de hora e cartão com previsto x observado
    horas = trecho["data"].tolist()
    hora = st.select_slider("Hora", options=horas, value=horas[0],
                            format_func=lambda d: d.strftime("%d/%m %H:00"))
    fig.add_vline(x=hora, line_dash="dash", line_color="black")
    st.plotly_chart(fig, width="stretch")

    linha = trecho[trecho["data"] == hora].iloc[0]
    prev, obs = linha["media"], linha["observado"]
    st.info(f"**{hora:%d/%m/%Y}** — Previsto para {hora:%H}:00: **{num(prev, 1)} mm** "
            f"({classe_chuva(prev)})  |  Choveu: **{num(obs, 1)} mm** ({classe_chuva(obs)})")
    st.caption(f"Classes ilustrativas usadas no cartão — {descricao_classes()}. "
               "Linhas não ligam horas separadas por lacunas de mais de 1 hora nos dados.")

# ---------------------------------------------------------------------------
# Tela 3 – Quanto dá para confiar
# ---------------------------------------------------------------------------
elif tela == "Quanto dá para confiar":
    st.title("Quanto dá para confiar")
    modelo = st.selectbox("Modelo", list(MODELOS))
    df = carregar_previsoes(modelo)
    obs, prev, anterior = df["observado"], df["media"], df["persistencia"]
    lim_chuva = CLASSES_CHUVA[1][1]  # limite de "sem chuva" (0,2 mm/h)
    st.caption(f"Todas as frases usam a previsão média das {N_SEMENTES} sementes "
               f"no período de teste inteiro ({num(len(df), 0)} horas).")

    # 1) Horas secas
    secas = obs == 0
    st.subheader("Nas horas sem chuva")
    st.write(f"Nas **{num(secas.sum(), 0)} horas** em que não choveu, o modelo previu em média "
             f"**{num(prev[secas].mean())} mm**. Em {pct((prev[secas] >= lim_chuva).mean())} "
             f"delas ele previu {num(lim_chuva, 1)} mm ou mais (um \"alarme falso\" de chuva fraca).")

    # 2) Início da chuva: choveu agora, mas não na hora anterior
    comeco = (obs > 0) & (anterior == 0)
    st.subheader("Na hora em que a chuva começa")
    st.write(f"Nas **{num(comeco.sum(), 0)} horas** em que a chuva começou (sem chuva na hora "
             f"anterior), choveu em média **{num(obs[comeco].mean())} mm** e o modelo previu "
             f"**{num(prev[comeco].mean())} mm**. Ele indicou {num(lim_chuva, 1)} mm ou mais em "
             f"{pct((prev[comeco] >= lim_chuva).mean())} desses casos, mas, em média, "
             "previu bem menos do que choveu: o início da chuva é difícil de antecipar.")

    # 3) Fim da chuva: choveu na hora anterior, mas não agora
    fim = (obs == 0) & (anterior > 0)
    st.subheader("Na hora em que a chuva para")
    st.write(f"Nas **{num(fim.sum(), 0)} horas** em que a chuva parou, o modelo ainda previu em "
             f"média **{num(prev[fim].mean())} mm** (a chuva da hora anterior era de "
             f"{num(anterior[fim].mean())} mm em média). Ele tende a \"continuar\" a chuva.")

    # 4) Chuvas fortes: subestimação
    st.subheader("Nas horas de chuva mais forte")
    for lim in (5, 10):
        m = obs > lim
        if m.sum() == 0:
            st.write(f"Não houve horas com mais de {lim} mm no teste.")
            continue
        razao = prev[m].mean() / obs[m].mean()
        st.write(f"Nas **{num(m.sum(), 0)} horas** com mais de {lim} mm, choveu em média "
                 f"**{num(obs[m].mean(), 1)} mm** e o modelo previu **{num(prev[m].mean(), 1)} mm**, "
                 f"ou seja, cerca de {pct(razao)} do que caiu.")

    # 5) Atraso: a previsão se parece mais com a hora anterior do que com a hora prevista?
    st.subheader("O modelo está \"atrasado\"?")
    c_ant = np.corrcoef(prev, anterior)[0, 1]
    c_obs = np.corrcoef(prev, obs)[0, 1]
    st.write(f"Considerando as **{num(len(df), 0)} horas**, a correlação da previsão com a chuva "
             f"**da hora anterior** é {num(c_ant)}, e com a chuva **da hora prevista** é "
             f"{num(c_obs)}. " +
             ("Como a primeira é maior, a previsão se parece mais com o que já choveu: "
              "na prática, ela reage com cerca de 1 hora de atraso."
              if c_ant > c_obs else
              "A previsão acompanha mais a hora prevista do que a anterior."))
    st.caption("Correlação vai de −1 a 1; quanto mais perto de 1, mais as duas séries sobem e descem juntas.")

# ---------------------------------------------------------------------------
# Tela 4 – Desempenho
# ---------------------------------------------------------------------------
elif tela == "Desempenho":
    st.title("Desempenho no período de teste")
    tab = carregar_tabela_comparacao()

    def com_dp(media, dp, casas=4):
        """'valor ± desvio' quando há variação entre sementes."""
        return num(media, casas) if dp == 0 else f"{num(media, casas)} ± {num(dp, casas)}"

    exibir = pd.DataFrame({
        "Modelo": tab["modelo"],
        "MAE (mm)": [com_dp(m, d) for m, d in zip(tab["MAE"], tab["MAE_dp"])],
        "RMSE (mm)": [com_dp(m, d) for m, d in zip(tab["RMSE"], tab["RMSE_dp"])],
        "R²": [com_dp(m, d) for m, d in zip(tab["R2"], tab["R2_dp"])],
        "RMSE só horas com chuva (mm)": [com_dp(m, d) for m, d in zip(tab["RMSE_chuva"], tab["RMSE_chuva_dp"])],
    })
    st.dataframe(exibir, hide_index=True, width="stretch")
    st.caption("Para as MLPs, o valor é a média de 5 sementes ± desvio padrão.")

    zero = tab.set_index("modelo").loc["Previsão zero"]
    st.subheader("Como ler a tabela")
    st.markdown(
        "- **MAE** (erro absoluto médio): em média, quantos mm a previsão erra por hora. Menor é melhor.\n"
        "- **RMSE** (raiz do erro quadrático médio): parecido com o MAE, mas pesa muito mais os "
        "erros grandes, como errar uma chuva forte. Menor é melhor. Foi a métrica principal do trabalho.\n"
        "- **R²**: quanto da variação da chuva o modelo explica. 1 seria perfeito; 0 equivale a "
        "prever sempre a média; negativo é pior que isso.\n\n"
        f"**Por que \"Previsão zero\" tem MAE baixo ({num(zero['MAE'], 2)} mm)?** "
        f"Na maior parte das horas não chove, então quem sempre diz \"zero\" acerta todas essas horas. "
        f"Mas ele erra todas as chuvas, e por isso o RMSE ({num(zero['RMSE'], 2)} mm) e o R² "
        f"({num(zero['R2'], 2)}) são ruins. É por isso que o MAE sozinho engana em dados de chuva."
    )

    st.subheader("Curvas de aprendizado (MLP base)")
    curvas = carregar_curvas()
    fig = go.Figure()
    cores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for s, g in curvas.groupby("semente"):
        cor = cores[int(s) % len(cores)]
        fig.add_scatter(x=g["epoca"], y=g["mse_treino"], mode="lines", line=dict(color=cor, dash="dot"),
                        name=f"Semente {s} – treino", legendgroup=str(s))
        fig.add_scatter(x=g["epoca"], y=g["mse_validacao"], mode="lines", line=dict(color=cor),
                        name=f"Semente {s} – validação", legendgroup=str(s))
        melhor = int(g["melhor_epoca"].iloc[0])
        ponto = g[g["epoca"] == melhor]
        fig.add_scatter(x=ponto["epoca"], y=ponto["mse_validacao"], mode="markers",
                        marker=dict(color=cor, size=11, symbol="star"),
                        name=f"Semente {s} – melhor época ({melhor})", legendgroup=str(s))
    fig.update_layout(xaxis_title="Época (passada completa pelos dados de treino)",
                      yaxis_title="Erro quadrático médio (MSE)", separators=",.", height=480)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "Linhas pontilhadas: erro nos dados de **treino**; linhas cheias: erro nos dados de "
        "**validação**, que o modelo não usa para aprender. A estrela marca a época com menor "
        "erro de validação, que é a versão do modelo guardada. Depois dela o erro de treino "
        "continua caindo, mas o de validação não melhora: o modelo começaria a \"decorar\" o "
        "treino em vez de aprender padrões úteis."
    )
