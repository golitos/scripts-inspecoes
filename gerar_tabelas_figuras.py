# -*- coding: utf-8 -*-
"""Gera tabelas e figuras dos resultados da MLP (4.5 a 4.7 do TC).
Le mlp_saida/ e preprocessamento_saida/ e grava em resultados_tc/."""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
VIRG = FuncFormatter(lambda v, _: (f"{v:.4f}".rstrip("0").rstrip(".") if v % 1 else f"{v:.0f}").replace(".", ","))

SAIDA = "resultados_tc"
os.makedirs(SAIDA, exist_ok=True)
CINZA, AZUL, LARANJA = "#8c8c8c", "#1f5f99", "#d9822b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 220})

def virgula(x, n=4):
    return f"{x:.{n}f}".replace(".", ",")

# ---------- Tabela 1: comparacao no teste ----------
base = pd.read_csv("preprocessamento_saida/resultados_baselines.csv", encoding="utf-8-sig")
bt = base[base.conjunto == "teste"]
def linha_base(modelo, rotulo):
    t = bt[bt.modelo == modelo].set_index("recorte")
    a, c = t.loc["todas_as_horas"], t.loc["horas_com_chuva"]
    return dict(modelo=rotulo, MAE=a.MAE, MAE_dp=0, RMSE=a.RMSE, RMSE_dp=0, R2=a.R2, R2_dp=0,
                MAE_chuva=c.MAE, RMSE_chuva=c.RMSE, RMSE_chuva_dp=0, R2_chuva=c.R2)
def linha_mlp(rotulo, arq):
    d = pd.read_csv(f"mlp_saida/{arq}", encoding="utf-8-sig")
    m, s = d.mean(numeric_only=True), d.std(numeric_only=True, ddof=1)
    return dict(modelo=rotulo, MAE=m.teste_MAE, MAE_dp=s.teste_MAE, RMSE=m.teste_RMSE, RMSE_dp=s.teste_RMSE,
                R2=m.teste_R2, R2_dp=s.teste_R2, MAE_chuva=m.teste_MAE_chuva, RMSE_chuva=m.teste_RMSE_chuva,
                RMSE_chuva_dp=s.teste_RMSE_chuva, R2_chuva=m.teste_R2_chuva)
linhas = [linha_base("zero", "Previsão zero"), linha_base("persistencia", "Persistência"),
          linha_base("media_treino", "Média do treino"), linha_base("regressao_linear", "Regressão linear"),
          linha_mlp("MLP (base)", "resultados_base.csv"),
          linha_mlp("MLP sem radiação", "resultados_sem_radiacao.csv"),
          linha_mlp("MLP log(1+y)", "resultados_log1p.csv")]
t1 = pd.DataFrame(linhas)
t1.to_csv(f"{SAIDA}/tabela_comparacao_teste.csv", index=False, encoding="utf-8-sig")

def fmt(v, dp, n=4):
    return virgula(v, n) if dp == 0 else f"{virgula(v, n)} ± {virgula(dp, n)}"
md = ["| Modelo | MAE | RMSE | R² | RMSE (horas com chuva) | R² (horas com chuva) |", "|---|---|---|---|---|---|"]
for r in linhas:
    md.append(f"| {r['modelo']} | {fmt(r['MAE'], r['MAE_dp'])} | {fmt(r['RMSE'], r['RMSE_dp'])} | "
              f"{fmt(r['R2'], r['R2_dp'])} | {fmt(r['RMSE_chuva'], r['RMSE_chuva_dp'])} | {virgula(r['R2_chuva'])} |")
open(f"{SAIDA}/tabela_comparacao_teste.md", "w", encoding="utf-8").write("\n".join(md) + "\n")

# ---------- Tabela 2: 10 melhores configuracoes ----------
rk = pd.read_csv("mlp_saida/ranking_grade.csv", encoding="utf-8-sig").head(10).copy()
rk.to_csv(f"{SAIDA}/tabela_top10_grade.csv", index=False, encoding="utf-8-sig")
md = ["| Posição | Configuração | RMSE val. (mm) | Desvio | MAE val. (mm) | RMSE teste (mm) |", "|---|---|---|---|---|---|"]
for i, r in enumerate(rk.itertuples(), 1):
    md.append(f"| {i} | {r.id_config} | {virgula(r.val_RMSE)} | {virgula(r.val_RMSE_dp)} | {virgula(r.val_MAE)} | {virgula(r.teste_RMSE)} |")
open(f"{SAIDA}/tabela_top10_grade.md", "w", encoding="utf-8").write("\n".join(md) + "\n")

# ---------- Figura 1: comparacao de RMSE ----------
fig, eixos = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=False)
nomes = [r["modelo"] for r in linhas]
cores = [CINZA] * 4 + [AZUL] * 3
for ax, col, dp, tit in [(eixos[0], "RMSE", "RMSE_dp", "Todas as horas"),
                         (eixos[1], "RMSE_chuva", "RMSE_chuva_dp", "Horas com chuva")]:
    v = [r[col] for r in linhas]; e = [r[dp] for r in linhas]
    ax.barh(range(len(v)), v, xerr=e, color=cores, error_kw={"lw": 1})
    for i, (x, err) in enumerate(zip(v, e)):
        ax.text(x + err + 0.03, i, virgula(x, 3), va="center", fontsize=8)
    ax.set_yticks(range(len(v)))
    ax.set_yticklabels(nomes if ax is eixos[0] else [""] * len(v))
    ax.invert_yaxis(); ax.set_title(tit, fontsize=9); ax.set_xlabel("RMSE no teste (mm/h)")
    ax.set_xlim(0, (max(v) + max(e)) * 1.2)
for ax in eixos: ax.xaxis.set_major_formatter(VIRG)
fig.tight_layout(); fig.savefig(f"{SAIDA}/figura_comparacao_rmse.png"); plt.close(fig)

# ---------- Figura 2: top-10 da grade ----------
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ids = list(rk.id_config)
ax.errorbar(rk.val_RMSE, range(10), xerr=rk.val_RMSE_dp, fmt="o", color=AZUL, capsize=3)
ax.axvline(0.9577, color=LARANJA, ls="--", lw=1)
ax.text(0.9574, 9.45, "regressão linear (0,9577) ", color=LARANJA, fontsize=8, va="center", ha="right")
ax.set_yticks(range(10)); ax.set_yticklabels(ids, fontsize=7.5); ax.set_ylim(9.8, -0.6)
ax.set_xlabel("RMSE de validação (mm/h), média ± desvio entre 5 sementes")
ax.xaxis.set_major_formatter(VIRG)
fig.tight_layout(); fig.savefig(f"{SAIDA}/figura_top10_grade.png"); plt.close(fig)

# ---------- Figuras 3 e 4 e diagnostico ----------
def carregar(n):
    d = np.load(f"mlp_saida/previsoes_{n}.npz", allow_pickle=True)
    P = np.stack([d[f"prev_semente_{i}"] for i in range(5)])
    return d["datas_teste"].astype(str), d["y_teste"], P
datas, y, Pb = carregar("base")
_, _, Pl = carregar("log1p")
pb, pl = Pb.mean(0), Pl.mean(0)

fig, eixos = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True)
chuva = y > 0
lim = max(y.max(), pb.max(), pl.max()) * 1.05
for ax, p, tit in [(eixos[0], pb, "MLP (base)"), (eixos[1], pl, "MLP log(1+y)")]:
    ax.scatter(y[chuva], p[chuva], s=9, alpha=0.5, color=AZUL, edgecolors="none")
    ax.plot([0, lim], [0, lim], color=CINZA, ls="--", lw=1)
    ax.set_title(tit, fontsize=9); ax.set_xlabel("Observado (mm/h)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
eixos[0].set_ylabel("Previsto (mm/h), média das 5 sementes")
fig.tight_layout(); fig.savefig(f"{SAIDA}/figura_observado_previsto.png"); plt.close(fig)

dt = pd.to_datetime(pd.Series(datas))
soma = pd.Series(y).rolling(168, min_periods=168).sum()
fim = int(soma.idxmax()); ini = fim - 167
sl = slice(ini, fim + 1)
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.bar(dt[sl], y[sl], width=1 / 24 * 0.9, color=CINZA, label="Observado")
# quebra a linha onde faltam horas (sem ligar trechos separados por lacunas)
tt = dt[sl].reset_index(drop=True)
ax.plot(tt, np.where(tt.diff() > pd.Timedelta(hours=1), np.nan, pb[sl]), color=AZUL, lw=1.2, label="MLP (base)")
ax.set_ylabel("Chuva (mm/h)"); ax.legend(frameon=False, fontsize=8)
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
ax.yaxis.set_major_formatter(VIRG)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(f"{SAIDA}/figura_serie_teste.png"); plt.close(fig)

with open(f"{SAIDA}/diagnostico.txt", "w", encoding="utf-8") as f:
    f.write(f"Janela da figura da serie: {dt[ini]} a {dt[fim]} (chuva total {y[sl].sum():.1f} mm)\n")
    f.write(f"Teste: n={len(y)}, horas com chuva={int(chuva.sum())}, max observado={y.max():.2f} mm/h, "
            f"max previsto base={pb.max():.2f}, max previsto log1p={pl.max():.2f}\n")
    f.write(f"Media observada={y.mean():.4f}; media prevista base={pb.mean():.4f}; log1p={pl.mean():.4f}\n\n")
    f.write("Faixa obs (mm/h) |   n | media obs | media prev base | media prev log1p\n")
    for a, b in [(0, 0), (0.0001, 1), (1, 5), (5, 10), (10, 1e9)]:
        m = (y == 0) if b == 0 else ((y > a) & (y <= b)) if a < 1 else ((y > a) & (y <= b))
        if m.sum():
            f.write(f"{('0' if b == 0 else f'({a:g}, {b:g}]'):>16} | {int(m.sum()):3d} | {y[m].mean():9.3f} | "
                    f"{pb[m].mean():15.3f} | {pl[m].mean():16.3f}\n")
    top = rk
    f.write(f"\nTop-10 grade: RMSE val {top.val_RMSE.min():.4f} a {top.val_RMSE.max():.4f}; "
            f"RMSE teste {top.teste_RMSE.min():.4f} a {top.teste_RMSE.max():.4f}\n")
print("ok")

# ---------- Figura: curvas de aprendizado (modo "curvas" do treinar_mlp.py) ----------
caminho_curvas = "mlp_saida/curvas_base.csv"
if os.path.exists(caminho_curvas):
    cv = pd.read_csv(caminho_curvas, encoding="utf-8-sig")
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, col, tit, cor in [(eixos[0], "mse_treino", "Treino", CINZA), (eixos[1], "mse_validacao", "Validação", AZUL)]:
        for s, g in cv.groupby("semente"):
            ax.plot(g.epoca, g[col], color=cor, lw=1, alpha=0.8)
            m = int(g.melhor_epoca.iloc[0])
            v = g.loc[g.epoca == m, col].iloc[0]
            ax.plot(m, v, "o", color=LARANJA, ms=4, zorder=3)
        ax.set_title(tit, fontsize=9); ax.set_xlabel("Época")
        ax.yaxis.set_major_formatter(VIRG)
    eixos[0].set_ylabel("Erro quadrático médio (mm²)")
    eixos[1].set_ylabel("Erro quadrático médio (mm²)")
    eixos[1].plot([], [], "o", color=LARANJA, ms=4, label="época com menor erro de validação")
    eixos[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{SAIDA}/figura_curvas_aprendizado.png"); plt.close(fig)
    print("curvas ok")
