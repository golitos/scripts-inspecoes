

#!/usr/bin/env python3
"""
Inspeciona exportações do Demetra / Plataforma +Vales.

Formato esperado (uma linha por medição, várias séries no mesmo arquivo):
    Data,Equipamento,Série,Unidade,Valor,Mínimo,Máximo,Ponto cardeal
    27/09/2026 03:30:00,ESTAÇÃO UNISC,Pluviometria,mm,0.2,,,
    25/09/2026 01:25:00,ESTAÇÃO UNISC,Direção do vento,°,79.2,,,L

Uso:
    python inspecionar_demetra.py arquivo.csv
    python inspecionar_demetra.py arquivo.csv --frequencia 5min
    python inspecionar_demetra.py arquivo.xlsx --aba "ESTAÇÃO UNISC"

Por padrão, a frequência esperada é estimada automaticamente para cada série
(o intervalo mais comum entre registros consecutivos).

O script NÃO altera o arquivo original. Gera, em <pasta acima do arquivo>/inspecao_<nome do arquivo>/:
    - relatorio_inspecao.txt
    - resumo_por_serie.csv
    - intervalos_suspeitos.csv
    - valores_fora_da_faixa.csv
    - dados_ordenados.csv      (formato longo, ordenado por série e data)
    - dados_pivotados.csv      (formato largo: uma coluna por série)
    - datas_invalidas.csv      (somente se houver linhas com data ilegível)

Dependências:
    pip install pandas openpyxl
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


COLUNAS_ESPERADAS = ["Data", "Equipamento", "Série", "Unidade", "Valor", "Mínimo", "Máximo", "Ponto cardeal"]
COLUNAS_OBRIGATORIAS = ["Data", "Série", "Valor"]
CHAVES_SERIE = ["Equipamento", "Série", "Unidade"]

FORMATOS_DATA = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"]

# Faixas físicas plausíveis (heurísticas, ajuste conforme a estação). None = sem limite.
FAIXAS_PLAUSIVEIS = {
    "pluviometria": (0, None),
    "temperatura do ar": (-15, 50),
    "umidade do ar": (0, 100),
    "pressão atm": (850, 1100),
    "direção do vento": (0, 360),
    "radiação solar": (0, 1500),
}


def ler_arquivo(arquivo: Path, aba: str | None) -> tuple[pd.DataFrame, str | None]:
    sufixo = arquivo.suffix.lower()
    if sufixo == ".csv":
        # utf-8-sig cobre UTF-8 com ou sem BOM; cp1252/latin-1 cobrem exportações do Windows.
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                df = pd.read_csv(arquivo, sep=",", dtype=str, encoding=encoding, skip_blank_lines=True)
                return df, None
            except UnicodeDecodeError:
                continue
        raise ValueError("não foi possível decodificar o CSV")
    if sufixo in (".xlsx", ".xlsm", ".xls"):
        excel = pd.ExcelFile(arquivo)
        aba = aba or excel.sheet_names[0]
        if aba not in excel.sheet_names:
            raise ValueError(f"aba '{aba}' não encontrada. Abas: {excel.sheet_names}")
        return pd.read_excel(arquivo, sheet_name=aba), aba
    raise ValueError(f"extensão não suportada: {sufixo} (use .csv ou .xlsx)")


def limpar_texto(s: pd.Series) -> pd.Series:
    s = s.where(s.isna(), s.astype(str).str.strip())
    return s.mask(s == "")


def converter_datas(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    texto = limpar_texto(s)
    datas = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for formato in FORMATOS_DATA:
        faltando = datas.isna() & texto.notna()
        if not faltando.any():
            break
        datas.loc[faltando] = pd.to_datetime(texto[faltando], format=formato, errors="coerce")
    return datas


def estimar_frequencia(unicos: pd.Series) -> pd.Timedelta | None:
    diffs = unicos.diff().dropna()
    diffs = diffs[diffs > pd.Timedelta(0)]
    if diffs.empty:
        return None
    return diffs.mode().iloc[0]


def analisar_intervalos(unicos: pd.Series, freq: pd.Timedelta) -> list[dict]:
    deltas = unicos.diff()
    resultado = []
    for i in deltas.index[(deltas != freq) & deltas.notna()]:
        delta = deltas.loc[i]
        ausentes = None
        if delta > freq and delta % freq == pd.Timedelta(0):
            ausentes = int(delta / freq) - 1
        resultado.append({
            "timestamp_anterior": unicos.loc[i - 1],
            "timestamp_seguinte": unicos.loc[i],
            "diferenca": str(delta),
            "intervalos_esperados_ausentes": ausentes,
            "tipo": (
                "lacuna" if delta > freq and ausentes is not None
                else "intervalo_maior_irregular" if delta > freq
                else "intervalo_menor_que_o_esperado"
            ),
        })
    return resultado


def maior_sequencia_constante(g: pd.DataFrame):
    s = g[["Data", "Valor"]].dropna(subset=["Valor"]).reset_index(drop=True)
    if s.empty:
        return None
    blocos = (s["Valor"] != s["Valor"].shift()).cumsum()
    tamanhos = blocos.value_counts()
    trecho = s[blocos == tamanhos.idxmax()]
    return len(trecho), trecho["Valor"].iloc[0], trecho["Data"].iloc[0], trecho["Data"].iloc[-1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspeciona datas, intervalos, duplicatas e valores de uma exportação do Demetra (CSV/XLSX)."
    )
    parser.add_argument("arquivo", help="Caminho do arquivo .csv ou .xlsx")
    parser.add_argument("--aba", default=None, help="Nome da aba, apenas para XLSX (padrão: primeira aba)")
    parser.add_argument(
        "--frequencia",
        default="auto",
        help="Intervalo esperado entre registros (padrão: auto, estimado por série; exemplos: 5min, 15min, 1h)",
    )
    parser.add_argument(
        "--saida",
        default=None,
        help="Pasta onde a subpasta de saída será criada (padrão: uma pasta acima da do arquivo)",
    )
    args = parser.parse_args()

    arquivo = Path(args.arquivo).expanduser().resolve()
    if not arquivo.exists():
        print(f"ERRO: arquivo não encontrado: {arquivo}", file=sys.stderr)
        return 2

    try:
        df, aba = ler_arquivo(arquivo, args.aba)
    except Exception as exc:
        print(f"ERRO ao abrir o arquivo: {exc}", file=sys.stderr)
        return 2

    df = df.dropna(how="all")
    if df.empty:
        print("ERRO: o arquivo não contém linhas de dados.", file=sys.stderr)
        return 2

    # Normaliza nomes de coluna (ignora espaços extras e maiúsculas/minúsculas).
    df.columns = [str(c).strip() for c in df.columns]
    mapa = {c.lower(): c for c in df.columns}
    faltando = [c for c in COLUNAS_OBRIGATORIAS if c.lower() not in mapa]
    if faltando:
        print(f"ERRO: colunas obrigatórias ausentes: {faltando}. Colunas lidas: {list(df.columns)}", file=sys.stderr)
        return 2
    df = df.rename(columns={mapa[c.lower()]: c for c in COLUNAS_ESPERADAS if c.lower() in mapa})
    colunas_ausentes = [c for c in COLUNAS_ESPERADAS if c not in df.columns]
    for c in colunas_ausentes:
        df[c] = pd.NA

    freq_fixa = None
    if args.frequencia.strip().lower() != "auto":
        try:
            freq_fixa = pd.Timedelta(args.frequencia)
            if freq_fixa <= pd.Timedelta(0):
                raise ValueError("a frequência precisa ser positiva")
        except Exception as exc:
            print(f"ERRO na frequência '{args.frequencia}': {exc}", file=sys.stderr)
            return 2

    # Vazios por coluna, medidos antes de qualquer conversão.
    vazios_por_coluna = {c: int(limpar_texto(df[c]).isna().sum()) for c in df.columns}

    for c in ("Equipamento", "Série", "Unidade", "Ponto cardeal"):
        df[c] = limpar_texto(df[c])
    for c in CHAVES_SERIE:
        df[c] = df[c].fillna("(vazio)")

    df["Data_original"] = df["Data"]
    df["Data"] = converter_datas(df["Data"])

    valor_texto = limpar_texto(df["Valor"])
    df["_valor_vazio"] = valor_texto.isna()
    df["Valor"] = pd.to_numeric(valor_texto, errors="coerce")
    df["_nao_numerico"] = ~df["_valor_vazio"] & df["Valor"].isna()
    for c in ("Mínimo", "Máximo"):
        df[c] = pd.to_numeric(limpar_texto(df[c]), errors="coerce")

    nome_pasta_saida = f"inspecao_{arquivo.stem}"
    if args.saida:
        out_dir = Path(args.saida).expanduser().resolve() / nome_pasta_saida
    else:
        out_dir = arquivo.parent.parent / nome_pasta_saida
    out_dir.mkdir(parents=True, exist_ok=True)

    validos = df[df["Data"].notna()]
    invalidos = df[df["Data"].isna()]

    linhas = []
    linhas.append("RELATÓRIO DE INSPEÇÃO — DEMETRA / PLATAFORMA +VALES")
    linhas.append("=" * 58)
    linhas.append(f"Arquivo: {arquivo.name}")
    if aba:
        linhas.append(f"Aba: {aba}")
    linhas.append(f"Linhas de dados lidas: {len(df)}")
    linhas.append(f"Datas inválidas/vazias: {len(invalidos)}")
    if len(validos):
        linhas.append(f"Período geral: {validos['Data'].min()} → {validos['Data'].max()}")
    linhas.append(
        "Frequência esperada: "
        + (str(freq_fixa) if freq_fixa is not None else "automática (intervalo mais comum de cada série)")
    )
    linhas.append("")
    linhas.append("COLUNAS (vazios no arquivo original)")
    for c in COLUNAS_ESPERADAS:
        if c in colunas_ausentes:
            linhas.append(f"- {c}: AUSENTE no arquivo")
        else:
            linhas.append(f"- {c}: {vazios_por_coluna[c]} vazios de {len(df)}")
    extras = [c for c in vazios_por_coluna if c not in COLUNAS_ESPERADAS]
    for c in extras:
        linhas.append(f"- {c} (coluna não prevista): {vazios_por_coluna[c]} vazios")
    linhas.append("")

    contagem = df.groupby(CHAVES_SERIE).size()
    linhas.append(f"SÉRIES ENCONTRADAS: {len(contagem)}")
    for (equip, serie, unidade), n in contagem.items():
        linhas.append(f"- {serie} [{unidade}] — {equip}: {n} registros")
    linhas.append("")

    resumo, intervalos, fora_faixa = [], [], []

    for (equip, serie, unidade), g in df.groupby(CHAVES_SERIE, sort=True):
        identificacao = {"equipamento": equip, "serie": serie, "unidade": unidade}
        linhas.append("-" * 58)
        linhas.append(f"SÉRIE: {serie} [{unidade}] — {equip}")

        gv = g[g["Data"].notna()].sort_values("Data", kind="stable")
        datas_inv = len(g) - len(gv)
        dup_mask = gv["Data"].duplicated(keep="first")
        n_dup = int(dup_mask.sum())
        conflitantes = 0
        if n_dup:
            todos_dup = gv[gv["Data"].duplicated(keep=False)]
            conflitantes = int((todos_dup.groupby("Data")["Valor"].nunique(dropna=False) > 1).sum())
        gu = gv[~dup_mask]  # uma linha por timestamp (primeira ocorrência)
        unicos = gu["Data"].reset_index(drop=True)

        linhas.append(f"  Registros: {len(g)} | datas inválidas: {datas_inv}")
        if unicos.empty:
            linhas.append("  Nenhum timestamp válido nesta série.")
            resumo.append({**identificacao, "registros": len(g), "datas_invalidas": datas_inv})
            continue

        freq = freq_fixa if freq_fixa is not None else estimar_frequencia(unicos)
        lac = analisar_intervalos(unicos, freq) if freq is not None else []
        for item in lac:
            intervalos.append({**identificacao, **item})
        ausentes = sum(x["intervalos_esperados_ausentes"] or 0 for x in lac)
        esperados = int((unicos.iloc[-1] - unicos.iloc[0]) / freq) + 1 if freq is not None else len(unicos)
        cobertura = len(unicos) / esperados * 100 if esperados else float("nan")

        linhas.append(f"  Período: {unicos.iloc[0]} → {unicos.iloc[-1]}")
        linhas.append(
            f"  Frequência usada: {freq if freq is not None else 'n/a'}"
            + (" (estimada)" if freq_fixa is None and freq is not None else "")
        )
        linhas.append(f"  Timestamps únicos: {len(unicos)} | esperados no período: {esperados} | cobertura: {cobertura:.2f}%")
        linhas.append(f"  Timestamps duplicados (além da 1ª ocorrência): {n_dup} | com valores conflitantes: {conflitantes}")
        linhas.append(f"  Intervalos irregulares: {len(lac)} | intervalos ausentes estimados: {ausentes}")
        maiores = sorted(
            (x for x in lac if x["tipo"] != "intervalo_menor_que_o_esperado"),
            key=lambda x: x["timestamp_seguinte"] - x["timestamp_anterior"],
            reverse=True,
        )[:5]
        for x in maiores:
            linhas.append(f"    lacuna: {x['timestamp_anterior']} → {x['timestamp_seguinte']} ({x['diferenca']})")

        valores = gu["Valor"].dropna()
        vazios = int(g["_valor_vazio"].sum())
        nao_num = int(g["_nao_numerico"].sum())
        linhas.append(f"  Valores numéricos: {len(valores)} | vazios: {vazios} | não numéricos: {nao_num}")
        estat = {}
        if len(valores):
            estat = {
                "minimo": valores.min(), "maximo": valores.max(),
                "media": valores.mean(), "mediana": valores.median(),
            }
            linhas.append(
                f"  Mín: {estat['minimo']:.6g} | Máx: {estat['maximo']:.6g} | "
                f"Média: {estat['media']:.6g} | Mediana: {estat['mediana']:.6g}"
            )

        n_fora = None
        faixa = FAIXAS_PLAUSIVEIS.get(serie.lower())
        if faixa:
            lo, hi = faixa
            mask = pd.Series(False, index=gv.index)
            if lo is not None:
                mask |= gv["Valor"] < lo
            if hi is not None:
                mask |= gv["Valor"] > hi
            n_fora = int(mask.sum())
            linhas.append(f"  Fora da faixa plausível [{lo}, {hi}]: {n_fora}")
            for _, r in gv[mask].iterrows():
                fora_faixa.append({**identificacao, "data": r["Data"], "valor": r["Valor"], "faixa_min": lo, "faixa_max": hi})

        seq = maior_sequencia_constante(gu)
        if seq:
            tam, val, ini, fim = seq
            linhas.append(f"  Maior sequência de valores idênticos: {tam} registros (valor {val:.6g}, {ini} → {fim})")

        extra = {}
        if "pluviometria" in serie.lower() or "precip" in serie.lower():
            zeros = int((valores == 0).sum())
            positivos = int((valores > 0).sum())
            extra = {"zeros": zeros, "positivos": positivos, "soma": valores.sum()}
            if len(valores):
                linhas.append(
                    f"  Zeros: {zeros} ({zeros / len(valores) * 100:.2f}%) | "
                    f"positivos: {positivos} ({positivos / len(valores) * 100:.2f}%)"
                )
            linhas.append(f"  Soma dos valores (sem duplicatas): {valores.sum():.6g} {unidade}")
        if gu["Ponto cardeal"].notna().any() or "vento" in serie.lower():
            pc_vazios = int((gu["Valor"].notna() & gu["Ponto cardeal"].isna()).sum())
            extra["ponto_cardeal_vazio"] = pc_vazios
            linhas.append(f"  Valores sem ponto cardeal: {pc_vazios}")
            dist = gu["Ponto cardeal"].value_counts()
            if len(dist):
                linhas.append("  Pontos cardeais: " + ", ".join(f"{k}={v}" for k, v in dist.items()))

        resumo.append({
            **identificacao,
            "registros": len(g), "datas_invalidas": datas_inv,
            "inicio": unicos.iloc[0], "fim": unicos.iloc[-1],
            "frequencia": str(freq) if freq is not None else None,
            "timestamps_unicos": len(unicos), "timestamps_esperados": esperados,
            "cobertura_pct": round(cobertura, 2),
            "duplicados": n_dup, "duplicados_conflitantes": conflitantes,
            "intervalos_irregulares": len(lac), "intervalos_ausentes": ausentes,
            "valores_vazios": vazios, "valores_nao_numericos": nao_num,
            **estat, "fora_da_faixa": n_fora, **extra,
        })

    linhas.append("-" * 58)
    linhas.append("")
    linhas.append("OBSERVAÇÕES")
    linhas.append("- O script identifica padrões suspeitos; não determina sozinho se um valor é erro.")
    linhas.append("- Célula vazia não deve ser substituída automaticamente por zero.")
    linhas.append("- As faixas plausíveis são heurísticas; ajuste FAIXAS_PLAUSIVEIS no script se necessário.")
    linhas.append("- Confirme no Demetra se a pluviometria é acumulada por intervalo ou acumulado contínuo antes de somar.")
    linhas.append("- Em dados_pivotados.csv, célula vazia significa ausência de registro, não zero.")
    linhas.append("- A ordenação cronológica é aplicada somente aos arquivos de saída, não ao original.")

    relatorio = "\n".join(linhas)
    (out_dir / "relatorio_inspecao.txt").write_text(relatorio, encoding="utf-8")

    pd.DataFrame(resumo).to_csv(out_dir / "resumo_por_serie.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervalos, columns=[
        "equipamento", "serie", "unidade", "timestamp_anterior", "timestamp_seguinte",
        "diferenca", "intervalos_esperados_ausentes", "tipo",
    ]).to_csv(out_dir / "intervalos_suspeitos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fora_faixa, columns=[
        "equipamento", "serie", "unidade", "data", "valor", "faixa_min", "faixa_max",
    ]).to_csv(out_dir / "valores_fora_da_faixa.csv", index=False, encoding="utf-8-sig")

    internas = ["_valor_vazio", "_nao_numerico", "Data_original"]
    ordenados = validos.sort_values(CHAVES_SERIE + ["Data"], kind="stable").drop(columns=internas)
    ordenados.to_csv(out_dir / "dados_ordenados.csv", index=False, encoding="utf-8-sig")

    if len(invalidos):
        invalidos.drop(columns=["_valor_vazio", "_nao_numerico"]).to_csv(
            out_dir / "datas_invalidas.csv", index=False, encoding="utf-8-sig"
        )

    # Formato largo: uma coluna por série; duplicatas resolvidas pela primeira ocorrência.
    base = validos.drop_duplicates(subset=CHAVES_SERIE + ["Data"], keep="first").copy()
    base["coluna"] = base["Série"] + " (" + base["Unidade"] + ")"
    if base["Equipamento"].nunique() > 1:
        base["coluna"] = base["Equipamento"] + " | " + base["coluna"]
    largo = base.pivot(index="Data", columns="coluna", values="Valor")
    com_pc = base[base["Ponto cardeal"].notna()]
    if not com_pc.empty:
        pc = com_pc.pivot(index="Data", columns="coluna", values="Ponto cardeal")
        pc.columns = [f"{c} - ponto cardeal" for c in pc.columns]
        largo = largo.join(pc, how="left")
    largo = largo.sort_index()
    largo.columns.name = None
    largo.reset_index().to_csv(out_dir / "dados_pivotados.csv", index=False, encoding="utf-8-sig")

    print(relatorio)
    print("\nArquivos gerados em:", out_dir)
    for nome in sorted(p.name for p in out_dir.iterdir()):
        print(f"- {nome}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

