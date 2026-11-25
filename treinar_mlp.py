#!/usr/bin/env python3
"""
treinar_mlp.py - Treino e avaliação do MLP

Lê o conjuntos.npz gerado por preprocessamento_baselines.py (entradas já
normalizadas com média e desvio do treino) e treina um perceptron multicamadas
para prever a chuva da hora seguinte (t+1) a partir das 6 horas anteriores.

Modos
    teste-rapido   1 treino, para conferir a instalação e medir o tempo
    grade          48 configurações x 5 sementes (retoma de onde parou)
    final          5 sementes da configuração vencedora (ou de --config)

Exemplos
    python treinar_mlp.py teste-rapido
    python treinar_mlp.py grade
    python treinar_mlp.py final --rotulo base
    python treinar_mlp.py final --alvo log1p --rotulo log1p
    python treinar_mlp.py final --conjuntos preprocessamento_sem_radiacao/conjuntos.npz --rotulo sem_radiacao

    (para a variante sem radiação, gere antes o conjunto com:
     python preprocessamento_baselines.py dados_pivotados.csv --sem-radiacao --saida preprocessamento_sem_radiacao)

Saídas (pasta mlp_saida por padrão)
    resultados_<rotulo>.csv   uma linha por treino (métricas na validação e no teste)
    relatorio_<rotulo>.txt    resumo legível, com comparação com os baselines
    ranking_grade.csv         médias por configuração (só no modo grade)
    previsoes_<rotulo>.npz    previsões no teste por semente (só no modo final)

Requisitos: numpy, pandas, torch.
"""

import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração (ajuste aqui se as decisões mudarem)
# ---------------------------------------------------------------------------

GRADE = {
    "camadas": [1, 2],
    "neuronios": [16, 32, 64],
    "lr": [1e-3, 1e-4],
    "dropout": [0.0, 0.2],
    "lote": [64, 256],
}
MAX_EPOCAS = 200
PACIENCIA = 20
CONFIG_TESTE = {"camadas": 2, "neuronios": 32, "lr": 1e-3, "dropout": 0.0, "lote": 64}
LIMITE_LOG = 8.0  # trava o expoente ao converter log(1+y) de volta, para evitar overflow


# ---------------------------------------------------------------------------
# Funções auxiliares (não dependem do PyTorch)
# ---------------------------------------------------------------------------

def id_config(c):
    return f"L{c['camadas']}_N{c['neuronios']}_lr{c['lr']:g}_d{c['dropout']:g}_b{c['lote']}"


def configs_da_grade():
    chaves = list(GRADE)
    return [dict(zip(chaves, v)) for v in itertools.product(*(GRADE[k] for k in chaves))]


def transformar(y, alvo):
    return np.log1p(y) if alvo == "log1p" else y


def inverter(z, alvo):
    """Volta para mm e corta valores negativos em zero."""
    p = np.expm1(np.minimum(z, LIMITE_LOG)) if alvo == "log1p" else z
    return np.clip(p, 0.0, None)


def _metricas(y, p):
    erro = y - p
    mae = float(np.mean(np.abs(erro)))
    rmse = float(np.sqrt(np.mean(erro ** 2)))
    var = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(erro ** 2) / var) if var > 0 else float("nan")
    return mae, rmse, r2


def metricas_conjunto(prefixo, y, p):
    """Métricas em todas as horas e só nas horas com chuva (y > 0)."""
    mae, rmse, r2 = _metricas(y, p)
    saida = {f"{prefixo}_MAE": mae, f"{prefixo}_RMSE": rmse, f"{prefixo}_R2": r2}
    chuva = y > 0
    if chuva.any():
        mae, rmse, r2 = _metricas(y[chuva], p[chuva])
    else:
        mae = rmse = r2 = float("nan")
    saida.update({f"{prefixo}_MAE_chuva": mae, f"{prefixo}_RMSE_chuva": rmse, f"{prefixo}_R2_chuva": r2})
    return saida


def carregar_dados(caminho):
    if not os.path.exists(caminho):
        sys.exit(f"Arquivo não encontrado: {caminho}\n"
                 "Rode antes o preprocessamento_baselines.py (ele gera o conjuntos.npz).")
    # allow_pickle: o preprocessamento_baselines.py grava as datas como arrays de objetos
    d = np.load(caminho, allow_pickle=True)
    dados = {}
    for k in d.files:
        a = d[k]
        dados[k] = a.astype(str) if a.dtype == object else a
    for k in ("X_treino", "y_treino", "X_validacao", "y_validacao", "X_teste", "y_teste"):
        if k not in dados:
            sys.exit(f"Chave ausente no {caminho}: {k}")
        dados[k] = dados[k].astype(np.float64 if k.startswith("y_") else np.float32)
    return dados


def resumo_dados(dados):
    linhas = []
    for nome in ("treino", "validacao", "teste"):
        y = dados[f"y_{nome}"]
        linhas.append(f"  {nome}: {len(y)} amostras, {dados[f'X_{nome}'].shape[1]} entradas, "
                      f"{100 * np.mean(y == 0):.1f}% de zeros no alvo")
    return "\n".join(linhas)


def ler_baselines(caminho_npz):
    p = os.path.join(os.path.dirname(os.path.abspath(caminho_npz)), "resultados_baselines.csv")
    if os.path.exists(p):
        return pd.read_csv(p, encoding="utf-8-sig")
    return None


def texto_baselines(base, conjunto="teste"):
    if base is None:
        return "(resultados_baselines.csv não encontrado ao lado do conjuntos.npz)"
    b = base[base["conjunto"] == conjunto]
    return b.to_string(index=False)


# ---------------------------------------------------------------------------
# Treino (PyTorch)
# ---------------------------------------------------------------------------

def treinar_uma(config, semente, dados, alvo, dispositivo, historico=None):
    """Treina uma rede e devolve (previsão_val_em_escala_do_alvo, previsão_teste, info)."""
    import torch
    from torch import nn

    torch.manual_seed(semente)
    np.random.seed(semente)
    dev = torch.device(dispositivo)

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=dev)

    Xtr, Xva, Xte = (tensor(dados[f"X_{n}"]) for n in ("treino", "validacao", "teste"))
    ytr = tensor(transformar(dados["y_treino"], alvo)).unsqueeze(1)
    yva = tensor(transformar(dados["y_validacao"], alvo)).unsqueeze(1)

    camadas, d = [], Xtr.shape[1]
    for _ in range(config["camadas"]):
        camadas += [nn.Linear(d, config["neuronios"]), nn.ReLU()]
        if config["dropout"] > 0:
            camadas.append(nn.Dropout(config["dropout"]))
        d = config["neuronios"]
    camadas.append(nn.Linear(d, 1))
    modelo = nn.Sequential(*camadas).to(dev)

    otim = torch.optim.Adam(modelo.parameters(), lr=config["lr"])
    perda = nn.MSELoss()
    gerador = torch.Generator()
    gerador.manual_seed(semente)

    n, lote = Xtr.shape[0], config["lote"]
    melhor, melhor_epoca, estado, sem_melhora = float("inf"), 0, None, 0
    epoca = 0
    for epoca in range(1, MAX_EPOCAS + 1):
        modelo.train()
        ordem = torch.randperm(n, generator=gerador).to(dev)
        for i in range(0, n, lote):
            idx = ordem[i:i + lote]
            otim.zero_grad(set_to_none=True)
            perda(modelo(Xtr[idx]), ytr[idx]).backward()
            otim.step()
        modelo.eval()
        with torch.no_grad():
            lv = perda(modelo(Xva), yva).item()
            if historico is not None:
                # avaliação em modo eval: não usa o gerador aleatório, então o treino não muda
                historico.append((epoca, perda(modelo(Xtr), ytr).item(), lv))
        if lv < melhor - 1e-9:
            melhor, melhor_epoca, sem_melhora = lv, epoca, 0
            estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= PACIENCIA:
                break

    modelo.load_state_dict(estado)
    modelo.eval()
    with torch.no_grad():
        pv = modelo(Xva).cpu().numpy().ravel().astype(np.float64)
        pt = modelo(Xte).cpu().numpy().ravel().astype(np.float64)
    return pv, pt, {"epocas": epoca, "melhor_epoca": melhor_epoca, "perda_val": melhor}


def executar_uma(config, semente, dados, alvo, dispositivo, historico=None):
    t0 = time.time()
    pv, pt, info = treinar_uma(config, semente, dados, alvo, dispositivo, historico)
    tempo = time.time() - t0
    pv_mm, pt_mm = inverter(pv, alvo), inverter(pt, alvo)
    linha = {"alvo": alvo, "id_config": id_config(config), **config, "semente": semente,
             "epocas": info["epocas"], "melhor_epoca": info["melhor_epoca"], "tempo_s": round(tempo, 1)}
    linha.update(metricas_conjunto("val", dados["y_validacao"], pv_mm))
    linha.update(metricas_conjunto("teste", dados["y_teste"], pt_mm))
    return linha, pt_mm


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------

def caminho_resultados(saida, rotulo):
    return os.path.join(saida, f"resultados_{rotulo}.csv")


def concluidos(caminho):
    if not os.path.exists(caminho):
        return set()
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    return set(zip(df["id_config"], df["semente"]))


def anexar(caminho, linha):
    df = pd.DataFrame([linha])
    novo = not os.path.exists(caminho)
    df.to_csv(caminho, mode="a", header=novo, index=False, encoding="utf-8-sig")


def ranking(df):
    cols = ["val_RMSE", "val_MAE", "val_R2", "teste_RMSE", "teste_MAE", "teste_R2", "epocas", "tempo_s"]
    g = df.groupby("id_config")[cols].mean()
    g["val_RMSE_dp"] = df.groupby("id_config")["val_RMSE"].std()
    g["sementes"] = df.groupby("id_config")["semente"].count()
    return g.sort_values("val_RMSE")


def melhor_config(saida):
    p = caminho_resultados(saida, "grade")
    if not os.path.exists(p):
        sys.exit(f"{p} não existe. Rode o modo 'grade' antes, ou informe --config.")
    df = pd.read_csv(p, encoding="utf-8-sig")
    r = ranking(df)
    return r.index[0], len(df)


def config_por_id(cid):
    for c in configs_da_grade():
        if id_config(c) == cid:
            return c
    sys.exit(f"Configuração desconhecida: {cid}\nExemplo de formato: {id_config(CONFIG_TESTE)}")


def media_dp(df, colunas):
    linhas = []
    for c in colunas:
        linhas.append({"métrica": c, "média": df[c].mean(), "desvio": df[c].std(), "mín": df[c].min(), "máx": df[c].max()})
    return pd.DataFrame(linhas).round(4).to_string(index=False)


def escrever_relatorio(saida, rotulo, cabecalho, corpo):
    texto = "\n".join(cabecalho + [""] + corpo)
    with open(os.path.join(saida, f"relatorio_{rotulo}.txt"), "w", encoding="utf-8") as fh:
        fh.write(texto)
    print("\n" + texto)


# ---------------------------------------------------------------------------
# Modos
# ---------------------------------------------------------------------------

def modo_teste_rapido(a, dados):
    t0 = time.time()
    linha, _ = executar_uma(CONFIG_TESTE, 0, dados, a.alvo, a.dispositivo)
    total = time.time() - t0
    print(f"\nConfiguração: {linha['id_config']} | alvo: {a.alvo} | dispositivo: {a.dispositivo}")
    print(f"Épocas treinadas: {linha['epocas']} (melhor: {linha['melhor_epoca']}) | tempo: {total:.1f} s")
    for k in ("val_MAE", "val_RMSE", "val_R2", "teste_MAE", "teste_RMSE", "teste_R2",
              "teste_MAE_chuva", "teste_RMSE_chuva", "teste_R2_chuva"):
        print(f"  {k}: {linha[k]:.4f}")
    n_grade = len(configs_da_grade()) * a.sementes
    print(f"\nEstimativa grosseira da grade ({n_grade} treinos): ~{n_grade * total / 60:.0f} min "
          "(esta configuração usa lote 64, que é o caso mais lento; metade da grade usa lote 256).")
    print("\nBaselines no teste (para comparar):")
    print(texto_baselines(ler_baselines(a.conjuntos)))


def modo_grade(a, dados):
    rotulo = a.rotulo or "grade"
    caminho = caminho_resultados(a.saida, rotulo)
    configs = configs_da_grade()
    if a.limite_config:
        configs = configs[:a.limite_config]
    sementes = list(range(a.sementes))
    feitos = concluidos(caminho)
    total = len(configs) * len(sementes)
    print(f"\nGrade: {len(configs)} configurações x {len(sementes)} sementes = {total} treinos "
          f"({len(feitos)} já concluídos em {caminho})")
    t_ini, n_novos = time.time(), 0
    for ci, c in enumerate(configs, 1):
        for s in sementes:
            if (id_config(c), s) in feitos:
                continue
            linha, _ = executar_uma(c, s, dados, a.alvo, a.dispositivo)
            anexar(caminho, linha)
            n_novos += 1
            decorrido = (time.time() - t_ini) / 60
            restantes = total - len(feitos) - n_novos
            eta = decorrido / n_novos * restantes
            print(f"[{ci}/{len(configs)}] {id_config(c)} semente {s}: val RMSE {linha['val_RMSE']:.4f} mm, "
                  f"{linha['epocas']} épocas, {linha['tempo_s']} s | restam ~{eta:.0f} min")
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    r = ranking(df)
    r.round(4).to_csv(os.path.join(a.saida, "ranking_grade.csv"), encoding="utf-8-sig")
    top = r.head(10).round(4)[["val_RMSE", "val_RMSE_dp", "val_MAE", "val_R2", "epocas", "sementes"]]
    cab = ["RELATÓRIO DA GRADE DE HIPERPARÂMETROS", "=" * 60,
           f"Treinos: {len(df)} | alvo: {a.alvo} | seleção: menor RMSE de validação em mm (média das sementes)",
           f"Melhor configuração: {r.index[0]}", "", "Dados:", resumo_dados(dados)]
    corpo = ["10 melhores configurações (validação):", top.to_string(),
             "", "Melhor configuração no teste (só para reportar; não participou da escolha):",
             media_dp(df[df["id_config"] == r.index[0]], ["teste_MAE", "teste_RMSE", "teste_R2",
                                                          "teste_MAE_chuva", "teste_RMSE_chuva", "teste_R2_chuva"]),
             "", "Baselines no teste:", texto_baselines(ler_baselines(a.conjuntos))]
    escrever_relatorio(a.saida, rotulo, cab, corpo)


def modo_final(a, dados):
    rotulo = a.rotulo or f"final_{a.alvo}"
    if a.config:
        cid = a.config
        config_por_id(cid)
    else:
        cid, _ = melhor_config(a.saida)
    config = config_por_id(cid)
    caminho = caminho_resultados(a.saida, rotulo)
    feitos = concluidos(caminho)
    previsoes = {}
    print(f"\nFinal '{rotulo}': configuração {cid} | alvo {a.alvo} | {a.sementes} sementes")
    for s in range(a.sementes):
        if (cid, s) in feitos:
            print(f"  semente {s}: já concluída, pulando (as previsões dela não entram no .npz)")
            continue
        linha, pt = executar_uma(config, s, dados, a.alvo, a.dispositivo)
        anexar(caminho, linha)
        previsoes[f"prev_semente_{s}"] = pt
        print(f"  semente {s}: val RMSE {linha['val_RMSE']:.4f} | teste RMSE {linha['teste_RMSE']:.4f} mm | "
              f"{linha['epocas']} épocas | {linha['tempo_s']} s")
    if previsoes:
        np.savez(os.path.join(a.saida, f"previsoes_{rotulo}.npz"),
                 datas_teste=dados.get("datas_teste", np.array([])), y_teste=dados["y_teste"], **previsoes)
    df = pd.read_csv(caminho, encoding="utf-8-sig")
    cols = ["val_MAE", "val_RMSE", "val_R2", "teste_MAE", "teste_RMSE", "teste_R2",
            "teste_MAE_chuva", "teste_RMSE_chuva", "teste_R2_chuva"]
    cab = ["RELATÓRIO FINAL", "=" * 60, f"Rótulo: {rotulo} | alvo: {a.alvo} | configuração: {cid}",
           f"Conjunto de dados: {a.conjuntos}", f"Sementes: {len(df)}", "", "Dados:", resumo_dados(dados)]
    corpo = ["Média e desvio entre as sementes:", media_dp(df, cols),
             "", "Baselines no teste:", texto_baselines(ler_baselines(a.conjuntos))]
    escrever_relatorio(a.saida, rotulo, cab, corpo)


def modo_curvas(a, dados):
    """Retreina a configuração final registrando o MSE de treino e de validação por época.
    Não altera os CSVs nem as previsões já gravadas; confere se as métricas batem com resultados_<rotulo>.csv."""
    rotulo = a.rotulo or "base"
    cid = a.config or melhor_config(a.saida)[0]
    config = config_por_id(cid)
    ref = pd.read_csv(caminho_resultados(a.saida, rotulo), encoding="utf-8-sig")
    linhas, difs = [], []
    print(f"\nCurvas de aprendizado: {cid} | alvo {a.alvo} | comparando com resultados_{rotulo}.csv")
    for s in range(a.sementes):
        hist = []
        linha, _ = executar_uma(config, s, dados, a.alvo, a.dispositivo, hist)
        r = ref[ref.semente == s].iloc[0]
        dif = max(abs(linha[c] - r[c]) for c in ("val_RMSE", "teste_RMSE", "teste_MAE"))
        difs.append(dif)
        linhas += [{"semente": s, "epoca": e, "mse_treino": tr, "mse_validacao": va,
                    "melhor_epoca": linha["melhor_epoca"]} for e, tr, va in hist]
        print(f"  semente {s}: {linha['epocas']} épocas (melhor {linha['melhor_epoca']}; antes {int(r.melhor_epoca)}) | "
              f"teste RMSE {linha['teste_RMSE']:.4f} (antes {r.teste_RMSE:.4f}) | maior diferença {dif:.2e}")
    destino = os.path.join(a.saida, f"curvas_{rotulo}.csv")
    pd.DataFrame(linhas).to_csv(destino, index=False, encoding="utf-8-sig")
    ok = max(difs) < 1e-6
    print(f"\nGravado: {destino}")
    print("CONFERÊNCIA: as métricas batem com as do TC." if ok else
          "ATENÇÃO: as métricas diferem das do TC; as curvas não são exatamente dos mesmos modelos.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modo", choices=["teste-rapido", "grade", "final", "curvas"])
    ap.add_argument("--conjuntos", default=os.path.join("preprocessamento_saida", "conjuntos.npz"),
                    help="conjuntos.npz do pré-processamento")
    ap.add_argument("--saida", default="mlp_saida", help="pasta de saída")
    ap.add_argument("--alvo", choices=["mm", "log1p"], default="mm",
                    help="escala do alvo no treino (padrão: mm); a avaliação é sempre em mm")
    ap.add_argument("--rotulo", default=None, help="nome da rodada nos arquivos de saída")
    ap.add_argument("--config", default=None, help="id da configuração (modo final); padrão: a melhor da grade")
    ap.add_argument("--sementes", type=int, default=5, help="número de sementes (padrão: 5)")
    ap.add_argument("--dispositivo", default="cpu", help="cpu (padrão) ou cuda")
    ap.add_argument("--limite-config", type=int, default=None, help="só para testes: usa as N primeiras configurações")
    a = ap.parse_args()

    os.makedirs(a.saida, exist_ok=True)
    dados = carregar_dados(a.conjuntos)
    print("Dados carregados:\n" + resumo_dados(dados))
    {"teste-rapido": modo_teste_rapido, "grade": modo_grade, "final": modo_final, "curvas": modo_curvas}[a.modo](a, dados)


if __name__ == "__main__":
    main()