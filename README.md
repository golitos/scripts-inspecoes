# Previsão pluviométrica com redes neurais (dados da Plataforma +Vales)

Código do Trabalho de Conclusão de Curso "Aplicação de redes neurais artificiais para previsão
pluviométrica com dados da Plataforma +Vales" (Ciência da Computação, UNISC).

O objetivo é prever a chuva da hora seguinte (t+1) na ESTAÇÃO UNISC a partir das 6 horas anteriores
de chuva, temperatura, pressão, vento, radiação solar e codificação cíclica de hora e mês, com um
perceptron multicamadas (MLP), comparado a baselines (zero, persistência, média e regressão linear).

## Scripts

| Arquivo | O que faz |
| --- | --- |
| `inspecionar_demetra.py` | Lê as exportações do Demetra (CSV ou XLSX), estima a frequência, aponta lacunas, valores fora da faixa e gera `dados_pivotados.csv` |
| `preprocessamento_baselines.py` | Limpeza, janelas de 6 h, divisão cronológica, normalização (ajustada no treino), baselines. Gera `conjuntos.npz` |
| `treinar_mlp.py` | Treino e avaliação do MLP em PyTorch: teste rápido, grade de hiperparâmetros e treinos finais (variantes log(1+y) e sem radiação) |

## Como rodar

```powershell
pip install -r requirements.txt

# 1. Pré-processamento e baselines (gera preprocessamento_saida\conjuntos.npz)
python preprocessamento_baselines.py inspecao_estacao-unisc-all-sensors-2y\dados_pivotados.csv

# 2. MLP
python treinar_mlp.py teste-rapido      # um treino, confere a instalação e mede o tempo
python treinar_mlp.py grade             # 48 configurações x 5 sementes (retoma se for interrompido)
python treinar_mlp.py final --rotulo base
python treinar_mlp.py final --alvo log1p --rotulo log1p

# Variante sem radiação solar
python preprocessamento_baselines.py inspecao_estacao-unisc-all-sensors-2y\dados_pivotados.csv --sem-radiacao --saida preprocessamento_sem_radiacao
python treinar_mlp.py final --conjuntos preprocessamento_sem_radiacao\conjuntos.npz --rotulo sem_radiacao
```

Os resultados vão para `mlp_saida/` (`resultados_*.csv` com uma linha por treino e
`relatorio_*.txt` com o resumo). O conjunto de teste não participa da escolha da configuração.

## Dados

Os dados exportados da Plataforma +Vales não estão neste repositório. Eles ficam na pasta do
projeto no Drive (pasta "10 - Apêndices"), junto com os relatórios de inspeção.

## Reprodutibilidade

- Python 3.14.3, NumPy 2.4.4, pandas 3.0.6, scikit-learn 1.9.1, PyTorch 2.15.0 (CPU).
- Todos os resultados do TC foram gerados na mesma máquina (CPU, AMD Ryzen 9 5900X). Rodar em
  outra máquina deve dar números muito próximos, mas não idênticos: o PyTorch não garante resultados
  bit a bit entre CPUs, sistemas ou versões diferentes. Por isso, não misture rodadas de máquinas
  diferentes no mesmo `resultados_*.csv`.

## Painel de demonstração

O painel em `painel/` apresenta os resultados do TC para quem não é da área de computação:
replay da chuva prevista e observada no período de teste, frases sobre onde o modelo acerta e
erra, a tabela de comparação e as curvas de aprendizado. Ele só lê os arquivos já salvos em
`mlp_saida/`, `preprocessamento_saida/` e `resultados_tc/`: não treina nem executa modelos. Ao
abrir, confere se os valores principais do texto (RMSE e número de horas com chuva) batem com os
arquivos e avisa se não baterem.

Para rodar, a partir da raiz do projeto:

```
pip install -r requirements.txt
streamlit run painel/app.py
```

> **Previsão experimental de um trabalho acadêmico. Não usar como alerta.** É uma demonstração
> local, sem dados ao vivo.

![Captura de tela do painel](painel/captura.png)
