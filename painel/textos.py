"""Constantes e funções de formatação do painel (textos em português do Brasil)."""

AVISO = "Previsão experimental de um trabalho acadêmico. Não usar como alerta."

# Classes ILUSTRATIVAS de intensidade da chuva, em mm por hora.
# Cada tupla: (nome, limite inferior incluído). A classe vale até o limite da próxima.
CLASSES_CHUVA = [
    ("sem chuva", 0.0),
    ("fraca", 0.2),
    ("moderada", 2.5),
    ("forte", 10.0),
]

# Valores de referência do texto do TC, conferidos ao abrir o painel.
REFERENCIAS = {
    "RMSE da MLP base (média de 5 sementes)": 1.0850,
    "RMSE da regressão linear": 1.0998,
    "RMSE da persistência": 1.2636,
}
REF_HORAS_CHUVA = 305
REF_HORAS_TOTAL = 2215
TOLERANCIA = 0.0005


def classe_chuva(mm):
    """Devolve o nome da classe ilustrativa para um valor em mm/h."""
    nome = CLASSES_CHUVA[0][0]
    for n, limite in CLASSES_CHUVA:
        if mm >= limite:
            nome = n
    return nome


def descricao_classes():
    """Texto com os limites usados, para mostrar na tela."""
    partes = []
    for i, (nome, lim) in enumerate(CLASSES_CHUVA):
        if i + 1 < len(CLASSES_CHUVA):
            prox = CLASSES_CHUVA[i + 1][1]
            if i == 0:
                partes.append(f"{nome}: menos de {num(prox, 1)} mm/h")
            else:
                partes.append(f"{nome}: de {num(lim, 1)} a menos de {num(prox, 1)} mm/h")
        else:
            partes.append(f"{nome}: {num(lim, 1)} mm/h ou mais")
    return "; ".join(partes)


def num(x, casas=2):
    """Formata número com vírgula decimal e ponto de milhar (ex.: 1.234,56)."""
    s = f"{x:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, casas=0):
    """Formata fração (0 a 1) como porcentagem com vírgula."""
    return num(100 * x, casas) + "%"
