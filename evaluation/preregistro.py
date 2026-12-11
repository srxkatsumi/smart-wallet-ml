"""
Plano de análise pré-registrado: registrado no commit que cria este arquivo,
antes do primeiro dia de dados (11/12/2026).

Este arquivo é a definição executável do plano: as hipóteses, as estatísticas,
o corte de dados e a regra de decisão estão aqui. Mudar qualquer coisa depois
do início vale como desvio do plano e tem de ser explicado na mensagem do
commit, com data e motivo.

  H1  direção D+1 ao vivo: excesso de acerto sobre um palpite com a mesma
      proporção de ▲ (média por dia; > 0)
  H2  replicação histórica, ativos fora do estudo de 18/11: QLIKE da EWMA
      menor que o da média histórica (N = 1)
  H3  replicação histórica: Brier da logística do movimento grande menor
      que o da taxa de base
  H4  movimento grande ao vivo: Brier da logística menor que o da taxa de base

Correção de Holm nas quatro. Aprovada = p de Holm < 0,05 e efeito na
direção esperada nas duas metades do período. H1 não aprovada: "sem vantagem
de 2 pontos ou mais" se o limite superior do IC95 < 0,02, senão "inconclusivo".

Veredito ao vivo (H1, H4) com DIAS_VEREDITO dias com dados (~20/03/2027), sem
parada antecipada nem prorrogação; antes disso scripts/veredito.py mostra só N
e média. H2 e H3 rodam uma única vez: scripts/estudo_volatilidade.py --replicacao.

Poder (pior caso de Holm, 0,05/4 unilateral, 80%):
  H1  dp diário 0,045 (log ao vivo até 26/11) -> efeito mínimo de 1,7 ponto em 70 dias
  H4  dp diário ~0,0065 com ~550 ativos -> 59 a 71 dias para o efeito do backtest
      (BSS +1,4%); com só os 6 ETFs seriam ~1.400 dias, por isso o universo amplo
  QLIKE ao vivo precisaria de ~370 dias (ruído comum entre ativos, rho 0,10):
      por isso H2 é testada na replicação histórica com ativos novos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.statistical_tests import dm_from_loss_diff

INICIO = "2026-12-11"         # primeira data de previsão contada (pred_date)
DIAS_VEREDITO = 70            # dias com dados para o veredito ao vivo (H1, H4)
MIN_TICKERS_DIA = 100         # dias com menos ativos (execução parcial) ficam fora
ALFA = 0.05
MARGEM_EQUIVALENCIA = 0.02    # H1: "sem vantagem de 2 pontos ou mais"


# ── séries diárias ───────────────────────────────────────────────────────

def excesso_direcao_diario(df_log: pd.DataFrame, horizonte: int = 1,
                           excluir: set[str] | None = None, inicio: str = INICIO) -> pd.Series:
    """
    Por dia: acerto do modelo menos o acerto esperado de um palpite aleatório
    com a mesma proporção de ▲ que o modelo usou naquele dia,
        e_d = acc_d - [q_d·u_d + (1 - q_d)·(1 - u_d)],
    com q_d = fração de ▲ prevista e u_d = fração de ativos que de fato
    fecharam acima da referência (empates excluídos). Vale 0 em
    média para qualquer regra sem informação, suba ou caia o mercado.
    """
    v = df_log[(df_log["horizon"] == horizonte) & df_log["correct"].notna() & df_log["ref_date"].notna()]
    v = v[pd.to_datetime(v["pred_date"]) >= pd.Timestamp(inicio)]
    # Empate (preço igual) conta como acerto para ▲ e ▼ no validador: fica fora.
    v = v[v["actual_change_pct"] != 0]
    if excluir:
        v = v[~v["ticker"].isin(excluir)]
    if v.empty:
        return pd.Series(dtype=float)
    v = v.assign(_q=(v["direction"] == "up").astype(float),
                 _u=(v["actual_change_pct"] > 0).astype(float),
                 _c=v["correct"].astype(float),
                 _d=pd.to_datetime(v["pred_date"]).dt.normalize())
    g = v.groupby("_d")
    q, u, c, n = g["_q"].mean(), g["_u"].mean(), g["_c"].mean(), g.size()
    e = c - (q * u + (1 - q) * (1 - u))
    return e[n >= MIN_TICKERS_DIA].sort_index()


def brier_diario(vol_log: pd.DataFrame, excluir: set[str] | None = None,
                 inicio: str = INICIO) -> pd.Series:
    """Por dia: Brier da logística menos Brier da taxa de base (< 0 = logística melhor)."""
    v = vol_log[vol_log["grande_real"].notna()]
    v = v[pd.to_datetime(v["pred_date"]) >= pd.Timestamp(inicio)]
    if excluir:
        v = v[~v["ticker"].isin(excluir)]
    if v.empty:
        return pd.Series(dtype=float)
    y = v["grande_real"].astype(float)
    d = (v["p_grande"] - y) ** 2 - (v["p_base"] - y) ** 2
    g = d.groupby(pd.to_datetime(v["pred_date"]).dt.normalize())
    return g.mean()[g.size() >= MIN_TICKERS_DIA].sort_index()


def qlike(real_var: pd.Series, prev_var: pd.Series) -> pd.Series:
    f = prev_var.clip(lower=1e-12)
    return real_var / f - np.log(real_var / f) - 1


# ── teste ────────────────────────────────────────────────────────────────

def teste_unilateral(serie: pd.Series, sinal: int, h: int = 1) -> dict:
    """
    DM com correção HLN e t(T-1) sobre a série diária, unilateral.
    sinal = +1: espera média > 0 (H1); sinal = -1: espera média < 0 (perdas).
    """
    s = serie.dropna().sort_index()
    T = len(s)
    if T < 10:
        return {"n_dias": T, "media": float(s.mean()) if T else None, "p": None,
                "ic95": None, "duas_metades": None}
    dm = dm_from_loss_diff(s.values, h=h)
    estat = dm["statistic"] * sinal
    p = float(stats.t.sf(estat, dm["df"]))
    ep = abs(s.mean() / dm["statistic"]) if dm["statistic"] else float(s.std(ddof=1) / np.sqrt(T))
    tcrit = stats.t.ppf(0.975, dm["df"])
    meio = T // 2
    return {"n_dias": T, "media": float(s.mean()), "p": p,
            "ic95": [float(s.mean() - tcrit * ep), float(s.mean() + tcrit * ep)],
            "duas_metades": [bool(sinal * s.iloc[:meio].mean() > 0), bool(sinal * s.iloc[meio:].mean() > 0)]}


def holm(ps: dict[str, float | None]) -> dict[str, float | None]:
    """p ajustados de Holm (testes sem p ficam None e não contam)."""
    validos = sorted(((p, k) for k, p in ps.items() if p is not None))
    m, out, acum = len(validos), {k: None for k in ps}, 0.0
    for i, (p, k) in enumerate(validos):
        acum = max(acum, min(1.0, (m - i) * p))
        out[k] = acum
    return out


def decidir(res: dict, p_holm: float | None) -> str:
    if p_holm is None:
        return "sem dados suficientes"
    if p_holm < ALFA and res["duas_metades"] and all(res["duas_metades"]):
        return "aprovada"
    return "não aprovada"


def equivalencia_h1(res: dict) -> str:
    """Se H1 não for aprovada: dá para dizer 'sem vantagem de 2 pontos'?"""
    if not res.get("ic95"):
        return "sem dados"
    return ("sem vantagem de 2 pontos ou mais" if res["ic95"][1] < MARGEM_EQUIVALENCIA
            else "inconclusivo: o intervalo ainda inclui uma vantagem de 2 pontos")
