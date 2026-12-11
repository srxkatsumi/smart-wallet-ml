"""Plano pré-registrado: estatísticas, teste unilateral, Holm e decisão."""
import numpy as np
import pandas as pd
import pytest

import evaluation.preregistro as P


def _log_direcao(n_dias=40, n_tick=150, habilidade=0.0, frac_alta=0.5, seed=0):
    rng = np.random.default_rng(seed)
    linhas = []
    for d in pd.bdate_range("2026-12-11", periods=n_dias):
        sobe = rng.random(n_tick) < frac_alta
        acerta = rng.random(n_tick) < 0.5 + habilidade
        prev_up = np.where(acerta, sobe, ~sobe)
        for i in range(n_tick):
            chg = 1.0 if sobe[i] else -1.0
            up = bool(prev_up[i])
            linhas.append({"ticker": f"T{i}", "pred_date": d, "horizon": 1, "ref_date": d,
                           "direction": "up" if up else "down", "actual_change_pct": chg,
                           "correct": float(up == (chg > 0))})
    return pd.DataFrame(linhas)


def test_excesso_e_zero_sem_habilidade_mesmo_com_mercado_caindo():
    e = P.excesso_direcao_diario(_log_direcao(frac_alta=0.3, habilidade=0.0))
    assert abs(e.mean()) < 0.01


def test_excesso_detecta_habilidade():
    e = P.excesso_direcao_diario(_log_direcao(habilidade=0.05))
    assert e.mean() > 0.02
    r = P.teste_unilateral(e, sinal=+1)
    assert r["p"] < 0.01 and r["duas_metades"] == [True, True]


def test_sempre_alta_nao_tem_excesso():
    df = _log_direcao(frac_alta=0.7)
    df["direction"] = "up"
    df["correct"] = (df["actual_change_pct"] > 0).astype(float)
    assert P.excesso_direcao_diario(df).abs().max() < 1e-12


def test_corte_de_inicio_empates_e_dias_parciais():
    df = _log_direcao(n_dias=5)
    antes = df.assign(pred_date=df["pred_date"] - pd.Timedelta(days=30))
    parcial = df[df["ticker"].isin(["T1", "T2"])].assign(pred_date=pd.Timestamp("2027-01-04"))
    empate = df.head(1).assign(actual_change_pct=0.0, pred_date=pd.Timestamp("2026-12-11"))
    e = P.excesso_direcao_diario(pd.concat([df, antes, parcial, empate]))
    assert len(e) == 5


def test_excluir_privados():
    df = _log_direcao(n_dias=3, n_tick=120)
    assert len(P.excesso_direcao_diario(df, excluir={f"T{i}" for i in range(30)})) == 0


def test_brier_diario_sinal():
    rng = np.random.default_rng(1)
    linhas = []
    for d in pd.bdate_range("2026-12-11", periods=20):
        for i in range(120):
            p = rng.uniform(0.05, 0.6)
            linhas.append({"ticker": f"T{i}", "pred_date": d, "p_grande": p, "p_base": 0.25,
                           "grande_real": float(rng.random() < p)})
    s = P.brier_diario(pd.DataFrame(linhas))
    assert len(s) == 20 and s.mean() < 0


def test_holm():
    ph = P.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert ph["a"] == pytest.approx(0.03) and ph["c"] == pytest.approx(0.06) and ph["b"] == pytest.approx(0.06)
    assert ph["d"] is None


def test_decisao_exige_duas_metades():
    assert P.decidir({"duas_metades": [True, True]}, 0.01) == "aprovada"
    assert P.decidir({"duas_metades": [True, False]}, 0.01) == "não aprovada"
    assert P.decidir({"duas_metades": [True, True]}, 0.2) == "não aprovada"
    assert P.decidir({}, None) == "sem dados suficientes"


def test_equivalencia():
    assert P.equivalencia_h1({"ic95": [-0.01, 0.015]}).startswith("sem vantagem")
    assert P.equivalencia_h1({"ic95": [-0.01, 0.03]}).startswith("inconclusivo")


def test_poucos_dias_nao_tem_p():
    assert P.teste_unilateral(pd.Series([0.01] * 5), sinal=+1)["p"] is None
