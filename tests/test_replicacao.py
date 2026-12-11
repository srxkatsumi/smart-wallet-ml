"""Replicação pré-registrada: universo fora do estudo original e walk-forward causal."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "estudo_volatilidade", Path(__file__).resolve().parent.parent / "scripts" / "estudo_volatilidade.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def test_universo_exclui_carteira_sglnl_e_privados(monkeypatch):
    import data.storage as S
    monkeypatch.setattr(S, "load_watchlist", lambda: ["ICGA.DE", "SGLN.L", "PRIV", "NOVO1", "NOVO2"])
    monkeypatch.setattr(S, "load_privados", lambda: ["PRIV"])
    monkeypatch.setattr(E, "portfolio_tickers", lambda cfg: ["ICGA.DE"])
    assert E.tickers_replicacao() == ["NOVO1", "NOVO2"]


def test_linhas_replicacao_media_historica_so_usa_o_passado():
    rng = np.random.default_rng(0)
    n = 900
    idx = pd.bdate_range("2022-01-03", periods=n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    r = close.pct_change()
    d = pd.DataFrame({"Close": close, "ret_1d": r, "ret_5d": close.pct_change(5)})
    d["ATR14"] = (close * r.abs()).rolling(14).mean()
    d["vol_10d"] = r.rolling(10).std()
    d["vol_ratio"], d["vix_level"], d["vix_change"] = 1.0, 20.0, 0.0
    d["BB_width"] = close.rolling(20).std() * 4 / close.rolling(20).mean()
    linhas = pd.DataFrame(E.linhas_replicacao("X", d))
    assert len(linhas) > 300
    # Mexer no futuro não pode mudar a média histórica de hoje
    d2 = d.copy()
    d2.loc[d2.index[-50:], "Close"] *= 3
    d2["ret_1d"] = d2["Close"].pct_change()
    l2 = pd.DataFrame(E.linhas_replicacao("X", d2))
    corte = linhas["data"] < d.index[-60]
    assert np.allclose(linhas.loc[corte, "var_const"], l2.loc[corte.values[:len(l2)], "var_const"])
