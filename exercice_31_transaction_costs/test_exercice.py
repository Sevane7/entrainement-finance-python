"""Tests — exercice 31 : coûts de transaction et turnover."""
import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

COLS = ["eq", "bond"]


def frame(rows, start="2024-01-01"):
    return pd.DataFrame(rows, index=pd.bdate_range(start, periods=len(rows)), columns=COLS, dtype=float)


def hand_case():
    w = frame([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]])
    r = frame([[0.0, 0.0], [0.1, -0.1], [0.0, 0.2]])
    return w, r


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=756)
    r = rng.multivariate_normal([0.0004, 0.0001], [[1.4e-4, -1e-5], [-1e-5, 3e-5]], 756)
    return pd.DataFrame(r, index=idx, columns=COLS)


def test_gross_returns_use_previous_weights():
    w, r = hand_case()
    gross = ex.portfolio_returns(w, r)
    np.testing.assert_allclose(gross.to_numpy(), [0.0, 0.0, 0.1], atol=1e-15)


def test_drifted_weights_by_hand():
    w, r = hand_case()
    d = ex.drifted_weights(w, r)
    np.testing.assert_allclose(d.to_numpy(), [[0, 0], [0.55, 0.45], [0.5 / 1.1, 0.6 / 1.1]], rtol=1e-12)


def test_turnover_by_hand():
    w, r = hand_case()
    to = ex.turnover(w, r)
    # Constitution initiale (1.0), rééquilibrage 55/45 -> 50/50 (0.1), puis bascule complète.
    np.testing.assert_allclose(to.to_numpy(), [1.0, 0.1, 2 * 0.6 / 1.1], rtol=1e-12)


def test_constant_weights_still_trade(market):
    # Piège : des poids cibles constants ne veulent pas dire turnover nul ; il faut revenir à la cible.
    w = pd.DataFrame(np.tile([0.6, 0.4], (len(market), 1)), index=market.index, columns=COLS)
    assert w.diff().abs().sum(axis=1).iloc[1:].sum() == 0.0
    to = ex.turnover(w, market)
    assert to.iloc[0] == pytest.approx(1.0)
    assert to.iloc[1:].mean() * 252 == pytest.approx(1.322, abs=1e-3)
    assert (to.iloc[1:] > 0).all()


def test_cash_does_not_move():
    # 50 % investi, 50 % cash : l'action fait +100 %, le portefeuille +50 %, poids action 1/1.5.
    w = pd.DataFrame([[0.5], [0.5]], index=pd.bdate_range("2024-01-01", periods=2), columns=["eq"])
    r = pd.DataFrame([[0.0], [1.0]], index=w.index, columns=["eq"])
    assert ex.drifted_weights(w, r).iloc[1, 0] == pytest.approx(1 / 1.5)
    assert ex.turnover(w, r).iloc[1] == pytest.approx(1 / 1.5 - 0.5)


def test_long_short_drift():
    w = frame([[1.0, -1.0], [1.0, -1.0]])
    r = frame([[0.0, 0.0], [0.1, 0.2]])
    # Portefeuille : 1 + 0.1 - 0.2 = 0.9 ; poids dérivés 1.1/0.9 et -1.2/0.9.
    np.testing.assert_allclose(ex.drifted_weights(w, r).iloc[1], [1.1 / 0.9, -1.2 / 0.9], rtol=1e-12)


def test_net_returns():
    w, r = hand_case()
    net = ex.net_returns(w, r, cost_bps=10)
    np.testing.assert_allclose(net.to_numpy(), [-1e-3, -1e-4, 0.1 - 1e-3 * 1.2 / 1.1], rtol=1e-12)
    np.testing.assert_allclose(ex.net_returns(w, r, 0), ex.portfolio_returns(w, r), atol=0)
    with pytest.raises(ValueError):
        ex.net_returns(w, r, -1)


def test_breakeven_cost(market):
    rng = np.random.default_rng(1)
    w = pd.DataFrame(rng.uniform(-0.5, 0.5, market.shape), index=market.index, columns=COLS)
    w.iloc[:, 0] = np.where(market.iloc[:, 0].shift(-1).fillna(0) > 0, 0.5, -0.5)  # devin parfait du lendemain
    be = ex.breakeven_cost_bps(w, market)
    assert be > 0
    assert ex.net_returns(w, market, be).mean() == pytest.approx(0.0, abs=1e-15)
    assert ex.breakeven_cost_bps(frame([[0, 0], [0, 0]]), frame([[0.01, 0.0], [0.02, 0.0]])) == float("inf")


def test_monthly_rebalancing_trades_less(market):
    target = pd.Series([0.6, 0.4], index=COLS)
    month_ends = market.index.to_series().groupby([market.index.year, market.index.month]).max()
    w = ex.rebalanced_weights(target, market, month_ends)
    assert w.shape == market.shape
    np.testing.assert_allclose(w.iloc[0], [0.6, 0.4])
    np.testing.assert_allclose(w.loc[month_ends.iloc[5]], [0.6, 0.4])
    to = ex.turnover(w, market)
    off = ~market.index.isin(month_ends) & (np.arange(len(market)) > 0)
    # Aucune transaction entre deux dates de rebalancement.
    assert to[off].abs().max() == pytest.approx(0.0, abs=1e-12)
    assert to.iloc[1:].mean() * 252 == pytest.approx(0.289, abs=1e-3)


def test_rebalanced_weights_drift_by_hand():
    target = pd.Series([0.5, 0.5], index=COLS)
    r = frame([[0.0, 0.0], [0.1, -0.1], [0.0, 0.2]])
    w = ex.rebalanced_weights(target, r, [])
    np.testing.assert_allclose(w.to_numpy(), [[0.5, 0.5], [0.55, 0.45], [0.55 / 1.09, 0.54 / 1.09]], rtol=1e-12)


def test_input_checks():
    w, r = hand_case()
    with pytest.raises(ValueError):
        ex.turnover(w, r.iloc[:2])
    with pytest.raises(ValueError):
        ex.portfolio_returns(w, r.rename(columns={"eq": "x"}))
    bad = w.copy()
    bad.iloc[1, 0] = np.nan
    with pytest.raises(ValueError):
        ex.turnover(bad, r)
    with pytest.raises(ValueError):
        ex.rebalanced_weights(pd.Series([1.0], index=["eq"]), r, [])
