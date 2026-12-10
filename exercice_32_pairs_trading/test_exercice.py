"""Tests — exercice 32 : pairs trading (cointégration, z-score)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def prices():
    return pd.read_csv(DATA / "prices.csv", index_col="date", parse_dates=True)


def s(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


def test_hedge_ratio_exact_and_aligned():
    x = s(np.linspace(1, 10, 20))
    y = 2.0 + 3.0 * x
    assert ex.hedge_ratio(y, x) == pytest.approx((2.0, 3.0), rel=1e-12)
    y_gap = y.copy()
    y_gap.iloc[[3, 7]] = np.nan
    x_short = x.iloc[2:]
    assert ex.hedge_ratio(y_gap, x_short) == pytest.approx((2.0, 3.0), rel=1e-12)
    with pytest.raises(ValueError):
        ex.hedge_ratio(y, s([1.0] * 20))


def test_adf_no_lag_closed_form():
    rng = np.random.default_rng(0)
    e = np.cumsum(rng.normal(size=300)) * 0.1 + rng.normal(size=300)
    lag, d = e[:-1], np.diff(e)
    g = lag @ d / (lag @ lag)
    s2 = ((d - g * lag) ** 2).sum() / (len(d) - 1)
    assert ex.adf_stat(e) == pytest.approx(g / math.sqrt(s2 / (lag @ lag)), rel=1e-10)


def test_adf_with_lags_against_explicit_regression():
    rng = np.random.default_rng(1)
    e = pd.Series(np.cumsum(rng.normal(size=400)))
    d = e.diff()
    design = pd.concat({"lag": e.shift(1), "d1": d.shift(1), "d2": d.shift(2), "y": d}, axis=1).dropna()
    X, y = design[["lag", "d1", "d2"]].to_numpy(), design["y"].to_numpy()
    coef = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ coef
    cov = resid @ resid / (len(y) - 3) * np.linalg.inv(X.T @ X)
    assert ex.adf_stat(e.to_numpy(), lags=2) == pytest.approx(coef[0] / math.sqrt(cov[0, 0]), rel=1e-10)


def test_adf_separates_stationary_from_random_walk():
    rng = np.random.default_rng(2)
    eps = rng.normal(size=1000)
    ar = np.zeros(1000)
    for t in range(1, 1000):
        ar[t] = 0.5 * ar[t - 1] + eps[t]
    assert ex.adf_stat(ar) < -10
    assert ex.adf_stat(np.cumsum(eps)) > -2.0
    with pytest.raises(ValueError):
        ex.adf_stat(np.array([1.0, 2.0, 1.5]))


def test_cointegrated_pair(prices):
    lp = np.log(prices)
    res = ex.engle_granger(lp["BBB"], lp["AAA"])
    assert set(res) == {"alpha", "beta", "adf_stat", "cointegrated", "half_life"}
    assert res["cointegrated"] is True
    assert res["beta"] == pytest.approx(0.8084, abs=1e-4)
    assert res["adf_stat"] == pytest.approx(-6.982, abs=1e-3)
    assert res["half_life"] == pytest.approx(10.63, abs=0.01)


def test_spurious_pair_is_rejected(prices):
    # Piège : la valeur critique de Dickey-Fuller (-2.86) conclurait à tort à la cointégration ;
    # sur des résidus estimés, il faut celle d'Engle-Granger (-3.34).
    lp = np.log(prices)
    res = ex.engle_granger(lp["CCC"], lp["AAA"])
    assert np.corrcoef(lp["CCC"], lp["AAA"])[0, 1] ** 2 > 0.6
    assert -3.34 < res["adf_stat"] < -2.86
    assert res["adf_stat"] == pytest.approx(-3.257, abs=1e-3)
    assert res["cointegrated"] is False


def test_half_life_infinite_without_mean_reversion():
    # Résidu explosif (il s'éloigne de sa moyenne) : pas de demi-vie finie.
    rng = np.random.default_rng(3)
    x = s(rng.normal(size=200))
    y = x + s(1.03 ** np.arange(200))
    res = ex.engle_granger(y, x)
    assert res["half_life"] == math.inf
    assert res["cointegrated"] is False


def test_rolling_zscore():
    z = ex.rolling_zscore(s([1.0, 2.0, 3.0, 10.0, 10.0, 10.0]), 3)
    assert z.iloc[:2].isna().all()
    assert z.iloc[2] == pytest.approx(1.0)  # (3 - 2) / 1
    assert z.iloc[3] == pytest.approx((10 - 5) / np.std([2, 3, 10], ddof=1))
    assert np.isnan(z.iloc[5])  # fenêtre constante : écart-type nul -> NaN, pas inf
    with pytest.raises(ValueError):
        ex.rolling_zscore(s([1.0, 2.0]), 1)


def test_positions_hysteresis_and_flip():
    z = s([0.0, 2.5, 1.5, 0.6, 0.4, -2.1, -1.0, 3.0, np.nan, -0.3, -2.2, -0.5])
    pos = ex.pairs_positions(z, entry=2.0, exit=0.5)
    # 1.5 et 0.6 : on reste vendeur du spread (entre les seuils) ; 0.4 : sortie ; -2.1 : achat ;
    # 3.0 : bascule directe ; NaN : coupure ; -0.5 : sortie (z >= -exit).
    assert pos.tolist() == [0, -1, -1, -1, 0, 1, 1, -1, 0, 0, 1, 0]
    assert pos.index.equals(z.index)
    with pytest.raises(ValueError):
        ex.pairs_positions(z, entry=1.0, exit=1.5)


def test_pnl_uses_previous_position():
    y = s([100.0, 110.0, 99.0])
    x = s([50.0, 50.0, 55.0])
    pos = s([1, -1, 0]).astype(int)
    pnl = ex.pairs_pnl(y, x, pos, beta=2.0)
    # Jour 2 : position +1 de la veille, r_y = 10 %, r_x = 0 ; jour 3 : position -1, r_y = -10 %, r_x = 10 %.
    np.testing.assert_allclose(pnl.to_numpy(), [0.0, 0.10, -(-0.10 - 2 * 0.10)], atol=1e-12)
    with pytest.raises(ValueError):
        ex.pairs_pnl(y, x.iloc[:2], pos, 1.0)


def test_full_pipeline(prices):
    lp = np.log(prices)
    alpha, beta = ex.hedge_ratio(lp["BBB"], lp["AAA"])
    spread = lp["BBB"] - alpha - beta * lp["AAA"]
    pos = ex.pairs_positions(ex.rolling_zscore(spread, 60), 2.0, 0.5)
    pnl = ex.pairs_pnl(prices["BBB"], prices["AAA"], pos, beta)
    assert int((pos.diff().abs() > 0).sum()) == 58
    assert pnl.mean() / pnl.std(ddof=1) * np.sqrt(252) == pytest.approx(1.766, abs=1e-3)
