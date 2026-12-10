"""Tests — exercice 29 : VaR et Expected Shortfall."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def sp500():
    close = pd.read_csv(DATA / "sp500.csv", index_col="date", parse_dates=True)["close"]
    return close.pct_change().dropna()


def test_historical_convention_small_sample():
    # 500 rendements -1 %, -2 %, ..., -5 % pour les 5 pires : à 99 %, k = 5 -> VaR = 5e pire perte.
    r = np.concatenate([[-0.05, -0.04, -0.03, -0.02, -0.01, -0.009], np.full(494, 0.001)])
    assert ex.historical_var(r, 0.99) == pytest.approx(0.01, rel=1e-12)
    assert ex.historical_es(r, 0.99) == pytest.approx(0.03, rel=1e-12)
    # 95 % : k = 25 -> 25e pire rendement = +0.001 -> VaR négative (gain).
    assert ex.historical_var(r, 0.95) == pytest.approx(-0.001, rel=1e-12)


def test_var_is_a_positive_loss_and_order_independent():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 1000)
    v = ex.historical_var(r, 0.99)
    assert v > 0
    assert ex.historical_var(rng.permutation(r), 0.99) == v
    assert v == pytest.approx(-np.sort(r)[9], rel=1e-12)


def test_tail_count_never_zero():
    # 50 observations à 99 % : n (1 - alpha) = 0.5 -> k = 1, la pire perte.
    r = np.linspace(-0.05, 0.05, 50)
    assert ex.historical_var(r, 0.99) == pytest.approx(0.05)
    assert ex.historical_es(r, 0.99) == pytest.approx(0.05)
    # Exactement 1 000 obs à 99 % : 1000 * 0.01 vaut 10.000000000000002 en flottant -> k = 10, pas 11.
    r = -np.arange(1, 1001) / 1e4
    assert ex.historical_var(r, 0.99) == pytest.approx(0.0991)


def test_nan_ignored():
    r = np.array([np.nan, -0.03, 0.01, np.nan, -0.01])
    assert ex.historical_var(r, 0.6) == pytest.approx(0.01)


def test_parametric_formulas():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.012, 2000)
    mu, sd = r.mean(), r.std(ddof=1)
    assert ex.parametric_var(r, 0.99) == pytest.approx(-(mu + sd * norm.ppf(0.01)), rel=1e-12)
    assert ex.parametric_es(r, 0.975) == pytest.approx(-mu + sd * norm.pdf(norm.ppf(0.975)) / 0.025, rel=1e-12)


def test_es_dominates_var():
    rng = np.random.default_rng(3)
    r = rng.standard_t(3, 3000) * 0.01
    for a in (0.95, 0.975, 0.99):
        assert ex.historical_es(r, a) >= ex.historical_var(r, a)
        assert ex.parametric_es(r, a) >= ex.parametric_var(r, a)


def test_sp500_fat_tails(sp500):
    assert ex.historical_var(sp500, 0.99) == pytest.approx(0.03473, abs=1e-5)
    assert ex.historical_es(sp500, 0.99) == pytest.approx(0.05151, abs=1e-5)
    assert ex.parametric_var(sp500, 0.99) == pytest.approx(0.02771, abs=1e-5)
    # Queues épaisses : la gaussienne sous-estime la VaR 99 % de plus de 20 %.
    assert ex.historical_var(sp500, 0.99) / ex.parametric_var(sp500, 0.99) > 1.2
    # À 95 %, c'est l'inverse : la gaussienne est (légèrement) plus prudente.
    assert ex.historical_var(sp500, 0.95) < ex.parametric_var(sp500, 0.95)


def test_monte_carlo_matches_gaussian_portfolio():
    w = np.array([0.6, 0.4])
    mu = np.array([0.0004, 0.0001])
    cov = np.array([[1e-4, 2e-5], [2e-5, 4e-5]])
    h = 10
    m, sd = h * w @ mu, math.sqrt(h * w @ cov @ w)  # règle de la racine du temps
    var, es = ex.monte_carlo_var_es(w, mu, cov, alpha=0.99, horizon=h, n_sims=200_000, seed=0)
    assert var == pytest.approx(-(m + sd * norm.ppf(0.01)), rel=1e-2)
    assert es == pytest.approx(-m + sd * norm.pdf(norm.ppf(0.99)) / 0.01, rel=1e-2)
    assert ex.monte_carlo_var_es(w, mu, cov, 0.99, h, 200_000, seed=0) == (var, es)


def test_monte_carlo_diversification():
    mu = np.zeros(2)
    w = np.array([0.5, 0.5])
    var_corr, _ = ex.monte_carlo_var_es(w, mu, np.array([[1e-4, 1e-4], [1e-4, 1e-4]]), n_sims=100_000, seed=4)
    var_indep, _ = ex.monte_carlo_var_es(w, mu, np.array([[1e-4, 0], [0, 1e-4]]), n_sims=100_000, seed=4)
    assert var_indep / var_corr == pytest.approx(1 / math.sqrt(2), rel=2e-2)


def test_monte_carlo_not_psd():
    with pytest.raises(ValueError):
        ex.monte_carlo_var_es(np.ones(2), np.zeros(2), np.array([[1e-4, 2e-4], [2e-4, 1e-4]]))


def test_monte_carlo_bad_dimensions():
    with pytest.raises(ValueError):
        ex.monte_carlo_var_es(np.ones(2), np.zeros(3), np.eye(2))
    with pytest.raises(ValueError):
        ex.monte_carlo_var_es(np.ones(2), np.zeros(2), np.eye(3))


def test_rolling_backtest_no_look_ahead():
    r = pd.Series([0.0, -0.01, 0.01, -0.02, -0.05, 0.0], index=pd.date_range("2024-01-01", periods=6))
    out = ex.rolling_var_exceptions(r, window=3, alpha=0.9)
    assert list(out.columns) == ["var", "exception"]
    assert list(out.index) == list(r.index[3:])
    # Date 4 (-2 %) : VaR sur les 3 rendements précédents (0, -1 %, +1 %) -> pire perte = 1 % -> exception.
    np.testing.assert_allclose(out["var"].to_numpy(), [0.01, 0.02, 0.05])
    assert out["exception"].tolist() == [True, True, False]


def test_rolling_backtest_sp500(sp500):
    out = ex.rolling_var_exceptions(sp500, window=250, alpha=0.99)
    assert out.index[0] == sp500.index[250] and len(out) == len(sp500) - 250
    assert out["exception"].dtype == bool
    # Attendu : 1 % de 4 782 jours = 48 exceptions ; on en observe 75 (regroupées en 2008 et 2020).
    assert int(out["exception"].sum()) == 75
    assert int(out.loc["2008", "exception"].sum()) == 12


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.5, 1.0])
def test_alpha_is_a_confidence_level(alpha):
    with pytest.raises(ValueError):
        ex.historical_var(np.array([0.01, -0.02]), alpha)


def test_empty_inputs():
    with pytest.raises(ValueError):
        ex.historical_var(np.array([np.nan]), 0.99)
    with pytest.raises(ValueError):
        ex.historical_es(np.array([]), 0.99)
    with pytest.raises(ValueError):
        ex.rolling_var_exceptions(pd.Series([0.01, 0.02]), window=5)
