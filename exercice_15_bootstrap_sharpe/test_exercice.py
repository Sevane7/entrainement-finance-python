"""Tests — exercice 15 : bootstrap du Sharpe ratio."""
import time

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


def iid_returns(t=2000, mu=0.0005, sigma=0.01, seed=42):
    return np.random.default_rng(seed).normal(mu, sigma, t)


def ar1_returns(t=2000, phi=0.5, mu=0.0005, sigma=0.01, seed=7):
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, sigma * np.sqrt(1 - phi**2), t)
    x = np.empty(t)
    x[0] = eps[0]
    for k in range(1, t):
        x[k] = phi * x[k - 1] + eps[k]
    return mu + x


# --- sharpe_ratio ------------------------------------------------------------

def test_sharpe_known_value():
    r = np.array([0.01, -0.005, 0.002, 0.007])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert ex.sharpe_ratio(r) == pytest.approx(expected, rel=1e-12)


def test_sharpe_with_rf_and_frequency():
    r = np.array([0.02, 0.01, -0.01, 0.03])
    ex_r = r - 0.024 / 12
    expected = ex_r.mean() / ex_r.std(ddof=1) * np.sqrt(12)
    assert ex.sharpe_ratio(r, rf_annual=0.024, periods_per_year=12) == pytest.approx(expected, rel=1e-12)


def test_sharpe_ignores_nan():
    r = np.array([0.01, np.nan, -0.005, 0.002, 0.007])
    assert ex.sharpe_ratio(r) == pytest.approx(ex.sharpe_ratio(r[~np.isnan(r)]), rel=1e-12)


@pytest.mark.parametrize("r", [[], [0.01], [0.01, 0.01, 0.01], [np.nan, 0.02]])
def test_sharpe_degenerate_is_nan(r):
    assert np.isnan(ex.sharpe_ratio(np.array(r, dtype=float)))


# --- bootstrap_sharpe_ci -----------------------------------------------------

def test_ci_contains_estimate_and_ordered():
    r = iid_returns()
    low, high = ex.bootstrap_sharpe_ci(r, n_boot=2000, seed=1)
    assert low < ex.sharpe_ratio(r) < high


def test_ci_width_matches_asymptotic_se():
    # Erreur-type asymptotique (rendements i.i.d. gaussiens) : sqrt((1 + SR_p² / 2) / T), annualisée.
    r = iid_returns()
    sr_p = r.mean() / r.std(ddof=1)
    se = np.sqrt((1 + sr_p**2 / 2) / len(r)) * np.sqrt(252)
    low, high = ex.bootstrap_sharpe_ci(r, n_boot=4000, seed=2)
    assert (high - low) == pytest.approx(2 * 1.959964 * se, rel=0.15)


def test_ci_reproducible_and_nested():
    r = iid_returns()
    a = ex.bootstrap_sharpe_ci(r, n_boot=1000, seed=3)
    assert a == ex.bootstrap_sharpe_ci(r, n_boot=1000, seed=3)
    narrow = ex.bootstrap_sharpe_ci(r, n_boot=1000, seed=3, alpha=0.20)
    assert a[0] < narrow[0] < narrow[1] < a[1]


def test_block_bootstrap_widens_ci_under_autocorrelation():
    # Piège : avec des rendements autocorrélés, le bootstrap i.i.d. sous-estime l'incertitude.
    r = ar1_returns()
    iid = ex.bootstrap_sharpe_ci(r, n_boot=3000, seed=4, block_size=1)
    block = ex.bootstrap_sharpe_ci(r, n_boot=3000, seed=4, block_size=25)
    assert (block[1] - block[0]) > 1.4 * (iid[1] - iid[0])


def test_block_bootstrap_similar_for_iid():
    r = iid_returns()
    iid = ex.bootstrap_sharpe_ci(r, n_boot=3000, seed=5, block_size=1)
    block = ex.bootstrap_sharpe_ci(r, n_boot=3000, seed=5, block_size=10)
    assert (block[1] - block[0]) == pytest.approx(iid[1] - iid[0], rel=0.2)


def test_ci_ignores_nan():
    r = iid_returns(500)
    r_nan = np.insert(r, [10, 100], np.nan)
    assert ex.bootstrap_sharpe_ci(r_nan, n_boot=500, seed=6) == ex.bootstrap_sharpe_ci(r, n_boot=500, seed=6)


@pytest.mark.parametrize(
    "kwargs",
    [{"alpha": 0.0}, {"alpha": 1.0}, {"n_boot": 0}, {"block_size": 0}, {"block_size": 10_000}],
)
def test_ci_invalid(kwargs):
    with pytest.raises(ValueError):
        ex.bootstrap_sharpe_ci(iid_returns(100), **kwargs)


def test_ci_single_obs_invalid():
    with pytest.raises(ValueError):
        ex.bootstrap_sharpe_ci(np.array([0.01]))


def test_ci_is_vectorized():
    r = iid_returns(2500)
    start = time.perf_counter()
    ex.bootstrap_sharpe_ci(r, n_boot=5000, seed=0, block_size=20)
    assert time.perf_counter() - start < 3.0
