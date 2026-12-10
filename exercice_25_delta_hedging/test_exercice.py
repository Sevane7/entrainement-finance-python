"""Tests — exercice 25 : delta-hedging simulé."""
import math

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

S0, K, R, SIGMA, T = 100.0, 100.0, 0.05, 0.2, 1.0


def test_one_step_by_hand():
    # Un seul rebalancement (en t = 0) : P&L = (prime - d0*S0) e^{rT} + d0*S_T - (S_T - K)^+.
    path = np.array([[100.0, 112.0]])
    prem = ex.bs_call_price(100.0, K, T, R, SIGMA)
    d0 = ex.bs_call_delta(100.0, K, T, R, SIGMA)
    expected = (prem - d0 * 100.0) * math.exp(R * T) + d0 * 112.0 - 12.0
    pnl = ex.delta_hedge_pnl(path, K, R, SIGMA, T)
    assert pnl.shape == (1,)
    assert pnl[0] == pytest.approx(expected, rel=1e-12)


def test_two_steps_by_hand_with_custom_premium():
    path = np.array([100.0, 95.0, 101.0])
    d0 = ex.bs_call_delta(100.0, K, 1.0, R, SIGMA)
    d1 = ex.bs_call_delta(95.0, K, 0.5, R, SIGMA)
    g = math.exp(R * 0.5)
    cash = ((12.0 - d0 * 100.0) * g - (d1 - d0) * 95.0) * g
    expected = cash + d1 * 101.0 - 1.0
    pnl = ex.delta_hedge_pnl(path, K, R, SIGMA, T, premium=12.0)
    assert pnl.shape == (1,)
    assert pnl[0] == pytest.approx(expected, rel=1e-12)


def test_constant_path_without_rates():
    # Prix figé, r = 0 : pas de gain sur l'action, le vendeur garde la prime (option finit à la monnaie).
    path = np.full((1, 11), 100.0)
    pnl = ex.delta_hedge_pnl(path, K, 0.0, SIGMA, T)
    assert pnl[0] == pytest.approx(ex.bs_call_price(100.0, K, T, 0.0, SIGMA), rel=1e-12)


@pytest.mark.parametrize("mu", [R, 0.15])
def test_mean_pnl_is_zero_whatever_the_drift(mu):
    # Piège : oublier de capitaliser le compte cash au taux r biaise la moyenne d'environ -2,5.
    paths = ex.simulate_gbm(S0, mu, SIGMA, T, 252, 20_000, seed=11)
    pnl = ex.delta_hedge_pnl(paths, K, R, SIGMA, T)
    assert pnl.shape == (20_000,)
    assert pnl.mean() == pytest.approx(0.0, abs=0.03)
    assert 0.35 < pnl.std() < 0.55


def test_realised_vol_above_implied_loses_money():
    # Vendeur de gamma : si la vol réalisée (30 %) dépasse la vol de couverture (20 %), il perd
    # environ la différence de prix BS, capitalisée jusqu'à T.
    paths = ex.simulate_gbm(S0, R, 0.30, T, 252, 20_000, seed=5)
    pnl = ex.delta_hedge_pnl(paths, K, R, SIGMA, T)
    gap = (ex.bs_call_price(S0, K, T, R, 0.2) - ex.bs_call_price(S0, K, T, R, 0.3)) * math.exp(R * T)
    assert pnl.mean() == pytest.approx(gap, abs=0.1)


def test_realised_vol_below_implied_makes_money():
    paths = ex.simulate_gbm(S0, R, 0.10, T, 252, 20_000, seed=6)
    pnl = ex.delta_hedge_pnl(paths, K, R, SIGMA, T)
    gap = (ex.bs_call_price(S0, K, T, R, 0.2) - ex.bs_call_price(S0, K, T, R, 0.1)) * math.exp(R * T)
    assert pnl.mean() == pytest.approx(gap, abs=0.1)


def test_premium_per_path_uses_each_starting_price():
    paths = np.array([[90.0, 92.0, 95.0], [110.0, 108.0, 111.0]])
    pnl = ex.delta_hedge_pnl(paths, K, R, SIGMA, T)
    one = [ex.delta_hedge_pnl(p, K, R, SIGMA, T)[0] for p in paths]
    np.testing.assert_allclose(pnl, one, rtol=1e-12)


def test_error_by_frequency_decreases_like_one_over_sqrt_n():
    freqs = [4, 12, 21, 63, 252]
    err = ex.hedging_error_by_frequency(S0, K, R, SIGMA, T, freqs, n_paths=20_000, seed=1)
    assert sorted(err) == freqs
    values = [err[f] for f in freqs]
    assert all(a > b for a, b in zip(values, values[1:]))
    assert err[252] == pytest.approx(0.44, abs=0.03)
    # Multiplier les rebalancements par 63 divise l'erreur par environ sqrt(63) ~ 8.
    assert 6.0 < err[4] / err[252] < 9.0


def test_error_by_frequency_uses_same_paths():
    # Même seed et mêmes fréquences -> résultats identiques ; une fréquence ajoutée ne change pas les autres
    # si la grille la plus fine est la même.
    a = ex.hedging_error_by_frequency(S0, K, R, SIGMA, T, [12, 252], n_paths=2_000, seed=3)
    b = ex.hedging_error_by_frequency(S0, K, R, SIGMA, T, [12, 21, 252], n_paths=2_000, seed=3)
    assert a[12] == b[12] and a[252] == b[252]


def test_frequencies_must_divide_finest_grid():
    with pytest.raises(ValueError):
        ex.hedging_error_by_frequency(S0, K, R, SIGMA, T, [5, 252], n_paths=100, seed=0)
    with pytest.raises(ValueError):
        ex.hedging_error_by_frequency(S0, K, R, SIGMA, T, [0, 10], n_paths=100, seed=0)


def test_convergence_order():
    err = ex.hedging_error_by_frequency(S0, K, R, SIGMA, T, [4, 12, 21, 63, 252], n_paths=20_000, seed=2)
    assert -0.6 < ex.convergence_order(err) < -0.4
    assert ex.convergence_order({10: 1.0, 1000: 0.01}) == pytest.approx(-1.0, rel=1e-12)
    with pytest.raises(ValueError):
        ex.convergence_order({10: 1.0})


@pytest.mark.parametrize(
    "paths",
    [np.array([[100.0]]), np.array([[100.0, -1.0]]), np.array([[100.0, np.nan]]), np.zeros((0, 3))],
)
def test_invalid_paths(paths):
    with pytest.raises(ValueError):
        ex.delta_hedge_pnl(paths, K, R, SIGMA, T)


def test_invalid_parameters():
    path = np.array([[100.0, 101.0]])
    with pytest.raises(ValueError):
        ex.delta_hedge_pnl(path, K, R, 0.0, T)
    with pytest.raises(ValueError):
        ex.delta_hedge_pnl(path, K, R, SIGMA, 0.0)
