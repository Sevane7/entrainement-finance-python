"""Tests — exercice 18 : mouvement brownien géométrique."""
import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

S0, MU, SIGMA, T = 100.0, 0.08, 0.25, 2.0


def test_time_grid():
    g = ex.time_grid(1.0, 4)
    np.testing.assert_allclose(g, [0, 0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError):
        ex.time_grid(0.0, 10)
    with pytest.raises(ValueError):
        ex.time_grid(1.0, 0)


def test_shape_and_start():
    p = ex.gbm_paths(S0, MU, SIGMA, T, 50, 1000, seed=0)
    assert p.shape == (1000, 51)
    assert np.all(p[:, 0] == S0)


def test_reproducible():
    a = ex.gbm_paths(S0, MU, SIGMA, T, 10, 100, seed=3)
    np.testing.assert_array_equal(a, ex.gbm_paths(S0, MU, SIGMA, T, 10, 100, seed=3))


def test_terminal_mean_and_median():
    n = 400_000
    st = ex.gbm_paths(S0, MU, SIGMA, T, 1, n, seed=1)[:, -1]
    # E[S_T] = S0 exp(mu T) ; médiane = S0 exp((mu - sigma²/2) T).
    mean_th = S0 * np.exp(MU * T)
    sd_th = mean_th * np.sqrt(np.expm1(SIGMA**2 * T))
    assert abs(st.mean() - mean_th) < 4 * sd_th / np.sqrt(n)
    assert np.median(st) == pytest.approx(S0 * np.exp((MU - SIGMA**2 / 2) * T), rel=5e-3)


def test_log_return_distribution():
    p = ex.gbm_paths(S0, MU, SIGMA, T, 1, 300_000, seed=2)
    lr = np.log(p[:, -1] / S0)
    assert lr.mean() == pytest.approx((MU - SIGMA**2 / 2) * T, abs=0.005)
    assert lr.std() == pytest.approx(SIGMA * np.sqrt(T), rel=5e-3)


def test_exact_scheme_coarse_steps_unbiased():
    # Piège : un schéma d'Euler S(1 + mu dt + sigma sqrt(dt) Z) devient négatif avec un pas grossier.
    p = ex.gbm_paths(100.0, 0.0, 1.5, 1.0, 1, 200_000, seed=4)
    assert np.all(p > 0)
    assert p[:, -1].mean() == pytest.approx(100.0, rel=0.03)


def test_step_independence_of_terminal_law():
    a = ex.gbm_paths(S0, MU, SIGMA, T, 1, 200_000, seed=5)[:, -1]
    b = ex.gbm_paths(S0, MU, SIGMA, T, 100, 200_000, seed=6)[:, -1]
    assert np.log(a).std() == pytest.approx(np.log(b).std(), rel=0.01)


def test_increments_uncorrelated():
    p = ex.gbm_paths(S0, MU, SIGMA, T, 200, 2000, seed=7)
    lr = np.diff(np.log(p), axis=1)
    c = np.corrcoef(lr[:, :-1].ravel(), lr[:, 1:].ravel())[0, 1]
    assert abs(c) < 0.01


def test_zero_vol_is_deterministic():
    p = ex.gbm_paths(S0, 0.05, 0.0, 1.0, 4, 3, seed=0)
    np.testing.assert_allclose(p, np.tile(S0 * np.exp(0.05 * np.linspace(0, 1, 5)), (3, 1)), rtol=1e-12)


def test_antithetic():
    p = ex.gbm_paths(S0, MU, SIGMA, T, 20, 1000, seed=8, antithetic=True)
    lr = np.log(p[:, 1:] / p[:, :-1]) - (MU - SIGMA**2 / 2) * (T / 20)
    np.testing.assert_allclose(lr[:500], -lr[500:], atol=1e-12)
    with pytest.raises(ValueError):
        ex.gbm_paths(S0, MU, SIGMA, T, 20, 999, seed=8, antithetic=True)


@pytest.mark.parametrize("kwargs", [{"s0": 0.0}, {"sigma": -0.1}, {"n_paths": 0}, {"n_steps": 0}, {"maturity": -1.0}])
def test_invalid(kwargs):
    args = {"s0": S0, "mu": MU, "sigma": SIGMA, "maturity": T, "n_steps": 10, "n_paths": 10, "seed": 0} | kwargs
    with pytest.raises(ValueError):
        ex.gbm_paths(**args)


def test_realized_volatility():
    n_steps = 252
    p = ex.gbm_paths(S0, MU, SIGMA, 1.0, n_steps, 2000, seed=9)
    rv = ex.realized_volatility(p, dt=1 / n_steps)
    assert rv.shape == (2000,)
    assert rv.mean() == pytest.approx(SIGMA, rel=0.01)
    # Dispersion de l'estimateur ≈ sigma / sqrt(2 n).
    assert rv.std() == pytest.approx(SIGMA / np.sqrt(2 * n_steps), rel=0.1)


def test_realized_volatility_invalid():
    with pytest.raises(ValueError):
        ex.realized_volatility(np.ones((3, 2)), dt=0.1)
    with pytest.raises(ValueError):
        ex.realized_volatility(np.ones((3, 5)), dt=0.0)
