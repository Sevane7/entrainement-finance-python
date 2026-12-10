"""Tests — exercice 17 : estimation de pi, convergence en 1/sqrt(N)."""
import time
import tracemalloc

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


def test_estimate_pi_close():
    est, se = ex.estimate_pi_with_se(1_000_000, seed=0)
    assert abs(est - np.pi) < 4 * se
    # Erreur-type théorique : 4 sqrt(p(1-p)/n) avec p = pi/4.
    assert se == pytest.approx(4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / 1_000_000), rel=0.01)


def test_estimate_pi_reproducible_and_seed_dependent():
    assert ex.estimate_pi(10_000, seed=1) == ex.estimate_pi(10_000, seed=1)
    assert ex.estimate_pi(10_000, seed=1) != ex.estimate_pi(10_000, seed=2)


def test_estimate_pi_matches_with_se_version():
    assert ex.estimate_pi(50_000, seed=3) == ex.estimate_pi_with_se(50_000, seed=3)[0]


@pytest.mark.parametrize("n", [0, 1, -5])
def test_invalid_n(n):
    with pytest.raises(ValueError):
        ex.estimate_pi_with_se(n, seed=0)


def test_estimate_values_are_multiples_of_4_over_n():
    est = ex.estimate_pi(1000, seed=4)
    assert (est * 1000 / 4) == pytest.approx(round(est * 1000 / 4), abs=1e-9)


def test_memory_is_bounded_for_large_n():
    # Piège : 20 millions de points d'un coup = 320 Mo de flottants.
    tracemalloc.start()
    start = time.perf_counter()
    est, se = ex.estimate_pi_with_se(20_000_000, seed=5)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 80 * 2**20
    assert elapsed < 10
    assert abs(est - np.pi) < 5 * se


def test_rmse_decreases_like_inverse_sqrt():
    ns = [1_000, 4_000, 16_000, 64_000]
    rmse = ex.rmse_by_sample_size(ns, n_reps=200, seed=6)
    assert rmse.shape == (4,)
    assert np.all(np.diff(rmse) < 0)
    theo = 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / np.array(ns))
    np.testing.assert_allclose(rmse, theo, rtol=0.2)


def test_convergence_rate_exact_power_law():
    ns = [10, 100, 1000]
    assert ex.convergence_rate(ns, 3.0 / np.sqrt(ns)) == pytest.approx(-0.5, abs=1e-12)
    assert ex.convergence_rate(ns, 2.0 / np.array(ns, float)) == pytest.approx(-1.0, abs=1e-12)


def test_convergence_rate_monte_carlo():
    ns = [500, 2_000, 8_000, 32_000, 128_000]
    rate = ex.convergence_rate(ns, ex.rmse_by_sample_size(ns, n_reps=100, seed=7))
    assert -0.6 < rate < -0.4


def test_convergence_rate_invalid():
    with pytest.raises(ValueError):
        ex.convergence_rate([10], np.array([0.1]))
