"""Tests — exercice 14 : espérance, variance, lois usuelles."""
from fractions import Fraction

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


# --- somme de dés ------------------------------------------------------------

def test_two_dice():
    d = ex.dice_sum_distribution(2)
    assert list(d) == list(range(2, 13))
    assert d[7] == Fraction(1, 6)
    assert d[2] == Fraction(1, 36)
    assert all(isinstance(p, Fraction) for p in d.values())
    assert sum(d.values()) == 1


def test_dice_edges():
    assert ex.dice_sum_distribution(0) == {0: Fraction(1)}
    assert ex.dice_sum_distribution(1, faces=2) == {1: Fraction(1, 2), 2: Fraction(1, 2)}
    with pytest.raises(ValueError):
        ex.dice_sum_distribution(-1)


def test_many_dice_exact_and_fast():
    d = ex.dice_sum_distribution(30)
    assert sum(d.values()) == 1
    assert d[30] == Fraction(1, 6**30)  # exact : un float donnerait ~4.5e-24 approximé


def test_mean_variance_dice():
    mean, var = ex.mean_and_variance(ex.dice_sum_distribution(3))
    assert mean == Fraction(21, 2)
    assert var == Fraction(35, 4)  # 3 x 35/12


def test_mean_variance_invalid():
    with pytest.raises(ValueError):
        ex.mean_and_variance({1: Fraction(1, 2), 2: Fraction(1, 3)})


def test_mean_variance_vs_simulation():
    rng = np.random.default_rng(0)
    sims = rng.integers(1, 7, size=(400_000, 4)).sum(axis=1)
    mean, var = ex.mean_and_variance(ex.dice_sum_distribution(4))
    assert float(mean) == pytest.approx(sims.mean(), abs=0.02)
    assert float(var) == pytest.approx(sims.var(), rel=0.01)


# --- maximum de dés ----------------------------------------------------------

@pytest.mark.parametrize(
    "n,faces,expected",
    [(1, 6, Fraction(7, 2)), (2, 6, Fraction(161, 36)), (3, 6, Fraction(119, 24)), (2, 2, Fraction(7, 4))],
)
def test_expected_max(n, faces, expected):
    assert ex.expected_max_of_dice(n, faces) == expected


def test_expected_max_vs_simulation():
    rng = np.random.default_rng(1)
    sims = rng.integers(1, 7, size=(300_000, 5)).max(axis=1)
    assert float(ex.expected_max_of_dice(5)) == pytest.approx(sims.mean(), abs=0.01)


# --- temps d'attente d'un motif ----------------------------------------------

@pytest.mark.parametrize(
    "pattern,expected",
    [("H", 2), ("HT", 4), ("HH", 6), ("HTH", 10), ("HHT", 8), ("HHH", 14), ("HTHT", 20), ("THTH", 20)],
)
def test_expected_flips(pattern, expected):
    # Piège : HH et HT ont la même probabilité par paire de lancers, mais pas le même temps d'attente.
    assert ex.expected_flips_until(pattern) == expected


@pytest.mark.parametrize("bad", ["", "HX", "ht"])
def test_expected_flips_invalid(bad):
    with pytest.raises(ValueError):
        ex.expected_flips_until(bad)


@pytest.mark.parametrize("pattern", ["HH", "HT", "HTH"])
def test_simulated_flips(pattern):
    est = ex.simulate_flips_until(pattern, 100_000, seed=4)
    assert est == pytest.approx(float(ex.expected_flips_until(pattern)), rel=0.03)


def test_simulated_flips_reproducible():
    assert ex.simulate_flips_until("HT", 1000, seed=9) == ex.simulate_flips_until("HT", 1000, seed=9)


# --- log-normale -------------------------------------------------------------

def test_lognormal_moments():
    m, v = ex.lognormal_moments(0.0, 1.0)
    assert m == pytest.approx(np.exp(0.5), rel=1e-12)
    assert v == pytest.approx((np.e - 1) * np.e, rel=1e-12)


def test_lognormal_jensen():
    # Piège : E[exp(X)] != exp(E[X]).
    m, _ = ex.lognormal_moments(0.05, 0.2)
    assert m > np.exp(0.05)


def test_lognormal_degenerate_and_invalid():
    m, v = ex.lognormal_moments(1.0, 0.0)
    assert m == pytest.approx(np.e) and v == 0.0
    with pytest.raises(ValueError):
        ex.lognormal_moments(0.0, -0.1)


def test_lognormal_small_sigma_precision():
    # Variance relative ≈ sigma² : une soustraction exp(s²) - 1 naïve perd des chiffres.
    _, v = ex.lognormal_moments(0.0, 1e-8)
    assert v == pytest.approx(1e-16, rel=1e-6)


def test_lognormal_vs_simulation():
    rng = np.random.default_rng(2)
    x = np.exp(rng.normal(0.1, 0.3, 1_000_000))
    m, v = ex.lognormal_moments(0.1, 0.3)
    assert m == pytest.approx(x.mean(), rel=2e-3)
    assert v == pytest.approx(x.var(), rel=1e-2)
