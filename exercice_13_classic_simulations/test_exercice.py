"""Tests — exercice 13 : anniversaires, Monty Hall, ruine du joueur."""
import time

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


def within(est, p, n_sims, k=4.0):
    """|estimation - p| <= k erreurs-types binomiales."""
    se = np.sqrt(p * (1 - p) / n_sims)
    return abs(est - p) <= k * se + 1e-12


# --- anniversaires -----------------------------------------------------------

def test_birthday_exact_values():
    assert ex.birthday_exact(23) == pytest.approx(0.5072972343, abs=1e-9)
    assert ex.birthday_exact(50) == pytest.approx(0.9703735796, abs=1e-9)
    assert ex.birthday_exact(2, days=2) == pytest.approx(0.5)


def test_birthday_exact_edges():
    assert ex.birthday_exact(0) == 0.0
    assert ex.birthday_exact(1) == 0.0
    assert ex.birthday_exact(366) == 1.0
    assert ex.birthday_exact(10**7) == 1.0   # ne doit pas boucler 10 millions de fois
    with pytest.raises(ValueError):
        ex.birthday_exact(-1)


def test_smallest_group():
    assert ex.smallest_group_for(0.5) == 23
    assert ex.smallest_group_for(0.99) == 57
    assert ex.smallest_group_for(0.0) == 0
    assert ex.smallest_group_for(1.0) == 366   # piège : en flottant, P « vaut » 1.0 dès n = 153
    with pytest.raises(ValueError):
        ex.smallest_group_for(1.5)


def test_birthday_simulated():
    est = ex.birthday_simulated(23, 200_000, seed=1)
    assert within(est, ex_ref_birthday(23), 200_000)
    assert ex.birthday_simulated(23, 1000, seed=5) == ex.birthday_simulated(23, 1000, seed=5)
    assert ex.birthday_simulated(1, 100, seed=0) == 0.0


def ex_ref_birthday(n):
    return 1 - np.prod((365 - np.arange(n)) / 365)


def test_birthday_simulated_is_vectorized():
    start = time.perf_counter()
    ex.birthday_simulated(40, 200_000, seed=2)
    assert time.perf_counter() - start < 3.0


# --- Monty Hall --------------------------------------------------------------

@pytest.mark.parametrize("switch,p", [(True, 2 / 3), (False, 1 / 3)])
def test_monty_hall_3_doors(switch, p):
    assert within(ex.monty_hall_simulated(300_000, switch, seed=11), p, 300_000)


@pytest.mark.parametrize("n_doors", [4, 10])
def test_monty_hall_n_doors(n_doors):
    # Piège : avec n portes, changer ne fait pas gagner « avec proba (n-1)/n ».
    p_switch = (n_doors - 1) / (n_doors * (n_doors - 2))
    assert within(ex.monty_hall_simulated(300_000, True, seed=3, n_doors=n_doors), p_switch, 300_000)
    assert within(ex.monty_hall_simulated(300_000, False, seed=3, n_doors=n_doors), 1 / n_doors, 300_000)


def test_monty_hall_invalid():
    with pytest.raises(ValueError):
        ex.monty_hall_simulated(100, True, seed=0, n_doors=2)


# --- ruine du joueur ---------------------------------------------------------

@pytest.mark.parametrize(
    "i,n,p,expected",
    [
        (5, 10, 0.5, 0.5),
        (1, 3, 0.5, 1 / 3),
        (3, 10, 0.6, (1 - (2 / 3) ** 3) / (1 - (2 / 3) ** 10)),
        (3, 10, 0.4, (1 - 1.5**3) / (1 - 1.5**10)),
        (0, 10, 0.7, 0.0),
        (10, 10, 0.3, 1.0),
        (4, 10, 0.0, 0.0),
        (4, 10, 1.0, 1.0),
    ],
)
def test_ruin_exact(i, n, p, expected):
    assert ex.gambler_ruin_exact(i, n, p) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_ruin_exact_near_half_is_continuous():
    # Piège : p = 0.5 + 1e-13 ne doit pas produire 0/0 ni une valeur aberrante.
    assert ex.gambler_ruin_exact(30, 100, 0.5 + 1e-13) == pytest.approx(0.3, abs=1e-6)


def test_ruin_exact_extreme_no_overflow():
    # Piège : r**n déborde (1.5**5000) ; résultat attendu ≈ (2/3)**10.
    res = ex.gambler_ruin_exact(4990, 5000, 0.4)
    assert np.isfinite(res)
    assert res == pytest.approx((2 / 3) ** 10, rel=1e-9)
    assert ex.gambler_ruin_exact(10, 5000, 0.6) == pytest.approx(1 - (2 / 3) ** 10, rel=1e-9)


@pytest.mark.parametrize("args", [(-1, 10, 0.5), (11, 10, 0.5), (1, 0, 0.5), (1, 10, 1.2)])
def test_ruin_invalid(args):
    with pytest.raises(ValueError):
        ex.gambler_ruin_exact(*args)


@pytest.mark.parametrize("i,n,p", [(3, 10, 0.5), (3, 10, 0.55), (7, 12, 0.45)])
def test_ruin_simulated(i, n, p):
    est = ex.gambler_ruin_simulated(i, n, p, 100_000, seed=8)
    assert within(est, ex.gambler_ruin_exact(i, n, p), 100_000)
