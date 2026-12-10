"""Tests — exercice 24 : convergence CRR -> Black-Scholes."""
import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

S, R, SIGMA, T = 100.0, 0.05, 0.2, 1.0
EVEN = [50, 100, 200, 400, 800]


def test_crr_errors_shape_and_definition():
    steps = [10, 11, 25]
    errs = ex.crr_errors(S, 100.0, T, R, SIGMA, steps)
    assert errs.shape == (3,)
    ref = ex.bs_price(S, 100.0, T, R, SIGMA)
    np.testing.assert_allclose(errs, [ex.crr_price(S, 100.0, T, R, SIGMA, n) - ref for n in steps], rtol=1e-12)


def test_atm_odd_even_oscillation():
    errs = ex.crr_errors(S, 100.0, T, R, SIGMA, [100, 101, 200, 201, 400, 401])
    assert np.all(errs[::2] < 0) and np.all(errs[1::2] > 0)


def test_atm_first_order_convergence():
    errs = ex.crr_errors(S, 100.0, T, R, SIGMA, EVEN)
    assert ex.convergence_order(EVEN, np.abs(errs)) == pytest.approx(-1.0, abs=0.05)


def test_convergence_order_exact_power_laws():
    assert ex.convergence_order([10, 100], np.array([0.1, 0.01])) == pytest.approx(-1.0)
    assert ex.convergence_order([10, 20, 40], 3.0 / np.array([10, 20, 40]) ** 2) == pytest.approx(-2.0)


def test_convergence_order_uses_absolute_value():
    # Piège : log d'une erreur négative.
    assert ex.convergence_order([10, 100], np.array([-0.1, -0.01])) == pytest.approx(-1.0)


@pytest.mark.parametrize("steps,errs", [([10], [0.1]), ([10, 20], [0.1]), ([10, 20], [0.1, 0.0])])
def test_convergence_order_invalid(steps, errs):
    with pytest.raises(ValueError):
        ex.convergence_order(steps, np.array(errs))


def test_odd_even_average_atm():
    ref = ex.bs_price(S, 100.0, T, R, SIGMA)
    raw = abs(ex.crr_price(S, 100.0, T, R, SIGMA, 100) - ref)
    smooth = abs(ex.odd_even_average(S, 100.0, T, R, SIGMA, 100) - ref)
    assert smooth < raw / 10


def test_richardson_atm_second_order():
    ref = ex.bs_price(S, 100.0, T, R, SIGMA)
    errs = np.array([ex.richardson_price(S, 100.0, T, R, SIGMA, n) - ref for n in [50, 100, 200]])
    assert abs(errs[1]) < 1e-4
    assert ex.convergence_order([50, 100, 200], np.abs(errs)) == pytest.approx(-2.0, abs=0.2)


@pytest.mark.parametrize("option", ["call", "put"])
def test_richardson_put_and_call(option):
    ref = ex.bs_price(S, 100.0, T, R, SIGMA, option)
    assert ex.richardson_price(S, 100.0, T, R, SIGMA, 200, option) == pytest.approx(ref, abs=2e-5)


def test_out_of_the_money_error_is_not_monotonic():
    # Piège : hors de la monnaie, la position du strike entre deux nœuds fait osciller l'erreur ;
    # doubler le nombre de pas ne divise pas toujours l'erreur par deux.
    errs = np.abs(ex.crr_errors(S, 110.0, T, R, SIGMA, [800, 1600]))
    assert errs[1] > errs[0]


def test_odd_even_invalid():
    with pytest.raises(ValueError):
        ex.odd_even_average(S, 100.0, T, R, SIGMA, 0)
