"""Tests — exercice 22 : volatilité implicite."""
import itertools
import math

import pytest
from scipy.stats import norm

from _loader import load_exercise

ex = load_exercise(__file__)


def bs(s, k, t, r, sigma, option="call", q=0.0):
    d1 = (math.log(s / k) + (r - q + sigma**2 / 2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    if option == "call":
        return s * math.exp(-q * t) * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d2)
    return k * math.exp(-r * t) * norm.cdf(-d2) - s * math.exp(-q * t) * norm.cdf(-d1)


def vega(s, k, t, r, sigma, q=0.0):
    d1 = (math.log(s / k) + (r - q + sigma**2 / 2) * t) / (sigma * math.sqrt(t))
    return s * math.exp(-q * t) * norm.pdf(d1) * math.sqrt(t)


GRID = [
    (k, t, sigma, option)
    for k, t, sigma, option in itertools.product(
        [50.0, 80.0, 100.0, 120.0, 200.0], [0.02, 0.25, 1.0, 5.0], [0.05, 0.2, 0.6, 2.0], ["call", "put"]
    )
    if vega(100.0, k, t, 0.02, sigma) > 1e-3  # au-delà, le prix ne contient plus d'information sur sigma
]

assert len(GRID) > 80  # la grille filtrée reste représentative


# --- bornes ------------------------------------------------------------------

def test_price_bounds():
    lo, hi = ex.price_bounds(110.0, 100.0, 1.0, 0.05, "call")
    assert lo == pytest.approx(110 - 100 * math.exp(-0.05)) and hi == 110.0
    lo, hi = ex.price_bounds(110.0, 100.0, 1.0, 0.05, "put")
    assert lo == 0.0 and hi == pytest.approx(100 * math.exp(-0.05))
    lo, hi = ex.price_bounds(100.0, 100.0, 1.0, 0.0, "call", q=0.04)
    assert hi == pytest.approx(100 * math.exp(-0.04))


@pytest.mark.parametrize("func", ["implied_vol", "implied_vol_bisection", "implied_vol_newton"])
@pytest.mark.parametrize(
    "price,option",
    [(5.0, "call"),      # piège : sous la valeur intrinsèque actualisée (≈ 14.88)
     (110.0, "call"),    # au-dessus du sous-jacent
     (96.0, "put")],     # au-dessus de K e^{-rT}
)
def test_arbitrage_prices_rejected(func, price, option):
    with pytest.raises(ValueError):
        getattr(ex, func)(price, 110.0, 100.0, 1.0, 0.05, option)


@pytest.mark.parametrize("func", ["implied_vol", "implied_vol_bisection", "implied_vol_newton"])
def test_price_at_lower_bound_gives_zero_vol(func):
    lower = 110 - 100 * math.exp(-0.05)
    assert getattr(ex, func)(lower, 110.0, 100.0, 1.0, 0.05, "call") == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("func", ["implied_vol", "implied_vol_bisection", "implied_vol_newton"])
def test_invalid_maturity(func):
    with pytest.raises(ValueError):
        getattr(ex, func)(5.0, 100.0, 100.0, 0.0, 0.05, "call")


# --- inversion ---------------------------------------------------------------

@pytest.mark.parametrize("k,t,sigma,option", GRID)
def test_robust_round_trip(k, t, sigma, option):
    price = bs(100.0, k, t, 0.02, sigma, option)
    assert ex.implied_vol(price, 100.0, k, t, 0.02, option) == pytest.approx(sigma, abs=1e-6)


@pytest.mark.parametrize("k,t,sigma,option", GRID[::3])
def test_bisection_round_trip(k, t, sigma, option):
    price = bs(100.0, k, t, 0.02, sigma, option)
    assert ex.implied_vol_bisection(price, 100.0, k, t, 0.02, option) == pytest.approx(sigma, abs=1e-6)


def test_with_dividend():
    price = bs(100.0, 95.0, 0.5, 0.03, 0.35, "put", q=0.05)
    assert ex.implied_vol(price, 100.0, 95.0, 0.5, 0.03, "put", q=0.05) == pytest.approx(0.35, abs=1e-8)


def test_newton_near_the_money_converges():
    price = bs(100.0, 105.0, 0.5, 0.01, 0.27)
    assert ex.implied_vol_newton(price, 100.0, 105.0, 0.5, 0.01) == pytest.approx(0.27, abs=1e-9)


@pytest.mark.parametrize("k,t,sigma", [(200.0, 0.02, 2.0), (50.0, 0.25, 0.6), (180.0, 0.25, 0.6)])
def test_newton_never_returns_a_wrong_value(k, t, sigma):
    # Piège : depuis sigma0 = 0.2, loin de la monnaie, la vega est quasi nulle et Newton s'envole.
    price = bs(100.0, k, t, 0.02, sigma)
    try:
        res = ex.implied_vol_newton(price, 100.0, k, t, 0.02)
    except RuntimeError as err:
        # NotImplementedError hérite de RuntimeError : un squelette vide ne doit pas passer.
        assert not isinstance(err, NotImplementedError)
        return
    assert res == pytest.approx(sigma, abs=1e-6)


def test_newton_fails_loudly_on_flat_vega():
    price = bs(100.0, 180.0, 0.25, 0.02, 0.6)
    with pytest.raises(RuntimeError) as exc_info:
        ex.implied_vol_newton(price, 100.0, 180.0, 0.25, 0.02, sigma0=0.05)
    assert not isinstance(exc_info.value, NotImplementedError)


def test_no_scipy_optimize():
    import ast
    import inspect

    ex.price_bounds(100.0, 100.0, 1.0, 0.0)
    tree = ast.parse(inspect.getsource(ex))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert "optimize" not in (node.module or "")
        if isinstance(node, ast.Import):
            assert all("optimize" not in a.name for a in node.names)
        if isinstance(node, ast.Attribute):
            assert node.attr != "optimize"
