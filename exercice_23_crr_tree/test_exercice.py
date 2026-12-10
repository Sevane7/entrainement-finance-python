"""Tests — exercice 23 : arbre binomial CRR."""
import math
import time

import pytest
from scipy.stats import norm

from _loader import load_exercise

ex = load_exercise(__file__)

S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


def bs(s, k, t, r, sigma, option="call", q=0.0):
    d1 = (math.log(s / k) + (r - q + sigma**2 / 2) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    if option == "call":
        return s * math.exp(-q * t) * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d2)
    return k * math.exp(-r * t) * norm.cdf(-d2) - s * math.exp(-q * t) * norm.cdf(-d1)


def test_one_step_by_hand():
    u, d = math.exp(SIGMA), math.exp(-SIGMA)
    p = (math.exp(R) - d) / (u - d)
    expected = math.exp(-R) * p * (S * u - K)
    assert ex.crr_price(S, K, T, R, SIGMA, 1) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("k", [80.0, 100.0, 120.0])
def test_european_converges_to_black_scholes(option, k):
    assert ex.crr_price(S, k, T, R, SIGMA, 2000, option) == pytest.approx(bs(S, k, T, R, SIGMA, option), abs=0.01)


@pytest.mark.parametrize("n", [1, 7, 50, 501])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_parity_holds_exactly_in_the_tree(n, q):
    c = ex.crr_price(S, 95.0, T, R, SIGMA, n, "call", q=q)
    p = ex.crr_price(S, 95.0, T, R, SIGMA, n, "put", q=q)
    assert c - p == pytest.approx(S * math.exp(-q * T) - 95.0 * math.exp(-R * T), abs=1e-9)


def test_american_call_without_dividend_is_european():
    # Piège : sans dividende, exercer un call américain avant l'échéance n'est jamais optimal.
    for k in (80.0, 100.0, 130.0):
        eu = ex.crr_price(S, k, T, R, SIGMA, 500, "call")
        am = ex.crr_price(S, k, T, R, SIGMA, 500, "call", american=True)
        assert am == pytest.approx(eu, rel=1e-12)


def test_american_call_with_dividend_has_premium():
    eu = ex.crr_price(S, 90.0, T, R, SIGMA, 500, "call", q=0.08)
    am = ex.crr_price(S, 90.0, T, R, SIGMA, 500, "call", american=True, q=0.08)
    assert am > eu + 0.05


def test_american_put_reference_value():
    # Valeur de référence : 6.0904 (Hull ; arbre de 10 000 pas : 6.09030).
    am = ex.crr_price(S, K, T, R, SIGMA, 5000, "put", american=True)
    assert am == pytest.approx(6.0904, abs=1e-3)
    assert am > bs(S, K, T, R, SIGMA, "put")


def test_american_put_at_least_intrinsic():
    for s in (40.0, 60.0, 80.0):
        assert ex.crr_price(s, K, T, R, SIGMA, 300, "put", american=True) >= K - s - 1e-12
    # Très dans la monnaie : exercice immédiat optimal.
    assert ex.crr_price(40.0, K, T, R, SIGMA, 300, "put", american=True) == pytest.approx(60.0, rel=1e-12)


def test_invalid_probability():
    # u = e^{0.01} < e^{0.2} : la probabilité risque-neutre dépasse 1, l'arbre admet un arbitrage.
    with pytest.raises(ValueError):
        ex.crr_price(S, K, 1.0, 0.2, 0.01, 1)


@pytest.mark.parametrize("bad", [{"n_steps": 0}, {"sigma": 0.0}, {"maturity": 0.0}, {"option": "digital"}, {"s": -1.0}])
def test_invalid_inputs(bad):
    args = {"s": S, "k": K, "maturity": T, "r": R, "sigma": SIGMA, "n_steps": 10} | bad
    with pytest.raises(ValueError):
        ex.crr_price(**args)


def test_fast_enough():
    start = time.perf_counter()
    ex.crr_price(S, K, T, R, SIGMA, 5000, "put", american=True)
    assert time.perf_counter() - start < 2.0


# --- grecques lues dans l'arbre ----------------------------------------------

def test_tree_delta_gamma_european():
    d1 = (math.log(S / K) + (R + SIGMA**2 / 2) * T) / (SIGMA * math.sqrt(T))
    delta, gamma = ex.crr_delta_gamma(S, K, T, R, SIGMA, 2000)
    assert delta == pytest.approx(norm.cdf(d1), abs=1e-3)
    assert gamma == pytest.approx(norm.pdf(d1) / (S * SIGMA * math.sqrt(T)), rel=0.01)


def test_tree_delta_american_put():
    delta, gamma = ex.crr_delta_gamma(S, K, T, R, SIGMA, 1000, "put", american=True)
    assert -1 < delta < 0 and gamma > 0
    # Très dans la monnaie (zone d'exercice) : delta = -1, gamma = 0.
    delta, gamma = ex.crr_delta_gamma(40.0, K, T, R, SIGMA, 1000, "put", american=True)
    assert delta == pytest.approx(-1.0, abs=1e-9) and gamma == pytest.approx(0.0, abs=1e-9)


def test_tree_greeks_need_two_steps():
    with pytest.raises(ValueError):
        ex.crr_delta_gamma(S, K, T, R, SIGMA, 1)
