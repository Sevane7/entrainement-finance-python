"""Tests — exercice 19 : option européenne par Monte Carlo, réduction de variance."""
import numpy as np
import pytest
from scipy.stats import norm

from _loader import load_exercise

ex = load_exercise(__file__)

S0, K, R, SIGMA, T = 100.0, 105.0, 0.03, 0.2, 1.0
METHODS = ["plain", "antithetic", "control"]


def bs(s, k, r, sigma, t, option):
    d1 = (np.log(s / k) + (r + sigma**2 / 2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    if option == "call":
        return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    return k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("option", ["call", "put"])
def test_price_close_to_black_scholes(method, option):
    price, se = ex.mc_european(S0, K, R, SIGMA, T, 200_000, seed=1, option=option, method=method)
    assert abs(price - bs(S0, K, R, SIGMA, T, option)) < 4 * se
    assert 0 < se < 0.05


def test_risk_neutral_drift_not_real_world():
    # Piège : le drift de simulation est r ; aucune espérance de rendement n'est passée en paramètre.
    price, se = ex.mc_european(S0, K, 0.10, SIGMA, T, 200_000, seed=2)
    assert abs(price - bs(S0, K, 0.10, SIGMA, T, "call")) < 4 * se


def test_variance_reduction_effective():
    se = {m: ex.mc_european(S0, K, R, SIGMA, T, 100_000, seed=3, method=m)[1] for m in METHODS}
    assert se["antithetic"] < 0.85 * se["plain"]
    assert se["control"] < 0.6 * se["plain"]


@pytest.mark.parametrize("method", METHODS)
def test_reported_standard_error_is_honest(method):
    # Piège (antithétique) : les 2n tirages ne sont pas indépendants ; l'erreur-type se calcule sur les n paires.
    # Strike 80 (dans la monnaie) : une erreur-type naïve serait fausse d'un facteur ~2.8.
    reps = [ex.mc_european(S0, 80.0, R, SIGMA, T, 4_000, seed=100 + i, method=method) for i in range(300)]
    prices, ses = np.array(reps).T
    assert prices.std(ddof=1) / ses.mean() == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("method", METHODS)
def test_reproducible(method):
    a = ex.mc_european(S0, K, R, SIGMA, T, 1000, seed=7, method=method)
    assert a == ex.mc_european(S0, K, R, SIGMA, T, 1000, seed=7, method=method)


def test_put_call_parity_on_estimates():
    c, sc = ex.mc_european(S0, K, R, SIGMA, T, 200_000, seed=8, option="call", method="control")
    p, sp = ex.mc_european(S0, K, R, SIGMA, T, 200_000, seed=8, option="put", method="control")
    assert abs((c - p) - (S0 - K * np.exp(-R * T))) < 4 * np.hypot(sc, sp)


def test_deep_out_of_the_money():
    price, se = ex.mc_european(S0, 400.0, R, SIGMA, T, 50_000, seed=9)
    assert price >= 0 and price < 1e-4 and np.isfinite(se)


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "quasi"}, {"option": "straddle"}, {"n_paths": 1}, {"sigma": 0.0}, {"maturity": 0.0}, {"s0": -1.0},
     {"method": "antithetic", "n_paths": 1001}],
)
def test_invalid(kwargs):
    args = {"s0": S0, "k": K, "r": R, "sigma": SIGMA, "maturity": T, "n_paths": 1000, "seed": 0} | kwargs
    with pytest.raises(ValueError):
        ex.mc_european(**args)
