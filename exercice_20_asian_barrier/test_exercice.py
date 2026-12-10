"""Tests — exercice 20 : options asiatiques et à barrière."""
import numpy as np
import pytest
from scipy.stats import norm

from _loader import load_exercise

ex = load_exercise(__file__)

S0, K, R, SIGMA, T = 100.0, 100.0, 0.03, 0.25, 1.0


def bs_call(s, k, r, sigma, t):
    d1 = (np.log(s / k) + (r + sigma**2 / 2) * t) / (sigma * np.sqrt(t))
    return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d1 - sigma * np.sqrt(t))


def geometric_asian_call(s, k, r, sigma, t, n):
    """Formule fermée : call sur moyenne géométrique discrète aux dates iT/n, i = 1..n."""
    m = np.log(s) + (r - sigma**2 / 2) * t * (n + 1) / (2 * n)
    v = sigma**2 * t * (n + 1) * (2 * n + 1) / (6 * n**2)
    d1 = (m - np.log(k) + v) / np.sqrt(v)
    d2 = d1 - np.sqrt(v)
    return np.exp(-r * t) * (np.exp(m + v / 2) * norm.cdf(d1) - k * norm.cdf(d2))


def down_and_out_call_continuous(s, k, h, r, sigma, t):
    """Down-and-out call, barrière continue H < K (Hull)."""
    lam = (r + sigma**2 / 2) / sigma**2
    y = np.log(h**2 / (s * k)) / (sigma * np.sqrt(t)) + lam * sigma * np.sqrt(t)
    cdi = s * (h / s) ** (2 * lam) * norm.cdf(y) - k * np.exp(-r * t) * (h / s) ** (2 * lam - 2) * norm.cdf(
        y - sigma * np.sqrt(t))
    return bs_call(s, k, r, sigma, t) - cdi


# --- asiatique ---------------------------------------------------------------

@pytest.mark.parametrize("n_steps", [1, 12, 52])
def test_geometric_asian_matches_closed_form(n_steps):
    price, se = ex.asian_call_mc(S0, K, R, SIGMA, T, n_steps, 200_000, seed=1, average="geometric")
    assert abs(price - geometric_asian_call(S0, K, R, SIGMA, T, n_steps)) < 4 * se


def test_asian_with_one_date_is_european():
    # Moyenne sur la seule date t_1 = T : on retrouve le call européen.
    price, se = ex.asian_call_mc(S0, K, R, SIGMA, T, 1, 200_000, seed=2)
    assert abs(price - bs_call(S0, K, R, SIGMA, T)) < 4 * se


def test_arithmetic_vs_geometric_and_european():
    a, _ = ex.asian_call_mc(S0, K, R, SIGMA, T, 52, 100_000, seed=3, average="arithmetic")
    g, _ = ex.asian_call_mc(S0, K, R, SIGMA, T, 52, 100_000, seed=3, average="geometric")
    assert a > g                           # moyenne arithmétique >= géométrique, trajectoire par trajectoire
    assert a < bs_call(S0, K, R, SIGMA, T)  # la moyenne réduit la volatilité effective
    # Valeur de référence (Monte Carlo, 10 millions de trajectoires) : 6.4963.
    assert a == pytest.approx(6.4963, abs=0.08)


def test_asian_invalid():
    with pytest.raises(ValueError):
        ex.asian_call_mc(S0, K, R, SIGMA, T, 12, 1000, seed=0, average="harmonic")
    with pytest.raises(ValueError):
        ex.asian_call_mc(S0, K, R, SIGMA, T, 0, 1000, seed=0)


# --- barrière ----------------------------------------------------------------

@pytest.mark.parametrize("pair,h", [(("down-and-out", "down-and-in"), 85.0), (("up-and-out", "up-and-in"), 120.0)])
def test_in_out_parity(pair, h):
    out, _ = ex.barrier_call_mc(S0, K, h, R, SIGMA, T, 100, 50_000, seed=4, kind=pair[0])
    in_, _ = ex.barrier_call_mc(S0, K, h, R, SIGMA, T, 100, 50_000, seed=4, kind=pair[1])
    assert out + in_ == pytest.approx(bs_call(S0, K, R, SIGMA, T), abs=0.15)
    assert out >= 0 and in_ >= 0


def test_in_out_parity_exact_same_paths():
    out, _ = ex.barrier_call_mc(S0, K, 90.0, R, SIGMA, T, 50, 20_000, seed=5, kind="down-and-out")
    in_, _ = ex.barrier_call_mc(S0, K, 90.0, R, SIGMA, T, 50, 20_000, seed=5, kind="down-and-in")
    out2, _ = ex.barrier_call_mc(S0, K, 1e-9, R, SIGMA, T, 50, 20_000, seed=5, kind="down-and-out")
    assert out + in_ == pytest.approx(out2, rel=1e-12)  # barrière inatteignable = vanille, mêmes trajectoires


def test_discrete_monitoring_bias():
    # Piège : la surveillance discrète rate des franchissements -> knock-out plus cher que la formule continue.
    h = 90.0
    cont = down_and_out_call_continuous(S0, K, h, R, SIGMA, T)
    price, se = ex.barrier_call_mc(S0, K, h, R, SIGMA, T, 12, 200_000, seed=6, kind="down-and-out")
    assert price > cont + 4 * se
    # Correction de Broadie-Glasserman-Kou : barrière décalée de exp(-0.5826 sigma sqrt(dt)).
    shifted = h * np.exp(-0.5826 * SIGMA * np.sqrt(T / 250))
    fine, se_f = ex.barrier_call_mc(S0, K, h, R, SIGMA, T, 250, 200_000, seed=7, kind="down-and-out")
    assert abs(fine - down_and_out_call_continuous(S0, K, shifted, R, SIGMA, T)) < 4 * se_f + 0.02


def test_barrier_already_breached():
    assert ex.barrier_call_mc(80.0, K, 85.0, R, SIGMA, T, 10, 1000, seed=0, kind="down-and-out") == (0.0, 0.0)
    out, _ = ex.barrier_call_mc(130.0, K, 120.0, R, SIGMA, T, 10, 1000, seed=0, kind="up-and-out")
    assert out == 0.0


def test_barrier_touch_is_inclusive():
    # Barrière égale au spot : touchée dès t_0.
    assert ex.barrier_call_mc(S0, K, S0, R, SIGMA, T, 10, 1000, seed=0, kind="down-and-out")[0] == 0.0


def test_up_and_out_cheaper_than_vanilla():
    p, _ = ex.barrier_call_mc(S0, K, 130.0, R, SIGMA, T, 100, 100_000, seed=8, kind="up-and-out")
    assert 0 < p < 0.5 * bs_call(S0, K, R, SIGMA, T)


@pytest.mark.parametrize("kwargs", [{"kind": "double-knock-out"}, {"barrier": -5.0}, {"n_paths": 1}, {"sigma": 0.0}])
def test_barrier_invalid(kwargs):
    args = {"s0": S0, "k": K, "barrier": 90.0, "r": R, "sigma": SIGMA, "maturity": T, "n_steps": 10,
            "n_paths": 100, "seed": 0} | kwargs
    with pytest.raises(ValueError):
        ex.barrier_call_mc(**args)
