"""Tests — exercice 21 : Black-Scholes, grecques, parité call-put."""
import math

import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

BASE = {"s": 100.0, "k": 100.0, "maturity": 1.0, "r": 0.05, "sigma": 0.2}


def test_reference_values():
    assert ex.bs_price(**BASE, option="call") == pytest.approx(10.450583572185565, rel=1e-12)
    assert ex.bs_price(**BASE, option="put") == pytest.approx(5.573526022256971, rel=1e-12)


def test_reference_with_dividend():
    # Hull : S=K=100, T=1, r=5 %, q=3 %, sigma=20 %.
    assert ex.bs_price(**BASE, option="call", q=0.03) == pytest.approx(8.652528553943291, rel=1e-10)


@pytest.mark.parametrize("q", [0.0, 0.03])
@pytest.mark.parametrize("k", [70.0, 100.0, 140.0])
def test_put_call_parity(k, q):
    args = BASE | {"k": k}
    c = ex.bs_price(**args, option="call", q=q)
    p = ex.bs_price(**args, option="put", q=q)
    assert ex.put_call_parity_gap(c, p, args["s"], k, args["maturity"], args["r"], q) == pytest.approx(0, abs=1e-10)


def test_parity_gap_detects_arbitrage():
    c = ex.bs_price(**BASE, option="call")
    p = ex.bs_price(**BASE, option="put")
    assert ex.put_call_parity_gap(c + 0.5, p, 100, 100, 1, 0.05) == pytest.approx(0.5, abs=1e-12)


def test_expiry_is_intrinsic():
    assert ex.bs_price(110, 100, 0.0, 0.05, 0.2, "call") == 10.0
    assert ex.bs_price(110, 100, 0.0, 0.05, 0.2, "put") == 0.0
    assert ex.bs_price(90, 100, 0.0, 0.05, 0.2, "put") == 10.0


def test_zero_vol_is_discounted_forward_intrinsic():
    # Piège : avec sigma = 0, ce n'est pas max(S - K, 0) mais max(S e^{-qT} - K e^{-rT}, 0).
    assert ex.bs_price(100, 100, 1.0, 0.05, 0.0, "call") == pytest.approx(100 - 100 * math.exp(-0.05), rel=1e-12)
    assert ex.bs_price(100, 100, 1.0, 0.05, 0.0, "put") == 0.0
    assert ex.bs_price(100, 104, 1.0, 0.05, 1e-9, "call") == pytest.approx(
        ex.bs_price(100, 104, 1.0, 0.05, 0.0, "call"), abs=1e-8)


def test_limits_and_extremes():
    assert ex.bs_price(100, 1e6, 1.0, 0.05, 0.2, "call") == pytest.approx(0.0, abs=1e-300)
    assert ex.bs_price(100, 100, 1.0, 0.05, 20.0, "call") == pytest.approx(100.0, rel=1e-6)
    tiny_t = ex.bs_price(100, 100, 1e-12, 0.05, 0.2, "call")
    assert math.isfinite(tiny_t) and tiny_t == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("bad", [{"s": 0.0}, {"k": -1.0}, {"maturity": -0.1}, {"sigma": -0.2}])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        ex.bs_price(**(BASE | bad))


def test_invalid_option():
    with pytest.raises(ValueError):
        ex.bs_price(**BASE, option="digital")


# --- grecques ----------------------------------------------------------------

def finite_diff(param, h, option, q, **kw):
    args = BASE | kw
    up = ex.bs_price(**(args | {param: args[param] + h}), option=option, q=q)
    dn = ex.bs_price(**(args | {param: args[param] - h}), option=option, q=q)
    return (up - dn) / (2 * h), up, dn


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.02])
@pytest.mark.parametrize("k", [80.0, 100.0, 125.0])
def test_greeks_against_finite_differences(option, q, k):
    g = ex.bs_greeks(**(BASE | {"k": k}), option=option, q=q)
    assert set(g) == {"delta", "gamma", "vega", "theta", "rho"}
    delta, up, dn = finite_diff("s", 1e-3, option, q, k=k)
    mid = ex.bs_price(**(BASE | {"k": k}), option=option, q=q)
    assert g["delta"] == pytest.approx(delta, rel=1e-6, abs=1e-9)
    assert g["gamma"] == pytest.approx((up - 2 * mid + dn) / 1e-6, rel=1e-3)
    assert g["vega"] == pytest.approx(finite_diff("sigma", 1e-5, option, q, k=k)[0], rel=1e-6)
    assert g["rho"] == pytest.approx(finite_diff("r", 1e-6, option, q, k=k)[0], rel=1e-5)
    # Piège : theta = dV/dt = -dV/dT.
    assert g["theta"] == pytest.approx(-finite_diff("maturity", 1e-6, option, q, k=k)[0], rel=1e-5)


def test_greeks_signs_and_bounds():
    gc = ex.bs_greeks(**BASE, option="call")
    gp = ex.bs_greeks(**BASE, option="put")
    assert 0 < gc["delta"] < 1 and -1 < gp["delta"] < 0
    assert gc["delta"] - gp["delta"] == pytest.approx(1.0, rel=1e-12)
    assert gc["gamma"] == pytest.approx(gp["gamma"]) and gc["vega"] == pytest.approx(gp["vega"])
    assert gc["theta"] < 0
    assert gc["vega"] == pytest.approx(37.52403469169379, rel=1e-10)  # par unité de vol (1.00 = 100 %)


def test_greeks_undefined_at_expiry():
    with pytest.raises(ValueError):
        ex.bs_greeks(**(BASE | {"maturity": 0.0}))
    with pytest.raises(ValueError):
        ex.bs_greeks(**(BASE | {"sigma": 0.0}))
