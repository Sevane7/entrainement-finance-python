"""Solution de référence — exercice 21 : Black-Scholes, grecques, parité call-put."""
from __future__ import annotations

import math

from scipy.stats import norm


def _check(s: float, k: float, maturity: float, sigma: float, option: str) -> None:
    if s <= 0 or k <= 0 or maturity < 0 or sigma < 0:
        raise ValueError("s > 0, k > 0, maturity >= 0 et sigma >= 0 requis")
    if option not in ("call", "put"):
        raise ValueError("option doit valoir 'call' ou 'put'")


def _d1_d2(s: float, k: float, maturity: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    vol_sqrt_t = sigma * math.sqrt(maturity)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma**2) * maturity) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(s: float, k: float, maturity: float, r: float, sigma: float, option: str = "call", q: float = 0.0) -> float:
    """Prix Black-Scholes-Merton (dividende continu q) ; cas limites T = 0 et sigma = 0 gérés."""
    _check(s, k, maturity, sigma, option)
    fwd_s = s * math.exp(-q * maturity)
    disc_k = k * math.exp(-r * maturity)
    if maturity == 0 or sigma == 0:
        intrinsic = fwd_s - disc_k if option == "call" else disc_k - fwd_s
        return max(intrinsic, 0.0)
    d1, d2 = _d1_d2(s, k, maturity, r, sigma, q)
    if option == "call":
        return fwd_s * norm.cdf(d1) - disc_k * norm.cdf(d2)
    return disc_k * norm.cdf(-d2) - fwd_s * norm.cdf(-d1)


def bs_greeks(
    s: float, k: float, maturity: float, r: float, sigma: float, option: str = "call", q: float = 0.0
) -> dict[str, float]:
    """Delta, gamma, vega (par unité de vol), theta (par an, dV/dt), rho (par unité de taux)."""
    _check(s, k, maturity, sigma, option)
    if maturity == 0 or sigma == 0:
        raise ValueError("grecques définies pour maturity > 0 et sigma > 0")
    d1, d2 = _d1_d2(s, k, maturity, r, sigma, q)
    eq, er = math.exp(-q * maturity), math.exp(-r * maturity)
    pdf = norm.pdf(d1)
    gamma = eq * pdf / (s * sigma * math.sqrt(maturity))
    vega = s * eq * pdf * math.sqrt(maturity)
    decay = -s * eq * pdf * sigma / (2 * math.sqrt(maturity))
    if option == "call":
        delta = eq * norm.cdf(d1)
        theta = decay - r * k * er * norm.cdf(d2) + q * s * eq * norm.cdf(d1)
        rho = k * maturity * er * norm.cdf(d2)
    else:
        delta = -eq * norm.cdf(-d1)
        theta = decay + r * k * er * norm.cdf(-d2) - q * s * eq * norm.cdf(-d1)
        rho = -k * maturity * er * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def put_call_parity_gap(
    call: float, put: float, s: float, k: float, maturity: float, r: float, q: float = 0.0
) -> float:
    """Écart à la parité : C - P - (S e^{-qT} - K e^{-rT}). Nul sans arbitrage."""
    return call - put - (s * math.exp(-q * maturity) - k * math.exp(-r * maturity))
