"""Solution de référence — exercice 22 : volatilité implicite (Newton-Raphson, dichotomie)."""
from __future__ import annotations

import math

from scipy.stats import norm


# --- Fourni (identique au squelette) -----------------------------------------

def bs_price(s: float, k: float, maturity: float, r: float, sigma: float, option: str = "call", q: float = 0.0) -> float:
    """Prix Black-Scholes-Merton (fourni)."""
    fwd_s, disc_k = s * math.exp(-q * maturity), k * math.exp(-r * maturity)
    if sigma == 0 or maturity == 0:
        return max(fwd_s - disc_k, 0.0) if option == "call" else max(disc_k - fwd_s, 0.0)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma**2) * maturity) / (sigma * math.sqrt(maturity))
    d2 = d1 - sigma * math.sqrt(maturity)
    if option == "call":
        return fwd_s * norm.cdf(d1) - disc_k * norm.cdf(d2)
    return disc_k * norm.cdf(-d2) - fwd_s * norm.cdf(-d1)


def bs_vega(s: float, k: float, maturity: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Vega Black-Scholes-Merton par unité de volatilité (fourni)."""
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma**2) * maturity) / (sigma * math.sqrt(maturity))
    return s * math.exp(-q * maturity) * norm.pdf(d1) * math.sqrt(maturity)


# --- À écrire ----------------------------------------------------------------

def price_bounds(s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0) -> tuple[float, float]:
    """Bornes de non-arbitrage (inf, sup) du prix d'une option européenne."""
    if option not in ("call", "put"):
        raise ValueError("option doit valoir 'call' ou 'put'")
    fwd_s, disc_k = s * math.exp(-q * maturity), k * math.exp(-r * maturity)
    if option == "call":
        return max(fwd_s - disc_k, 0.0), fwd_s
    return max(disc_k - fwd_s, 0.0), disc_k


def _check_price(price: float, s: float, k: float, maturity: float, r: float, option: str, q: float) -> float:
    """Valide les entrées ; renvoie la borne inférieure."""
    if s <= 0 or k <= 0 or maturity <= 0:
        raise ValueError("s > 0, k > 0 et maturity > 0 requis")
    low, high = price_bounds(s, k, maturity, r, option, q)
    if not low - 1e-12 <= price < high:
        raise ValueError(f"prix hors des bornes de non-arbitrage [{low:.6g}, {high:.6g}[")
    return low


def implied_vol_bisection(
    price: float, s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0,
    lo: float = 1e-8, hi: float = 10.0, tol: float = 1e-10, max_iter: int = 200,
) -> float:
    """Volatilité implicite par dichotomie sur [lo, hi] ; le prix est croissant en sigma."""
    low = _check_price(price, s, k, maturity, r, option, q)
    if price <= low:
        return 0.0
    if bs_price(s, k, maturity, r, hi, option, q) < price:
        raise ValueError("volatilité implicite au-delà de hi")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if bs_price(s, k, maturity, r, mid, option, q) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def implied_vol_newton(
    price: float, s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0,
    sigma0: float = 0.2, tol: float = 1e-10, max_iter: int = 50,
) -> float:
    """Newton-Raphson ; RuntimeError si vega quasi nulle, sigma hors de ]0, 10] ou non-convergence."""
    low = _check_price(price, s, k, maturity, r, option, q)
    if price <= low:
        return 0.0
    sigma = sigma0
    for _ in range(max_iter):
        diff = bs_price(s, k, maturity, r, sigma, option, q) - price
        if abs(diff) < tol:
            return sigma
        vega = bs_vega(s, k, maturity, r, sigma, q)
        if vega < 1e-12:
            raise RuntimeError("vega quasi nulle : Newton ne peut pas progresser")
        sigma -= diff / vega
        if not 0 < sigma <= 10:
            raise RuntimeError("Newton sort du domaine des volatilités")
    raise RuntimeError("Newton n'a pas convergé")


def implied_vol(price: float, s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0) -> float:
    """Version robuste : Newton depuis le point d'inflexion du prix en sigma, repli sur la dichotomie."""
    low = _check_price(price, s, k, maturity, r, option, q)
    if price <= low:
        return 0.0
    # Point d'inflexion de sigma -> prix : Newton y converge de façon monotone (Manaster-Koehler).
    log_moneyness = math.log(s / k) + (r - q) * maturity
    sigma0 = max(math.sqrt(2 * abs(log_moneyness) / maturity), 0.1)
    try:
        return implied_vol_newton(price, s, k, maturity, r, option, q, sigma0=sigma0, tol=1e-12, max_iter=100)
    except RuntimeError:
        return implied_vol_bisection(price, s, k, maturity, r, option, q, tol=1e-12)
