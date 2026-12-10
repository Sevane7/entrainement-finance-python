"""Exercice 22 : volatilité implicite (Newton-Raphson, dichotomie). Voir enonce.md."""
from __future__ import annotations

import math

from scipy.stats import norm


# --- Fourni : ne pas modifier (c'est l'exercice 21) --------------------------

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
    """Bornes de non-arbitrage (inf, sup) du prix d'une option européenne. ValueError si option inconnue."""
    raise NotImplementedError


def implied_vol_bisection(
    price: float, s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0,
    lo: float = 1e-8, hi: float = 10.0, tol: float = 1e-10, max_iter: int = 200,
) -> float:
    """Volatilité implicite par dichotomie sur [lo, hi].

    0.0 si price est égal à la borne inférieure ; ValueError si price hors bornes ou maturity <= 0.
    """
    raise NotImplementedError


def implied_vol_newton(
    price: float, s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0,
    sigma0: float = 0.2, tol: float = 1e-10, max_iter: int = 50,
) -> float:
    """Volatilité implicite par Newton-Raphson depuis sigma0.

    Mêmes cas limites que la dichotomie. RuntimeError si la vega devient < 1e-12, si sigma sort
    de ]0, 10] ou si |prix(sigma) - price| >= tol après max_iter itérations.
    """
    raise NotImplementedError


def implied_vol(price: float, s: float, k: float, maturity: float, r: float, option: str = "call", q: float = 0.0) -> float:
    """Volatilité implicite robuste : rapide quand c'est possible, juste dans tous les cas (précision 1e-6)."""
    raise NotImplementedError
