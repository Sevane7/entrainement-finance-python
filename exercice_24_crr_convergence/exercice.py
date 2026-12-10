"""Exercice 24 : convergence de l'arbre CRR vers Black-Scholes. Voir enonce.md."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


# --- Fourni : ne pas modifier (exercices 21 et 23) ---------------------------

def bs_price(s: float, k: float, maturity: float, r: float, sigma: float, option: str = "call") -> float:
    """Prix Black-Scholes d'un call ou d'un put européen (fourni)."""
    d1 = (math.log(s / k) + (r + 0.5 * sigma**2) * maturity) / (sigma * math.sqrt(maturity))
    d2 = d1 - sigma * math.sqrt(maturity)
    if option == "call":
        return s * norm.cdf(d1) - k * math.exp(-r * maturity) * norm.cdf(d2)
    return k * math.exp(-r * maturity) * norm.cdf(-d2) - s * norm.cdf(-d1)


def crr_price(s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int, option: str = "call") -> float:
    """Prix CRR européen à n_steps pas (fourni)."""
    dt = maturity / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    p = (math.exp(r * dt) - 1 / u) / (u - 1 / u)
    sign = 1.0 if option == "call" else -1.0
    spot = s * u ** (2 * np.arange(n_steps + 1) - n_steps)
    values = np.maximum(sign * (spot - k), 0.0)
    disc = math.exp(-r * dt)
    for _ in range(n_steps):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
    return float(values[0])


# --- À écrire ----------------------------------------------------------------

def crr_errors(
    s: float, k: float, maturity: float, r: float, sigma: float, steps: list[int], option: str = "call"
) -> np.ndarray:
    """Erreur signée (prix CRR - prix Black-Scholes) pour chaque nombre de pas de `steps`."""
    raise NotImplementedError


def convergence_order(steps: list[int], abs_errors: np.ndarray) -> float:
    """Exposant b de |erreur| ≈ a · n^b (régression log-log).

    ValueError si moins de 2 points, longueurs différentes ou erreur nulle.
    """
    raise NotImplementedError


def odd_even_average(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int, option: str = "call"
) -> float:
    """Moyenne des prix CRR à n_steps et n_steps + 1 pas. ValueError si n_steps < 1."""
    raise NotImplementedError


def richardson_price(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int, option: str = "call"
) -> float:
    """Extrapolation de Richardson des prix lissés (odd_even_average) à n_steps et 2 n_steps pas."""
    raise NotImplementedError
