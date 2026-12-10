"""Solution de référence — exercice 24 : convergence de l'arbre CRR vers Black-Scholes."""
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
    """Erreur signée CRR - Black-Scholes pour chaque nombre de pas."""
    ref = bs_price(s, k, maturity, r, sigma, option)
    return np.array([crr_price(s, k, maturity, r, sigma, n, option) - ref for n in steps])


def convergence_order(steps: list[int], abs_errors: np.ndarray) -> float:
    """Pente de log|erreur| contre log(n) (régression linéaire)."""
    errs = np.abs(np.asarray(abs_errors, dtype=float))
    if len(steps) < 2 or len(steps) != errs.size or np.any(errs == 0):
        raise ValueError("au moins 2 erreurs non nulles, de même longueur que steps")
    slope, _ = np.polyfit(np.log(steps), np.log(errs), 1)
    return float(slope)


def odd_even_average(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int, option: str = "call"
) -> float:
    """Moyenne des prix CRR à n et n + 1 pas (compense l'oscillation pair / impair)."""
    if n_steps < 1:
        raise ValueError("n_steps >= 1 requis")
    return 0.5 * (crr_price(s, k, maturity, r, sigma, n_steps, option)
                  + crr_price(s, k, maturity, r, sigma, n_steps + 1, option))


def richardson_price(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int, option: str = "call"
) -> float:
    """Extrapolation de Richardson des prix lissés à n et 2n pas, pour une erreur en 1/n."""
    return 2 * odd_even_average(s, k, maturity, r, sigma, 2 * n_steps, option) - odd_even_average(
        s, k, maturity, r, sigma, n_steps, option)
