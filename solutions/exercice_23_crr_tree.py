"""Solution de référence — exercice 23 : arbre binomial CRR, options européennes et américaines."""
from __future__ import annotations

import math

import numpy as np


def _backward(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int, option: str, american: bool, q: float
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Induction rétrograde ; renvoie (prix, valeurs à l'étape 1, valeurs à l'étape 2, u)."""
    if s <= 0 or k <= 0 or maturity <= 0 or sigma <= 0 or n_steps < 1:
        raise ValueError("s, k, maturity, sigma > 0 et n_steps >= 1 requis")
    if option not in ("call", "put"):
        raise ValueError("option doit valoir 'call' ou 'put'")
    dt = maturity / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("probabilité risque-neutre hors de ]0, 1[ : pas de temps trop grand")
    disc = math.exp(-r * dt)
    sign = 1.0 if option == "call" else -1.0

    j = np.arange(n_steps + 1)
    spot = s * u ** (2 * j - n_steps)  # j hausses, n - j baisses
    values = np.maximum(sign * (spot - k), 0.0)
    saved: dict[int, np.ndarray] = {n_steps: values}
    for step in range(n_steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            spot = s * u ** (2 * np.arange(step + 1) - step)
            values = np.maximum(values, sign * (spot - k))
        if step <= 2:
            saved[step] = values
    return float(values[0]), saved.get(1, np.array([])), saved.get(2, np.array([])), u


def crr_price(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int,
    option: str = "call", american: bool = False, q: float = 0.0,
) -> float:
    """Prix CRR (u = e^{sigma sqrt(dt)}, d = 1/u), européen ou américain."""
    return _backward(s, k, maturity, r, sigma, n_steps, option, american, q)[0]


def crr_delta_gamma(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int,
    option: str = "call", american: bool = False, q: float = 0.0,
) -> tuple[float, float]:
    """Delta (étape 1) et gamma (étape 2) lus dans l'arbre. ValueError si n_steps < 2."""
    if n_steps < 2:
        raise ValueError("n_steps >= 2 requis pour le gamma")
    _, v1, v2, u = _backward(s, k, maturity, r, sigma, n_steps, option, american, q)
    delta = (v1[1] - v1[0]) / (s * u - s / u)
    s_uu, s_ud, s_dd = s * u * u, s, s / (u * u)
    delta_up = (v2[2] - v2[1]) / (s_uu - s_ud)
    delta_dn = (v2[1] - v2[0]) / (s_ud - s_dd)
    gamma = (delta_up - delta_dn) / (0.5 * (s_uu - s_dd))
    return float(delta), float(gamma)
