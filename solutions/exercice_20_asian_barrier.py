"""Solution de référence — exercice 20 : options asiatiques et à barrière par Monte Carlo."""
from __future__ import annotations

import numpy as np

BARRIER_KINDS = ("up-and-out", "up-and-in", "down-and-out", "down-and-in")


def _paths(s0: float, r: float, sigma: float, maturity: float, n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """Trajectoires risque-neutres aux dates t_1..t_n (sans t_0), schéma exact."""
    if s0 <= 0 or sigma <= 0 or maturity <= 0 or n_steps < 1 or n_paths < 2:
        raise ValueError("paramètres invalides")
    dt = maturity / n_steps
    z = np.random.default_rng(seed).standard_normal((n_paths, n_steps))
    return s0 * np.exp(np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1))


def _estimate(discounted: np.ndarray) -> tuple[float, float]:
    return float(discounted.mean()), float(discounted.std(ddof=1) / np.sqrt(discounted.size))


def asian_call_mc(
    s0: float, k: float, r: float, sigma: float, maturity: float,
    n_steps: int, n_paths: int, seed: int, average: str = "arithmetic",
) -> tuple[float, float]:
    """Call asiatique à moyenne discrète sur t_1..t_n ; retourne (prix, erreur-type)."""
    paths = _paths(s0, r, sigma, maturity, n_steps, n_paths, seed)
    if average == "arithmetic":
        avg = paths.mean(axis=1)
    elif average == "geometric":
        avg = np.exp(np.log(paths).mean(axis=1))
    else:
        raise ValueError("average doit valoir 'arithmetic' ou 'geometric'")
    return _estimate(np.exp(-r * maturity) * np.maximum(avg - k, 0.0))


def barrier_call_mc(
    s0: float, k: float, barrier: float, r: float, sigma: float, maturity: float,
    n_steps: int, n_paths: int, seed: int, kind: str = "down-and-out",
) -> tuple[float, float]:
    """Call à barrière surveillée en t_0..t_n (barrière touchée si S <= H en bas, S >= H en haut)."""
    if kind not in BARRIER_KINDS:
        raise ValueError(f"kind doit être dans {BARRIER_KINDS}")
    if barrier <= 0:
        raise ValueError("barrier > 0 requis")
    paths = _paths(s0, r, sigma, maturity, n_steps, n_paths, seed)
    if kind.startswith("down"):
        hit = (s0 <= barrier) | (paths.min(axis=1) <= barrier)
    else:
        hit = (s0 >= barrier) | (paths.max(axis=1) >= barrier)
    alive = ~hit if kind.endswith("out") else hit
    payoff = np.where(alive, np.maximum(paths[:, -1] - k, 0.0), 0.0)
    return _estimate(np.exp(-r * maturity) * payoff)
