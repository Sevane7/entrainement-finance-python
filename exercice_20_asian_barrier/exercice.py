"""Exercice 20 : options asiatiques et à barrière par Monte Carlo. Voir enonce.md."""
from __future__ import annotations


def asian_call_mc(
    s0: float, k: float, r: float, sigma: float, maturity: float,
    n_steps: int, n_paths: int, seed: int, average: str = "arithmetic",
) -> tuple[float, float]:
    """Call asiatique : payoff max(A - K, 0), A = moyenne (arithmétique ou géométrique) de S en t_1..t_n.

    t_i = i * maturity / n_steps (t_0 exclu). Retourne (prix, erreur-type). ValueError si paramètres invalides.
    """
    raise NotImplementedError


def barrier_call_mc(
    s0: float, k: float, barrier: float, r: float, sigma: float, maturity: float,
    n_steps: int, n_paths: int, seed: int, kind: str = "down-and-out",
) -> tuple[float, float]:
    """Call à barrière ("up-and-out", "up-and-in", "down-and-out", "down-and-in").

    Barrière surveillée en t_0..t_n, touchée si S <= H (down) ou S >= H (up).
    Retourne (prix, erreur-type). ValueError si paramètres invalides.
    """
    raise NotImplementedError
