"""Exercice 19 : option européenne par Monte Carlo et réduction de variance. Voir enonce.md."""
from __future__ import annotations


def mc_european(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    seed: int,
    option: str = "call",
    method: str = "plain",
) -> tuple[float, float]:
    """Prix Monte Carlo d'un call ou d'un put européen et son erreur-type.

    method : "plain", "antithetic" (n_paths pair : n_paths/2 paires de chocs opposés)
    ou "control" (variable de contrôle : le sous-jacent actualisé).
    ValueError si paramètres invalides.
    """
    raise NotImplementedError
