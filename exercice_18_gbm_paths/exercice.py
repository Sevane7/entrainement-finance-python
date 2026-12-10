"""Exercice 18 : trajectoires de mouvement brownien géométrique. Voir enonce.md."""
from __future__ import annotations

import numpy as np


def time_grid(maturity: float, n_steps: int) -> np.ndarray:
    """Grille de temps 0, dt, ..., maturity (n_steps + 1 points). ValueError si maturity <= 0 ou n_steps < 1."""
    raise NotImplementedError


def gbm_paths(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    antithetic: bool = False,
) -> np.ndarray:
    """Simule (n_paths, n_steps + 1) trajectoires de dS = mu S dt + sigma S dW, colonne 0 = s0.

    Antithétique : la seconde moitié des trajectoires utilise les chocs opposés de la première
    (n_paths pair obligatoire). ValueError si paramètres invalides.
    """
    raise NotImplementedError


def realized_volatility(paths: np.ndarray, dt: float) -> np.ndarray:
    """Volatilité réalisée annualisée de chaque trajectoire (écart-type ddof=1 des log-rendements)."""
    raise NotImplementedError
