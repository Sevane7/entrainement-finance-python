"""Solution de référence — exercice 06 : vectorisation NumPy."""
from __future__ import annotations

import numpy as np


def _check_prices(prices: np.ndarray) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    if p.ndim not in (1, 2):
        raise ValueError("prices doit être 1D (T,) ou 2D (T, N)")
    if np.any(p <= 0):
        raise ValueError("prix nuls ou négatifs")
    return p


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """Rendements simples P_t / P_{t-1} - 1 le long de l'axe 0."""
    p = _check_prices(prices)
    return p[1:] / p[:-1] - 1.0


def log_returns(prices: np.ndarray) -> np.ndarray:
    """Rendements logarithmiques ln(P_t / P_{t-1}) le long de l'axe 0."""
    p = _check_prices(prices)
    return np.diff(np.log(p), axis=0)


def correlation_matrix(returns: np.ndarray) -> np.ndarray:
    """Corrélation de Pearson (N, N) des colonnes, sans boucle ; NaN pour une colonne constante."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2 or r.shape[0] < 2:
        raise ValueError("returns doit être 2D avec au moins 2 observations")
    centered = r - r.mean(axis=0)
    cov = centered.T @ centered / (r.shape[0] - 1)
    std = np.sqrt(np.diag(cov))
    # Variance nulle détectée exactement : la moyenne flottante d'une colonne constante
    # peut laisser un résidu ~1e-19 et donner une « corrélation » aberrante.
    constant = np.ptp(r, axis=0) == 0
    std[constant] = np.nan
    corr = cov / np.outer(std, std)
    return np.clip(corr, -1.0, 1.0)
