"""Exercice 06 : vectorisation NumPy (rendements, corrélation). Voir enonce.md."""
from __future__ import annotations

import numpy as np


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """Rendements simples le long de l'axe du temps (axe 0).

    `prices` : (T,) ou (T, N). Retour : (T-1,) ou (T-1, N).
    ValueError si un prix est nul ou négatif.
    """
    raise NotImplementedError


def log_returns(prices: np.ndarray) -> np.ndarray:
    """Rendements logarithmiques, mêmes conventions que `simple_returns`."""
    raise NotImplementedError


def correlation_matrix(returns: np.ndarray) -> np.ndarray:
    """Matrice de corrélation de Pearson (N, N) des colonnes de `returns` (T, N).

    Sans boucle, sans np.corrcoef / np.cov. Colonne constante -> lignes et colonnes NaN.
    ValueError si `returns` n'est pas 2D ou a moins de 2 lignes.
    """
    raise NotImplementedError
