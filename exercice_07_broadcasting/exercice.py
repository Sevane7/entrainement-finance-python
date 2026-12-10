"""Exercice 07 : broadcasting et indexation avancée. Voir enonce.md."""
from __future__ import annotations

import numpy as np


def zscore_columns(x: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Z-score de chaque colonne de `x` (T, N), NaN ignorés dans les statistiques.

    Colonne d'écart-type nul -> colonne de NaN. ValueError si `x` n'est pas 2D.
    """
    raise NotImplementedError


def min_max_normalize(x: np.ndarray) -> np.ndarray:
    """Ramène chaque colonne sur [0, 1] (NaN ignorés). Colonne constante -> NaN."""
    raise NotImplementedError


def filter_extreme_returns(returns: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Remplace par NaN les rendements dont |z-score| > k (z-score par colonne, ddof=1).

    Retourne (copie nettoyée, masque booléen des valeurs retirées). ValueError si k <= 0.
    """
    raise NotImplementedError


def top_n_per_row(scores: np.ndarray, n: int) -> np.ndarray:
    """Indices (T, n) des n plus grands scores de chaque ligne, par score décroissant.

    NaN classés en dernier, égalités départagées par indice croissant. ValueError si n hors [1, N].
    """
    raise NotImplementedError
