"""Solution de référence — exercice 07 : broadcasting et indexation avancée."""
from __future__ import annotations

import warnings

import numpy as np


def _as_2d(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 2:
        raise ValueError("tableau 2D (T, N) attendu")
    return a


def zscore_columns(x: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Z-score par colonne en ignorant les NaN ; colonne d'écart-type nul -> NaN."""
    a = _as_2d(x)
    # Colonne entièrement NaN : nanmean/nanstd émettent un RuntimeWarning attendu.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(a, axis=0)
        std = np.nanstd(a, axis=0, ddof=ddof)
    std = np.where(std > 0, std, np.nan)
    return (a - mean) / std


def min_max_normalize(x: np.ndarray) -> np.ndarray:
    """Ramène chaque colonne sur [0, 1] en ignorant les NaN ; colonne constante -> NaN."""
    a = _as_2d(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanmin(a, axis=0)
        hi = np.nanmax(a, axis=0)
    span = np.where(hi > lo, hi - lo, np.nan)
    return (a - lo) / span


def filter_extreme_returns(returns: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Remplace par NaN les rendements dont |z-score| (ddof=1, par colonne) dépasse strictement k.

    Retourne (copie nettoyée, masque booléen des valeurs retirées).
    """
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    a = _as_2d(returns)
    z = zscore_columns(a, ddof=1)
    with np.errstate(invalid="ignore"):
        mask = np.abs(z) > k
    cleaned = a.copy()
    cleaned[mask] = np.nan
    return cleaned, mask


def top_n_per_row(scores: np.ndarray, n: int) -> np.ndarray:
    """Indices de colonnes des n plus grands scores de chaque ligne, par score décroissant.

    NaN classés en dernier ; égalités départagées par indice croissant.
    """
    a = _as_2d(scores)
    if not 1 <= n <= a.shape[1]:
        raise ValueError("n doit être entre 1 et le nombre de colonnes")
    filled = np.where(np.isnan(a), -np.inf, a)
    return np.argsort(-filled, axis=1, kind="stable")[:, :n]
