"""Solution de référence — exercice 08 : algèbre linéaire."""
from __future__ import annotations

import numpy as np


def covariance_matrix(returns: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Covariance (N, N) des colonnes de `returns` (T, N), sans np.cov."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2:
        raise ValueError("returns doit être 2D (T, N)")
    if r.shape[0] <= ddof:
        raise ValueError("pas assez d'observations")
    centered = r - r.mean(axis=0)
    return centered.T @ centered / (r.shape[0] - ddof)


def correlated_normals(corr: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Tirages (n_samples, N) de normales centrées réduites de corrélation `corr`, via Cholesky."""
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("corr doit être carrée")
    if not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1.0):
        raise ValueError("corr doit être symétrique avec une diagonale unité")
    if n_samples <= 0:
        raise ValueError("n_samples doit être strictement positif")
    try:
        lower = np.linalg.cholesky(c)
    except np.linalg.LinAlgError as err:
        raise ValueError("corr n'est pas définie positive") from err
    z = np.random.default_rng(seed).standard_normal((n_samples, c.shape[0]))
    return z @ lower.T


def ols_beta(y: np.ndarray, X: np.ndarray, add_intercept: bool = True) -> np.ndarray:
    """Coefficients OLS via np.linalg.lstsq ; constante en premier si add_intercept ; lignes NaN écartées."""
    yv = np.asarray(y, dtype=float)
    Xm = np.asarray(X, dtype=float)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if yv.ndim != 1 or Xm.ndim != 2 or Xm.shape[0] != yv.shape[0]:
        raise ValueError("dimensions incompatibles entre y et X")
    keep = ~(np.isnan(yv) | np.isnan(Xm).any(axis=1))
    yv, Xm = yv[keep], Xm[keep]
    if add_intercept:
        Xm = np.column_stack([np.ones(len(yv)), Xm])
    if len(yv) < Xm.shape[1]:
        raise ValueError("moins d'observations que de coefficients")
    beta, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    return beta
