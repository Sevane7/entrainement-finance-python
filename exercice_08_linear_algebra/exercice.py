"""Exercice 08 : algèbre linéaire (covariance, Cholesky, OLS). Voir enonce.md."""
from __future__ import annotations

import numpy as np


def covariance_matrix(returns: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Matrice de covariance (N, N) des colonnes de `returns` (T, N), sans np.cov.

    ValueError si `returns` n'est pas 2D ou si T <= ddof.
    """
    raise NotImplementedError


def correlated_normals(corr: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Tire (n_samples, N) normales centrées réduites de matrice de corrélation `corr`.

    Utilise np.random.default_rng(seed) et une décomposition de Cholesky.
    ValueError si `corr` n'est pas une matrice de corrélation valide ou si n_samples <= 0.
    """
    raise NotImplementedError


def ols_beta(y: np.ndarray, X: np.ndarray, add_intercept: bool = True) -> np.ndarray:
    """Coefficients OLS de y sur X via np.linalg.lstsq.

    X : (T,) ou (T, K). Retour : (K+1,) avec la constante en premier si add_intercept, sinon (K,).
    Les lignes contenant un NaN (dans y ou X) sont écartées.
    ValueError si dimensions incompatibles ou moins d'observations que de coefficients.
    """
    raise NotImplementedError
