"""Solution de référence — exercice 29 : VaR et Expected Shortfall."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def _check_alpha(alpha: float) -> None:
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha est un niveau de confiance dans ]0.5, 1[ (ex. 0.99)")


def _clean(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        raise ValueError("aucun rendement")
    return r


def _tail_count(n: int, alpha: float) -> int:
    return max(1, math.ceil(round(n * (1 - alpha), 9)))


def historical_var(returns, alpha: float = 0.99) -> float:
    """VaR historique (perte positive) : -r_(k), k = ceil(n (1 - alpha)), r_(1) le pire rendement."""
    _check_alpha(alpha)
    r = np.sort(_clean(returns))
    return float(-r[_tail_count(r.size, alpha) - 1])


def historical_es(returns, alpha: float = 0.99) -> float:
    """ES historique : moyenne des k pires pertes (même k que la VaR)."""
    _check_alpha(alpha)
    r = np.sort(_clean(returns))
    return float(-r[: _tail_count(r.size, alpha)].mean())


def parametric_var(returns, alpha: float = 0.99) -> float:
    """VaR gaussienne : -(mu + sigma * z_{1-alpha}), mu et sigma (ddof=1) estimés sur l'échantillon."""
    _check_alpha(alpha)
    r = _clean(returns)
    if r.size < 2:
        raise ValueError("au moins 2 rendements requis")
    mu, sigma = r.mean(), r.std(ddof=1)
    return float(-(mu + sigma * norm.ppf(1 - alpha)))


def parametric_es(returns, alpha: float = 0.99) -> float:
    """ES gaussienne : -mu + sigma * phi(z_alpha) / (1 - alpha)."""
    _check_alpha(alpha)
    r = _clean(returns)
    if r.size < 2:
        raise ValueError("au moins 2 rendements requis")
    mu, sigma = r.mean(), r.std(ddof=1)
    return float(-mu + sigma * norm.pdf(norm.ppf(alpha)) / (1 - alpha))


def monte_carlo_var_es(
    weights,
    mu,
    cov,
    alpha: float = 0.99,
    horizon: int = 1,
    n_sims: int = 100_000,
    seed: int = 0,
) -> tuple[float, float]:
    """(VaR, ES) d'un portefeuille de rendements gaussiens (mu, cov journaliers) sur `horizon` jours.

    Rendements simulés N(horizon * mu, horizon * cov) ; VaR et ES selon la convention historique.
    """
    _check_alpha(alpha)
    w = np.asarray(weights, dtype=float)
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if w.ndim != 1 or mu.shape != w.shape or cov.shape != (w.size, w.size):
        raise ValueError("dimensions incohérentes")
    if horizon < 1 or n_sims < 1:
        raise ValueError("horizon et n_sims >= 1 requis")
    if not np.allclose(cov, cov.T):
        raise ValueError("covariance non symétrique")
    # Cholesky échoue sur une matrice seulement semi-définie (actifs parfaitement corrélés) :
    # on factorise par diagonalisation.
    eigval, eigvec = np.linalg.eigh(cov * horizon)
    if eigval.min() < -1e-12 * max(1.0, abs(eigval).max()):
        raise ValueError("covariance non semi-définie positive")
    factor = eigvec * np.sqrt(np.clip(eigval, 0.0, None))
    rng = np.random.default_rng(seed)
    sims = mu * horizon + rng.standard_normal((n_sims, w.size)) @ factor.T
    port = sims @ w
    return historical_var(port, alpha), historical_es(port, alpha)


def rolling_var_exceptions(returns: pd.Series, window: int = 250, alpha: float = 0.99) -> pd.DataFrame:
    """Backtest de la VaR historique glissante.

    Pour chaque date t >= window, VaR calculée sur les `window` rendements STRICTEMENT antérieurs à t.
    Renvoie un DataFrame indexé par ces dates, colonnes "var" et "exception" (perte du jour > VaR).
    """
    _check_alpha(alpha)
    r = pd.Series(returns, dtype=float).dropna()
    if window < 1 or len(r) <= window:
        raise ValueError("pas assez de données pour la fenêtre")
    values = r.to_numpy()
    k = _tail_count(window, alpha)
    windows = np.lib.stride_tricks.sliding_window_view(values[:-1], window)
    var = -np.partition(windows, k - 1, axis=1)[:, k - 1]
    out = pd.DataFrame({"var": var, "exception": -values[window:] > var}, index=r.index[window:])
    return out
