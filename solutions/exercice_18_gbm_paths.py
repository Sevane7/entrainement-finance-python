"""Solution de référence — exercice 18 : trajectoires de mouvement brownien géométrique."""
from __future__ import annotations

import numpy as np


def time_grid(maturity: float, n_steps: int) -> np.ndarray:
    """Grille 0, dt, ..., T de n_steps + 1 points."""
    if maturity <= 0 or n_steps < 1:
        raise ValueError("maturity > 0 et n_steps >= 1 requis")
    return np.linspace(0.0, maturity, n_steps + 1)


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
    """Trajectoires (n_paths, n_steps + 1) par discrétisation exacte du log-prix."""
    if s0 <= 0 or sigma < 0 or n_paths < 1:
        raise ValueError("s0 > 0, sigma >= 0 et n_paths >= 1 requis")
    if antithetic and n_paths % 2:
        raise ValueError("n_paths doit être pair en mode antithétique")
    dt = time_grid(maturity, n_steps)[1]
    rng = np.random.default_rng(seed)
    if antithetic:
        half = rng.standard_normal((n_paths // 2, n_steps))
        z = np.vstack([half, -half])
    else:
        z = rng.standard_normal((n_paths, n_steps))
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


def realized_volatility(paths: np.ndarray, dt: float) -> np.ndarray:
    """Volatilité réalisée annualisée de chaque trajectoire (écart-type ddof=1 des log-rendements)."""
    if dt <= 0:
        raise ValueError("dt > 0 requis")
    log_ret = np.diff(np.log(paths), axis=1)
    if log_ret.shape[1] < 2:
        raise ValueError("au moins 2 rendements par trajectoire requis")
    return log_ret.std(axis=1, ddof=1) / np.sqrt(dt)
