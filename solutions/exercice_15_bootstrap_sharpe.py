"""Solution de référence — exercice 15 : intervalle de confiance bootstrap du Sharpe ratio."""
from __future__ import annotations

import numpy as np


def sharpe_ratio(returns: np.ndarray, rf_annual: float = 0.0, periods_per_year: int = 252) -> float:
    """Sharpe annualisé des rendements périodiques (NaN ignorés, ddof=1). NaN si < 2 obs ou volatilité nulle."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return float("nan")
    excess = r - rf_annual / periods_per_year
    std = excess.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def bootstrap_sharpe_ci(
    returns: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    block_size: int = 1,
    rf_annual: float = 0.0,
    periods_per_year: int = 252,
) -> tuple[float, float]:
    """IC percentile à 1 - alpha du Sharpe, par bootstrap circulaire par blocs (block_size=1 : i.i.d.)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    t = r.size
    if t < 2 or n_boot < 1 or not 0 < alpha < 1 or not 1 <= block_size <= t:
        raise ValueError("paramètres invalides")
    rng = np.random.default_rng(seed)
    n_blocks = -(-t // block_size)
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_size)) % t
    samples = r[idx.reshape(n_boot, -1)[:, :t]] - rf_annual / periods_per_year
    std = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = samples.mean(axis=1) / std * np.sqrt(periods_per_year)
    low, high = np.nanquantile(sharpes, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
