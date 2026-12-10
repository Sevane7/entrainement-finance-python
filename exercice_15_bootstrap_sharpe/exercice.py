"""Exercice 15 : intervalle de confiance bootstrap du Sharpe ratio. Voir enonce.md."""
from __future__ import annotations

import numpy as np


def sharpe_ratio(returns: np.ndarray, rf_annual: float = 0.0, periods_per_year: int = 252) -> float:
    """Sharpe ratio annualisé (NaN ignorés, écart-type ddof=1).

    NaN s'il reste moins de 2 observations ou si la volatilité est nulle.
    """
    raise NotImplementedError


def bootstrap_sharpe_ci(
    returns: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    block_size: int = 1,
    rf_annual: float = 0.0,
    periods_per_year: int = 252,
) -> tuple[float, float]:
    """Intervalle de confiance percentile (1 - alpha) du Sharpe par bootstrap circulaire par blocs.

    block_size=1 : bootstrap i.i.d. ValueError si paramètres invalides ou moins de 2 observations.
    """
    raise NotImplementedError
