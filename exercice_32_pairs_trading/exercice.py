"""Exercice 32 : pairs trading (cointégration, z-score). Voir enonce.md."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

EG_CRITICAL_5PCT = -3.34  # MacKinnon, 2 variables, constante dans la régression de cointégration


def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """(alpha, beta) de la régression MCO y = alpha + beta x + e, sur les dates communes sans NaN.

    ValueError si moins de 3 observations communes ou si x est constant.
    """
    raise NotImplementedError


def adf_stat(series, lags: int = 0) -> float:
    """Statistique t de gamma dans  Δe_t = gamma e_{t-1} + Σ_{i=1..lags} phi_i Δe_{t-i} + eps  (sans constante).

    NaN ignorés. ValueError si lags < 0 ou si la série est trop courte.
    """
    raise NotImplementedError


def engle_granger(y: pd.Series, x: pd.Series, lags: int = 0) -> dict:
    """Test d'Engle-Granger en deux étapes.

    Renvoie {"alpha", "beta", "adf_stat", "cointegrated", "half_life"} ; cointegrated si
    adf_stat < EG_CRITICAL_5PCT ; half_life en jours (inf sans retour à la moyenne).
    """
    raise NotImplementedError


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """(spread - moyenne glissante) / écart-type glissant (ddof=1) sur les `window` dernières valeurs, t inclus.

    NaN si l'écart-type est nul. ValueError si window < 2.
    """
    raise NotImplementedError


def pairs_positions(z: pd.Series, entry: float = 2.0, exit: float = 0.5) -> pd.Series:
    """Position sur le spread décidée à la clôture t : -1 (vendre le spread), 0 ou +1 (l'acheter).

    ValueError si on n'a pas 0 <= exit < entry.
    """
    raise NotImplementedError


def pairs_pnl(y_prices: pd.Series, x_prices: pd.Series, positions: pd.Series, beta: float) -> pd.Series:
    """Rendement quotidien de la stratégie : position de la veille × (r_y - beta r_x) ; 0 à la 1re date.

    ValueError si les trois index diffèrent.
    """
    raise NotImplementedError
