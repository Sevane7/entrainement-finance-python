"""Exercice 29 : VaR et Expected Shortfall. Voir enonce.md."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def historical_var(returns, alpha: float = 0.99) -> float:
    """VaR historique au niveau de confiance alpha, exprimée comme une perte positive.

    Convention : VaR = -r_(k) avec k = ceil(n (1 - alpha)) (au moins 1), r_(1) le pire rendement.
    NaN ignorés. ValueError si alpha hors de ]0.5, 1[ ou s'il n'y a aucun rendement.
    """
    raise NotImplementedError


def historical_es(returns, alpha: float = 0.99) -> float:
    """ES historique : moyenne des k pires pertes (même k que historical_var)."""
    raise NotImplementedError


def parametric_var(returns, alpha: float = 0.99) -> float:
    """VaR gaussienne, moyenne et écart-type (ddof=1) estimés sur l'échantillon."""
    raise NotImplementedError


def parametric_es(returns, alpha: float = 0.99) -> float:
    """ES gaussienne, moyenne et écart-type (ddof=1) estimés sur l'échantillon."""
    raise NotImplementedError


def monte_carlo_var_es(
    weights,
    mu,
    cov,
    alpha: float = 0.99,
    horizon: int = 1,
    n_sims: int = 100_000,
    seed: int = 0,
) -> tuple[float, float]:
    """(VaR, ES) d'un portefeuille dont les rendements d'actifs suivent N(horizon * mu, horizon * cov).

    mu et cov sont journaliers. VaR et ES selon la convention historique sur les rendements simulés.
    ValueError si les dimensions sont incohérentes ou si cov n'est pas symétrique semi-définie positive.
    """
    raise NotImplementedError


def rolling_var_exceptions(returns: pd.Series, window: int = 250, alpha: float = 0.99) -> pd.DataFrame:
    """Backtest de la VaR historique glissante.

    Pour chaque date à partir de la position `window`, VaR calculée sur les `window` rendements
    précédents. DataFrame indexé par ces dates, colonnes "var" et "exception" (bool : perte > VaR).
    """
    raise NotImplementedError
