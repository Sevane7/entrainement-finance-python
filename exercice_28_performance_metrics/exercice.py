"""Exercice 28 : métriques de performance. Voir enonce.md."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Rendement annualisé composé (CAGR). NaN ignorés ; -1.0 en cas de perte totale.

    ValueError si la série est vide ou contient un rendement < -100 %.
    """
    raise NotImplementedError


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Volatilité annualisée (écart-type ddof=1). ValueError si moins de 2 rendements."""
    raise NotImplementedError


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Sharpe annualisé ; rf est un taux annuel composé. NaN si l'écart-type des excès est nul."""
    raise NotImplementedError


def sortino_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Sortino annualisé (cible = rf par période). inf s'il n'y a aucun excès négatif et une moyenne > 0."""
    raise NotImplementedError


def max_drawdown(returns: pd.Series) -> tuple[float, object, object, object]:
    """(drawdown max <= 0, date du pic, date du creux, date de retour au pic ou None).

    La richesse vaut 1 avant le premier rendement ; si le pic est ce capital initial, sa date est None.
    Sans drawdown : (0.0, None, None, None).
    """
    raise NotImplementedError


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """CAGR / |drawdown max| ; inf s'il n'y a aucun drawdown."""
    raise NotImplementedError


def performance_summary(returns: pd.DataFrame, rf: float = 0.0, periods_per_year: int = 252) -> pd.DataFrame:
    """Une ligne par colonne de returns, colonnes : cagr, vol, sharpe, sortino, max_drawdown, calmar."""
    raise NotImplementedError
