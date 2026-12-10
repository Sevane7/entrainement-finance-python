"""Exercice 10 : resample, rolling, groupby. Voir enonce.md."""
from __future__ import annotations

import pandas as pd


def weekly_ohlc(daily: pd.DataFrame) -> pd.DataFrame:
    """Barres hebdomadaires à partir de barres journalières (colonnes open, high, low, close, volume).

    Index : vendredi de chaque semaine. Les semaines sans aucune séance sont absentes.
    """
    raise NotImplementedError


def rolling_volatility(close: pd.Series, window: int = 20, periods_per_year: int = 252) -> pd.Series:
    """Volatilité annualisée glissante des log-rendements sur `window` rendements (ddof=1).

    Même index que `close` ; NaN tant que la fenêtre est incomplète. ValueError si window < 2.
    """
    raise NotImplementedError


def monthly_returns_by_ticker(long: pd.DataFrame) -> pd.DataFrame:
    """Rendements mensuels par titre à partir d'un format long (date, ticker, close).

    Index : fins de mois ; une colonne par ticker (ordre alphabétique) ; premier mois NaN.
    """
    raise NotImplementedError
