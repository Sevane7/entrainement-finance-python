"""Solution de référence — exercice 10 : resample, rolling, groupby."""
from __future__ import annotations

import numpy as np
import pandas as pd


def weekly_ohlc(daily: pd.DataFrame) -> pd.DataFrame:
    """Barres hebdomadaires (semaines se terminant le vendredi) ; semaines sans séance supprimées."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    weekly = daily.sort_index().resample("W-FRI").agg(agg)
    n_days = daily["close"].resample("W-FRI").count()
    return weekly[n_days > 0]


def rolling_volatility(close: pd.Series, window: int = 20, periods_per_year: int = 252) -> pd.Series:
    """Volatilité annualisée glissante des log-rendements (ddof=1), NaN tant que la fenêtre est incomplète."""
    if window < 2:
        raise ValueError("window doit être >= 2")
    log_ret = np.log(close.sort_index()).diff()
    return log_ret.rolling(window, min_periods=window).std() * np.sqrt(periods_per_year)


def monthly_returns_by_ticker(long: pd.DataFrame) -> pd.DataFrame:
    """Rendements mensuels (dernière clôture du mois / dernière clôture du mois précédent - 1), un titre par colonne."""
    df = long.assign(date=pd.to_datetime(long["date"]))
    month_end = (
        df.set_index("date")
        .groupby("ticker")["close"]
        .resample("ME")
        .last()
        .unstack("ticker")
    )
    return month_end.pct_change(fill_method=None)
