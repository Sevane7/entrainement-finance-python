"""Solution de référence — exercice 12 : pivot, MultiIndex, shift."""
from __future__ import annotations

import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def monthly_returns_table(close: pd.Series) -> pd.DataFrame:
    """Tableau année x mois (1..12) des rendements mensuels + colonne "Annual" (composée)."""
    monthly = close.sort_index().resample("ME").last().pct_change(fill_method=None)
    df = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.to_numpy()})
    table = df.pivot(index="year", columns="month", values="ret").reindex(columns=range(1, 13))
    annual = (1 + table).prod(axis=1, min_count=1) - 1
    table["Annual"] = annual
    table.index.name = "year"
    table.columns.name = None
    return table


def to_long(table: pd.DataFrame) -> pd.Series:
    """Série à MultiIndex (year, month) des rendements mensuels, sans "Annual" ni NaN."""
    monthly = table.drop(columns="Annual")
    long = monthly.stack()
    long.index = long.index.set_names(["year", "month"])
    return long.rename("ret").astype(float)


def seasonality(table: pd.DataFrame) -> pd.DataFrame:
    """Statistiques par mois calendaire : mean, median, hit_ratio (part > 0), count."""
    long = to_long(table)
    g = long.groupby(level="month")
    return pd.DataFrame({
        "mean": g.mean(),
        "median": g.median(),
        "hit_ratio": g.apply(lambda s: (s > 0).mean()),
        "count": g.size(),
    })


def forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    """Rendement futur sur `horizon` séances : P(t+h) / P(t) - 1, aligné sur la date t."""
    if horizon < 1:
        raise ValueError("horizon doit être >= 1")
    return close.shift(-horizon) / close - 1


def weekday_effect(close: pd.Series) -> pd.Series:
    """Rendement journalier moyen selon le jour de la semaine où il est réalisé (lundi..vendredi)."""
    ret = close.sort_index().pct_change(fill_method=None).dropna()
    return ret.groupby(ret.index.day_name()).mean().reindex(WEEKDAYS)
