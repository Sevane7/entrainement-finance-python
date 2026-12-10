"""Solution de référence — exercice 28 : métriques de performance."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _clean(returns: pd.Series) -> pd.Series:
    r = pd.Series(returns, dtype=float).dropna()
    if r.empty:
        raise ValueError("série de rendements vide")
    if (r < -1).any():
        raise ValueError("rendement < -100 % impossible")
    return r


def _per_period_rf(rf: float, periods_per_year: int) -> float:
    return (1.0 + rf) ** (1.0 / periods_per_year) - 1.0


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Rendement annualisé géométrique (CAGR) : prod(1 + r) ** (ppy / n) - 1."""
    r = _clean(returns)
    growth = float(np.prod(1.0 + r.to_numpy()))
    if growth == 0.0:
        return -1.0
    return growth ** (periods_per_year / len(r)) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Écart-type (ddof=1) des rendements périodiques multiplié par sqrt(ppy)."""
    r = _clean(returns)
    if len(r) < 2:
        raise ValueError("au moins 2 rendements requis")
    return float(r.std(ddof=1) * math.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Sharpe annualisé ; rf est un taux annuel composé converti en taux par période."""
    r = _clean(returns)
    if len(r) < 2:
        raise ValueError("au moins 2 rendements requis")
    excess = r - _per_period_rf(rf, periods_per_year)
    sd = excess.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd * math.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    """Sortino annualisé : moyenne des excès / sqrt(moyenne(min(excès, 0)^2)) sur toutes les périodes."""
    r = _clean(returns)
    excess = r - _per_period_rf(rf, periods_per_year)
    downside = math.sqrt(float(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    if downside == 0:
        return float("inf") if excess.mean() > 0 else float("nan")
    return float(excess.mean() / downside * math.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> tuple[float, object, object, object]:
    """(drawdown max <= 0, date du pic, date du creux, date de retour au pic ou None).

    La richesse part de 1 avant le premier rendement : si le pic est ce point de départ, sa date est None.
    """
    r = _clean(returns)
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + r.to_numpy())])
    peaks = np.maximum.accumulate(wealth)
    dd = wealth / peaks - 1.0
    trough = int(np.argmin(dd))
    if dd[trough] == 0:
        return 0.0, None, None, None
    peak = int(np.flatnonzero(wealth[: trough + 1] == peaks[trough])[-1])
    dates = [None, *r.index]
    rec = np.flatnonzero(wealth[trough:] >= wealth[peak])
    recovery = dates[trough + int(rec[0])] if rec.size else None
    return float(dd[trough]), dates[peak], dates[trough], recovery


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Rendement annualisé / |drawdown max| ; inf si aucun drawdown."""
    mdd = max_drawdown(returns)[0]
    cagr = annualized_return(returns, periods_per_year)
    if mdd == 0:
        return float("inf")
    return cagr / abs(mdd)


def performance_summary(returns: pd.DataFrame, rf: float = 0.0, periods_per_year: int = 252) -> pd.DataFrame:
    """Tableau (une ligne par colonne de returns) : cagr, vol, sharpe, sortino, max_drawdown, calmar."""
    rows = {}
    for name, col in returns.items():
        rows[name] = {
            "cagr": annualized_return(col, periods_per_year),
            "vol": annualized_volatility(col, periods_per_year),
            "sharpe": sharpe_ratio(col, rf, periods_per_year),
            "sortino": sortino_ratio(col, rf, periods_per_year),
            "max_drawdown": max_drawdown(col)[0],
            "calmar": calmar_ratio(col, periods_per_year),
        }
    return pd.DataFrame.from_dict(rows, orient="index")[["cagr", "vol", "sharpe", "sortino", "max_drawdown", "calmar"]]
