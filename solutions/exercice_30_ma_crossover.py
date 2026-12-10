"""Solution de référence — exercice 30 : backtest d'un croisement de moyennes mobiles sans look-ahead."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def crossover_signal(prices: pd.Series, short: int, long: int) -> pd.Series:
    """1 si SMA(short) > SMA(long) à la clôture t, 0 sinon (y compris pendant le préchauffage)."""
    if not (isinstance(short, int) and isinstance(long, int)) or short < 1 or short >= long:
        raise ValueError("1 <= short < long requis")
    if prices.isna().any() or (prices <= 0).any():
        raise ValueError("prix manquants ou non positifs")
    fast = prices.rolling(short).mean()
    slow = prices.rolling(long).mean()
    return (fast > slow).astype(int).rename("signal")


def strategy_returns(prices: pd.Series, signal: pd.Series) -> pd.Series:
    """Rendement de la stratégie : signal de la veille × rendement du jour ; 0 à la première date."""
    if not prices.index.equals(signal.index):
        raise ValueError("prices et signal doivent avoir le même index")
    position = signal.shift(1).fillna(0)
    asset = prices.pct_change().fillna(0.0)
    return (position * asset).rename("strategy")


def count_trades(signal: pd.Series) -> int:
    """Nombre d'entrées et de sorties de position (on part sans position)."""
    values = np.concatenate([[0], signal.to_numpy()])
    return int(np.count_nonzero(np.diff(values)))


def sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Sharpe annualisé sans taux sans risque (NaN si écart-type nul)."""
    sd = returns.std(ddof=1)
    return float("nan") if sd == 0 else float(returns.mean() / sd * math.sqrt(periods_per_year))


def backtest(prices: pd.Series, short: int, long: int) -> pd.DataFrame:
    """Colonnes : price, signal, position, strategy_return, equity, buy_hold (richesses partant de 1)."""
    sig = crossover_signal(prices, short, long)
    strat = strategy_returns(prices, sig)
    return pd.DataFrame(
        {
            "price": prices,
            "signal": sig,
            "position": sig.shift(1).fillna(0).astype(int),
            "strategy_return": strat,
            "equity": (1 + strat).cumprod(),
            "buy_hold": prices / prices.iloc[0],
        }
    )


def in_out_of_sample(
    prices: pd.Series, pairs: list[tuple[int, int]], split: str
) -> pd.DataFrame:
    """Sharpe in-sample (dates < split) et out-of-sample (dates >= split) pour chaque couple (short, long).

    Les signaux sont calculés sur toute la série (les moyennes mobiles n'utilisent que le passé) ;
    seule l'évaluation est coupée. Index : MultiIndex (short, long) ; colonnes sharpe_in, sharpe_out.
    """
    cut = pd.Timestamp(split)
    rows = {}
    for short, long in pairs:
        strat = strategy_returns(prices, crossover_signal(prices, short, long))
        rows[(short, long)] = {
            "sharpe_in": sharpe(strat[strat.index < cut]),
            "sharpe_out": sharpe(strat[strat.index >= cut]),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["short", "long"])
    return out
