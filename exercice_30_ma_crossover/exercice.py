"""Exercice 30 : backtest d'un croisement de moyennes mobiles sans look-ahead. Voir enonce.md."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def crossover_signal(prices: pd.Series, short: int, long: int) -> pd.Series:
    """Signal décidé à la clôture t : 1 si SMA(short) > SMA(long), 0 sinon (préchauffage compris).

    ValueError si on n'a pas 1 <= short < long (entiers), ou si un prix est manquant ou <= 0.
    """
    raise NotImplementedError


def strategy_returns(prices: pd.Series, signal: pd.Series) -> pd.Series:
    """Rendements simples de la stratégie, même index que prices ; 0 à la première date.

    ValueError si prices et signal n'ont pas le même index.
    """
    raise NotImplementedError


def count_trades(signal: pd.Series) -> int:
    """Nombre d'entrées et de sorties de position, en partant sans position."""
    raise NotImplementedError


def backtest(prices: pd.Series, short: int, long: int) -> pd.DataFrame:
    """Colonnes, dans cet ordre : price, signal, position, strategy_return, equity, buy_hold.

    position : exposition détenue pendant la journée t ; equity et buy_hold partent de 1.
    """
    raise NotImplementedError


def in_out_of_sample(prices: pd.Series, pairs: list[tuple[int, int]], split: str) -> pd.DataFrame:
    """Sharpe annualisé (sans taux sans risque, ddof=1, sqrt(252)) avant et après `split` pour chaque couple.

    Index : MultiIndex (short, long) ; colonnes sharpe_in (dates < split), sharpe_out (dates >= split).
    """
    raise NotImplementedError
