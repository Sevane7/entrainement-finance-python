"""Solution de référence — exercice 31 : coûts de transaction et turnover."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _check(weights: pd.DataFrame, returns: pd.DataFrame) -> None:
    if not (weights.index.equals(returns.index) and weights.columns.equals(returns.columns)):
        raise ValueError("weights et returns doivent avoir le même index et les mêmes colonnes")
    if weights.isna().to_numpy().any() or returns.isna().to_numpy().any():
        raise ValueError("valeurs manquantes")


def portfolio_returns(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Rendement brut du jour t : poids décidés à la clôture t-1 × rendements du jour t ; 0 à la 1re date."""
    _check(weights, returns)
    gross = (weights.shift(1).fillna(0.0) * returns).sum(axis=1)
    return gross.rename("gross")


def drifted_weights(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Poids juste avant le rebalancement de la clôture t (poids de t-1 déformés par les rendements de t).

    La part non investie (1 - somme des poids) est du cash à rendement nul. Première ligne : 0.
    """
    _check(weights, returns)
    prev = weights.shift(1).fillna(0.0)
    grown = prev * (1.0 + returns)
    total = 1.0 + (prev * returns).sum(axis=1)
    return grown.div(total, axis=0)


def turnover(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Somme des |poids cibles - poids dérivés| échangés à chaque clôture (constitution initiale comprise)."""
    return (weights - drifted_weights(weights, returns)).abs().sum(axis=1).rename("turnover")


def net_returns(weights: pd.DataFrame, returns: pd.DataFrame, cost_bps: float) -> pd.Series:
    """Rendement net : brut du jour t moins cost_bps × turnover de la clôture t."""
    if cost_bps < 0:
        raise ValueError("cost_bps >= 0 requis")
    net = portfolio_returns(weights, returns) - cost_bps * 1e-4 * turnover(weights, returns)
    return net.rename("net")


def breakeven_cost_bps(weights: pd.DataFrame, returns: pd.DataFrame) -> float:
    """Coût (bps par unité de turnover) qui annule le rendement moyen net."""
    to = turnover(weights, returns).mean()
    if to == 0:
        return float("inf")
    return float(portfolio_returns(weights, returns).mean() / to * 1e4)


def rebalanced_weights(target: pd.Series, returns: pd.DataFrame, rebalance_dates) -> pd.DataFrame:
    """Chemin des poids d'un portefeuille ramené à `target` aux clôtures de `rebalance_dates` et laissé
    dériver entre deux (pas de transaction). La première date est toujours une date de rebalancement.
    """
    if not target.index.equals(returns.columns):
        raise ValueError("target doit être indexé par les colonnes de returns")
    if returns.isna().to_numpy().any():
        raise ValueError("valeurs manquantes")
    dates = set(pd.DatetimeIndex(rebalance_dates))
    r = returns.to_numpy()
    tgt = target.to_numpy(dtype=float)
    out = np.empty_like(r, dtype=float)
    w = tgt.copy()
    for i, d in enumerate(returns.index):
        if i > 0:
            w = w * (1.0 + r[i]) / (1.0 + w @ r[i])
        if i == 0 or d in dates:
            w = tgt.copy()
        out[i] = w
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)
