"""Exercice 31 : coûts de transaction et turnover. Voir enonce.md."""
from __future__ import annotations

import numpy as np
import pandas as pd


def portfolio_returns(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Rendement brut du jour t : poids décidés à la clôture t-1 appliqués aux rendements du jour t.

    0 à la première date. ValueError si index ou colonnes diffèrent, ou en cas de NaN.
    """
    raise NotImplementedError


def drifted_weights(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Poids juste avant le rebalancement de la clôture t (poids de t-1 déformés par les rendements de t).

    La part non investie (1 - somme des poids) est du cash à rendement nul. Première ligne : 0.
    """
    raise NotImplementedError


def turnover(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Somme des |poids cibles - poids dérivés| à chaque clôture (constitution initiale comprise)."""
    raise NotImplementedError


def net_returns(weights: pd.DataFrame, returns: pd.DataFrame, cost_bps: float) -> pd.Series:
    """Rendement brut du jour t moins cost_bps (en bps du montant échangé) × turnover de la clôture t.

    ValueError si cost_bps < 0.
    """
    raise NotImplementedError


def breakeven_cost_bps(weights: pd.DataFrame, returns: pd.DataFrame) -> float:
    """Coût en bps qui annule le rendement net moyen ; inf si le turnover est nul."""
    raise NotImplementedError


def rebalanced_weights(target: pd.Series, returns: pd.DataFrame, rebalance_dates) -> pd.DataFrame:
    """Poids détenus après chaque clôture pour un portefeuille ramené à `target` aux clôtures de
    `rebalance_dates` et laissé dériver entre deux. La première date est toujours un rebalancement.

    ValueError si target n'est pas indexé par les colonnes de returns, ou en cas de NaN.
    """
    raise NotImplementedError
