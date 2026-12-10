"""Exercice 27 : VWAP, TWAP, spread, déséquilibre du carnet. Voir enonce.md."""
from __future__ import annotations

import numpy as np
import pandas as pd


# --- Fourni : ne pas modifier -------------------------------------------------

def load_csv(path: str) -> pd.DataFrame:
    """Lit un CSV de l'exercice et convertit la colonne ts en Timestamp avec fuseau (fourni)."""
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["ts"], format="ISO8601")
    return df


# --- À écrire ----------------------------------------------------------------

def vwap(
    trades: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    include_auctions: bool = False,
) -> float:
    """VWAP des transactions sur [start, end) (bornes optionnelles).

    Colonnes : ts, price, size, condition. Condition "X" (annulée) : toujours exclue ;
    "A" (fixing) : exclue sauf si include_auctions. NaN si aucun volume.
    """
    raise NotImplementedError


def interval_vwap(trades: pd.DataFrame, freq: str = "30min", include_auctions: bool = False) -> pd.Series:
    """VWAP par intervalle [début, début + freq), indexé par le début ; NaN si l'intervalle est vide."""
    raise NotImplementedError


def twap(quotes: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Mid moyen pondéré par le temps sur [start, end).

    Colonnes : ts, bid, ask, bid_size, ask_size, triées par ts. Une cotation reste en vigueur
    jusqu'à la suivante. ValueError si aucune cotation n'est en vigueur à start, ou si end <= start.
    """
    raise NotImplementedError


def time_weighted_spread_bps(quotes: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Spread relatif (ask - bid) / mid en points de base, pondéré par le temps sur [start, end)."""
    raise NotImplementedError


def book_imbalance(quotes: pd.DataFrame) -> pd.Series:
    """(bid_size - ask_size) / (bid_size + ask_size) pour chaque cotation ; NaN si les deux sont nulles."""
    raise NotImplementedError


def slippage_bps(exec_price: float, benchmark: float, side: str) -> float:
    """Écart d'exécution au benchmark en bps, positif quand l'exécution est défavorable.

    ValueError si side n'est pas 'buy' ou 'sell', ou si un prix est <= 0.
    """
    raise NotImplementedError
