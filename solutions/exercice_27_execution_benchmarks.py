"""Solution de référence — exercice 27 : VWAP, TWAP, spread, déséquilibre du carnet."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """Lit un CSV de l'exercice et convertit la colonne ts en Timestamp avec fuseau (fourni)."""
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["ts"], format="ISO8601")
    return df


def _eligible_trades(trades: pd.DataFrame, include_auctions: bool) -> pd.DataFrame:
    cond = trades["condition"]
    mask = cond.ne("X")
    if not include_auctions:
        mask &= cond.ne("A")
    return trades[mask]


def vwap(
    trades: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    include_auctions: bool = False,
) -> float:
    """VWAP des transactions valides sur [start, end). NaN si aucun volume."""
    t = _eligible_trades(trades, include_auctions)
    if start is not None:
        t = t[t["ts"] >= pd.Timestamp(start)]
    if end is not None:
        t = t[t["ts"] < pd.Timestamp(end)]
    volume = t["size"].sum()
    if volume == 0:
        return float("nan")
    return float((t["price"] * t["size"]).sum() / volume)


def interval_vwap(trades: pd.DataFrame, freq: str = "30min", include_auctions: bool = False) -> pd.Series:
    """VWAP par intervalle [début, début + freq) ; NaN pour un intervalle sans transaction."""
    t = _eligible_trades(trades, include_auctions).set_index("ts")
    notional = (t["price"] * t["size"]).resample(freq).sum()
    volume = t["size"].resample(freq).sum()
    out = notional / volume.where(volume > 0)
    out.name = "vwap"
    return out


def _time_weighted(quotes: pd.DataFrame, values: pd.Series, start, end) -> float:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end <= start:
        raise ValueError("end doit être postérieur à start")
    order = np.argsort(quotes["ts"].to_numpy(), kind="stable")
    ts = quotes["ts"].iloc[order].reset_index(drop=True)
    vals = values.iloc[order].reset_index(drop=True)
    before = np.flatnonzero((ts <= start).to_numpy())
    if before.size == 0:
        raise ValueError("aucune cotation en vigueur à start")
    i0 = before[-1]
    i1 = int((ts < end).to_numpy().sum())
    seg_ts = ts.iloc[i0:i1].copy()
    seg_ts.iloc[0] = start
    nxt = seg_ts.shift(-1)
    nxt.iloc[-1] = end
    dur = (nxt - seg_ts).dt.total_seconds().to_numpy()
    return float(np.dot(vals.iloc[i0:i1].to_numpy(), dur) / dur.sum())


def twap(quotes: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Moyenne du mid pondérée par la durée de validité de chaque cotation sur [start, end)."""
    mid = (quotes["bid"] + quotes["ask"]) / 2
    return _time_weighted(quotes, mid, start, end)


def time_weighted_spread_bps(quotes: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Spread relatif (ask - bid) / mid en points de base, pondéré par le temps sur [start, end)."""
    mid = (quotes["bid"] + quotes["ask"]) / 2
    spread = (quotes["ask"] - quotes["bid"]) / mid * 1e4
    return _time_weighted(quotes, spread, start, end)


def book_imbalance(quotes: pd.DataFrame) -> pd.Series:
    """(bid_size - ask_size) / (bid_size + ask_size), NaN si les deux tailles sont nulles."""
    total = quotes["bid_size"] + quotes["ask_size"]
    out = (quotes["bid_size"] - quotes["ask_size"]) / total.where(total > 0)
    out.name = "imbalance"
    return out.astype(float)


def slippage_bps(exec_price: float, benchmark: float, side: str) -> float:
    """Coût d'exécution par rapport à un benchmark, en bps : positif = moins bon que le benchmark."""
    if side not in ("buy", "sell"):
        raise ValueError("side doit valoir 'buy' ou 'sell'")
    if not (exec_price > 0 and benchmark > 0):
        raise ValueError("prix strictement positifs requis")
    sign = 1.0 if side == "buy" else -1.0
    return sign * (exec_price / benchmark - 1.0) * 1e4
