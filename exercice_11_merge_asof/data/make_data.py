"""Génère quotes.csv et trades.csv : une séance simulée (15/03/2024) sur 3 titres.

Usage : python exercice_11_merge_asof/data/make_data.py  (seed fixe, sortie déterministe)

Pièges injectés :
- fichiers triés par ticker puis par heure, donc pas globalement par heure ;
- cotations invalides : croisées ou bloquées (bid >= ask), bid nul ;
- mise à jour de la cotation au même instant que certains trades (réaction au trade) ;
- trou de cotation de 5 minutes sur MC.PA (11:00-11:05), d'où des cotations périmées ;
- trades de pré-ouverture (avant la première cotation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 7
DAY = pd.Timestamp("2024-03-15")
OPEN, CLOSE = DAY + pd.Timedelta(hours=9), DAY + pd.Timedelta(hours=17, minutes=30)
TICKERS = {"AIR.PA": (165.0, 0.02), "MC.PA": (820.0, 0.1), "TTE.PA": (62.0, 0.01)}  # (prix, tick)
GAP = ("MC.PA", DAY + pd.Timedelta(hours=11), DAY + pd.Timedelta(hours=11, minutes=5))


def _times(rng: np.random.Generator, start: pd.Timestamp, end: pd.Timestamp, mean_gap_s: float) -> pd.DatetimeIndex:
    """Instants d'un processus de Poisson, à la microseconde."""
    n = int((end - start).total_seconds() / mean_gap_s * 1.2)
    offsets = np.cumsum(rng.exponential(mean_gap_s, n))
    offsets = offsets[offsets < (end - start).total_seconds()]
    return start + pd.to_timedelta(np.round(offsets, 6), unit="s")


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construit (quotes, trades)."""
    rng = np.random.default_rng(SEED)
    all_quotes, all_trades = [], []
    for ticker, (p0, tick) in TICKERS.items():
        qt = _times(rng, OPEN, CLOSE, 3.0)
        if ticker == GAP[0]:
            qt = qt[(qt < GAP[1]) | (qt >= GAP[2])]
        mid_ticks = np.round(p0 / tick + np.cumsum(rng.choice([-1, 0, 1], len(qt), p=[0.3, 0.4, 0.3])))
        half = rng.choice([1, 1, 2, 3], len(qt))
        bid = np.round((mid_ticks - half) * tick, 4)
        ask = np.round((mid_ticks + half) * tick, 4)
        quotes = pd.DataFrame({"timestamp": qt, "ticker": ticker, "bid": bid, "ask": ask})

        # Trades : cotés sur la dernière cotation valide strictement antérieure.
        tt = _times(rng, OPEN, CLOSE, 12.0)
        tt = tt[tt > qt[0]]
        pos = quotes["timestamp"].searchsorted(tt, side="left") - 1
        side = rng.choice([1, -1, 0], len(tt), p=[0.45, 0.45, 0.10])
        q = quotes.iloc[pos].reset_index(drop=True)
        price = np.where(side == 1, q["ask"], np.where(side == -1, q["bid"], (q["bid"] + q["ask"]) / 2))
        trades = pd.DataFrame({"timestamp": tt, "ticker": ticker, "price": price,
                               "qty": rng.integers(1, 50, len(tt)) * 10})

        # Mise à jour de cotation au même instant que 5 % des trades (prix décalé d'un tick).
        react = rng.random(len(tt)) < 0.05
        shift = np.where(side[react] >= 0, tick, -tick)
        reaction = pd.DataFrame({"timestamp": tt[react], "ticker": ticker,
                                 "bid": np.round(q["bid"].to_numpy()[react] + shift, 4),
                                 "ask": np.round(q["ask"].to_numpy()[react] + shift, 4)})

        # Cotations invalides glissées juste avant certains trades (après la cotation valide).
        bad_idx = rng.choice(len(tt), 8, replace=False)
        bad_t = tt[bad_idx] - pd.Timedelta(microseconds=500)
        bad_t = bad_t[bad_t > q["timestamp"].iloc[bad_idx].to_numpy()]
        n_bad = len(bad_t)
        crossed = pd.DataFrame({"timestamp": bad_t, "ticker": ticker,
                                "bid": np.round(q["ask"].to_numpy()[bad_idx][:n_bad] + np.where(np.arange(n_bad) % 2, tick, 0), 4),
                                "ask": q["ask"].to_numpy()[bad_idx][:n_bad]})
        crossed.loc[crossed.index[:2], "bid"] = 0.0

        # Pré-ouverture : 4 trades avant 9h.
        pre = pd.DataFrame({"timestamp": OPEN - pd.to_timedelta(rng.uniform(1, 300, 4), unit="s").round("us"),
                            "ticker": ticker, "price": p0, "qty": 100})
        all_quotes += [quotes, reaction, crossed]
        all_trades += [trades, pre]

    quotes = pd.concat(all_quotes).sort_values(["ticker", "timestamp"], kind="stable").reset_index(drop=True)
    trades = pd.concat(all_trades).sort_values(["ticker", "timestamp"], kind="stable").reset_index(drop=True)
    return quotes, trades


if __name__ == "__main__":
    q, t = build()
    q.to_csv(HERE / "quotes.csv", index=False)
    t.to_csv(HERE / "trades.csv", index=False)
