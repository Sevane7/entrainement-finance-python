"""Génère les données simulées de l'exercice 27 (seed fixe) : une séance d'une action, cotations et transactions.

Usage : python exercice_27_execution_benchmarks/data/make_data.py

Caractéristiques volontaires :
- activité en U : beaucoup de cotations à l'ouverture et à la clôture, très peu entre 12h et 14h ;
- le prix baisse pendant la pause déjeuner (la moyenne simple des mids et le TWAP diffèrent) ;
- plusieurs cotations peuvent partager le même horodatage (seule la dernière compte) ;
- transactions : fixing d'ouverture et de clôture (condition "A") et quelques transactions
  annulées par la bourse (condition "X", prix aberrants) ; les transactions normales ont une
  condition vide.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 2024
TICK = 0.1
DAY = pd.Timestamp("2024-03-15 09:00:00", tz="Europe/Paris")
SESSION = 8.5 * 3600  # 09:00 -> 17:30, en secondes


def intensity(t: np.ndarray) -> np.ndarray:
    """Intensité relative en forme de U, très faible entre 12h et 14h."""
    h = t / 3600.0
    lam = 1.0 + 4.0 * np.exp(-h / 0.4) + 3.0 * np.exp(-(8.5 - h) / 0.4)
    lunch = (h >= 3.0) & (h < 5.0)
    return np.where(lunch, 0.08 * lam, lam)


def event_times(rng: np.random.Generator, n_target: int) -> np.ndarray:
    """Processus de Poisson non homogène par amincissement (secondes depuis 09:00)."""
    grid = np.linspace(0, SESSION, 100_001)
    lam_max = intensity(grid).max()
    mean_lam = intensity(grid).mean()
    rate = n_target / (SESSION * mean_lam) * lam_max
    n = rng.poisson(rate * SESSION)
    t = np.sort(rng.uniform(0, SESSION, n))
    keep = rng.uniform(0, lam_max, n) < intensity(t)
    t = np.round(t[keep], 3)  # précision milliseconde -> doublons d'horodatage possibles
    return t


def mid_path(rng: np.random.Generator, t: np.ndarray) -> np.ndarray:
    """Mid continu : brownien (vol 25 %/an) + baisse de 1,2 % entre 12h et 14h."""
    dt = np.diff(np.concatenate([[0.0], t]))
    sigma_s = 0.25 / np.sqrt(252 * SESSION)
    log_mid = np.cumsum(sigma_s * np.sqrt(dt) * rng.standard_normal(len(t)))
    h = t / 3600.0
    dip = -0.012 * np.clip((h - 3.0) / 2.0, 0, 1)
    return 812.0 * np.exp(log_mid + dip)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # --- cotations -------------------------------------------------------------
    qt = event_times(rng, 15_000)
    qt = np.concatenate([[0.0], qt[qt > 0]])
    # quelques mises à jour multiples au même horodatage
    dup = rng.choice(np.arange(1, len(qt)), 150, replace=False)
    qt = np.sort(np.concatenate([qt, qt[dup]]))
    mid = mid_path(rng, qt)
    half_spread_ticks = rng.choice([1, 1, 1, 2, 2, 3], len(qt))
    bid = np.round(np.floor(mid / TICK) * TICK - (half_spread_ticks - 1) * TICK, 1)
    ask = np.round(bid + half_spread_ticks * TICK, 1)
    bid_size = rng.integers(0, 600, len(qt))
    ask_size = rng.integers(0, 600, len(qt))
    empty = rng.choice(len(qt), 20, replace=False)
    bid_size[empty] = 0
    ask_size[empty] = 0
    quotes = pd.DataFrame(
        {"ts": DAY + pd.to_timedelta(qt, unit="s"), "bid": bid, "ask": ask, "bid_size": bid_size, "ask_size": ask_size}
    )

    # --- transactions ----------------------------------------------------------
    tt = event_times(rng, 4_000)
    tt = tt[(tt > 0) & (tt < SESSION)]
    pos = np.searchsorted(qt, tt, side="right") - 1
    buy = rng.random(len(tt)) < 0.5
    price = np.where(buy, ask[pos], bid[pos])
    size = np.maximum(1, np.round(rng.lognormal(3.5, 1.0, len(tt)))).astype(int)
    cond = np.array([""] * len(tt), dtype=object)
    busted = rng.choice(len(tt), 6, replace=False)
    price[busted] = np.round(price[busted] * rng.choice([0.9, 1.1], 6), 1)
    size[busted] = 5_000
    cond[busted] = "X"
    trades = pd.DataFrame({"ts": DAY + pd.to_timedelta(tt, unit="s"), "price": price, "size": size, "condition": cond})
    auctions = pd.DataFrame(
        {
            "ts": [DAY, DAY + pd.Timedelta(hours=8, minutes=35)],
            "price": [812.0, np.round(mid[-1], 1)],
            "size": [45_000, 120_000],
            "condition": ["A", "A"],
        }
    )
    trades = pd.concat([auctions.iloc[:1], trades, auctions.iloc[1:]], ignore_index=True)

    fmt = "%Y-%m-%dT%H:%M:%S.%f%z"
    for df in (quotes, trades):
        df["ts"] = df["ts"].dt.strftime(fmt).str.replace(r"(\d{3})\d{3}(\+)", r"\1\2", regex=True)
        df["ts"] = df["ts"].str.replace(r"\+(\d{2})(\d{2})$", r"+\1:\2", regex=True)
    quotes.to_csv(HERE / "quotes.csv", index=False)
    trades.to_csv(HERE / "trades.csv", index=False)
    print(f"{len(quotes)} cotations, {len(trades)} transactions")


if __name__ == "__main__":
    main()
