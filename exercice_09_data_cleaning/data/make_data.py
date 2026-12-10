"""Génère raw_prices.csv : clôtures simulées de 3 titres en 2023, avec défauts injectés.

Usage : python exercice_09_data_cleaning/data/make_data.py  (seed fixe, sortie déterministe)

Défauts injectés volontairement (positions disjointes) :
- tickers mal saisis (casse, espaces), lignes mélangées ;
- horodatages dans plusieurs fuseaux : Paris, UTC (« Z »), New York, Tokyo ;
- 15 clôtures manquantes, 3 clôtures nulles, 3 négatives ;
- 5 pics isolés (erreur de virgule : prix × 10 ou ÷ 10) ;
- 8 doublons exacts + 4 corrections (ligne erronée suivie plus loin de la ligne corrigée) ;
- jours fériés propres à chaque place (Euronext / NYSE), donc dates manquantes ;
- un vrai décrochage de -25 % sur AIR.PA le 2023-07-20 (à NE PAS supprimer).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 42

HOLIDAYS = {
    "PA": ["2023-04-07", "2023-04-10", "2023-05-01", "2023-12-25", "2023-12-26"],
    "US": ["2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29",
           "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25"],
}
TICKERS = {  # ticker: (place, prix initial, vol journalière)
    "MC.PA": ("PA", 800.0, 0.018),
    "AIR.PA": ("PA", 120.0, 0.017),
    "AAPL": ("US", 130.0, 0.020),
}
JUMP = ("AIR.PA", pd.Timestamp("2023-07-20"), 0.75)


def _timestamp(day: pd.Timestamp, place: str, rng: np.random.Generator) -> str:
    """Horodatage de clôture au format ISO, dans un fuseau tiré au hasard."""
    if place == "PA":
        local = day.replace(hour=17, minute=35).tz_localize("Europe/Paris")
        zones = ["Europe/Paris", "UTC"]
    else:
        local = day.replace(hour=16, minute=0).tz_localize("America/New_York")
        zones = ["America/New_York", "UTC", "Asia/Tokyo"]
    zone = zones[rng.integers(len(zones))]
    ts = local.tz_convert(zone)
    if zone == "UTC":
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return ts.isoformat(sep=" ")


def build() -> pd.DataFrame:
    """Construit le DataFrame brut (timestamp, ticker, close)."""
    rng = np.random.default_rng(SEED)
    days = pd.bdate_range("2023-01-02", "2023-12-29")
    rows = []
    for ticker, (place, p0, vol) in TICKERS.items():
        open_days = days.difference(pd.to_datetime(HOLIDAYS[place]))
        log_ret = rng.normal(0.0003, vol, len(open_days))
        prices = p0 * np.exp(np.cumsum(log_ret))
        if ticker == JUMP[0]:
            prices[open_days >= JUMP[1]] *= JUMP[2]
        for day, price in zip(open_days, prices):
            rows.append({"timestamp": _timestamp(day, place, rng), "ticker": ticker,
                         "close": round(float(price), 2), "day": day})
    df = pd.DataFrame(rows)

    # Positions des défauts : disjointes, loin des bords et du décrochage AIR.PA.
    df["pos"] = df.groupby("ticker").cumcount()
    n_per = df.groupby("ticker")["pos"].transform("max")
    eligible = df.index[(df["pos"] > 3) & (df["pos"] < n_per - 3)
                        & ~((df["ticker"] == JUMP[0]) & ((df["day"] - JUMP[1]).abs() < pd.Timedelta(days=7)))]
    chosen: list[int] = []
    for idx in rng.permutation(eligible):
        if all(abs(idx - c) > 3 for c in chosen):
            chosen.append(int(idx))
        if len(chosen) == 15 + 6 + 5 + 4:
            break
    nan_idx, nonpos_idx, spike_idx, corr_idx = (chosen[:15], chosen[15:21], chosen[21:26], chosen[26:30])

    df.loc[nan_idx, "close"] = np.nan
    df.loc[nonpos_idx[:3], "close"] = 0.0
    df.loc[nonpos_idx[3:], "close"] = -df.loc[nonpos_idx[3:], "close"]
    for k, i in enumerate(spike_idx):
        df.loc[i, "close"] = round(df.loc[i, "close"] * (10 if k % 2 == 0 else 0.1), 2)

    # Tickers mal saisis.
    messy = rng.random(len(df)) < 0.10
    df.loc[messy, "ticker"] = " " + df.loc[messy, "ticker"].str.lower() + " "

    df = df.drop(columns=["day", "pos"])
    df = df.iloc[rng.permutation(len(df))].reset_index()  # colonne "index" = ligne d'origine
    df["wrong"] = False

    # Corrections : la ligne erronée (+3 %) est insérée AVANT la ligne correcte.
    pieces = []
    corr_set = set(corr_idx)
    for _, row in df.iterrows():
        if row["index"] in corr_set:
            wrong = row.copy()
            wrong["close"] = round(row["close"] * 1.03, 2)
            wrong["wrong"] = True
            pieces.append(wrong)
        pieces.append(row)
    df = pd.DataFrame(pieces).drop(columns="index").reset_index(drop=True)
    wrong_rows = df["wrong"].eq(True)
    df = df.drop(columns="wrong")

    # Doublons exacts (jamais d'une ligne erronée) insérés après l'original.
    clean_rows = df.index[(df["close"] > 0) & ~wrong_rows]
    for i in rng.choice(clean_rows, 8, replace=False):
        insert_at = int(rng.integers(i + 1, len(df) + 1))
        df = pd.concat([df.iloc[:insert_at], df.iloc[[i]], df.iloc[insert_at:]], ignore_index=True)
    return df


if __name__ == "__main__":
    build().to_csv(HERE / "raw_prices.csv", index=False)
