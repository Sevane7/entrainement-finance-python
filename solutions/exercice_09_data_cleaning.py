"""Solution de référence — exercice 09 : nettoyage de données de prix."""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_paris_date(timestamps: pd.Series) -> pd.Series:
    """Convertit des horodatages ISO à fuseaux mélangés en date (minuit, sans fuseau) à Paris."""
    ts = pd.to_datetime(timestamps, utc=True, format="ISO8601")
    return ts.dt.tz_convert("Europe/Paris").dt.tz_localize(None).dt.normalize()


def _spike_mask(close: pd.Series, threshold: float) -> pd.Series:
    """Pic isolé : saut > seuil (en log) suivi d'un saut inverse > seuil, entre valeurs valides voisines."""
    valid = close.dropna()
    lr = np.log(valid).diff()
    nxt = lr.shift(-1)
    spike = (lr.abs() > threshold) & (nxt.abs() > threshold) & (np.sign(lr) != np.sign(nxt))
    return spike.reindex(close.index, fill_value=False)


def clean_prices(
    raw: pd.DataFrame, spike_threshold: float = 0.2, ffill_limit: int = 1
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Nettoie un fichier brut (timestamp, ticker, close) et renvoie (prix larges, rapport)."""
    if ffill_limit < 0:
        raise ValueError("ffill_limit doit être positif ou nul")
    df = raw[["timestamp", "ticker", "close"]].copy()
    df["ticker"] = df["ticker"].str.strip().str.upper()
    df["date"] = to_paris_date(df["timestamp"])

    n_before = len(df)
    df = df.drop_duplicates(subset=["date", "ticker"], keep="last")
    n_duplicates = n_before - len(df)

    df = df.sort_values(["ticker", "date"])
    close = pd.to_numeric(df["close"], errors="coerce")
    n_missing = int(close.isna().sum())
    non_positive = close <= 0
    close = close.mask(non_positive)
    spikes = close.groupby(df["ticker"]).transform(lambda s: _spike_mask(s, spike_threshold)).astype(bool)
    close = close.mask(spikes)

    wide = (
        df.assign(close=close)
        .pivot(index="date", columns="ticker", values="close")
        .sort_index()
        .sort_index(axis=1)
    )
    if ffill_limit > 0:
        wide = wide.ffill(limit=ffill_limit)
    wide.columns.name = None
    report = {
        "duplicates": int(n_duplicates),
        "missing": n_missing,
        "non_positive": int(non_positive.sum()),
        "spikes": int(spikes.sum()),
    }
    return wide, report
