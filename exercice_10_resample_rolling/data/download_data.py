"""Télécharge une fois les données de l'exercice 10 (yfinance) et les sauvegarde en CSV.

Usage : python exercice_10_resample_rolling/data/download_data.py
Les CSV sont commités : l'exercice et les tests ne font jamais d'appel réseau.
"""
from __future__ import annotations

from pathlib import Path

import yfinance as yf

HERE = Path(__file__).resolve().parent
START, END = "2018-01-01", "2025-01-01"


def main() -> None:
    """Écrit cac40_daily.csv (OHLCV du CAC 40) et closes_long.csv (clôtures, format long)."""
    ohlc = yf.download("^FCHI", start=START, end=END, progress=False, auto_adjust=False)
    ohlc.columns = ohlc.columns.get_level_values(0)
    ohlc = ohlc[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower).dropna()
    ohlc.index.name = "date"
    ohlc.round(4).to_csv(HERE / "cac40_daily.csv")

    tickers = ["MC.PA", "AIR.PA", "TTE.PA", "SAN.PA"]
    closes = yf.download(tickers, start=START, end=END, progress=False, auto_adjust=True)["Close"]
    long = closes.stack().rename("close").reset_index()
    long.columns = ["date", "ticker", "close"]
    long.sort_values(["ticker", "date"]).round(4).to_csv(HERE / "closes_long.csv", index=False)


if __name__ == "__main__":
    main()
