"""Télécharge une fois les clôtures utilisées par l'exercice 16 (yfinance).

Usage : python exercice_16_hypothesis_tests/data/download_data.py
"""
from __future__ import annotations

from pathlib import Path

import yfinance as yf

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Écrit closes.csv : clôtures ajustées du S&P 500 et de l'EUR/USD, 2010 à fin 2024."""
    df = yf.download(["^GSPC", "EURUSD=X"], start="2010-01-01", end="2025-01-01", progress=False, auto_adjust=True)
    close = df["Close"].rename(columns={"^GSPC": "sp500", "EURUSD=X": "eurusd"})[["sp500", "eurusd"]]
    close.index.name = "date"
    close.round(6).to_csv(HERE / "closes.csv")


if __name__ == "__main__":
    main()
