"""Télécharge une fois l'historique du S&P 500 pour l'exercice 12 (yfinance).

Usage : python exercice_12_pivot_seasonality/data/download_data.py
"""
from __future__ import annotations

from pathlib import Path

import yfinance as yf

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Écrit sp500_close.csv (date, close) de 1990 à fin 2024."""
    df = yf.download("^GSPC", start="1990-01-01", end="2025-01-01", progress=False, auto_adjust=True)
    close = df["Close"].squeeze().dropna().rename("close")
    close.index.name = "date"
    close.round(4).to_csv(HERE / "sp500_close.csv")


if __name__ == "__main__":
    main()
