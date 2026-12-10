"""Télécharge une fois les données de l'exercice 28 (yfinance).

Usage : python exercice_28_performance_metrics/data/download_data.py
"""
from __future__ import annotations

from pathlib import Path

import yfinance as yf

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Écrit prices.csv : clôtures ajustées du S&P 500 (indice) et de l'ETF obligataire TLT, 2005 à fin 2024."""
    df = yf.download(["^GSPC", "TLT"], start="2005-01-01", end="2025-01-01", progress=False, auto_adjust=True)
    close = df["Close"].rename(columns={"^GSPC": "sp500", "TLT": "tlt"})[["sp500", "tlt"]].dropna()
    close.index.name = "date"
    close.round(6).to_csv(HERE / "prices.csv")


if __name__ == "__main__":
    main()
