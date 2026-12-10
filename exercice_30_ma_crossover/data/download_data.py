"""Télécharge une fois les données de l'exercice 30 (yfinance).

Usage : python exercice_30_ma_crossover/data/download_data.py
"""
from __future__ import annotations

from pathlib import Path

import yfinance as yf

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Écrit cac40.csv : clôtures du CAC 40 (indice prix, hors dividendes), 2000 à fin 2024."""
    df = yf.download("^FCHI", start="2000-01-01", end="2025-01-01", progress=False, auto_adjust=True)
    close = df["Close"].squeeze().rename("close").dropna()
    close.index.name = "date"
    close.round(6).to_csv(HERE / "cac40.csv")


if __name__ == "__main__":
    main()
