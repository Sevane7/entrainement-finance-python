"""Génère la courbe des taux simulée de l'exercice 35 (seed fixe).

Usage : python exercice_35_pca_yield_curve/data/make_data.py

Modèle de Nelson-Siegel à trois facteurs (niveau, pente, courbure) qui suivent des marches
aléatoires, plus un bruit propre à chaque maturité. Taux en %, 10 maturités, 1 500 jours ouvrés.
Quelques cotations manquent (NaN) : jours où une maturité n'a pas été publiée.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 35
N = 1500
TENORS = {"3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5, "7Y": 7, "10Y": 10, "20Y": 20, "30Y": 30}
LAMBDA = 0.6


def loadings(tau: np.ndarray) -> np.ndarray:
    x = LAMBDA * tau
    slope = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(tau), slope, slope - np.exp(-x)])


def main() -> None:
    rng = np.random.default_rng(SEED)
    tau = np.array(list(TENORS.values()), dtype=float)
    vols_bp = np.array([6.0, 5.0, 8.0])
    factors = np.array([4.0, -2.0, 0.0]) + np.cumsum(rng.normal(0, 1, (N, 3)) * vols_bp / 100, axis=0)
    yields = factors @ loadings(tau).T + rng.normal(0, 0.007, (N, len(tau)))
    idx = pd.bdate_range("2019-01-01", periods=N, name="date")
    df = pd.DataFrame(yields, index=idx, columns=list(TENORS))
    for row, col in zip(rng.choice(np.arange(1, N - 1), 6, replace=False), rng.choice(len(tau), 6)):
        df.iloc[row, col] = np.nan
    df.round(4).to_csv(HERE / "yields.csv")


if __name__ == "__main__":
    main()
