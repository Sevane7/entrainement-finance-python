"""Génère les prix simulés de l'exercice 32 (seeds fixes).

Usage : python exercice_32_pairs_trading/data/make_data.py

Trois actions fictives sur 1 500 jours ouvrés :
- AAA : marche aléatoire géométrique (vol ~25 %/an) ;
- BBB : cointégrée avec AAA : log BBB = 0.4 + 0.85 log AAA + u, u processus AR(1) (demi-vie ~10 jours) ;
- CCC : marche aléatoire indépendante de AAA. La seed est choisie pour que la régression de CCC sur
  AAA soit trompeuse (R² ~ 0.65, statistique ADF des résidus ~ -3.26 : « cointégrée » avec la valeur
  critique de Dickey-Fuller, mais pas avec celle d'Engle-Granger).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N = 1500


def main() -> None:
    rng = np.random.default_rng(110)
    log_a = np.log(50) + np.cumsum(rng.normal(0.0002, 0.016, N))
    log_c = np.log(30) + np.cumsum(rng.normal(0.0002, 0.016, N))

    rng_b = np.random.default_rng(7)
    phi = 0.5 ** (1 / 10)
    u = np.zeros(N)
    shocks = rng_b.normal(0, 0.012, N)
    for t in range(1, N):
        u[t] = phi * u[t - 1] + shocks[t]
    log_b = 0.4 + 0.85 * log_a + u

    idx = pd.bdate_range("2019-01-01", periods=N, name="date")
    prices = pd.DataFrame({"AAA": np.exp(log_a), "BBB": np.exp(log_b), "CCC": np.exp(log_c)}, index=idx)
    prices.round(4).to_csv(HERE / "prices.csv")


if __name__ == "__main__":
    main()
