"""Génère le jeu de signaux simulé de l'exercice 33 (seed fixe).

Usage : python exercice_33_ridge_lasso/data/make_data.py

- 15 signaux quotidiens f01..f15, très persistants (AR(1), phi = 0.98), à des échelles très
  différentes (certains en %, d'autres en bps, un en unités brutes de valorisation) ;
- seuls f02, f07 et f11 prédisent le rendement du lendemain ;
- la cible y_fwd5 est le rendement cumulé des 5 jours SUIVANTS : deux cibles consécutives se
  chevauchent sur 4 jours, et les 5 dernières lignes n'ont pas de cible (NaN).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 33
N = 2500
SCALES = np.array([1, 100, 0.01, 1, 50, 1, 0.1, 1, 1000, 1, 1, 10, 1, 0.01, 1], dtype=float)
TRUE = {1: 0.0012, 6: -0.0009, 10: 0.0006}  # indices 0-based -> f02, f07, f11 (effet par écart-type)


def main() -> None:
    rng = np.random.default_rng(SEED)
    phi = 0.98
    z = np.zeros((N, 15))
    shocks = rng.standard_normal((N, 15)) * np.sqrt(1 - phi**2)
    for t in range(1, N):
        z[t] = phi * z[t - 1] + shocks[t]
    daily = rng.normal(0, 0.01, N)
    for j, b in TRUE.items():
        daily[1:] += b * z[:-1, j]  # le signal de t prédit le rendement de t+1
    fwd5 = pd.Series(daily).rolling(5).sum().shift(-5)  # somme des rendements t+1..t+5
    idx = pd.bdate_range("2015-01-01", periods=N, name="date")
    df = pd.DataFrame(z * SCALES, index=idx, columns=[f"f{i:02d}" for i in range(1, 16)])
    df["y_fwd5"] = fwd5.to_numpy()
    df.round(8).to_csv(HERE / "signals.csv")


if __name__ == "__main__":
    main()
