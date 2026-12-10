"""Exercice 16 : tests d'hypothèse sur les rendements (t-test, Welch, Kolmogorov-Smirnov). Voir enonce.md."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns_by_column(closes: pd.DataFrame) -> dict[str, np.ndarray]:
    """Log-rendements de chaque colonne, calculés uniquement sur ses propres jours de cotation."""
    raise NotImplementedError


def t_test_mean(returns: np.ndarray, mu0: float = 0.0) -> tuple[float, float]:
    """Test de Student bilatéral de H0 : E[r] = mu0. Retourne (statistique t, p-value).

    NaN ignorés ; ValueError si moins de 2 observations ou échantillon constant.
    """
    raise NotImplementedError


def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Test de Welch bilatéral de H0 : E[a] = E[b]. Retourne (t, degrés de liberté, p-value)."""
    raise NotImplementedError


def ks_test_normal(returns: np.ndarray) -> tuple[float, float]:
    """Test de Kolmogorov-Smirnov des rendements standardisés contre N(0, 1). Retourne (D, p-value)."""
    raise NotImplementedError
