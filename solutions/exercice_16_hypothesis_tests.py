"""Solution de référence — exercice 16 : tests d'hypothèse sur les rendements."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def log_returns_by_column(closes: pd.DataFrame) -> dict[str, np.ndarray]:
    """Log-rendements de chaque colonne, calculés sur ses seules dates de cotation (NaN retirés avant)."""
    return {col: np.diff(np.log(closes[col].dropna().to_numpy())) for col in closes.columns}


def _clean(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if a.size < 2:
        raise ValueError("au moins 2 observations requises")
    if a.std() == 0:
        raise ValueError("échantillon constant")
    return a


def t_test_mean(returns: np.ndarray, mu0: float = 0.0) -> tuple[float, float]:
    """Test de Student bilatéral H0 : E[r] = mu0. Retourne (t, p-value)."""
    r = _clean(returns)
    n = r.size
    t = (r.mean() - mu0) / (r.std(ddof=1) / np.sqrt(n))
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return float(t), float(p)


def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Test de Welch bilatéral H0 : E[a] = E[b] (variances inégales). Retourne (t, ddl, p-value)."""
    x, y = _clean(a), _clean(b)
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    t = (x.mean() - y.mean()) / np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx**2 / (x.size - 1) + vy**2 / (y.size - 1))
    p = 2 * stats.t.sf(abs(t), df=df)
    return float(t), float(df), float(p)


def ks_test_normal(returns: np.ndarray) -> tuple[float, float]:
    """Kolmogorov-Smirnov des rendements standardisés (moyenne, écart-type ddof=1) contre N(0, 1)."""
    r = _clean(returns)
    n = r.size
    z = np.sort((r - r.mean()) / r.std(ddof=1))
    cdf = stats.norm.cdf(z)
    i = np.arange(1, n + 1)
    d = max(np.max(i / n - cdf), np.max(cdf - (i - 1) / n))
    return float(d), float(stats.kstwo.sf(d, n))
