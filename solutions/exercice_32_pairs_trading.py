"""Solution de référence — exercice 32 : pairs trading (cointégration, z-score)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

EG_CRITICAL_5PCT = -3.34  # MacKinnon, 2 variables, avec constante dans la régression de cointégration


def _aligned(y: pd.Series, x: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    df = pd.concat([y, x], axis=1, join="inner").dropna()
    if len(df) < 3:
        raise ValueError("pas assez d'observations communes")
    return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)


def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """(alpha, beta) de la régression MCO y = alpha + beta x + e, sur les dates communes sans NaN."""
    yv, xv = _aligned(y, x)
    if np.ptp(xv) == 0:
        raise ValueError("x constant")
    beta = float(np.cov(xv, yv, ddof=1)[0, 1] / np.var(xv, ddof=1))
    alpha = float(yv.mean() - beta * xv.mean())
    return alpha, beta


def adf_stat(series, lags: int = 0) -> float:
    """Statistique t de gamma dans  d e_t = gamma e_{t-1} + sum_i phi_i d e_{t-i} + eps  (sans constante)."""
    e = np.asarray(series, dtype=float)
    e = e[~np.isnan(e)]
    if lags < 0:
        raise ValueError("lags >= 0 requis")
    de = np.diff(e)
    n = len(de) - lags
    if n < lags + 3:
        raise ValueError("série trop courte")
    target = de[lags:]
    cols = [e[lags:-1]] + [de[lags - i : len(de) - i] for i in range(1, lags + 1)]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    s2 = resid @ resid / (n - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[0] / math.sqrt(cov[0, 0]))


def engle_granger(y: pd.Series, x: pd.Series, lags: int = 0) -> dict:
    """Test d'Engle-Granger en deux étapes sur des log-prix.

    Renvoie {"alpha", "beta", "adf_stat", "cointegrated", "half_life"} ; half_life en jours, issue de
    l'AR(1) du résidu (inf si le résidu ne revient pas vers sa moyenne).
    """
    alpha, beta = hedge_ratio(y, x)
    yv, xv = _aligned(y, x)
    resid = yv - alpha - beta * xv
    stat = adf_stat(resid, lags)
    lagged, diff = resid[:-1], np.diff(resid)
    gamma = float(lagged @ diff / (lagged @ lagged))
    half_life = -math.log(2) / math.log(1 + gamma) if -1 < gamma < 0 else math.inf
    return {
        "alpha": alpha,
        "beta": beta,
        "adf_stat": stat,
        "cointegrated": bool(stat < EG_CRITICAL_5PCT),
        "half_life": half_life,
    }


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """(spread - moyenne glissante) / écart-type glissant (ddof=1), fenêtre finissant en t inclus."""
    if window < 2:
        raise ValueError("window >= 2 requis")
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std(ddof=1)
    return ((spread - mean) / std.where(std > 0)).rename("zscore")


def pairs_positions(z: pd.Series, entry: float = 2.0, exit: float = 0.5) -> pd.Series:
    """Position sur le spread décidée à la clôture t : -1 (vendre le spread), 0, +1 (l'acheter).

    Entrée à -1 si z > entry, à +1 si z < -entry ; sortie d'un -1 quand z <= exit, d'un +1 quand
    z >= -exit ; passage direct de -1 à +1 (ou l'inverse) si l'autre seuil d'entrée est franchi.
    z NaN : la position est coupée.
    """
    if not 0 <= exit < entry:
        raise ValueError("0 <= exit < entry requis")
    pos = np.zeros(len(z), dtype=int)
    state = 0
    for i, value in enumerate(z.to_numpy(dtype=float)):
        if np.isnan(value):
            state = 0
        elif value > entry:
            state = -1
        elif value < -entry:
            state = 1
        elif state == -1 and value <= exit:
            state = 0
        elif state == 1 and value >= -exit:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index, name="position")


def pairs_pnl(y_prices: pd.Series, x_prices: pd.Series, positions: pd.Series, beta: float) -> pd.Series:
    """Rendement quotidien : position de la veille × (r_y - beta r_x), rendements simples ; 0 à la 1re date."""
    if not (y_prices.index.equals(x_prices.index) and y_prices.index.equals(positions.index)):
        raise ValueError("index différents")
    ry = y_prices.pct_change().fillna(0.0)
    rx = x_prices.pct_change().fillna(0.0)
    return (positions.shift(1).fillna(0) * (ry - beta * rx)).rename("pnl")
