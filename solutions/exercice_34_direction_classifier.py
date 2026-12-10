"""Solution de référence — exercice 34 : classification de la direction du marché avec un Pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_direction_dataset(
    prices: pd.Series, lags: int = 5, vol_window: int = 20
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """(X, y, fwd_return) à la date t, avec uniquement l'information connue à la clôture t.

    X : ret_1 (log-rendement du jour t), ..., ret_{lags} (celui de t - lags + 1), vol_{vol_window}
    (écart-type ddof=1 des log-rendements jusqu'à t). y : 1 si le rendement de t+1 est > 0, sinon 0.
    fwd_return : rendement simple de t à t+1. Lignes incomplètes retirées.
    """
    if lags < 1 or vol_window < 2:
        raise ValueError("lags >= 1 et vol_window >= 2 requis")
    if prices.isna().any() or (prices <= 0).any():
        raise ValueError("prix manquants ou non positifs")
    logret = np.log(prices).diff()
    X = pd.DataFrame({f"ret_{k}": logret.shift(k - 1) for k in range(1, lags + 1)})
    X[f"vol_{vol_window}"] = logret.rolling(vol_window).std(ddof=1)
    fwd = prices.pct_change().shift(-1).rename("fwd_return")
    ok = X.notna().all(axis=1) & fwd.notna()
    X, fwd = X[ok], fwd[ok]
    y = (fwd > 0).astype(int).rename("up")
    return X, y, fwd


def build_classifier(C: float = 1.0) -> Pipeline:
    """Pipeline StandardScaler -> LogisticRegression(C)."""
    if C <= 0:
        raise ValueError("C > 0 requis")
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=1_000))])


def walk_forward_proba(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.Series:
    """Probabilités de hausse hors échantillon sur les plis de test d'un TimeSeriesSplit(n_splits)."""
    parts = []
    for train, test in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = clone(model).fit(X.iloc[train], y.iloc[train])
        up = list(m.classes_).index(1)
        parts.append(pd.Series(m.predict_proba(X.iloc[test])[:, up], index=X.index[test]))
    return pd.concat(parts).rename("proba_up")


def evaluate(y_true: pd.Series, proba: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    """accuracy, baseline_accuracy (toujours la classe majoritaire), balanced_accuracy, roc_auc, up_rate_predicted."""
    y = y_true.loc[proba.index]
    pred = (proba > threshold).astype(int)
    share_up = float(y.mean())
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "baseline_accuracy": max(share_up, 1 - share_up),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)) if y.nunique() == 2 else float("nan"),
        "up_rate_predicted": float(pred.mean()),
    }


def strategy_returns(proba: pd.Series, fwd_return: pd.Series, threshold: float = 0.5) -> pd.Series:
    """Investi (1) si proba > threshold, sinon cash (0) ; rendement = position × fwd_return de la même ligne."""
    pos = (proba > threshold).astype(float)
    return (pos * fwd_return.loc[proba.index]).rename("strategy")
