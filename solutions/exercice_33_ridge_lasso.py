"""Solution de référence — exercice 33 : Ridge et Lasso avec validation TimeSeriesSplit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def prepare_xy(df: pd.DataFrame, target: str = "y_fwd5") -> tuple[pd.DataFrame, pd.Series]:
    """Sépare features et cible, retire les lignes où une valeur manque (sans réordonner)."""
    if target not in df.columns:
        raise ValueError(f"colonne cible {target!r} absente")
    clean = df.dropna()
    return clean.drop(columns=[target]), clean[target]


def build_model(kind: str, alpha: float) -> Pipeline:
    """Pipeline StandardScaler -> Ridge ou Lasso (alpha > 0)."""
    if alpha <= 0:
        raise ValueError("alpha > 0 requis")
    if kind == "ridge":
        reg = Ridge(alpha=alpha)
    elif kind == "lasso":
        reg = Lasso(alpha=alpha, max_iter=50_000)
    else:
        raise ValueError("kind doit valoir 'ridge' ou 'lasso'")
    return Pipeline([("scaler", StandardScaler()), ("reg", reg)])


def time_series_cv_scores(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, gap: int = 0) -> np.ndarray:
    """R² hors échantillon de chaque pli d'un TimeSeriesSplit(n_splits, gap)."""
    from sklearn.base import clone

    scores = []
    for train, test in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(X):
        m = clone(model).fit(X.iloc[train], y.iloc[train])
        scores.append(r2_score(y.iloc[test], m.predict(X.iloc[test])))
    return np.array(scores)


def select_alpha(
    X: pd.DataFrame, y: pd.Series, kind: str, alphas: list[float], n_splits: int = 5, gap: int = 0
) -> tuple[float, dict[float, float]]:
    """(meilleur alpha, {alpha: R² moyen}) ; en cas d'égalité, le plus grand alpha (le plus régularisé)."""
    if not alphas:
        raise ValueError("liste d'alphas vide")
    means = {a: float(time_series_cv_scores(build_model(kind, a), X, y, n_splits, gap).mean()) for a in alphas}
    best = max(sorted(alphas, reverse=True), key=lambda a: means[a])
    return best, means


def lasso_selected_features(X: pd.DataFrame, y: pd.Series, alpha: float) -> list[str]:
    """Noms des features à coefficient non nul après ajustement du pipeline Lasso, dans l'ordre des colonnes."""
    model = build_model("lasso", alpha).fit(X, y)
    coef = model.named_steps["reg"].coef_
    return [c for c, b in zip(X.columns, coef) if b != 0]
