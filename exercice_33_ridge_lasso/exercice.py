"""Exercice 33 : Ridge et Lasso avec validation TimeSeriesSplit. Voir enonce.md."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def prepare_xy(df: pd.DataFrame, target: str = "y_fwd5") -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) : toutes les autres colonnes comme features ; lignes incomplètes retirées, ordre conservé.

    ValueError si la colonne cible est absente.
    """
    raise NotImplementedError


def build_model(kind: str, alpha: float) -> Pipeline:
    """Pipeline StandardScaler -> Ridge(alpha) ou Lasso(alpha). ValueError si kind inconnu ou alpha <= 0."""
    raise NotImplementedError


def time_series_cv_scores(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, gap: int = 0) -> np.ndarray:
    """R² hors échantillon de chaque pli de TimeSeriesSplit(n_splits, gap=gap), dans l'ordre des plis.

    Le modèle est cloné et réentraîné sur chaque pli d'entraînement.
    """
    raise NotImplementedError


def select_alpha(
    X: pd.DataFrame, y: pd.Series, kind: str, alphas: list[float], n_splits: int = 5, gap: int = 0
) -> tuple[float, dict[float, float]]:
    """(meilleur alpha, {alpha: R² moyen des plis}). Égalité : le plus grand alpha. ValueError si alphas vide."""
    raise NotImplementedError


def lasso_selected_features(X: pd.DataFrame, y: pd.Series, alpha: float) -> list[str]:
    """Features à coefficient non nul du pipeline Lasso entraîné sur tout (X, y), dans l'ordre des colonnes."""
    raise NotImplementedError
