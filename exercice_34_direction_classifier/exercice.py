"""Exercice 34 : classification de la direction du marché avec un Pipeline. Voir enonce.md."""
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
    """(X, y, fwd_return) indexés par la date t, avec uniquement l'information connue à la clôture t.

    X : colonnes ret_1, ..., ret_{lags}, vol_{vol_window}. y : 1 si le rendement de t à t+1 est > 0.
    fwd_return : rendement simple de t à t+1. ValueError si lags < 1, vol_window < 2, ou prix invalides.
    """
    raise NotImplementedError


def build_classifier(C: float = 1.0) -> Pipeline:
    """Pipeline StandardScaler -> LogisticRegression(C=C). ValueError si C <= 0."""
    raise NotImplementedError


def walk_forward_proba(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.Series:
    """Probabilité de hausse prédite hors échantillon sur chaque pli de test de TimeSeriesSplit(n_splits)."""
    raise NotImplementedError


def evaluate(y_true: pd.Series, proba: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    """Métriques sur les dates de `proba` : accuracy, baseline_accuracy, balanced_accuracy, roc_auc,
    up_rate_predicted. Prédiction de hausse si proba > threshold (strict).
    """
    raise NotImplementedError


def strategy_returns(proba: pd.Series, fwd_return: pd.Series, threshold: float = 0.5) -> pd.Series:
    """Investi si proba > threshold, sinon cash ; indexé comme proba."""
    raise NotImplementedError
