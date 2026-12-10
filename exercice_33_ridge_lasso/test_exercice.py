"""Tests — exercice 33 : Ridge et Lasso avec TimeSeriesSplit."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"
TRUE = {"f02", "f07", "f11"}


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA / "signals.csv", index_col="date", parse_dates=True)


@pytest.fixture(scope="module")
def xy(raw):
    return ex.prepare_xy(raw)


class Recorder(BaseEstimator, RegressorMixin):
    """Modèle factice qui enregistre les dates vues à l'entraînement et en test."""

    log: list = []

    def fit(self, X, y):
        Recorder.log.append(("fit", X.index.copy()))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        Recorder.log.append(("predict", X.index.copy()))
        return np.full(len(X), self.mean_)


def test_prepare_xy(raw, xy):
    X, y = xy
    assert list(X.columns) == [f"f{i:02d}" for i in range(1, 16)]
    assert len(X) == len(y) == 2495
    assert X.index.equals(y.index) and X.index[-1] == raw.index[-6]
    assert not X.isna().any().any() and not y.isna().any()
    with pytest.raises(ValueError):
        ex.prepare_xy(raw, target="absent")


@pytest.mark.parametrize(("kind", "cls"), [("ridge", Ridge), ("lasso", Lasso)])
def test_build_model(kind, cls):
    model = ex.build_model(kind, 0.5)
    assert isinstance(model, Pipeline)
    assert isinstance(model.steps[0][1], StandardScaler)
    assert isinstance(model.steps[-1][1], cls) and model.steps[-1][1].alpha == 0.5


def test_build_model_errors():
    with pytest.raises(ValueError):
        ex.build_model("ols", 1.0)
    with pytest.raises(ValueError):
        ex.build_model("ridge", 0.0)


def test_folds_are_chronological_with_gap(xy):
    X, y = xy
    Recorder.log = []
    scores = ex.time_series_cv_scores(Recorder(), X, y, n_splits=4, gap=5)
    assert len(scores) == 4
    fits = [idx for kind, idx in Recorder.log if kind == "fit"]
    preds = [idx for kind, idx in Recorder.log if kind == "predict"]
    assert len(fits) == len(preds) == 4
    for train, test in zip(fits, preds):
        assert train[0] == X.index[0]
        # Piège : la cible à 5 jours chevauche ; il faut un trou d'au moins 5 lignes avant le test.
        assert X.index.get_loc(test[0]) - X.index.get_loc(train[-1]) == 6
    assert all(len(a) < len(b) for a, b in zip(fits, fits[1:]))


def test_cv_scores_match_manual(xy):
    X, y = xy
    scores = ex.time_series_cv_scores(ex.build_model("ridge", 10.0), X, y, n_splits=5, gap=5)
    manual = []
    model = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=10.0))])
    for tr, te in TimeSeriesSplit(5, gap=5).split(X):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        manual.append(r2_score(y.iloc[te], m.predict(X.iloc[te])))
    np.testing.assert_allclose(scores, manual, rtol=1e-10)


def test_shuffled_kfold_is_a_mirage(xy):
    # Avec des cibles qui se chevauchent et des signaux persistants, mélanger les dates fait fuiter
    # le futur : le R² « validé » est très optimiste.
    X, y = xy
    honest = ex.time_series_cv_scores(ex.build_model("ridge", 10.0), X, y, n_splits=5, gap=5).mean()
    leaky = cross_val_score(ex.build_model("ridge", 10.0), X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    assert honest < 0 < 0.1 < leaky


def test_select_alpha_lasso(xy):
    X, y = xy
    alphas = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    best, means = ex.select_alpha(X, y, "lasso", alphas, n_splits=5, gap=5)
    assert best == 1e-3
    assert sorted(means) == sorted(alphas)
    assert means[1e-3] == pytest.approx(0.0318, abs=1e-3)
    assert means[3e-5] < 0  # quasi-MCO : R² hors échantillon négatif


def test_select_alpha_ridge(xy):
    X, y = xy
    best, means = ex.select_alpha(X, y, "ridge", [0.1, 1.0, 10.0, 100.0, 1000.0], n_splits=5, gap=5)
    assert best == 100.0
    assert max(means.values()) < 0  # même le meilleur Ridge ne bat pas la moyenne historique


def test_select_alpha_ties_prefer_more_regularisation(xy):
    X, y = xy
    # Alphas énormes : tous les coefficients sont nuls, scores identiques -> le plus grand alpha.
    best, means = ex.select_alpha(X, y, "lasso", [1.0, 10.0, 5.0], n_splits=3)
    assert len(set(means.values())) == 1
    assert best == 10.0
    with pytest.raises(ValueError):
        ex.select_alpha(X, y, "lasso", [])


def test_lasso_selection(xy):
    X, y = xy
    assert ex.lasso_selected_features(X, y, 2e-3) == ["f02", "f07", "f09", "f11"]
    chosen = ex.lasso_selected_features(X, y, 1e-3)
    assert TRUE <= set(chosen)
    assert ex.lasso_selected_features(X, y, 1.0) == []


def test_scaling_matters_for_lasso(xy):
    # Sans standardisation, la pénalité dépend des unités : f07 (exprimé en dixièmes) disparaît.
    X, y = xy
    scaled = ex.lasso_selected_features(X, y, 1e-3)
    raw_coef = Lasso(alpha=1e-3, max_iter=50_000).fit(X, y).coef_
    raw = [c for c, b in zip(X.columns, raw_coef) if b != 0]
    assert "f07" in scaled and "f07" not in raw
