"""Tests — exercice 34 : classification de direction, Pipeline, et pourquoi l'accuracy trompe."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def prices():
    return pd.read_csv(DATA / "sp500.csv", index_col="date", parse_dates=True)["close"]


@pytest.fixture(scope="module")
def dataset(prices):
    return ex.make_direction_dataset(prices)


@pytest.fixture(scope="module")
def proba(dataset):
    X, y, _ = dataset
    return ex.walk_forward_proba(ex.build_classifier(1.0), X, y, n_splits=5)


def s(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


def test_dataset_by_hand():
    p = s([100, 101, 99, 102, 102, 103, 101])
    X, y, fwd = ex.make_direction_dataset(p, lags=2, vol_window=3)
    lr = np.log(p).diff()
    # Première ligne complète : t = 3 (vol sur 3 rendements). Dernière : t = 5 (t = 6 n'a pas de lendemain).
    assert list(X.index) == list(p.index[3:6])
    assert list(X.columns) == ["ret_1", "ret_2", "vol_3"]
    assert X["ret_1"].iloc[0] == pytest.approx(lr.iloc[3])
    assert X["ret_2"].iloc[0] == pytest.approx(lr.iloc[2])
    assert X["vol_3"].iloc[0] == pytest.approx(lr.iloc[1:4].std(ddof=1))
    # Lendemains : 102 -> 102 (0, pas une hausse), 102 -> 103, 103 -> 101.
    assert y.tolist() == [0, 1, 0]
    np.testing.assert_allclose(fwd.to_numpy(), [0.0, 1 / 102, 101 / 103 - 1])


def test_features_do_not_see_tomorrow(prices):
    X, y, _ = ex.make_direction_dataset(prices)
    t = 3000
    date = X.index[t]
    nxt = prices.index[prices.index.get_loc(date) + 1]
    shocked = prices.copy()
    shocked.loc[nxt] *= 0.9 if y.iloc[t] == 1 else 1.1
    X2, y2, _ = ex.make_direction_dataset(shocked)
    pd.testing.assert_series_equal(X2.loc[date], X.loc[date])
    assert y2.loc[date] != y.loc[date]


def test_dataset_on_data(dataset, prices):
    X, y, fwd = dataset
    assert X.shape == (6268, 6)
    assert X.index[0] == pd.Timestamp("2000-02-01") and X.index[-1] == pd.Timestamp("2024-12-30")
    assert X.index.equals(y.index) and X.index.equals(fwd.index)
    assert set(y.unique()) == {0, 1}
    assert y.mean() == pytest.approx(0.5359, abs=1e-4)


def test_dataset_errors():
    with pytest.raises(ValueError):
        ex.make_direction_dataset(s([1.0, 2.0, -1.0, 3.0]), lags=1, vol_window=2)
    with pytest.raises(ValueError):
        ex.make_direction_dataset(s(range(1, 30)), lags=0)


def test_build_classifier():
    model = ex.build_classifier(0.3)
    assert isinstance(model, Pipeline)
    assert isinstance(model.steps[0][1], StandardScaler)
    assert isinstance(model.steps[-1][1], LogisticRegression) and model.steps[-1][1].C == 0.3
    with pytest.raises(ValueError):
        ex.build_classifier(0)


def test_walk_forward_matches_manual(dataset, proba):
    X, y, _ = dataset
    folds = list(TimeSeriesSplit(5).split(X))
    assert len(proba) == sum(len(te) for _, te in folds) == 5220
    assert proba.index[0] == X.index[folds[0][1][0]]  # rien sur le premier pli d'entraînement
    tr, te = folds[2]
    manual = clone(Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, max_iter=1000))]))
    manual.fit(X.iloc[tr], y.iloc[tr])
    np.testing.assert_allclose(proba.loc[X.index[te]].to_numpy(), manual.predict_proba(X.iloc[te])[:, 1], rtol=1e-6)
    assert proba.between(0, 1).all()


def test_evaluate_by_hand():
    y = s([1, 1, 1, 0, 1, 0, 1, 1]).astype(int)
    p = s([0.9, 0.6, 0.7, 0.4, 0.3, 0.8, 0.55, 0.65])
    out = ex.evaluate(y, p)
    assert set(out) == {"accuracy", "baseline_accuracy", "balanced_accuracy", "roc_auc", "up_rate_predicted"}
    # Prédictions : 1 1 1 0 0 1 1 1 -> 6 bonnes sur 8.
    assert out["accuracy"] == pytest.approx(6 / 8)
    assert out["baseline_accuracy"] == pytest.approx(6 / 8)  # « toujours hausse » fait aussi bien
    assert out["balanced_accuracy"] == pytest.approx((5 / 6 + 1 / 2) / 2)
    assert out["up_rate_predicted"] == pytest.approx(6 / 8)
    # Paires (hausse, baisse) bien ordonnées : 5 contre la baisse à 0.4, 1 contre celle à 0.8 -> 6 / 12.
    assert out["roc_auc"] == pytest.approx(6 / 12)


def test_evaluate_threshold_is_strict():
    y = s([1, 0]).astype(int)
    out = ex.evaluate(y, s([0.5, 0.5]))
    assert out["up_rate_predicted"] == 0.0


def test_accuracy_is_misleading_on_sp500(dataset, proba):
    _, y, _ = dataset
    out = ex.evaluate(y, proba)
    assert out["accuracy"] == pytest.approx(0.5261, abs=1e-3)
    assert out["baseline_accuracy"] == pytest.approx(0.5454, abs=1e-3)
    assert out["accuracy"] < out["baseline_accuracy"]  # 52.6 % paraît bien, mais « toujours hausse » fait 54.5 %
    assert abs(out["balanced_accuracy"] - 0.5) < 0.02
    assert abs(out["roc_auc"] - 0.5) < 0.02


def test_leakage_gives_perfect_scores(dataset):
    # Un feature qui contient le rendement du lendemain donne un modèle « parfait » : signe de fuite.
    X, y, fwd = dataset
    leaky = X.assign(leak=fwd)
    out = ex.evaluate(y, ex.walk_forward_proba(ex.build_classifier(), leaky, y, 5))
    assert out["roc_auc"] > 0.99


def test_real_signal_is_detected():
    rng = np.random.default_rng(0)
    n = 3000
    idx = pd.bdate_range("2010-01-01", periods=n)
    signal = rng.normal(size=n)
    X = pd.DataFrame({"signal": signal, "noise": rng.normal(size=n)}, index=idx)
    y = pd.Series((0.8 * signal + rng.normal(size=n) > 0).astype(int), index=idx)
    out = ex.evaluate(y, ex.walk_forward_proba(ex.build_classifier(), X, y, 5))
    assert out["roc_auc"] > 0.7 and out["balanced_accuracy"] > 0.65


def test_strategy_returns_no_extra_shift(dataset, proba):
    p = s([0.6, 0.4, 0.7])
    fwd = s([0.01, 0.02, -0.03])
    np.testing.assert_allclose(ex.strategy_returns(p, fwd).to_numpy(), [0.01, 0.0, -0.03])
    _, _, f = dataset
    r = ex.strategy_returns(proba, f)
    assert r.index.equals(proba.index)
    sharpe = r.mean() / r.std(ddof=1) * math.sqrt(252)
    # Moins bonne accuracy que « toujours hausse », mais meilleur Sharpe (sort du marché quand la vol monte).
    assert sharpe == pytest.approx(0.868, abs=1e-2)
