"""Tests — exercice 35 : PCA sur la courbe des taux."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def yields():
    return pd.read_csv(DATA / "yields.csv", index_col="date", parse_dates=True)


@pytest.fixture(scope="module")
def changes(yields):
    return ex.yield_changes(yields)


@pytest.fixture(scope="module")
def pca(changes):
    return ex.fit_pca(changes)


def sign_changes(v):
    return int(np.sum(np.diff(np.sign(v)) != 0))


def test_yield_changes_by_hand():
    y = pd.DataFrame(
        {"2Y": [1.00, 1.02, np.nan, 1.10, 1.07], "10Y": [2.00, 2.05, 2.04, 2.00, 2.01]},
        index=pd.bdate_range("2024-01-01", periods=5),
    )
    c = ex.yield_changes(y)
    # Le NaN du 3e jour supprime les variations du 3e et du 4e jour (pas de « trou bouché » à 0 puis +8 bp).
    assert list(c.index) == [y.index[1], y.index[4]]
    np.testing.assert_allclose(c.to_numpy(), [[2.0, 5.0], [-3.0, 1.0]], atol=1e-10)


def test_yield_changes_on_data(yields, changes):
    assert list(changes.columns) == list(yields.columns)
    assert changes.shape == (1487, 10)
    assert not changes.isna().any().any()


def test_pca_is_on_covariance_not_correlation(changes, pca):
    assert isinstance(pca, PCA)
    eig = np.sort(np.linalg.eigvalsh(np.cov(changes.to_numpy(), rowvar=False, ddof=1)))[::-1]
    np.testing.assert_allclose(pca.explained_variance_, eig, rtol=1e-8)
    assert ex.fit_pca(changes, n_components=3).n_components_ == 3


def test_explained_variance(pca):
    ratio = pca.explained_variance_ratio_
    assert ratio[0] == pytest.approx(0.9255, abs=1e-4)
    assert ratio[:3].sum() == pytest.approx(0.9854, abs=1e-4)


def test_level_slope_curvature_shapes(changes, pca):
    comp = ex.aligned_components(pca, list(changes.columns))
    assert list(comp.columns) == list(changes.columns)
    assert list(comp.index[:3]) == ["PC1", "PC2", "PC3"]
    pc1, pc2, pc3 = (comp.loc[f"PC{i}"].to_numpy() for i in (1, 2, 3))
    assert (pc1 > 0).all()  # niveau : tous les taux bougent dans le même sens
    assert sign_changes(pc2) == 1 and pc2[-1] > 0 > pc2[0]  # pente
    assert sign_changes(pc3) == 2 and pc3[5] > 0  # courbure : bosse au milieu
    assert pc1[0] == pytest.approx(0.345, abs=1e-3)
    np.testing.assert_allclose(np.linalg.norm(comp.to_numpy(), axis=1), 1.0, rtol=1e-10)


def test_signs_do_not_depend_on_solver(changes, pca):
    # Piège : le signe d'un vecteur propre est arbitraire ; la convention doit le fixer.
    flipped = copy.deepcopy(pca)
    flipped.components_[:3] *= -1
    a = ex.aligned_components(pca, list(changes.columns))
    b = ex.aligned_components(flipped, list(changes.columns))
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(ValueError):
        ex.aligned_components(pca, ["2Y", "10Y"])


def test_n_components_for(pca):
    assert ex.n_components_for(pca, 0.90) == 1
    assert ex.n_components_for(pca, 0.95) == 2
    assert ex.n_components_for(pca, 0.99) == 5
    assert ex.n_components_for(pca, 1.0) <= 10
    exact = float(pca.explained_variance_ratio_[:2].sum())
    assert ex.n_components_for(pca, exact) == 2  # seuil atteint pile : pas besoin d'une 3e
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            ex.n_components_for(pca, bad)


def test_factor_scores(changes, pca):
    comp = ex.aligned_components(pca, list(changes.columns)).iloc[:3]
    scores = ex.factor_scores(changes, pca, comp)
    assert list(scores.columns) == ["PC1", "PC2", "PC3"] and scores.index.equals(changes.index)
    np.testing.assert_allclose(scores.var(ddof=1).to_numpy(), pca.explained_variance_[:3], rtol=1e-8)
    corr = np.corrcoef(scores.to_numpy(), rowvar=False)
    np.testing.assert_allclose(corr, np.eye(3), atol=1e-8)
    # Avec la convention de signe, un score PC1 positif = hausse générale des taux.
    assert np.corrcoef(scores["PC1"], changes.mean(axis=1))[0, 1] > 0.99
    steepening = changes["30Y"] - changes["3M"]
    assert np.corrcoef(scores["PC2"], steepening)[0, 1] > 0.9


def test_reconstruction(changes, pca):
    full = ex.reconstruct(changes, pca, 10)
    np.testing.assert_allclose(full.to_numpy(), changes.to_numpy(), atol=1e-9)
    rmse = [float(np.sqrt(((ex.reconstruct(changes, pca, k) - changes) ** 2).to_numpy().mean())) for k in (1, 2, 3)]
    assert rmse[0] > rmse[1] > rmse[2]
    assert rmse[2] == pytest.approx(0.817, abs=1e-3)  # proche du bruit propre à chaque maturité (0.7 bp)
    assert list(ex.reconstruct(changes, pca, 3).columns) == list(changes.columns)
    with pytest.raises(ValueError):
        ex.reconstruct(changes, pca, 0)
