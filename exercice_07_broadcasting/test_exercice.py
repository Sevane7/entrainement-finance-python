"""Tests — exercice 07 : broadcasting et indexation avancée."""
import ast
import inspect
import warnings

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

X = np.array([[1.0, 10.0, 5.0], [2.0, 20.0, 5.0], [3.0, 60.0, 5.0], [6.0, 30.0, 5.0]])


# --- zscore_columns ----------------------------------------------------------

def test_zscore_basic_ddof1():
    z = ex.zscore_columns(X)
    col0 = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std(ddof=1)
    np.testing.assert_allclose(z[:, 0], col0, rtol=1e-12)
    np.testing.assert_allclose(np.nanmean(z[:, :2], axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.nanstd(z[:, :2], axis=0, ddof=1), 1.0, rtol=1e-12)


def test_zscore_ddof0():
    z = ex.zscore_columns(X, ddof=0)
    np.testing.assert_allclose(z[:, 1], (X[:, 1] - X[:, 1].mean()) / X[:, 1].std(), rtol=1e-12)


def test_zscore_constant_column_is_nan_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = ex.zscore_columns(X)
    assert np.all(np.isnan(z[:, 2]))


def test_zscore_ignores_nan():
    a = X.copy()
    a[1, 0] = np.nan
    z = ex.zscore_columns(a)
    valid = a[[0, 2, 3], 0]
    assert np.isnan(z[1, 0])
    np.testing.assert_allclose(z[[0, 2, 3], 0], (valid - valid.mean()) / valid.std(ddof=1), rtol=1e-12)


def test_zscore_rejects_1d():
    with pytest.raises(ValueError):
        ex.zscore_columns(np.arange(5.0))


def test_zscore_does_not_mutate():
    a = X.copy()
    ex.zscore_columns(a)
    np.testing.assert_array_equal(a, X)


# --- min_max_normalize -------------------------------------------------------

def test_minmax():
    m = ex.min_max_normalize(X)
    np.testing.assert_allclose(m[:, 0], [0.0, 0.2, 0.4, 1.0], rtol=1e-12)
    np.testing.assert_allclose(m[:, 1], [0.0, 0.2, 1.0, 0.4], rtol=1e-12)
    assert np.all(np.isnan(m[:, 2]))


def test_minmax_with_nan_and_extremes():
    a = np.array([[np.nan, -1e308], [1.0, 1e308], [3.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dépassement autorisé sur la colonne extrême
        m = ex.min_max_normalize(a)
    assert np.isnan(m[0, 0])
    np.testing.assert_allclose(m[1:, 0], [0.0, 1.0])


def test_minmax_single_row():
    assert np.all(np.isnan(ex.min_max_normalize(np.array([[1.0, 2.0]]))))


# --- filter_extreme_returns --------------------------------------------------

def make_returns():
    rng = np.random.default_rng(42)
    r = rng.normal(0, 0.01, size=(500, 3))
    r[100, 0] = 0.25   # krach / erreur de saisie
    r[300, 2] = -0.30
    return r


def test_filter_extremes():
    r = make_returns()
    cleaned, mask = ex.filter_extreme_returns(r, k=5)
    assert mask.dtype == bool and mask.shape == r.shape
    assert mask[100, 0] and mask[300, 2]
    assert mask.sum() == 2
    assert np.isnan(cleaned[100, 0]) and np.isnan(cleaned[300, 2])
    np.testing.assert_array_equal(cleaned[~mask], r[~mask])


def test_filter_does_not_mutate_input():
    r = make_returns()
    original = r.copy()
    ex.filter_extreme_returns(r, k=5)
    np.testing.assert_array_equal(r, original)


def test_filter_threshold_is_strict():
    # z-scores exacts de [-1, 1] (ddof=1) : ±1/sqrt(2)... on teste la stricte inégalité.
    r = np.array([[-1.0], [1.0]])
    z = 1 / np.sqrt(2)
    _, mask = ex.filter_extreme_returns(r, k=z * 1.0000001)
    assert not mask.any()
    _, mask = ex.filter_extreme_returns(r, k=z * 0.9999999)
    assert mask.all()


@pytest.mark.parametrize("k", [0, -1])
def test_filter_invalid_k(k):
    with pytest.raises(ValueError):
        ex.filter_extreme_returns(make_returns(), k)


# --- top_n_per_row -----------------------------------------------------------

def test_top_n_basic():
    scores = np.array([[0.1, 0.5, 0.3, 0.9], [4.0, 3.0, 2.0, 1.0]])
    np.testing.assert_array_equal(ex.top_n_per_row(scores, 2), [[3, 1], [0, 1]])


def test_top_n_ties_and_nan():
    scores = np.array([[np.nan, 1.0, 1.0, 0.0], [np.nan, np.nan, -5.0, np.nan]])
    np.testing.assert_array_equal(ex.top_n_per_row(scores, 3), [[1, 2, 3], [2, 0, 1]])


def test_top_n_can_gather_values():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(50, 10))
    idx = ex.top_n_per_row(scores, 3)
    picked = np.take_along_axis(scores, idx, axis=1)
    np.testing.assert_allclose(picked, -np.sort(-scores, axis=1)[:, :3])


@pytest.mark.parametrize("n", [0, 5])
def test_top_n_invalid(n):
    with pytest.raises(ValueError):
        ex.top_n_per_row(np.ones((2, 4)), n)


def test_module_has_no_python_loops():
    ex.zscore_columns(X)
    tree = ast.parse(inspect.getsource(ex))
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)
    assert not any(isinstance(n, loops) for n in ast.walk(tree)), "boucle Python interdite"
