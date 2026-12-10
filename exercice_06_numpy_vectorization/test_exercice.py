"""Tests — exercice 06 : vectorisation NumPy."""
import ast
import inspect
import warnings

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

RNG = np.random.default_rng(42)
PRICES_2D = 100 * np.exp(np.cumsum(RNG.normal(0, 0.01, size=(250, 4)), axis=0))


def test_simple_returns_1d():
    res = ex.simple_returns(np.array([100.0, 110.0, 99.0]))
    np.testing.assert_allclose(res, [0.10, -0.10], rtol=1e-12)


def test_log_returns_1d():
    res = ex.log_returns(np.array([100.0, 110.0, 99.0]))
    np.testing.assert_allclose(res, [np.log(1.1), np.log(0.9)], rtol=1e-12)


def test_returns_2d_along_time_axis():
    # Piège : les rendements se calculent dans le temps (axe 0), pas entre actifs.
    s = ex.simple_returns(PRICES_2D)
    l = ex.log_returns(PRICES_2D)
    assert s.shape == l.shape == (249, 4)
    np.testing.assert_allclose(s[:, 2], PRICES_2D[1:, 2] / PRICES_2D[:-1, 2] - 1, rtol=1e-12)
    np.testing.assert_allclose(l, np.log1p(s), rtol=1e-10, atol=1e-14)


def test_log_returns_are_additive():
    l = ex.log_returns(PRICES_2D)
    np.testing.assert_allclose(l.sum(axis=0), np.log(PRICES_2D[-1] / PRICES_2D[0]), rtol=1e-10)


def test_single_price_gives_empty():
    assert ex.simple_returns(np.array([100.0])).shape == (0,)
    assert ex.log_returns(np.array([[1.0, 2.0]])).shape == (0, 2)


@pytest.mark.parametrize("func", ["simple_returns", "log_returns"])
@pytest.mark.parametrize("bad", [[100.0, 0.0, 101.0], [100.0, -3.0]])
def test_non_positive_prices_raise(func, bad):
    with pytest.raises(ValueError):
        getattr(ex, func)(np.array(bad))


@pytest.mark.parametrize("func", ["simple_returns", "log_returns"])
def test_nan_propagates_locally(func):
    res = getattr(ex, func)(np.array([100.0, np.nan, 102.0, 103.0]))
    assert np.isnan(res[0]) and np.isnan(res[1])
    assert np.isfinite(res[2])


def test_accepts_list_input():
    np.testing.assert_allclose(ex.simple_returns([1.0, 2.0]), [1.0])


# --- correlation_matrix ------------------------------------------------------

def test_corr_matches_numpy():
    r = ex.log_returns(PRICES_2D)
    np.testing.assert_allclose(ex.correlation_matrix(r), np.corrcoef(r, rowvar=False), rtol=1e-10, atol=1e-12)


def test_corr_properties():
    c = ex.correlation_matrix(RNG.normal(size=(100, 6)))
    assert c.shape == (6, 6)
    np.testing.assert_allclose(c, c.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(c), 1.0, rtol=1e-12)
    assert np.all(np.abs(c) <= 1.0)


def test_corr_perfect_and_anti():
    x = RNG.normal(size=50)
    c = ex.correlation_matrix(np.column_stack([x, 3 * x + 2, -x]))
    np.testing.assert_allclose(c, [[1, 1, -1], [1, 1, -1], [-1, -1, 1]], atol=1e-12)


def test_corr_constant_column_is_nan_without_warning():
    r = np.column_stack([RNG.normal(size=30), np.full(30, 0.001), RNG.normal(size=30)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = ex.correlation_matrix(r)
    assert np.all(np.isnan(c[1])) and np.all(np.isnan(c[:, 1]))
    assert np.isfinite(c[0, 2])


@pytest.mark.parametrize("bad", [np.ones((1, 3)), np.ones(5)])
def test_corr_invalid_shape(bad):
    with pytest.raises(ValueError):
        ex.correlation_matrix(bad)


def test_corr_is_vectorized():
    ex.correlation_matrix(np.eye(3))
    src = inspect.getsource(ex.correlation_matrix)
    tree = ast.parse(src)
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)
    assert not any(isinstance(n, loops) for n in ast.walk(tree)), "boucle interdite"
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"corrcoef", "cov"}, "np.corrcoef / np.cov interdits"
