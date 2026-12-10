"""Tests — exercice 08 : algèbre linéaire (covariance, Cholesky, OLS)."""
import ast
import inspect

import numpy as np
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

RNG = np.random.default_rng(42)
R = RNG.normal(0, 0.01, size=(300, 4))


# --- covariance_matrix -------------------------------------------------------

def test_cov_matches_numpy_ddof1():
    np.testing.assert_allclose(ex.covariance_matrix(R), np.cov(R, rowvar=False), rtol=1e-10)


def test_cov_ddof0():
    np.testing.assert_allclose(ex.covariance_matrix(R, ddof=0), np.cov(R, rowvar=False, ddof=0), rtol=1e-10)


def test_cov_is_symmetric_psd():
    c = ex.covariance_matrix(R)
    np.testing.assert_allclose(c, c.T, atol=1e-18)
    assert np.all(np.linalg.eigvalsh(c) > -1e-15)


def test_cov_shift_invariant():
    np.testing.assert_allclose(ex.covariance_matrix(R + 1000.0), ex.covariance_matrix(R), rtol=1e-6)


def test_cov_does_not_use_np_cov():
    ex.covariance_matrix(R)
    tree = ast.parse(inspect.getsource(ex.covariance_matrix))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"cov", "corrcoef"}, "np.cov interdit"


@pytest.mark.parametrize("bad", [np.ones(5), np.ones((1, 3))])
def test_cov_invalid(bad):
    with pytest.raises(ValueError):
        ex.covariance_matrix(bad)


# --- correlated_normals ------------------------------------------------------

CORR = np.array([[1.0, 0.8, -0.3], [0.8, 1.0, 0.1], [-0.3, 0.1, 1.0]])


def test_correlated_normals_statistics():
    x = ex.correlated_normals(CORR, 200_000, seed=7)
    assert x.shape == (200_000, 3)
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=0.01)
    np.testing.assert_allclose(x.std(axis=0), 1.0, atol=0.01)
    np.testing.assert_allclose(np.corrcoef(x, rowvar=False), CORR, atol=0.01)


def test_correlated_normals_reproducible():
    a = ex.correlated_normals(CORR, 1000, seed=1)
    b = ex.correlated_normals(CORR, 1000, seed=1)
    c = ex.correlated_normals(CORR, 1000, seed=2)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_identity_gives_independent():
    x = ex.correlated_normals(np.eye(2), 100_000, seed=3)
    assert abs(np.corrcoef(x, rowvar=False)[0, 1]) < 0.02


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]),  # piège : pas définie positive
        np.array([[1.0, 0.5], [0.4, 1.0]]),                               # non symétrique
        np.array([[2.0, 0.5], [0.5, 1.0]]),                               # diagonale != 1
        np.ones((2, 3)),
    ],
)
def test_correlated_normals_invalid_matrix(bad):
    with pytest.raises(ValueError):
        ex.correlated_normals(bad, 10, seed=0)


def test_correlated_normals_invalid_n():
    with pytest.raises(ValueError):
        ex.correlated_normals(CORR, 0, seed=0)


# --- ols_beta ----------------------------------------------------------------

def simulate_capm(t=5000):
    rng = np.random.default_rng(123)
    market = rng.normal(0.0003, 0.01, t)
    stock = 0.0002 + 1.3 * market + rng.normal(0, 0.005, t)
    return stock, market


def test_ols_recovers_beta():
    y, m = simulate_capm()
    beta = ex.ols_beta(y, m)
    assert beta.shape == (2,)
    assert beta[0] == pytest.approx(0.0002, abs=2e-4)
    assert beta[1] == pytest.approx(1.3, abs=0.02)


def test_ols_matches_normal_equations():
    y, m = simulate_capm(500)
    X = np.column_stack([np.ones_like(m), m])
    expected = np.linalg.solve(X.T @ X, X.T @ y)
    np.testing.assert_allclose(ex.ols_beta(y, m), expected, rtol=1e-8)


def test_ols_without_intercept_multifactor():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(1000, 3))
    true = np.array([0.5, -1.0, 2.0])
    y = X @ true
    np.testing.assert_allclose(ex.ols_beta(y, X, add_intercept=False), true, rtol=1e-10)


def test_ols_drops_nan_rows():
    y, m = simulate_capm(500)
    y2, m2 = y.copy(), m.copy()
    y2[10] = np.nan
    m2[20] = np.nan
    keep = np.ones(500, bool)
    keep[[10, 20]] = False
    np.testing.assert_allclose(ex.ols_beta(y2, m2), ex.ols_beta(y[keep], m[keep]), rtol=1e-12)


def test_ols_collinear_does_not_crash():
    # Piège : X'X singulier -> l'inversion explicite échoue, lstsq non.
    rng = np.random.default_rng(4)
    x = rng.normal(size=200)
    X = np.column_stack([x, 2 * x])
    y = 3 * x + 1
    beta = ex.ols_beta(y, X)
    assert np.all(np.isfinite(beta))
    fitted = beta[0] + X @ beta[1:]
    np.testing.assert_allclose(fitted, y, atol=1e-8)


def test_ols_too_few_points():
    with pytest.raises(ValueError):
        ex.ols_beta(np.array([1.0]), np.array([2.0]))


def test_ols_shape_mismatch():
    with pytest.raises(ValueError):
        ex.ols_beta(np.ones(5), np.ones(4))
