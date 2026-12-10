"""Tests — exercice 16 : tests d'hypothèse sur les rendements."""
import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).parent / "data"
RNG = np.random.default_rng(2024)


@pytest.fixture(scope="module")
def closes():
    return pd.read_csv(DATA / "closes.csv", index_col="date", parse_dates=True)


@pytest.fixture(scope="module")
def rets(closes):
    return ex.log_returns_by_column(closes)


# --- log_returns_by_column ---------------------------------------------------

def test_log_returns_skip_other_market_holidays():
    closes = pd.DataFrame(
        {"a": [100.0, np.nan, 110.0, 121.0], "b": [1.0, 1.1, np.nan, 1.21]},
        index=pd.bdate_range("2024-01-01", periods=4),
    )
    res = ex.log_returns_by_column(closes)
    # Piège : le jour férié de « a » ne doit ni créer de NaN ni être rempli à 0.
    np.testing.assert_allclose(res["a"], np.log([1.1, 1.1]))
    np.testing.assert_allclose(res["b"], np.log([1.1, 1.1]))


def test_log_returns_on_file(closes, rets):
    assert set(rets) == {"sp500", "eurusd"}
    for col, r in rets.items():
        assert len(r) == closes[col].notna().sum() - 1
        assert np.isfinite(r).all()


# --- t-test ------------------------------------------------------------------

@pytest.mark.parametrize("mu0", [0.0, 0.001])
def test_t_test_matches_scipy(mu0):
    x = RNG.normal(0.0005, 0.01, 300)
    t, p = ex.t_test_mean(x, mu0)
    ref = stats.ttest_1samp(x, mu0)
    assert t == pytest.approx(ref.statistic, rel=1e-10)
    assert p == pytest.approx(ref.pvalue, rel=1e-8)


def test_t_test_ignores_nan():
    x = RNG.normal(0, 1, 50)
    assert ex.t_test_mean(np.append(x, np.nan)) == pytest.approx(ex.t_test_mean(x))


@pytest.mark.parametrize("bad", [[], [0.01], [0.01, 0.01, 0.01]])
def test_t_test_degenerate(bad):
    with pytest.raises(ValueError):
        ex.t_test_mean(np.array(bad, dtype=float))


def test_t_test_sp500_drift(rets):
    # 15 ans de marché haussier : drift journalier significatif à 5 % seulement.
    t, p = ex.t_test_mean(rets["sp500"])
    ref = stats.ttest_1samp(rets["sp500"], 0.0)
    assert t == pytest.approx(ref.statistic, rel=1e-10)
    assert p == pytest.approx(ref.pvalue, rel=1e-8)
    assert 0.001 < p < 0.05


# --- Welch -------------------------------------------------------------------

def test_welch_matches_scipy_unequal_sizes_and_variances():
    a = RNG.normal(0.001, 0.02, 80)
    b = RNG.normal(0.0, 0.005, 500)
    t, df, p = ex.welch_t_test(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert t == pytest.approx(ref.statistic, rel=1e-10)
    assert p == pytest.approx(ref.pvalue, rel=1e-8)
    # Piège : ddl de Welch-Satterthwaite, pas n_a + n_b - 2.
    assert df < 80 + 500 - 2
    assert 79 < df < 100


def test_welch_symmetry():
    a, b = RNG.normal(0, 1, 40), RNG.normal(0.5, 2, 60)
    t1, df1, p1 = ex.welch_t_test(a, b)
    t2, df2, p2 = ex.welch_t_test(b, a)
    assert t1 == pytest.approx(-t2) and df1 == pytest.approx(df2) and p1 == pytest.approx(p2)


def test_welch_on_file(rets):
    t, df, p = ex.welch_t_test(rets["sp500"], rets["eurusd"])
    ref = stats.ttest_ind(rets["sp500"], rets["eurusd"], equal_var=False)
    assert p == pytest.approx(ref.pvalue, rel=1e-8)


# --- Kolmogorov-Smirnov ------------------------------------------------------

def test_ks_matches_scipy_statistic_and_exact_pvalue():
    x = RNG.normal(3.0, 2.0, 400)
    d, p = ex.ks_test_normal(x)
    z = (x - x.mean()) / x.std(ddof=1)
    ref = stats.kstest(z, "norm", method="exact")
    assert d == pytest.approx(ref.statistic, rel=1e-12)
    assert p == pytest.approx(ref.pvalue, rel=1e-6)
    assert p > 0.01  # échantillon réellement gaussien


def test_ks_both_sides_of_the_step():
    # Échantillon où l'écart maximal est juste avant un saut de la fonction de répartition empirique.
    x = np.array([-0.2, -0.1, 0.0, 0.1, 3.0])
    d, _ = ex.ks_test_normal(x)
    z = (x - x.mean()) / x.std(ddof=1)
    assert d == pytest.approx(stats.kstest(z, "norm").statistic, rel=1e-12)


def test_ks_rejects_fat_tails():
    x = RNG.standard_t(df=3, size=3000)
    _, p = ex.ks_test_normal(x)
    assert p < 1e-3


def test_ks_sp500_not_normal(rets):
    d, p = ex.ks_test_normal(rets["sp500"])
    assert p < 1e-10
    assert 0.05 < d < 0.15


def test_no_ready_made_tests():
    ex.t_test_mean(np.array([1.0, 2.0, 4.0]))
    tree = ast.parse(inspect.getsource(ex))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"ttest_1samp", "ttest_ind", "kstest", "ks_1samp", "ttest_rel"}
