"""Tests — exercice 28 : métriques de performance."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def returns():
    prices = pd.read_csv(DATA / "prices.csv", index_col="date", parse_dates=True)
    return prices.pct_change().iloc[1:]


def s(values, start="2024-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="B"), dtype=float)


def test_cagr_is_geometric_not_arithmetic():
    # +100 % puis -50 % : on revient au point de départ. Moyenne arithmétique 25 %, CAGR 0.
    r = s([1.0, -0.5])
    assert ex.annualized_return(r, periods_per_year=2) == pytest.approx(0.0, abs=1e-15)
    assert ex.annualized_return(s([0.01] * 12), periods_per_year=12) == pytest.approx(1.01**12 - 1, rel=1e-12)
    assert ex.annualized_return(s([0.1]), periods_per_year=4) == pytest.approx(1.1**4 - 1, rel=1e-12)


def test_total_loss_and_nan():
    assert ex.annualized_return(s([0.1, -1.0, 0.2]), periods_per_year=252) == -1.0
    r = s([0.01, np.nan, 0.02])
    assert ex.annualized_return(r, periods_per_year=2) == pytest.approx(1.01 * 1.02 - 1, rel=1e-12)


def test_volatility():
    r = s([0.01, -0.02, 0.03, 0.0])
    assert ex.annualized_volatility(r, 252) == pytest.approx(np.std([0.01, -0.02, 0.03, 0.0], ddof=1) * math.sqrt(252))


def test_sharpe_with_annual_rf_converted_per_period():
    rng = np.random.default_rng(0)
    r = s(rng.normal(0.0004, 0.01, 1000))
    rf = 0.03
    rf_d = 1.03 ** (1 / 252) - 1
    expected = (r - rf_d).mean() / (r - rf_d).std(ddof=1) * math.sqrt(252)
    assert ex.sharpe_ratio(r, rf=rf) == pytest.approx(expected, rel=1e-10)
    assert ex.sharpe_ratio(r, rf=rf) < ex.sharpe_ratio(r)
    assert np.isnan(ex.sharpe_ratio(s([0.01, 0.01, 0.01])))


def test_sortino_downside_uses_all_periods():
    r = s([0.02, -0.01, 0.03, -0.02])
    downside = math.sqrt((0.01**2 + 0.02**2) / 4)  # divisé par 4, pas par 2
    assert ex.sortino_ratio(r, periods_per_year=252) == pytest.approx(np.mean(r) / downside * math.sqrt(252), rel=1e-12)
    assert ex.sortino_ratio(s([0.01, 0.02])) == math.inf


def test_max_drawdown_small():
    r = s([0.10, -0.20, 0.05, 0.20, -0.05])
    mdd, peak, trough, recovery = ex.max_drawdown(r)
    assert mdd == pytest.approx(-0.20, rel=1e-12)
    assert peak == r.index[0] and trough == r.index[1]
    # 1.1 * 0.8 * 1.05 * 1.2 = 1.1088 >= 1.1 : retour au pic à la 4e date.
    assert recovery == r.index[3]


def test_drawdown_from_initial_capital():
    # Piège : si le premier rendement est négatif, le pic est le capital initial (avant la première date).
    r = s([-0.10, 0.05, -0.10])
    mdd, peak, trough, recovery = ex.max_drawdown(r)
    assert mdd == pytest.approx(0.9 * 1.05 * 0.9 - 1, rel=1e-12)
    assert peak is None and trough == r.index[2] and recovery is None


def test_no_drawdown():
    assert ex.max_drawdown(s([0.01, 0.0, 0.02])) == (0.0, None, None, None)
    assert ex.calmar_ratio(s([0.01, 0.02])) == math.inf


def test_sp500_great_financial_crisis(returns):
    mdd, peak, trough, recovery = ex.max_drawdown(returns["sp500"])
    assert mdd == pytest.approx(-0.5678, abs=5e-4)
    assert peak == pd.Timestamp("2007-10-09")
    assert trough == pd.Timestamp("2009-03-09")
    assert recovery == pd.Timestamp("2013-03-28")


def test_tlt_not_recovered(returns):
    mdd, peak, trough, recovery = ex.max_drawdown(returns["tlt"])
    assert mdd == pytest.approx(-0.4835, abs=5e-4)
    assert (peak, trough, recovery) == (pd.Timestamp("2020-08-04"), pd.Timestamp("2023-10-19"), None)


def test_summary_on_data(returns):
    table = ex.performance_summary(returns, rf=0.02)
    assert list(table.columns) == ["cagr", "vol", "sharpe", "sortino", "max_drawdown", "calmar"]
    assert list(table.index) == ["sp500", "tlt"]
    sp = table.loc["sp500"]
    assert sp["cagr"] == pytest.approx(0.0828, abs=5e-4)
    assert sp["vol"] == pytest.approx(0.1917, abs=5e-4)
    assert sp["sharpe"] == pytest.approx(0.4076, abs=1e-3)
    assert sp["sortino"] == pytest.approx(0.5671, abs=1e-3)
    assert sp["calmar"] == pytest.approx(0.1458, abs=1e-3)
    # La moyenne arithmétique annualisée (~9.8 %) surestime le rendement composé.
    assert returns["sp500"].mean() * 252 - sp["cagr"] > 0.01


@pytest.mark.parametrize("func", ["annualized_return", "annualized_volatility", "sharpe_ratio", "sortino_ratio", "max_drawdown"])
def test_empty_or_invalid(func):
    with pytest.raises(ValueError):
        getattr(ex, func)(s([]))
    with pytest.raises(ValueError):
        getattr(ex, func)(s([0.1, -1.5]))
