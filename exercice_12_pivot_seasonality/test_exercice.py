"""Tests — exercice 12 : pivot, MultiIndex, shift."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def spx():
    return pd.read_csv(DATA / "sp500_close.csv", index_col="date", parse_dates=True)["close"]


@pytest.fixture(scope="module")
def table(spx):
    return ex.monthly_returns_table(spx)


def toy_close():
    # Fins de mois : déc. 2022 = 100, jan. 2023 = 110, fév. 2023 = 99 ; mars manquant ; avr. 2023 = 108.9
    dates = pd.to_datetime(["2022-12-15", "2022-12-30", "2023-01-31", "2023-02-10", "2023-02-28", "2023-04-28"])
    return pd.Series([90.0, 100.0, 110.0, 120.0, 99.0, 108.9], index=dates)


def test_table_toy():
    t = ex.monthly_returns_table(toy_close())
    assert list(t.columns) == list(range(1, 13)) + ["Annual"]
    assert list(t.index) == [2022, 2023]
    assert t.loc[2023, 1] == pytest.approx(0.10)
    assert t.loc[2023, 2] == pytest.approx(-0.10)
    assert np.isnan(t.loc[2023, 3])
    assert np.isnan(t.loc[2023, 4])     # piège : pas de clôture de mars -> rendement d'avril indéfini
    assert np.isnan(t.loc[2022, 12])    # premier mois : pas de mois précédent
    # Annuel composé : 1.1 * 0.9 - 1, et non 0.10 - 0.10.
    assert t.loc[2023, "Annual"] == pytest.approx(1.1 * 0.9 - 1)
    assert np.isnan(t.loc[2022, "Annual"])


def test_table_unsorted_input():
    c = toy_close()
    pd.testing.assert_frame_equal(ex.monthly_returns_table(c.iloc[::-1]), ex.monthly_returns_table(c))


def test_table_sp500(table, spx):
    assert table.index.min() == 1990 and table.index.max() == 2024
    assert np.isnan(table.loc[1990, 1])
    # Rendement 2008 et octobre 2008 (crise financière).
    assert table.loc[2008, 10] == pytest.approx(spx.loc["2008-10"].iloc[-1] / spx.loc["2008-09"].iloc[-1] - 1, rel=1e-10)
    year_end = spx.resample("YE").last()
    np.testing.assert_allclose(table.loc[1991:2024, "Annual"].to_numpy(),
                               year_end.pct_change().iloc[1:].to_numpy(), rtol=1e-9)


def test_to_long(table):
    long = ex.to_long(table)
    assert isinstance(long.index, pd.MultiIndex)
    assert list(long.index.names) == ["year", "month"]
    assert long.notna().all()
    assert len(long) == 35 * 12 - 1
    assert long.loc[(2008, 10)] == table.loc[2008, 10]


def test_seasonality(table):
    s = ex.seasonality(table)
    assert list(s.index) == list(range(1, 13))
    assert list(s.columns) == ["mean", "median", "hit_ratio", "count"]
    assert s.loc[1, "count"] == 34 and s.loc[2, "count"] == 35
    assert ((s["hit_ratio"] >= 0) & (s["hit_ratio"] <= 1)).all()
    oct_ = table[10].dropna()
    assert s.loc[10, "hit_ratio"] == pytest.approx((oct_ > 0).mean())
    assert s.loc[10, "median"] == pytest.approx(oct_.median())


def test_forward_returns_alignment():
    close = pd.Series([100.0, 110.0, 121.0, 133.1], index=pd.bdate_range("2024-01-01", periods=4))
    fwd = ex.forward_returns(close, 1)
    np.testing.assert_allclose(fwd.iloc[:3].to_numpy(), 0.10)
    assert np.isnan(fwd.iloc[3])
    fwd2 = ex.forward_returns(close, 2)
    assert fwd2.iloc[0] == pytest.approx(0.21)
    assert fwd2.iloc[-2:].isna().all()


def test_forward_returns_invalid():
    with pytest.raises(ValueError):
        ex.forward_returns(pd.Series([1.0, 2.0]), 0)


def test_forward_returns_no_lookahead_sp500(spx):
    # Le rendement futur à t ne doit dépendre que de P(t) et P(t+h).
    fwd = ex.forward_returns(spx, 5)
    i = 1000
    assert fwd.iloc[i] == pytest.approx(spx.iloc[i + 5] / spx.iloc[i] - 1)
    assert fwd.iloc[-5:].isna().all() and fwd.iloc[:-5].notna().all()


def test_weekday_effect_toy():
    # Lundi 1er janv. 2024 -> vendredi 12 : le rendement du lundi 8 est réalisé le lundi.
    dates = pd.bdate_range("2024-01-01", "2024-01-12")
    close = pd.Series(100.0, index=dates)
    close.loc["2024-01-08":] = 110.0
    res = ex.weekday_effect(close)
    assert list(res.index) == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    assert res["Monday"] == pytest.approx(0.10)
    assert res["Friday"] == pytest.approx(0.0)


def test_weekday_effect_sp500(spx):
    res = ex.weekday_effect(spx)
    assert res.notna().all() and (res.abs() < 0.005).all()
    mondays = spx.pct_change()[spx.index.dayofweek == 0].mean()
    assert res["Monday"] == pytest.approx(mondays, rel=1e-10)
