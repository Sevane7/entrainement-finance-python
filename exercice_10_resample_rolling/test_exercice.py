"""Tests — exercice 10 : resample, rolling, groupby."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def cac():
    return pd.read_csv(DATA / "cac40_daily.csv", index_col="date", parse_dates=True)


@pytest.fixture(scope="module")
def long():
    return pd.read_csv(DATA / "closes_long.csv")


def toy_daily(dates):
    idx = pd.to_datetime(dates)
    n = len(idx)
    return pd.DataFrame(
        {"open": np.arange(n) + 10.0, "high": np.arange(n) + 20.0, "low": np.arange(n) + 1.0,
         "close": np.arange(n) + 15.0, "volume": np.full(n, 100)},
        index=idx,
    )


# --- weekly_ohlc -------------------------------------------------------------

def test_weekly_toy_with_holiday_friday_and_empty_week():
    # Semaine 1 : lun 3 -> jeu 6 avril 2023 (vendredi saint férié) ; semaine 2 vide ; semaine 3 : lun 17.
    daily = toy_daily(["2023-04-03", "2023-04-04", "2023-04-05", "2023-04-06", "2023-04-17"])
    w = ex.weekly_ohlc(daily)
    assert list(w.index) == list(pd.to_datetime(["2023-04-07", "2023-04-21"]))
    first = w.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"], first["volume"]) == (10, 23, 1, 18, 400)
    assert w.iloc[1]["open"] == 14 and w.iloc[1]["volume"] == 100


def test_weekly_unsorted_input():
    daily = toy_daily(["2023-04-03", "2023-04-04", "2023-04-05"]).iloc[::-1]
    w = ex.weekly_ohlc(daily)
    assert w.iloc[0]["open"] == 10 and w.iloc[0]["close"] == 17


def test_weekly_on_cac40(cac):
    w = ex.weekly_ohlc(cac)
    assert list(w.columns) == ["open", "high", "low", "close", "volume"]
    assert (w.index.dayofweek == 4).all()
    assert (w["high"] >= w[["open", "close"]].max(axis=1)).all()
    assert (w["low"] <= w[["open", "close"]].min(axis=1)).all()
    assert w["volume"].sum() == cac["volume"].sum()
    # Comparaison avec un regroupement indépendant par semaine ISO.
    iso = cac.index.isocalendar()
    key = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    g = cac.groupby(key.values, sort=False)
    np.testing.assert_allclose(np.sort(w["high"].to_numpy()), np.sort(g["high"].max().to_numpy()))
    assert len(w) == g.ngroups


# --- rolling_volatility ------------------------------------------------------

def test_rolling_vol_toy():
    close = pd.Series([100.0, 101.0, 99.0, 102.0, 103.0], index=pd.bdate_range("2024-01-01", periods=5))
    vol = ex.rolling_volatility(close, window=3, periods_per_year=252)
    lr = np.log(close).diff()
    assert vol.iloc[:3].isna().all()  # 1re valeur : il faut 3 rendements, donc 4 prix
    assert vol.iloc[3] == pytest.approx(lr.iloc[1:4].std(ddof=1) * np.sqrt(252), rel=1e-12)
    assert vol.iloc[4] == pytest.approx(lr.iloc[2:5].std(ddof=1) * np.sqrt(252), rel=1e-12)


def test_rolling_vol_cac40_order_of_magnitude(cac):
    vol = ex.rolling_volatility(cac["close"], window=20)
    assert vol.index.equals(cac.index)
    assert vol.iloc[:20].isna().all() and vol.iloc[20:].notna().all()
    assert 0.08 < vol.median() < 0.30
    # Mars 2020 : pic de volatilité du Covid.
    assert vol.loc["2020-03"].max() > 0.6


@pytest.mark.parametrize("window", [0, 1])
def test_rolling_vol_invalid_window(window):
    with pytest.raises(ValueError):
        ex.rolling_volatility(pd.Series([1.0, 2.0, 3.0]), window=window)


# --- monthly_returns_by_ticker -----------------------------------------------

def test_monthly_toy_two_tickers():
    long = pd.DataFrame({
        "date": ["2024-01-30", "2024-01-31", "2024-02-15", "2024-02-29", "2024-01-31", "2024-02-28"],
        "ticker": ["A", "A", "A", "A", "B", "B"],
        "close": [99.0, 100.0, 130.0, 110.0, 50.0, 40.0],
    })
    m = ex.monthly_returns_by_ticker(long)
    assert list(m.columns) == ["A", "B"]
    assert list(m.index) == list(pd.to_datetime(["2024-01-31", "2024-02-29"]))
    assert m.iloc[0].isna().all()  # premier mois : pas de clôture précédente
    assert m.loc["2024-02-29", "A"] == pytest.approx(0.10)
    assert m.loc["2024-02-29", "B"] == pytest.approx(-0.20)


def test_monthly_unsorted_long(long):
    shuffled = long.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(ex.monthly_returns_by_ticker(shuffled), ex.monthly_returns_by_ticker(long))


def test_monthly_on_file(long):
    m = ex.monthly_returns_by_ticker(long)
    assert sorted(m.columns) == ["AIR.PA", "MC.PA", "SAN.PA", "TTE.PA"]
    assert len(m) == 84  # 2018-2024
    wide = long.assign(date=pd.to_datetime(long["date"])).pivot(index="date", columns="ticker", values="close")
    lv = wide["MC.PA"]
    expected = lv.loc["2023-06"].iloc[-1] / lv.loc["2023-05"].iloc[-1] - 1
    assert m.loc["2023-06-30", "MC.PA"] == pytest.approx(expected, rel=1e-12)
    assert m["AIR.PA"].loc["2020-03-31"] < -0.4  # krach Covid sur l'aérien
