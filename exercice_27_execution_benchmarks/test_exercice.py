"""Tests — exercice 27 : VWAP, TWAP, spread, déséquilibre du carnet."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"
TZ = "Europe/Paris"


def ts(hms: str) -> pd.Timestamp:
    return pd.Timestamp(f"2024-03-15 {hms}", tz=TZ)


@pytest.fixture(scope="module")
def quotes():
    return ex.load_csv(DATA / "quotes.csv")


@pytest.fixture(scope="module")
def trades():
    return ex.load_csv(DATA / "trades.csv")


def small_trades():
    return pd.DataFrame(
        {
            "ts": [ts("09:00:00"), ts("09:10:00"), ts("09:20:00"), ts("09:25:00"), ts("10:05:00"), ts("17:35:00")],
            "price": [100.0, 101.0, 102.0, 150.0, 104.0, 103.0],
            "size": [1000, 100, 300, 10_000, 200, 5000],
            "condition": ["A", np.nan, np.nan, "X", np.nan, "A"],
        }
    )


def small_quotes():
    return pd.DataFrame(
        {
            "ts": [ts("10:00:00"), ts("10:00:10"), ts("10:00:10"), ts("10:00:40"), ts("10:01:00")],
            "bid": [99.0, 50.0, 100.0, 101.0, 90.0],
            "ask": [101.0, 60.0, 102.0, 101.2, 91.0],
            "bid_size": [100, 1, 300, 0, 0],
            "ask_size": [300, 1, 100, 50, 0],
        }
    )


def test_data_files_load(quotes, trades):
    assert ex.vwap(trades) > 0
    assert len(quotes) > 10_000 and len(trades) > 3_000
    assert str(quotes["ts"].dt.tz) != "None"
    assert set(trades["condition"].dropna()) == {"A", "X"}


def test_vwap_small_excludes_busted_and_auctions():
    t = small_trades()
    expected = (101 * 100 + 102 * 300 + 104 * 200) / 600
    assert ex.vwap(t) == pytest.approx(expected, rel=1e-12)
    with_auctions = (100 * 1000 + 101 * 100 + 102 * 300 + 104 * 200 + 103 * 5000) / 6600
    assert ex.vwap(t, include_auctions=True) == pytest.approx(with_auctions, rel=1e-12)


def test_vwap_half_open_interval():
    t = small_trades()
    # [09:10, 09:20) contient la transaction de 09:10 mais pas celle de 09:20.
    assert ex.vwap(t, ts("09:10:00"), ts("09:20:00")) == pytest.approx(101.0)
    assert ex.vwap(t, start=ts("09:20:00")) == pytest.approx((102 * 300 + 104 * 200) / 500)
    assert np.isnan(ex.vwap(t, ts("11:00:00"), ts("12:00:00")))


def test_vwap_on_data(trades):
    ok = trades[trades["condition"].isna()]
    expected = (ok["price"] * ok["size"]).sum() / ok["size"].sum()
    v = ex.vwap(trades)
    assert v == pytest.approx(expected, rel=1e-12)
    assert v == pytest.approx(799.781, abs=1e-3)
    # Les transactions annulées (prix aberrants, 5 000 titres) déplaceraient le VWAP de plus de 40 bps.
    naive = (trades["price"] * trades["size"]).sum() / trades["size"].sum()
    assert abs(naive / v - 1) > 40e-4


def test_interval_vwap_small():
    out = ex.interval_vwap(small_trades(), freq="30min")
    assert list(out.index) == [ts("09:00:00"), ts("09:30:00"), ts("10:00:00")]
    assert out.iloc[0] == pytest.approx((101 * 100 + 102 * 300) / 400)
    assert np.isnan(out.iloc[1])  # intervalle sans transaction : NaN, pas 0
    assert out.iloc[2] == pytest.approx(104.0)


def test_interval_vwap_matches_vwap_on_data(trades):
    out = ex.interval_vwap(trades, freq="1h")
    assert len(out) == 9
    for start, value in out.items():
        assert value == pytest.approx(ex.vwap(trades, start, start + pd.Timedelta("1h")), rel=1e-12)


def test_twap_small_by_hand():
    q = small_quotes()
    # [10:00:05, 10:01:00) : mid 100 pendant 5 s, puis 101 (la 2e cotation de 10:00:10 remplace la 1re)
    # pendant 30 s, puis 101.1 pendant 20 s.
    expected = (100 * 5 + 101 * 30 + 101.1 * 20) / 55
    assert ex.twap(q, ts("10:00:05"), ts("10:01:00")) == pytest.approx(expected, rel=1e-12)
    # start pile sur une cotation : c'est elle (la dernière à cet horodatage) qui est en vigueur.
    assert ex.twap(q, ts("10:00:10"), ts("10:00:40")) == pytest.approx(101.0, rel=1e-12)
    # end après la dernière cotation : la dernière reste en vigueur jusqu'à end.
    assert ex.twap(q, ts("10:00:50"), ts("10:01:10")) == pytest.approx((101.1 * 10 + 90.5 * 10) / 20, rel=1e-12)


def test_twap_errors():
    q = small_quotes()
    with pytest.raises(ValueError):
        ex.twap(q, ts("09:59:00"), ts("10:01:00"))  # aucune cotation en vigueur au départ
    with pytest.raises(ValueError):
        ex.twap(q, ts("10:00:30"), ts("10:00:30"))


def test_twap_on_data_against_fine_grid(quotes):
    start, end = ts("09:00:00"), ts("17:30:00")
    grid = pd.date_range(start, end, freq="100ms", inclusive="left")
    pos = np.searchsorted(quotes["ts"].to_numpy(), grid.to_numpy(), side="right") - 1
    brute = ((quotes["bid"] + quotes["ask"]) / 2).to_numpy()[pos].mean()
    value = ex.twap(quotes, start, end)
    assert value == pytest.approx(brute, abs=1e-3)
    # Piège : la moyenne simple des mids surpondère les périodes actives (ouverture, clôture).
    simple = ((quotes["bid"] + quotes["ask"]) / 2).mean()
    assert abs(simple - value) > 0.5


def test_spread_bps(quotes):
    q = small_quotes()
    expected = 2 / 101 * 1e4
    assert ex.time_weighted_spread_bps(q, ts("10:00:10"), ts("10:00:40")) == pytest.approx(expected, rel=1e-12)
    s = ex.time_weighted_spread_bps(quotes, ts("09:00:00"), ts("17:30:00"))
    assert s == pytest.approx(2.063, abs=1e-3)


def test_book_imbalance():
    out = ex.book_imbalance(small_quotes())
    assert isinstance(out, pd.Series) and len(out) == 5
    np.testing.assert_allclose(out.to_numpy()[:4], [-0.5, 0.0, 0.5, -1.0])
    assert np.isnan(out.iloc[4])


def test_book_imbalance_on_data(quotes):
    out = ex.book_imbalance(quotes)
    assert out.index.equals(quotes.index)
    assert out.isna().sum() == 20
    assert out.dropna().between(-1, 1).all()


@pytest.mark.parametrize(
    ("price", "bench", "side", "expected"),
    [(101.0, 100.0, "buy", 100.0), (101.0, 100.0, "sell", -100.0), (99.5, 100.0, "sell", 50.0), (100.0, 100.0, "buy", 0.0)],
)
def test_slippage_sign_convention(price, bench, side, expected):
    # Positif = coût : acheter au-dessus du benchmark ou vendre en dessous.
    assert ex.slippage_bps(price, bench, side) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_slippage_errors():
    with pytest.raises(ValueError):
        ex.slippage_bps(100.0, 100.0, "long")
    with pytest.raises(ValueError):
        ex.slippage_bps(100.0, 0.0, "buy")
