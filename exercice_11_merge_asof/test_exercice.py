"""Tests — exercice 11 : jointures temporelles trades / cotations."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).parent / "data"
T0 = pd.Timestamp("2024-03-15 10:00:00")


def s(seconds):
    return T0 + pd.Timedelta(seconds=seconds)


def toy():
    quotes = pd.DataFrame({
        "timestamp": [s(0), s(1), s(2), s(2.5), s(0.5), s(10)],
        "ticker":    ["A",  "A",  "A",  "A",    "B",    "A"],
        "bid":       [9.9,  9.8,  10.0, 0.0,    50.0,   9.7],
        "ask":       [10.1, 10.2, 10.0, 10.2,   50.2,   9.9],
    })
    trades = pd.DataFrame({
        "timestamp": [s(1.5), s(1),  s(3),  s(0.7), s(-1), s(20)],
        "ticker":    ["A",    "A",   "A",   "B",    "A",   "A"],
        "price":     [10.2,   9.9,   9.8,   50.1,   10.0,  9.9],
        "qty":       [100,    200,   300,   400,    500,   600],
    }, index=[10, 11, 12, 13, 14, 15])
    return trades, quotes


def test_toy_prevailing_quote_rules():
    trades, quotes = toy()
    res = ex.attach_quotes(trades, quotes, tolerance="2s")
    # Ordre et index d'origine conservés, colonnes d'origine intactes.
    assert list(res.index) == [10, 11, 12, 13, 14, 15]
    pd.testing.assert_series_equal(res["qty"], trades["qty"])
    qt = res["quote_time"]
    assert qt[10] == s(1)            # dernière cotation avant 1.5 s
    assert qt[11] == s(0)            # piège : cotation à 1 s exactement exclue (strictement antérieure)
    assert qt[12] == s(1)            # piège : 2 s croisée (bid == ask) et 2.5 s bid nul ignorées
    assert qt[13] == s(0.5)          # par ticker
    assert pd.isna(qt[14])           # avant toute cotation
    assert pd.isna(qt[15])           # cotation de 10 s périmée (> 2 s)
    assert res.loc[10, "mid"] == pytest.approx(10.0)
    assert np.isnan(res.loc[15, "bid"])


def test_toy_tolerance_parameter():
    trades, quotes = toy()
    res = ex.attach_quotes(trades, quotes, tolerance="15s")
    assert res.loc[15, "quote_time"] == s(10)


def test_does_not_mutate_inputs():
    trades, quotes = toy()
    t0, q0 = trades.copy(), quotes.copy()
    ex.attach_quotes(trades, quotes)
    pd.testing.assert_frame_equal(trades, t0)
    pd.testing.assert_frame_equal(quotes, q0)


def test_trade_sign_toy():
    enriched = pd.DataFrame({"price": [10.2, 9.8, 10.0, 0.1 + 0.2, 5.0],
                             "mid": [10.0, 10.0, 10.0, 0.3, np.nan]})
    # 0.1 + 0.2 != 0.3 en flottant : doit compter comme « au mid ».
    assert ex.trade_sign(enriched).tolist() == [1, -1, 0, 0, 0]


def test_effective_spread_toy():
    enriched = pd.DataFrame({"ticker": ["B", "A", "A", "A"],
                             "price": [50.1, 10.1, 9.9, 1.0],
                             "mid": [50.0, 10.0, 10.0, np.nan]})
    res = ex.effective_spread_bps(enriched)
    assert list(res.index) == ["A", "B"]
    assert res["A"] == pytest.approx(200.0)
    assert res["B"] == pytest.approx(2 * 0.1 / 50 * 1e4)


# --- fichiers fournis --------------------------------------------------------

@pytest.fixture(scope="module")
def files():
    trades = pd.read_csv(DATA / "trades.csv", parse_dates=["timestamp"])
    quotes = pd.read_csv(DATA / "quotes.csv", parse_dates=["timestamp"])
    return trades, quotes, ex.attach_quotes(trades, quotes)  # tolérance par défaut : 10 s


def test_file_no_lookahead_and_tolerance(files):
    trades, quotes, res = files
    has = res["quote_time"].notna()
    assert (res.loc[has, "quote_time"] < res.loc[has, "timestamp"]).all()
    assert ((res.loc[has, "timestamp"] - res.loc[has, "quote_time"]) <= pd.Timedelta("10s")).all()
    assert (res.loc[has, "ask"] > res.loc[has, "bid"]).all() and (res.loc[has, "bid"] > 0).all()
    # Trades de pré-ouverture (4 par titre) sans cotation.
    assert (~has[res["timestamp"] < pd.Timestamp("2024-03-15 09:00")]).all()
    assert (~has).sum() > 12  # + trades pendant le trou de cotation de MC.PA


def test_file_against_bruteforce(files):
    trades, quotes, res = files
    valid = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(trades), 150, replace=False):
        tr = trades.iloc[i]
        cand = valid[(valid["ticker"] == tr["ticker"]) & (valid["timestamp"] < tr["timestamp"])
                     & (valid["timestamp"] >= tr["timestamp"] - pd.Timedelta("10s"))]
        got = res.iloc[i]
        if cand.empty:
            assert pd.isna(got["quote_time"])
        else:
            last = cand.iloc[-1]
            assert got["quote_time"] == last["timestamp"]
            assert got["bid"] == last["bid"] and got["ask"] == last["ask"]


def test_file_signs_and_spreads(files):
    _, _, res = files
    signs = ex.trade_sign(res)
    assert set(signs.unique()) <= {-1, 0, 1}
    share = signs.value_counts(normalize=True)
    assert 0.35 < share[1] < 0.55 and 0.35 < share[-1] < 0.55
    spreads = ex.effective_spread_bps(res)
    assert list(spreads.index) == ["AIR.PA", "MC.PA", "TTE.PA"]
    assert (spreads > 0).all() and (spreads < 20).all()


def test_file_vectorized_speed(files):
    import time

    trades, quotes, _ = files
    start = time.perf_counter()
    ex.attach_quotes(trades, quotes)
    assert time.perf_counter() - start < 1.0
