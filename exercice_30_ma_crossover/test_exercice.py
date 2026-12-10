"""Tests — exercice 30 : croisement de moyennes mobiles sans look-ahead."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def cac():
    return pd.read_csv(DATA / "cac40.csv", index_col="date", parse_dates=True)["close"]


def s(values):
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="B"), dtype=float)


def test_signal_by_hand():
    p = s([10, 11, 12, 11, 10, 9, 10, 12])
    sig = ex.crossover_signal(p, 2, 3)
    # SMA2 : -, 10.5, 11.5, 11.5, 10.5, 9.5, 9.5, 11 ; SMA3 : -, -, 11, 11.33, 11, 10, 9.67, 10.33
    assert sig.tolist() == [0, 0, 1, 1, 0, 0, 0, 1]
    assert sig.index.equals(p.index)


def test_equal_averages_give_no_position():
    sig = ex.crossover_signal(s([5.0] * 10), 2, 4)
    assert sig.tolist() == [0] * 10


def test_strategy_returns_by_hand():
    p = s([100, 110, 99, 99, 108.9])
    sig = s([1, 0, 1, 1, 0]).astype(int)
    out = ex.strategy_returns(p, sig)
    # Position de la veille × rendement du jour : 0, +10 %, 0, 0, +10 %.
    np.testing.assert_allclose(out.to_numpy(), [0.0, 0.10, 0.0, 0.0, 0.10], atol=1e-12)


def test_no_look_ahead_perturbation(cac):
    # Choquer le prix du jour t ne doit pas changer la position détenue le jour t.
    base = ex.backtest(cac, 5, 20)
    t = 3000
    shocked = cac.copy()
    shocked.iloc[t] *= 1.08
    after = ex.backtest(shocked, 5, 20)
    assert (after["position"].iloc[: t + 1] == base["position"].iloc[: t + 1]).all()
    shocked_ret = shocked.iloc[t] / shocked.iloc[t - 1] - 1
    assert after["strategy_return"].iloc[t] == pytest.approx(base["position"].iloc[t] * shocked_ret, abs=1e-15)


def test_look_ahead_would_be_spectacular(cac):
    # Avec la position du jour même (look-ahead), le 5/20 aurait un Sharpe de 0.65 ; en réalité -0.01.
    bt = ex.backtest(cac, 5, 20)
    r = bt["strategy_return"]
    assert r.mean() / r.std(ddof=1) * np.sqrt(252) == pytest.approx(-0.0113, abs=1e-3)


def test_backtest_on_cac(cac):
    bt = ex.backtest(cac, 50, 200)
    assert list(bt.columns) == ["price", "signal", "position", "strategy_return", "equity", "buy_hold"]
    assert bt.index.equals(cac.index)
    assert (bt["signal"].iloc[:199] == 0).all()
    assert bt["position"].iloc[0] == 0 and bt["strategy_return"].iloc[0] == 0
    assert bt["equity"].iloc[-1] == pytest.approx(1.5025, abs=1e-4)
    assert bt["buy_hold"].iloc[-1] == pytest.approx(7380.740234 / 5917.370117, rel=1e-9)
    assert ex.count_trades(bt["signal"]) == 32


def test_count_trades():
    assert ex.count_trades(s([0, 0, 1, 1, 0, 1]).astype(int)) == 3
    assert ex.count_trades(s([1, 1, 1]).astype(int)) == 1  # l'entrée initiale compte
    assert ex.count_trades(s([0, 0]).astype(int)) == 0


def test_in_out_of_sample(cac):
    pairs = [(s_, l) for s_ in (5, 10, 20, 50) for l in (20, 50, 100, 200) if s_ < l]
    table = ex.in_out_of_sample(cac, pairs, "2013-01-01")
    assert list(table.columns) == ["sharpe_in", "sharpe_out"]
    assert table.index.names == ["short", "long"] and len(table) == len(pairs)
    assert table.loc[(20, 200), "sharpe_in"] == pytest.approx(0.3155, abs=1e-3)
    assert table.loc[(20, 200), "sharpe_out"] == pytest.approx(0.1769, abs=1e-3)
    # Le meilleur couple in-sample n'est pas le meilleur out-of-sample.
    assert table["sharpe_in"].idxmax() != table["sharpe_out"].idxmax()


def test_signals_use_full_history_for_out_of_sample(cac):
    # Le signal du 2 janvier 2013 dépend des 200 clôtures précédentes : il ne repart pas de zéro au split.
    table = ex.in_out_of_sample(cac, [(50, 200)], "2013-01-01")
    after = cac[cac.index >= "2013-01-01"]
    restarted = ex.strategy_returns(after, ex.crossover_signal(after, 50, 200))
    restarted_sharpe = restarted.mean() / restarted.std(ddof=1) * np.sqrt(252)
    assert table.loc[(50, 200), "sharpe_out"] != pytest.approx(restarted_sharpe, abs=1e-3)


@pytest.mark.parametrize(("short", "long"), [(20, 20), (50, 20), (0, 10)])
def test_invalid_windows(short, long):
    with pytest.raises(ValueError):
        ex.crossover_signal(s(range(1, 50)), short, long)


def test_invalid_prices_and_index():
    with pytest.raises(ValueError):
        ex.crossover_signal(s([1.0, np.nan, 2.0, 3.0]), 1, 2)
    with pytest.raises(ValueError):
        ex.crossover_signal(s([1.0, -2.0, 2.0, 3.0]), 1, 2)
    p = s([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        ex.strategy_returns(p, pd.Series([1, 1, 1]))
