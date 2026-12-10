"""Tests — exercice 02 : dictionnaires et collections."""
import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


# --- char_frequencies -------------------------------------------------------

def test_freq_basic():
    assert ex.char_frequencies("CAC 40, cac!") == {"c": 4, "a": 2}


def test_freq_order_and_ties():
    res = ex.char_frequencies("bbaacd")
    assert list(res.items()) == [("a", 2), ("b", 2), ("c", 1), ("d", 1)]


def test_freq_empty():
    assert ex.char_frequencies("") == {}
    assert ex.char_frequencies("123 !?") == {}


def test_freq_accents_are_letters():
    assert ex.char_frequencies("Éé") == {"é": 2}


# --- group_anagrams ---------------------------------------------------------

def test_anagrams_basic():
    words = ["listen", "silent", "enlist", "google", "gogole", "cat"]
    assert ex.group_anagrams(words) == [["listen", "silent", "enlist"], ["google", "gogole"], ["cat"]]


def test_anagrams_case_insensitive_keeps_original():
    assert ex.group_anagrams(["Tea", "eat", "ATE"]) == [["Tea", "eat", "ATE"]]


def test_anagrams_empty_and_single():
    assert ex.group_anagrams([]) == []
    assert ex.group_anagrams(["x"]) == [["x"]]


def test_anagrams_repeated_letters():
    # "aab" et "abb" ont les mêmes lettres mais pas les mêmes comptes.
    assert ex.group_anagrams(["aab", "abb", "baa"]) == [["aab", "baa"], ["abb"]]


# --- group_trades_by_ticker -------------------------------------------------

TRADES = [
    {"ticker": "MC.PA", "side": "BUY", "qty": 100, "price": 700.0},
    {"ticker": " mc.pa", "side": "sell", "qty": 40, "price": 710.0},
    {"ticker": "AAPL", "side": "BUY", "qty": 10, "price": 190.0},
    {"ticker": "MC.PA ", "side": "Sell", "qty": 60, "price": 705.0},
    {"ticker": "aapl", "side": "BUY", "qty": 30, "price": 194.0},
]


def test_trades_grouping():
    res = ex.group_trades_by_ticker(TRADES)
    assert list(res) == ["AAPL", "MC.PA"]
    assert res["AAPL"]["net_qty"] == 40
    assert res["AAPL"]["gross_qty"] == 40
    assert res["AAPL"]["n_trades"] == 2
    assert res["AAPL"]["vwap"] == pytest.approx((10 * 190 + 30 * 194) / 40, rel=1e-12)


def test_trades_flat_position_vwap_defined():
    # Piège : position nette nulle -> le VWAP est sur le volume brut, pas de division par 0.
    res = ex.group_trades_by_ticker(TRADES)["MC.PA"]
    assert res["net_qty"] == 0
    assert res["gross_qty"] == 200
    assert res["vwap"] == pytest.approx((100 * 700 + 40 * 710 + 60 * 705) / 200, rel=1e-12)


def test_trades_empty():
    assert ex.group_trades_by_ticker([]) == {}


def test_trades_bad_side():
    with pytest.raises(ValueError):
        ex.group_trades_by_ticker([{"ticker": "X", "side": "HOLD", "qty": 1, "price": 1.0}])


@pytest.mark.parametrize("qty", [0, -5])
def test_trades_bad_qty(qty):
    with pytest.raises(ValueError):
        ex.group_trades_by_ticker([{"ticker": "X", "side": "BUY", "qty": qty, "price": 1.0}])


def test_trades_does_not_mutate_input():
    trades = [dict(t) for t in TRADES]
    ex.group_trades_by_ticker(trades)
    assert trades == TRADES
