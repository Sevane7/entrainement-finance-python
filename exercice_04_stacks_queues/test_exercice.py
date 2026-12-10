"""Tests — exercice 04 : piles et files."""
import random
import time

import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


# --- is_balanced -------------------------------------------------------------

@pytest.mark.parametrize(
    "expr,expected",
    [
        ("", True),
        ("()", True),
        ("([]{})", True),
        ("max(a[i], f({x: 1}))", True),
        ("(]", False),
        ("([)]", False),          # piège : compter ne suffit pas
        (")(", False),            # piège : fermant en premier
        ("((", False),
        ("())", False),
        ("{[()()]}" * 1000, True),
    ],
)
def test_is_balanced(expr, expected):
    assert ex.is_balanced(expr) is expected


def test_is_balanced_long_nesting():
    assert ex.is_balanced("(" * 100_000 + ")" * 100_000) is True


# --- stock_span --------------------------------------------------------------

def brute_span(prices):
    out = []
    for i, p in enumerate(prices):
        k = 1
        while i - k >= 0 and prices[i - k] <= p:
            k += 1
        out.append(k)
    return out


def test_span_classic():
    assert ex.stock_span([100, 80, 60, 70, 60, 75, 85]) == [1, 1, 1, 2, 1, 4, 6]


def test_span_equal_prices_are_included():
    assert ex.stock_span([10, 10, 10]) == [1, 2, 3]


def test_span_edge_cases():
    assert ex.stock_span([]) == []
    assert ex.stock_span([42.0]) == [1]
    assert ex.stock_span([5, 4, 3, 2]) == [1, 1, 1, 1]
    assert ex.stock_span([1, 2, 3, 4]) == [1, 2, 3, 4]


def test_span_random_against_bruteforce():
    rng = random.Random(7)
    prices = [rng.randint(90, 110) for _ in range(800)]
    assert ex.stock_span(prices) == brute_span(prices)


def test_span_linear_time():
    # Série croissante puis décroissante : quadratique si on remonte naïvement.
    prices = list(range(100_000)) + list(range(100_000, 0, -1))
    start = time.perf_counter()
    res = ex.stock_span(prices)
    assert time.perf_counter() - start < 1.5
    assert res[99_999] == 100_000
    assert res[100_000] == 100_001


# --- sliding_max -------------------------------------------------------------

def test_sliding_max_example():
    assert ex.sliding_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]


def test_sliding_max_edge_cases():
    assert ex.sliding_max([], 3) == []
    assert ex.sliding_max([1.0, 2.0], 3) == []
    assert ex.sliding_max([4.0], 1) == [4.0]
    assert ex.sliding_max([2, 2, 2, 2], 2) == [2, 2, 2]


@pytest.mark.parametrize("window", [0, -1, 1.5])
def test_sliding_max_invalid_window(window):
    with pytest.raises(ValueError):
        ex.sliding_max([1, 2, 3], window)


def test_sliding_max_random_against_bruteforce():
    rng = random.Random(3)
    prices = [rng.gauss(100, 3) for _ in range(1000)]
    for w in (1, 5, 50):
        expected = [max(prices[i - w + 1 : i + 1]) for i in range(w - 1, len(prices))]
        assert ex.sliding_max(prices, w) == expected


def test_sliding_max_linear_time():
    prices = [float(i % 1000) for i in range(300_000)]
    start = time.perf_counter()
    ex.sliding_max(prices, 10_000)
    assert time.perf_counter() - start < 1.5
