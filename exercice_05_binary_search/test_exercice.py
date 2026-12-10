"""Tests — exercice 05 : tri et recherche dichotomique."""
import ast
import bisect
import inspect
import random
import time
from datetime import date, timedelta

import pytest

from _loader import load_exercise

ex = load_exercise(__file__)


# --- sort_by_date ------------------------------------------------------------

def test_sort_by_date():
    d, p = ex.sort_by_date(["2024-03-01", "2024-01-15", "2024-02-10"], [3.0, 1.0, 2.0])
    assert d == ["2024-01-15", "2024-02-10", "2024-03-01"]
    assert p == [1.0, 2.0, 3.0]


def test_sort_by_date_errors():
    with pytest.raises(ValueError):
        ex.sort_by_date(["2024-01-01"], [1.0, 2.0])
    with pytest.raises(ValueError):
        ex.sort_by_date(["2024-01-01", "2024-01-01"], [1.0, 2.0])


def test_sort_by_date_empty():
    assert ex.sort_by_date([], []) == ([], [])


# --- lower_bound -------------------------------------------------------------

@pytest.mark.parametrize("x", [-5, 0, 1, 2, 2.5, 3, 7, 8, 100])
def test_lower_bound_matches_bisect_left(x):
    values = [0, 1, 2, 2, 2, 3, 5, 8]
    assert ex.lower_bound(values, x) == bisect.bisect_left(values, x)


def test_lower_bound_edge_cases():
    assert ex.lower_bound([], 3) == 0
    assert ex.lower_bound([5.0], 5.0) == 0
    assert ex.lower_bound([5.0], 6.0) == 1


def test_lower_bound_random():
    rng = random.Random(11)
    values = sorted(rng.randint(0, 50) for _ in range(300))
    for x in range(-2, 53):
        assert ex.lower_bound(values, x) == bisect.bisect_left(values, x)


def test_no_bisect_module():
    assert ex.lower_bound([1, 2, 3], 2) == 1
    tree = ast.parse(inspect.getsource(ex))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "bisect" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "bisect"


# --- first_dates_above -------------------------------------------------------

DATES = ["2024-01-05", "2024-01-02", "2024-01-04", "2024-01-03", "2024-01-08"]
PRICES = [104.0, 100.0, 99.0, 103.0, 110.0]
# Ordre chronologique : 02:100, 03:103, 04:99, 05:104, 08:110


def test_first_dates_above_example():
    res = ex.first_dates_above(DATES, PRICES, [101, 103, 104, 105, 50, 111])
    assert res == ["2024-01-03", "2024-01-03", "2024-01-05", "2024-01-08", "2024-01-02", None]


def test_threshold_equal_counts():
    # « atteint ou dépasse » : un prix égal au seuil compte.
    assert ex.first_dates_above(DATES, PRICES, [110.0]) == ["2024-01-08"]


def test_non_monotonic_prices_trap():
    # Piège : une dichotomie directe sur les prix non triés renverrait une mauvaise date.
    dates = [f"2024-02-{d:02d}" for d in range(1, 8)]
    prices = [10.0, 50.0, 1.0, 2.0, 3.0, 4.0, 60.0]
    assert ex.first_dates_above(dates, prices, [40.0, 55.0]) == ["2024-02-02", "2024-02-07"]


def test_edge_cases():
    assert ex.first_dates_above([], [], [1.0]) == [None]
    assert ex.first_dates_above(["2024-01-01"], [5.0], [4.0, 5.0, 6.0]) == ["2024-01-01", "2024-01-01", None]
    assert ex.first_dates_above(DATES, PRICES, []) == []


def test_random_against_bruteforce():
    rng = random.Random(5)
    start = date(2020, 1, 1)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(400)]
    prices = [100 + rng.gauss(0, 10) for _ in dates]
    shuffled = list(zip(dates, prices))
    rng.shuffle(shuffled)
    sd, sp = [d for d, _ in shuffled], [p for _, p in shuffled]
    thresholds = [rng.uniform(70, 140) for _ in range(200)]
    expected = [next((d for d, p in zip(dates, prices) if p >= t), None) for t in thresholds]
    assert ex.first_dates_above(sd, sp, thresholds) == expected


def test_many_queries_fast():
    n = 200_000
    rng = random.Random(1)
    start = date(1500, 1, 1)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n)]
    prices = [float(i) / n + rng.random() for i in range(n)]
    thresholds = [rng.uniform(0, 2.5) for _ in range(n)]
    t0 = time.perf_counter()
    res = ex.first_dates_above(dates, prices, thresholds)
    assert time.perf_counter() - t0 < 3.0
    assert len(res) == n
