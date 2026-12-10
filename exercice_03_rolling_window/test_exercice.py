"""Tests — exercice 03 : fenêtre glissante."""
import math
import random
import statistics
import time

import pytest

from _loader import load_exercise

ex = load_exercise(__file__)
NAN = float("nan")
FUNCS = ["rolling_mean", "rolling_median"]


def brute(prices, window, agg):
    out = []
    for i in range(len(prices)):
        if i < window - 1:
            out.append(None)
            continue
        w = prices[i - window + 1 : i + 1]
        out.append(None if any(math.isnan(x) for x in w) else agg(w))
    return out


def assert_same(res, expected):
    assert len(res) == len(expected)
    for r, e in zip(res, expected):
        if e is None:
            assert r is None
        else:
            assert r == pytest.approx(e, rel=1e-9, abs=1e-9)


def test_mean_example():
    assert_same(ex.rolling_mean([1, 2, 3, 4, 5], 3), [None, None, 2.0, 3.0, 4.0])


def test_median_example_odd_and_even():
    assert_same(ex.rolling_median([5, 1, 4, 2, 3], 3), [None, None, 4.0, 2.0, 3.0])
    assert_same(ex.rolling_median([5, 1, 4, 2], 2), [None, 3.0, 2.5, 3.0])


@pytest.mark.parametrize("name", FUNCS)
def test_empty(name):
    assert getattr(ex, name)([], 3) == []


@pytest.mark.parametrize("name", FUNCS)
def test_window_larger_than_series(name):
    assert getattr(ex, name)([1.0, 2.0], 5) == [None, None]


@pytest.mark.parametrize("name", FUNCS)
def test_window_one_is_identity(name):
    assert_same(getattr(ex, name)([3.0, 1.0, 2.0], 1), [3.0, 1.0, 2.0])


@pytest.mark.parametrize("name", FUNCS)
@pytest.mark.parametrize("window", [0, -2, 2.0, True])
def test_invalid_window(name, window):
    with pytest.raises(ValueError):
        getattr(ex, name)([1.0, 2.0, 3.0], window)


@pytest.mark.parametrize("name,agg", [("rolling_mean", statistics.fmean), ("rolling_median", statistics.median)])
def test_nan_only_poisons_its_windows(name, agg):
    # Piège : un NaN ajouté à une somme courante la contamine pour toujours.
    prices = [1.0, 2.0, NAN, 4.0, 5.0, 6.0, 7.0]
    res = getattr(ex, name)(prices, 2)
    assert_same(res, [None, 1.5, None, None, 4.5, 5.5, 6.5])


@pytest.mark.parametrize("name,agg", [("rolling_mean", statistics.fmean), ("rolling_median", statistics.median)])
def test_random_against_bruteforce(name, agg):
    rng = random.Random(42)
    prices = [100 + rng.gauss(0, 5) for _ in range(500)]
    for i in rng.sample(range(500), 10):
        prices[i] = NAN
    for window in (1, 2, 7, 20):
        assert_same(getattr(ex, name)(prices, window), brute(prices, window, agg))


def test_mean_large_magnitude_precision():
    # Prix élevés et longues séries : la dérive de la somme courante doit rester négligeable.
    rng = random.Random(0)
    prices = [1e6 + rng.random() for _ in range(50_000)]
    res = ex.rolling_mean(prices, 10)
    assert res[-1] == pytest.approx(sum(prices[-10:]) / 10, rel=1e-12)


def test_mean_is_linear_time():
    prices = [float(i % 97) for i in range(200_000)]
    start = time.perf_counter()
    ex.rolling_mean(prices, 5_000)
    assert time.perf_counter() - start < 1.5


def test_median_with_duplicates():
    assert_same(ex.rolling_median([2, 2, 2, 1, 1, 3], 3), [None, None, 2.0, 2.0, 1.0, 1.0])


def test_does_not_mutate_input():
    prices = [3.0, 1.0, 2.0, 5.0]
    ex.rolling_median(prices, 2)
    ex.rolling_mean(prices, 2)
    assert prices == [3.0, 1.0, 2.0, 5.0]
