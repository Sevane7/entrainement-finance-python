"""Tests — exercice 01 : Fibonacci."""
import time

import pytest

from _loader import load_exercise

ex = load_exercise(__file__)

FIRST = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610]
F100 = 354224848179261915075
ALL = ["fib_recursive", "fib_memo", "fib_iterative", "fib_matrix"]
FAST = ["fib_memo", "fib_iterative", "fib_matrix"]


@pytest.mark.parametrize("name", ALL)
def test_first_values(name):
    f = getattr(ex, name)
    assert [f(n) for n in range(len(FIRST))] == FIRST


@pytest.mark.parametrize("name", ALL)
def test_base_cases(name):
    f = getattr(ex, name)
    assert f(0) == 0
    assert f(1) == 1


@pytest.mark.parametrize("name", ALL)
def test_negative_raises(name):
    with pytest.raises(ValueError):
        getattr(ex, name)(-1)


@pytest.mark.parametrize("name", ALL)
def test_non_integer_raises(name):
    with pytest.raises(TypeError):
        getattr(ex, name)(2.0)


def test_recursive_n25():
    assert ex.fib_recursive(25) == 75025


@pytest.mark.parametrize("name", FAST)
def test_exact_big_integer(name):
    # Piège : un calcul en float (formule de Binet, numpy int64) perd la précision.
    res = getattr(ex, name)(100)
    assert isinstance(res, int)
    assert res == F100


@pytest.mark.parametrize("name", FAST)
def test_n_2000_no_recursion_error(name):
    # Piège : une mémoïsation purement récursive explose la pile (limite ~1000).
    assert getattr(ex, name)(2000) == ex_ref_2000()


def ex_ref_2000() -> int:
    a, b = 0, 1
    for _ in range(2000):
        a, b = b, a + b
    return a


def test_matrix_is_fast():
    start = time.perf_counter()
    big = ex.fib_matrix(200_000)
    elapsed = time.perf_counter() - start
    assert big % 10 == 5  # F(200000) se termine par 5 (période de Pisano 60)
    assert elapsed < 2.0


def test_identity_cassini():
    # F(n-1) F(n+1) - F(n)^2 = (-1)^n
    f = ex.fib_matrix
    for n in (1, 10, 77, 500):
        assert f(n - 1) * f(n + 1) - f(n) ** 2 == (-1) ** n
