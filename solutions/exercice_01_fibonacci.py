"""Solution de référence — exercice 01 : Fibonacci."""
from __future__ import annotations

from functools import lru_cache


def _check(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n doit être un entier")
    if n < 0:
        raise ValueError("n doit être positif ou nul")


def fib_recursive(n: int) -> int:
    """Récursion naïve, O(phi^n)."""
    _check(n)
    if n < 2:
        return n
    return fib_recursive(n - 1) + fib_recursive(n - 2)


def fib_memo(n: int) -> int:
    """Récursion mémoïsée, O(n) temps et mémoire (bottom-up pour éviter la limite de récursion)."""
    _check(n)

    @lru_cache(maxsize=None)
    def f(k: int) -> int:
        return k if k < 2 else f(k - 1) + f(k - 2)

    # Remplissage progressif : la profondeur de pile reste bornée même pour n grand.
    for k in range(0, n + 1, 100):
        f(k)
    return f(n)


def fib_iterative(n: int) -> int:
    """Itératif, O(n) temps, O(1) mémoire."""
    _check(n)
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _mat_mult(x: tuple[int, int, int, int], y: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a, b, c, d = x
    e, f, g, h = y
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


def fib_matrix(n: int) -> int:
    """Exponentiation rapide de [[1,1],[1,0]], O(log n) multiplications."""
    _check(n)
    result = (1, 0, 0, 1)
    base = (1, 1, 1, 0)
    k = n
    while k:
        if k & 1:
            result = _mat_mult(result, base)
        base = _mat_mult(base, base)
        k >>= 1
    return result[1]
