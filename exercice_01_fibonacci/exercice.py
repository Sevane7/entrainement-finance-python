"""Exercice 01 : Fibonacci (quatre implémentations).

Convention : F(0) = 0, F(1) = 1. Voir enonce.md.
"""
from __future__ import annotations


def fib_recursive(n: int) -> int:
    """Retourne F(n) par récursion naïve.

    Lève TypeError si n n'est pas un int, ValueError si n < 0.
    """
    raise NotImplementedError


def fib_memo(n: int) -> int:
    """Retourne F(n) par récursion avec mémoïsation (doit fonctionner pour n = 2000)."""
    raise NotImplementedError


def fib_iterative(n: int) -> int:
    """Retourne F(n) en O(n) temps et O(1) mémoire."""
    raise NotImplementedError


def fib_matrix(n: int) -> int:
    """Retourne F(n) par exponentiation rapide de matrice 2x2, O(log n) multiplications."""
    raise NotImplementedError
