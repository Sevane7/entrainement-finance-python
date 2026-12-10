"""Exercice 04 : piles et files. Voir enonce.md."""
from __future__ import annotations


def is_balanced(expr: str) -> bool:
    """True si les (), [] et {} de `expr` sont correctement appariés et imbriqués."""
    raise NotImplementedError


def stock_span(prices: list[float]) -> list[int]:
    """Pour chaque jour i, nombre de jours consécutifs jusqu'à i inclus dont le prix est <= prices[i]."""
    raise NotImplementedError


def sliding_max(prices: list[float], window: int) -> list[float]:
    """Plus haut sur chaque fenêtre complète de `window` points (longueur n - window + 1, ou []).

    ValueError si `window` n'est pas un int strictement positif.
    """
    raise NotImplementedError
