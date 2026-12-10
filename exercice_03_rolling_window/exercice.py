"""Exercice 03 : moyenne et médiane mobiles en Python natif. Voir enonce.md."""
from __future__ import annotations


def rolling_mean(prices: list[float], window: int) -> list[float | None]:
    """Moyenne mobile sur `window` points, alignée à droite.

    Même longueur que `prices`. None si la fenêtre est incomplète ou contient un NaN.
    ValueError si `window` n'est pas un int strictement positif.
    """
    raise NotImplementedError


def rolling_median(prices: list[float], window: int) -> list[float | None]:
    """Médiane mobile sur `window` points, mêmes conventions que `rolling_mean`."""
    raise NotImplementedError
