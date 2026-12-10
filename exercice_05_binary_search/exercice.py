"""Exercice 05 : tri et recherche dichotomique sur séries de prix. Voir enonce.md."""
from __future__ import annotations


def sort_by_date(dates: list[str], prices: list[float]) -> tuple[list[str], list[float]]:
    """Retourne (dates, prix) triés par date ISO croissante.

    ValueError si les longueurs diffèrent ou si une date apparaît deux fois.
    """
    raise NotImplementedError


def lower_bound(sorted_values: list[float], x: float) -> int:
    """Premier indice i tel que sorted_values[i] >= x, ou len(sorted_values) si aucun. Sans `bisect`."""
    raise NotImplementedError


def first_dates_above(dates: list[str], prices: list[float], thresholds: list[float]) -> list[str | None]:
    """Pour chaque seuil, première date (chronologique) où le prix atteint ou dépasse le seuil, sinon None."""
    raise NotImplementedError
