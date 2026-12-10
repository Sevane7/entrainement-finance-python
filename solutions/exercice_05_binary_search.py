"""Solution de référence — exercice 05 : tri et recherche dichotomique."""
from __future__ import annotations


def sort_by_date(dates: list[str], prices: list[float]) -> tuple[list[str], list[float]]:
    """Trie la série par date ISO croissante ; ValueError si longueurs différentes ou dates en double."""
    if len(dates) != len(prices):
        raise ValueError("dates et prices doivent avoir la même longueur")
    if len(set(dates)) != len(dates):
        raise ValueError("dates en double")
    pairs = sorted(zip(dates, prices))
    return [d for d, _ in pairs], [p for _, p in pairs]


def lower_bound(sorted_values: list[float], x: float) -> int:
    """Premier indice i tel que sorted_values[i] >= x (len si aucun). O(log n)."""
    lo, hi = 0, len(sorted_values)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_values[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def first_dates_above(dates: list[str], prices: list[float], thresholds: list[float]) -> list[str | None]:
    """Pour chaque seuil, première date où le prix est >= seuil. O((n + q) log n)."""
    d, p = sort_by_date(dates, prices)
    running_max: list[float] = []
    current = float("-inf")
    for x in p:
        current = max(current, x)
        running_max.append(current)
    out: list[str | None] = []
    for t in thresholds:
        i = lower_bound(running_max, t)
        out.append(d[i] if i < len(d) else None)
    return out
