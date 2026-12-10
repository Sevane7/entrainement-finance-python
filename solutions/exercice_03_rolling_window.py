"""Solution de référence — exercice 03 : fenêtre glissante en Python natif."""
from __future__ import annotations

import bisect
import math


def _check_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValueError("window doit être un entier strictement positif")


def _is_nan(x: float) -> bool:
    return isinstance(x, float) and math.isnan(x)


def rolling_mean(prices: list[float], window: int) -> list[float | None]:
    """Moyenne mobile O(n) par somme courante ; None si fenêtre incomplète ou contenant un NaN."""
    _check_window(window)
    out: list[float | None] = []
    running = 0.0
    n_nan = 0
    for i, x in enumerate(prices):
        if _is_nan(x):
            n_nan += 1
        else:
            running += x
        if i >= window:
            old = prices[i - window]
            if _is_nan(old):
                n_nan -= 1
            else:
                running -= old
        if i >= window - 1 and n_nan == 0:
            out.append(running / window)
        else:
            out.append(None)
    return out


def rolling_median(prices: list[float], window: int) -> list[float | None]:
    """Médiane mobile via une fenêtre triée maintenue par insort : O(n·w)."""
    _check_window(window)
    out: list[float | None] = []
    sorted_win: list[float] = []
    n_nan = 0
    for i, x in enumerate(prices):
        if _is_nan(x):
            n_nan += 1
        else:
            bisect.insort(sorted_win, x)
        if i >= window:
            old = prices[i - window]
            if _is_nan(old):
                n_nan -= 1
            else:
                del sorted_win[bisect.bisect_left(sorted_win, old)]
        if i >= window - 1 and n_nan == 0:
            mid = window // 2
            if window % 2:
                out.append(float(sorted_win[mid]))
            else:
                out.append((sorted_win[mid - 1] + sorted_win[mid]) / 2)
        else:
            out.append(None)
    return out
