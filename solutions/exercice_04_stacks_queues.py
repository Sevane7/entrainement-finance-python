"""Solution de référence — exercice 04 : piles et files."""
from __future__ import annotations

from collections import deque

_PAIRS = {")": "(", "]": "[", "}": "{"}


def is_balanced(expr: str) -> bool:
    """Vérifie l'équilibre de (), [] et {} ; les autres caractères sont ignorés."""
    stack: list[str] = []
    for c in expr:
        if c in "([{":
            stack.append(c)
        elif c in _PAIRS:
            if not stack or stack.pop() != _PAIRS[c]:
                return False
    return not stack


def stock_span(prices: list[float]) -> list[int]:
    """Span : nb de jours consécutifs jusqu'à aujourd'hui inclus avec prix <= prix du jour. O(n) par pile monotone."""
    spans: list[int] = []
    stack: list[int] = []  # indices de prix strictement décroissants
    for i, p in enumerate(prices):
        while stack and prices[stack[-1]] <= p:
            stack.pop()
        spans.append(i + 1 if not stack else i - stack[-1])
        stack.append(i)
    return spans


def sliding_max(prices: list[float], window: int) -> list[float]:
    """Plus haut glissant sur `window` points (fenêtres complètes uniquement). O(n) par file monotone."""
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValueError("window doit être un entier strictement positif")
    dq: deque[int] = deque()  # indices de prix décroissants
    out: list[float] = []
    for i, p in enumerate(prices):
        while dq and prices[dq[-1]] <= p:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - window:
            dq.popleft()
        if i >= window - 1:
            out.append(prices[dq[0]])
    return out
