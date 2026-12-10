"""Solution de référence — exercice 02 : dictionnaires et collections."""
from __future__ import annotations

from collections import Counter, defaultdict


def char_frequencies(text: str) -> dict[str, int]:
    """Fréquence des lettres, insensible à la casse, hors non-lettres. Tri : fréquence décroissante puis lettre."""
    counts = Counter(c for c in text.lower() if c.isalpha())
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def group_anagrams(words: list[str]) -> list[list[str]]:
    """Regroupe les anagrammes (casse ignorée). Groupes dans l'ordre de première apparition."""
    groups: dict[str, list[str]] = {}
    for w in words:
        key = "".join(sorted(w.lower()))
        groups.setdefault(key, []).append(w)
    return list(groups.values())


def group_trades_by_ticker(trades: list[dict]) -> dict[str, dict]:
    """Agrège des trades par ticker normalisé (strip + upper).

    Retourne {ticker: {"net_qty", "gross_qty", "vwap", "n_trades"}}, tickers triés.
    """
    acc: dict[str, dict] = defaultdict(lambda: {"net_qty": 0, "gross_qty": 0, "notional": 0.0, "n_trades": 0})
    for t in trades:
        side = t["side"].strip().upper()
        if side not in ("BUY", "SELL"):
            raise ValueError(f"side inconnu : {t['side']!r}")
        qty = t["qty"]
        if qty <= 0:
            raise ValueError("qty doit être strictement positive")
        ticker = t["ticker"].strip().upper()
        a = acc[ticker]
        a["net_qty"] += qty if side == "BUY" else -qty
        a["gross_qty"] += qty
        a["notional"] += qty * t["price"]
        a["n_trades"] += 1
    return {
        tk: {
            "net_qty": a["net_qty"],
            "gross_qty": a["gross_qty"],
            "vwap": a["notional"] / a["gross_qty"],
            "n_trades": a["n_trades"],
        }
        for tk, a in sorted(acc.items())
    }
