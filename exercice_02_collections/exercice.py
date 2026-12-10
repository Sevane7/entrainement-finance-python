"""Exercice 02 : dictionnaires et collections. Voir enonce.md."""
from __future__ import annotations


def char_frequencies(text: str) -> dict[str, int]:
    """Fréquence des lettres de `text` (casse ignorée, non-lettres exclues).

    Ordre des clés : fréquence décroissante, puis ordre alphabétique.
    """
    raise NotImplementedError


def group_anagrams(words: list[str]) -> list[list[str]]:
    """Regroupe les mots anagrammes les uns des autres (casse ignorée).

    Groupes et mots dans l'ordre de première apparition ; mots conservés tels quels.
    """
    raise NotImplementedError


def group_trades_by_ticker(trades: list[dict]) -> dict[str, dict]:
    """Agrège une liste de trades par ticker.

    Chaque trade : {"ticker": str, "side": "BUY"|"SELL", "qty": int > 0, "price": float}.
    Retourne {ticker: {"net_qty": int, "gross_qty": int, "vwap": float, "n_trades": int}},
    clés triées par ordre alphabétique.
    """
    raise NotImplementedError
