"""Exercice 26 : carnet d'ordres et moteur d'appariement. Voir enonce.md."""
from __future__ import annotations

from typing import NamedTuple


class Trade(NamedTuple):
    """Exécution : identifiants acheteur et vendeur, prix d'exécution, quantité (fourni)."""

    buy_id: str
    sell_id: str
    price: float
    qty: int


class OrderBook:
    """Carnet d'ordres à priorité prix-temps ; les prix sont sur une grille de pas `tick_size`."""

    def __init__(self, tick_size: float = 0.01) -> None:
        """Carnet vide. ValueError si tick_size <= 0."""
        raise NotImplementedError

    def submit_limit(self, order_id: str, side: str, price: float, qty: int) -> list[Trade]:
        """Ordre à cours limité ('buy' ou 'sell').

        Exécute d'abord ce qui croise (meilleur prix d'abord, puis ancienneté), au prix des ordres
        au carnet ; le reliquat est inscrit au carnet à `price`. Renvoie les exécutions dans l'ordre.
        """
        raise NotImplementedError

    def submit_market(self, order_id: str, side: str, qty: int) -> list[Trade]:
        """Ordre au marché : exécute contre le carnet ; le reliquat non exécuté est abandonné."""
        raise NotImplementedError

    def cancel(self, order_id: str) -> bool:
        """Annule le reliquat d'un ordre au carnet. False s'il est inconnu, exécuté ou déjà annulé."""
        raise NotImplementedError

    def best_bid(self) -> float | None:
        """Meilleur prix acheteur, None si aucun."""
        raise NotImplementedError

    def best_ask(self) -> float | None:
        """Meilleur prix vendeur, None si aucun."""
        raise NotImplementedError

    def depth(self, side: str, levels: int = 5) -> list[tuple[float, int]]:
        """[(prix, quantité totale)] des `levels` meilleures limites de `side`, de la meilleure à la moins bonne."""
        raise NotImplementedError

    def open_quantity(self, order_id: str) -> int:
        """Quantité encore au carnet pour cet ordre (0 s'il est inconnu, exécuté ou annulé)."""
        raise NotImplementedError
