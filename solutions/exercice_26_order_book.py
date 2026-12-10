"""Solution de référence — exercice 26 : carnet d'ordres et moteur d'appariement."""
from __future__ import annotations

import heapq
from collections import deque
from typing import NamedTuple


class Trade(NamedTuple):
    """Exécution : identifiants acheteur et vendeur, prix d'exécution, quantité."""

    buy_id: str
    sell_id: str
    price: float
    qty: int


class OrderBook:
    """Carnet d'ordres à priorité prix-temps, prix sur une grille de pas `tick_size`."""

    def __init__(self, tick_size: float = 0.01) -> None:
        if not tick_size > 0:
            raise ValueError("tick_size > 0 requis")
        self._tick = float(tick_size)
        # niveau (en ticks) -> file FIFO d'entrées [order_id, qty restante]
        self._levels = {"buy": {}, "sell": {}}
        self._level_qty = {"buy": {}, "sell": {}}
        self._heaps = {"buy": [], "sell": []}  # buy : -ticks, sell : +ticks (suppression paresseuse)
        self._live: dict[str, tuple[str, int, list]] = {}
        self._used_ids: set[str] = set()

    # -- utilitaires -----------------------------------------------------------
    def _to_ticks(self, price: float) -> int:
        ticks = round(price / self._tick)
        if abs(ticks * self._tick - price) > 1e-9 * max(1.0, abs(price)):
            raise ValueError(f"prix {price} hors de la grille de cotation")
        if ticks <= 0:
            raise ValueError("prix > 0 requis")
        return ticks

    def _to_price(self, ticks: int) -> float:
        return round(ticks * self._tick, 10)

    @staticmethod
    def _check(order_id: str, side: str, qty: int) -> None:
        if side not in ("buy", "sell"):
            raise ValueError("side doit valoir 'buy' ou 'sell'")
        if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
            raise ValueError("quantité entière > 0 requise")

    def _register(self, order_id: str) -> None:
        if order_id in self._used_ids:
            raise ValueError(f"identifiant {order_id!r} déjà utilisé")
        self._used_ids.add(order_id)

    def _best_ticks(self, side: str) -> int | None:
        heap, levels = self._heaps[side], self._levels[side]
        while heap:
            t = -heap[0] if side == "buy" else heap[0]
            if t in levels:
                return t
            heapq.heappop(heap)
        return None

    def _match(self, order_id: str, side: str, qty: int, limit: int | None) -> tuple[list[Trade], int]:
        opp = "sell" if side == "buy" else "buy"
        trades: list[Trade] = []
        while qty > 0:
            best = self._best_ticks(opp)
            if best is None:
                break
            if limit is not None and (best > limit if side == "buy" else best < limit):
                break
            queue = self._levels[opp][best]
            while qty > 0 and queue:
                entry = queue[0]
                if entry[1] == 0:  # annulé
                    queue.popleft()
                    continue
                fill = min(qty, entry[1])
                entry[1] -= fill
                qty -= fill
                self._level_qty[opp][best] -= fill
                buy_id, sell_id = (order_id, entry[0]) if side == "buy" else (entry[0], order_id)
                trades.append(Trade(buy_id, sell_id, self._to_price(best), fill))
                if entry[1] == 0:
                    queue.popleft()
                    del self._live[entry[0]]
            if self._level_qty[opp][best] == 0:
                del self._levels[opp][best]
                del self._level_qty[opp][best]
        return trades, qty

    # -- API -------------------------------------------------------------------
    def submit_limit(self, order_id: str, side: str, price: float, qty: int) -> list[Trade]:
        """Ordre à cours limité : exécute ce qui croise, le reliquat est inscrit au carnet."""
        self._check(order_id, side, qty)
        ticks = self._to_ticks(price)
        self._register(order_id)
        trades, rest = self._match(order_id, side, qty, ticks)
        if rest > 0:
            levels = self._levels[side]
            if ticks not in levels:
                levels[ticks] = deque()
                self._level_qty[side][ticks] = 0
                heapq.heappush(self._heaps[side], -ticks if side == "buy" else ticks)
            entry = [order_id, rest]
            levels[ticks].append(entry)
            self._level_qty[side][ticks] += rest
            self._live[order_id] = (side, ticks, entry)
        return trades

    def submit_market(self, order_id: str, side: str, qty: int) -> list[Trade]:
        """Ordre au marché : exécute contre le carnet, le reliquat non exécuté est annulé."""
        self._check(order_id, side, qty)
        self._register(order_id)
        trades, _ = self._match(order_id, side, qty, None)
        return trades

    def cancel(self, order_id: str) -> bool:
        """Annule le reliquat d'un ordre au carnet. False s'il est inconnu, exécuté ou déjà annulé."""
        info = self._live.pop(order_id, None)
        if info is None:
            return False
        side, ticks, entry = info
        self._level_qty[side][ticks] -= entry[1]
        entry[1] = 0
        if self._level_qty[side][ticks] == 0:
            del self._levels[side][ticks]
            del self._level_qty[side][ticks]
        return True

    def best_bid(self) -> float | None:
        t = self._best_ticks("buy")
        return None if t is None else self._to_price(t)

    def best_ask(self) -> float | None:
        t = self._best_ticks("sell")
        return None if t is None else self._to_price(t)

    def depth(self, side: str, levels: int = 5) -> list[tuple[float, int]]:
        """[(prix, quantité totale)] des `levels` meilleures limites, de la meilleure à la moins bonne."""
        if side not in ("buy", "sell"):
            raise ValueError("side doit valoir 'buy' ou 'sell'")
        keys = sorted(self._level_qty[side], reverse=(side == "buy"))[:levels]
        return [(self._to_price(t), self._level_qty[side][t]) for t in keys]

    def open_quantity(self, order_id: str) -> int:
        """Quantité restante au carnet (0 si inconnu, exécuté ou annulé)."""
        info = self._live.get(order_id)
        return 0 if info is None else info[2][1]
