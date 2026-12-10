# Exercice 26 : carnet d'ordres et moteur d'appariement

**Niveau :** ★★★ · **Temps cible :** 60 min

## Contexte
Grand classique des entretiens en trading électronique et chez les market makers : coder le moteur d'appariement d'une bourse. Le carnet reçoit des ordres limités, des ordres au marché et des annulations. Il les exécute selon la priorité prix-temps : le meilleur prix d'abord, puis, à prix égal, le plus ancien.

## Consigne
Compléter la classe `OrderBook` (`Trade` est fourni) :
```python
class OrderBook:
    def __init__(self, tick_size: float = 0.01) -> None: ...
    def submit_limit(self, order_id: str, side: str, price: float, qty: int) -> list[Trade]: ...
    def submit_market(self, order_id: str, side: str, qty: int) -> list[Trade]: ...
    def cancel(self, order_id: str) -> bool: ...
    def best_bid(self) -> float | None: ...
    def best_ask(self) -> float | None: ...
    def depth(self, side: str, levels: int = 5) -> list[tuple[float, int]]: ...
    def open_quantity(self, order_id: str) -> int: ...
```
- **Ordre limité** : il s'exécute contre le côté opposé tant que les prix croisent. Le reliquat est inscrit au carnet à sa limite.
- **Ordre au marché** : il s'exécute contre le carnet. Le reliquat est abandonné, jamais inscrit.
- **Exécutions** : renvoyées dans l'ordre chronologique, sous forme de `Trade(buy_id, sell_id, price, qty)`. Le prix d'exécution est celui de l'ordre **au carnet**.
- **`cancel`** : retire le reliquat d'un ordre et renvoie `True`. Renvoie `False` si l'ordre est inconnu, déjà exécuté ou déjà annulé.
- **`depth`** : quantité totale par niveau de prix, du meilleur au moins bon. Un niveau vidé disparaît.
- **`ValueError`** dans les cas suivants :
  - `side` différent de `'buy'` ou `'sell'` ;
  - quantité qui n'est pas un entier strictement positif (`True` est refusé) ;
  - prix `<= 0` ou hors de la grille `tick_size` ;
  - `order_id` déjà utilisé, même par un ordre exécuté ;
  - `tick_size <= 0`.

## Contraintes
- Python standard uniquement (`heapq`, `collections`, `bisect`… autorisés).
- Le meilleur prix et l'annulation doivent coûter au plus O(log n), pas un parcours du carnet. Test : 100 000 ordres limités et 33 000 annulations en moins de 3 s.
- Le moteur est comparé ordre par ordre à un moteur naïf, sur 2 000 ordres aléatoires.

## Exemples
```
b = OrderBook(tick_size=0.01)
b.submit_limit("s1", "sell", 100.02, 50)   -> []
b.submit_limit("s2", "sell", 100.01, 30)   -> []
b.submit_limit("b1", "buy", 100.05, 60)
  -> [Trade('b1', 's2', 100.01, 30), Trade('b1', 's1', 100.02, 30)]
b.depth("sell") -> [(100.02, 20)]
b.best_bid()    -> None   (b1 a été entièrement exécuté)
```

## Pistes de réflexion
- Les prix flottants posent un problème : `0.1 + 0.2` est-il le même niveau que `0.3` ? Comment représenter un prix sans ambiguïté ?
- Quelle structure donne le meilleur prix en O(1) ou O(log n), et que faire quand un niveau se vide ?
- Faut-il vraiment retirer un ordre annulé du milieu d'une file ?
- Un acheteur agressif à 100,05 face à un vendeur à 100,01 : à quel prix l'échange a-t-il lieu ?
