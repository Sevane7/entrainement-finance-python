# Exercice 05 : tri et recherche dichotomique sur une série de prix

**Niveau :** ★★ · **Temps cible :** 35 min

## Contexte
Un structureur prépare un backtest de produits autocallables : pour des milliers de niveaux de barrière, il faut retrouver la **première date** à laquelle le sous-jacent a atteint chaque niveau. L'historique est extrait d'une base qui ne garantit pas l'ordre des lignes.

## Consigne
```python
def sort_by_date(dates: list[str], prices: list[float]) -> tuple[list[str], list[float]]: ...
def lower_bound(sorted_values: list[float], x: float) -> int: ...
def first_dates_above(dates: list[str], prices: list[float], thresholds: list[float]) -> list[str | None]: ...
```
1. **`sort_by_date`** : trie la série par date (format `AAAA-MM-JJ`). Longueurs différentes ou date en double : `ValueError`.
2. **`lower_bound`** : dans une liste triée par ordre croissant, renvoie le premier indice `i` tel que `sorted_values[i] >= x`, ou `len(sorted_values)` s'il n'y en a aucun. Dichotomie écrite à la main.
3. **`first_dates_above`** : pour chaque seuil, renvoie la première date chronologique où le prix **atteint ou dépasse** ce seuil, ou `None` s'il n'est jamais atteint.

## Contraintes
- Python standard, **module `bisect` interdit** (vérifié par les tests).
- `first_dates_above` en O((n + q) log n) pour n prix et q seuils : 200 000 prix et 200 000 seuils en moins de 3 s.

## Exemples
```
dates  = ["2024-01-05", "2024-01-02", "2024-01-04", "2024-01-03", "2024-01-08"]
prices = [104.0,        100.0,        99.0,         103.0,        110.0]

first_dates_above(dates, prices, [101, 105, 111])
-> ["2024-01-03", "2024-01-08", None]
lower_bound([0, 1, 2, 2, 2, 3], 2) -> 2
```

## Pistes de réflexion
- La dichotomie suppose une propriété de la liste. Les prix d'une action l'ont-ils ?
- Quelle série construite à partir des prix est, elle, monotone ? Que signifie « le prix a atteint X avant la date t » en termes de cette série ?
- Invariant de boucle : que savez-vous de `lo` et de `hi` à chaque itération ? Quand utiliser `<` plutôt que `<=` ?
