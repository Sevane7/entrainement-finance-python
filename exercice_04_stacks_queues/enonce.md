# Exercice 04 : piles et files (parenthèses, stock span, plus haut glissant)

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Questions très fréquentes en entretien de trading algorithmique. Sur un écran de suivi, le *stock span* indique depuis combien de séances un titre n'a pas vu de cours plus élevé que celui du jour, et le plus haut glissant sert de niveau de stop suiveur. Avant cela, un échauffement : le validateur de formules d'un outil de pricing doit refuser les expressions mal parenthésées.

## Consigne
```python
def is_balanced(expr: str) -> bool: ...
def stock_span(prices: list[float]) -> list[int]: ...
def sliding_max(prices: list[float], window: int) -> list[float]: ...
```
1. **`is_balanced`** : `True` si les `()`, `[]` et `{}` sont correctement appariés et imbriqués. Tout autre caractère est ignoré.
2. **`stock_span`** : pour chaque jour `i`, le nombre de jours consécutifs, en remontant le temps et en comptant le jour `i`, dont le prix est **inférieur ou égal** à `prices[i]`.
3. **`sliding_max`** : le maximum de chaque fenêtre **complète** de `window` points, soit `n - window + 1` valeurs (liste vide si `n < window`). `window` qui n'est pas un `int` strictement positif : `ValueError`.

## Contraintes
- Python standard (`collections.deque` autorisé).
- Les trois fonctions en **O(n)**. Les tests chronomètrent des séries de 200 000 à 300 000 points avec des cas défavorables.
- Pas de récursion pour `is_balanced` : 100 000 niveaux d'imbrication.

## Exemples
```
is_balanced("max(a[i], f({x: 1}))")             -> True
is_balanced("([)]")                              -> False
stock_span([100, 80, 60, 70, 60, 75, 85])        -> [1, 1, 1, 2, 1, 4, 6]
sliding_max([1, 3, -1, -3, 5, 3, 6, 7], 3)       -> [3, 3, 5, 5, 6, 7]
```

## Pistes de réflexion
- Un compteur par type de parenthèse suffit-il ? Trouvez un contre-exemple.
- Stock span : lorsqu'un prix du passé est dépassé par le prix du jour, peut-il encore servir de « mur » pour un jour futur ?
- Plus haut glissant : quels indices méritent d'être conservés dans la fenêtre ? De quel côté les fait-on sortir ?
- Pourquoi la complexité reste-t-elle O(n) malgré la boucle `while` imbriquée ?
