# Exercice 03 : moyenne et médiane mobiles (sans pandas)

**Niveau :** ★★ · **Temps cible :** 35 min

## Contexte
Un pricer embarqué tourne dans un environnement où pandas et numpy ne sont pas disponibles. Il reçoit un flux de prix de clôture, parfois incomplet (les cotations manquantes valent `NaN`), et doit calculer une moyenne et une médiane mobiles pour un indicateur de tendance.

## Consigne
```python
def rolling_mean(prices: list[float], window: int) -> list[float | None]: ...
def rolling_median(prices: list[float], window: int) -> list[float | None]: ...
```
- Sortie de **même longueur** que l'entrée, fenêtre alignée à droite : l'élément `i` porte sur `prices[i-window+1 : i+1]`.
- `None` tant que la fenêtre est incomplète, et pour toute fenêtre qui contient au moins un `NaN`.
- Médiane d'un nombre pair de valeurs : moyenne des deux valeurs centrales.
- `window` qui n'est pas un `int` strictement positif (`0`, `-2`, `2.0`, `True`) : `ValueError`.
- L'entrée ne doit pas être modifiée.

## Contraintes
- Python standard uniquement : ni numpy, ni pandas, ni `statistics`.
- `rolling_mean` en **O(n)**, quelle que soit la taille de la fenêtre (200 000 points avec une fenêtre de 5 000 en moins de 1,5 s).
- `rolling_median` : mieux que de retrier chaque fenêtre. O(n·w) est accepté, et vous pouvez expliquer comment faire mieux.

## Exemples
```
rolling_mean([1, 2, 3, 4, 5], 3)       -> [None, None, 2.0, 3.0, 4.0]
rolling_median([5, 1, 4, 2], 2)        -> [None, 3.0, 2.5, 3.0]
rolling_mean([1, 2, nan, 4, 5, 6], 2)  -> [None, 1.5, None, None, 4.5, 5.5]
```

## Pistes de réflexion
- En O(n), qu'ajoute-t-on et que retire-t-on à chaque pas ? Que devient votre accumulateur quand un `NaN` y entre ?
- Que vaut `nan == nan` ? Comment tester proprement qu'une valeur est un NaN ?
- Pour la médiane : quelle structure maintenir pour éviter de retrier w éléments à chaque pas ? (Bonus d'entretien : deux tas.)
