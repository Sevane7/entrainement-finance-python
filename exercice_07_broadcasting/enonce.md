# Exercice 07 : broadcasting, masques booléens, indexation avancée

**Niveau :** ★★ · **Temps cible :** 35 min

## Contexte
Un gérant quantitatif construit un signal cross-sectional. Il standardise chaque facteur, écarte les rendements aberrants (erreurs de flux, splits non ajustés), puis choisit chaque jour les meilleures valeurs selon un score. La matrice compte des milliers de dates sur des centaines de titres : pas de boucle Python.

## Consigne
Tous les tableaux sont de forme `(T, N)`, avec une ligne par date et une colonne par titre. Toute autre dimension lève `ValueError`.

```python
def zscore_columns(x: np.ndarray, ddof: int = 1) -> np.ndarray: ...
def min_max_normalize(x: np.ndarray) -> np.ndarray: ...
def filter_extreme_returns(returns: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]: ...
def top_n_per_row(scores: np.ndarray, n: int) -> np.ndarray: ...
```
1. **`zscore_columns`** : `(x - moyenne) / écart-type` pour chaque colonne. Les NaN sont ignorés dans les statistiques et restent NaN en sortie. Une colonne d'écart-type nul donne une colonne de NaN, **sans warning**.
2. **`min_max_normalize`** : ramène chaque colonne sur [0, 1] en ignorant les NaN. Une colonne constante donne des NaN.
3. **`filter_extreme_returns`** : remplace par NaN toute valeur dont le |z-score| de sa colonne (ddof = 1) est **strictement** supérieur à `k`. Renvoie `(copie_nettoyée, masque)`. `k <= 0` : `ValueError`.
4. **`top_n_per_row`** : pour chaque ligne, les indices de colonnes des `n` plus grands scores, du plus grand au plus petit. Les NaN passent en dernier, et en cas d'égalité l'indice le plus petit passe devant. `n` hors de `[1, N]` : `ValueError`.

Aucune fonction ne modifie son entrée.

## Contraintes
- NumPy uniquement, **aucune boucle Python** dans le module (vérifié par les tests).
- Tolérance des tests : `rtol = 1e-12`.

## Exemples
```
X = [[1, 10], [2, 20], [3, 60], [6, 30]]
min_max_normalize(X)[:, 0]               -> [0.0, 0.2, 0.4, 1.0]
top_n_per_row([[0.1, 0.5, 0.3, 0.9]], 2) -> [[3, 1]]
```

## Pistes de réflexion
- Quelle est la forme de `x.mean(axis=0)` ? Comment se combine-t-elle avec `(T, N)` ? Et si l'on voulait normaliser par ligne ?
- `ddof` : quelle convention utilise NumPy par défaut, et laquelle utilise pandas ?
- Comment éviter un `RuntimeWarning` sans tout passer sous silence ?
- Avec quelle fonction peut-on à la fois trier et récupérer des indices ? Est-elle stable ?
