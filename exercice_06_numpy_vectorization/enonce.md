# Exercice 06 : vectorisation : rendements et matrice de corrélation

**Niveau :** ★★ · **Temps cible :** 30 min

## Contexte
L'équipe risque recalcule chaque nuit la matrice de corrélation de plusieurs milliers de sous-jacents. Le script historique, écrit avec des boucles Python imbriquées, prend une heure. On vous demande une version entièrement vectorisée.

## Consigne
```python
def simple_returns(prices: np.ndarray) -> np.ndarray: ...
def log_returns(prices: np.ndarray) -> np.ndarray: ...
def correlation_matrix(returns: np.ndarray) -> np.ndarray: ...
```
- `prices` est un tableau `(T,)` (un actif) ou `(T, N)` (une colonne par actif, une ligne par date). On accepte aussi une liste Python.
- Les rendements sont de taille `(T-1,)` ou `(T-1, N)`. Un prix **nul ou négatif** lève `ValueError`. Un `NaN` se propage seulement aux rendements qui l'utilisent.
- `correlation_matrix` prend des rendements `(T, N)` et renvoie la matrice de Pearson `(N, N)`. Une colonne de variance nulle donne une ligne et une colonne de `NaN`, **sans warning** NumPy. Entrée qui n'est pas 2D, ou qui a moins de 2 lignes : `ValueError`.

## Contraintes
- NumPy uniquement. Dans `correlation_matrix` : **aucune boucle** ni compréhension, ni `np.corrcoef`, ni `np.cov` (vérifié par les tests).
- Tolérance des tests : `rtol = 1e-10` par rapport à la référence NumPy.

## Exemples
```
simple_returns(np.array([100., 110., 99.]))  -> array([ 0.1, -0.1])
log_returns(np.array([100., 110., 99.]))     -> array([ 0.0953, -0.1054])
correlation_matrix(np.column_stack([x, 3*x + 2, -x]))
-> [[ 1,  1, -1],
    [ 1,  1, -1],
    [-1, -1,  1]]
```

## Pistes de réflexion
- Sur un tableau `(T, N)`, quelle tranche donne « tous les prix sauf le premier » ? Selon quel axe ?
- Une corrélation est une covariance normalisée. Comment écrire toutes les covariances en un seul produit matriciel ?
- Quel rendement est additif dans le temps ? Lequel est additif entre les actifs d'un portefeuille ?
- Que se passe-t-il numériquement quand on divise par un écart-type nul ? Comment le gérer sans masquer d'autres erreurs ?
