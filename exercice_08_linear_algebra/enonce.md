# Exercice 08 : covariance, Cholesky et régression OLS

**Niveau :** ★★★ · **Temps cible :** 45 min

## Contexte
Pour pricer un panier (basket) sur trois sous-jacents, le desk de structuration doit simuler des chocs corrélés à partir d'une matrice de corrélation fournie par l'équipe market data. Le même outil sert aussi à estimer le bêta d'une action contre son indice. L'entretien teste trois choses : la maîtrise de l'algèbre linéaire, la robustesse aux matrices « sales » et la stabilité numérique.

## Consigne
```python
def covariance_matrix(returns: np.ndarray, ddof: int = 1) -> np.ndarray: ...
def correlated_normals(corr: np.ndarray, n_samples: int, seed: int) -> np.ndarray: ...
def ols_beta(y: np.ndarray, X: np.ndarray, add_intercept: bool = True) -> np.ndarray: ...
```
1. **`covariance_matrix`** : covariance `(N, N)` des colonnes de `returns` `(T, N)`, calculée à la main (`np.cov` interdit). Entrée qui n'est pas 2D, ou `T <= ddof` : `ValueError`.
2. **`correlated_normals`** : `n_samples` tirages de N lois normales centrées réduites dont la corrélation est `corr`, avec un générateur `np.random.default_rng(seed)` et une **décomposition de Cholesky**. Même seed, même résultat. Lève `ValueError` si `corr` n'est pas carrée, pas symétrique, n'a pas une diagonale unité ou **n'est pas définie positive**, ou si `n_samples <= 0`.
3. **`ols_beta`** : coefficients des moindres carrés de `y` sur `X`, calculés avec `np.linalg.lstsq`. `X` peut être 1D (un seul facteur). Avec `add_intercept=True`, la constante est le premier coefficient. Les observations qui contiennent un NaN sont écartées. Dimensions incompatibles, ou moins d'observations que de coefficients : `ValueError`.

## Contraintes
- NumPy uniquement (pas de scipy, statsmodels ni sklearn).
- Tolérances des tests : `rtol = 1e-10` pour la covariance, `atol = 0.01` pour les corrélations simulées (200 000 tirages), `abs = 0.02` pour le bêta estimé.

## Exemples
```
corr = [[1, 0.8, -0.3], [0.8, 1, 0.1], [-0.3, 0.1, 1]]
x = correlated_normals(corr, 200_000, seed=7)
np.corrcoef(x, rowvar=False)   -> ≈ corr à 0.01 près

# action = 0.0002 + 1.3 × marché + bruit
ols_beta(action, marche)       -> ≈ [0.0002, 1.30]
```

## Pistes de réflexion
- Une matrice symétrique, de diagonale 1, avec des coefficients dans [-1, 1], est-elle forcément une matrice de corrélation ? Essayez `[[1, .9, .9], [.9, 1, -.9], [.9, -.9, 1]]`.
- Si `Z` a des colonnes indépendantes et `L` est triangulaire inférieure, quelle est la covariance de `Z Lᵀ` ?
- Pourquoi préférer `lstsq` à `inv(X.T @ X) @ X.T @ y` ? Que se passe-t-il avec deux facteurs colinéaires ?
- `np.linalg.cholesky` lève quelle exception ? Faut-il la laisser remonter telle quelle à l'utilisateur ?
