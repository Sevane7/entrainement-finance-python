# Exercice 35 : PCA sur la courbe des taux

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Sur un desk de taux, on résume le risque d'une courbe de 10 maturités en trois facteurs : **niveau**, **pente** et **courbure**. On les obtient par analyse en composantes principales (PCA) des variations quotidiennes de taux, puis on s'en sert pour couvrir et pour expliquer le P&L. On demande souvent en entretien de retrouver ces trois facteurs et de les interpréter.

## Données
`data/yields.csv` contient des taux **simulés** par `data/make_data.py` (seed fixe), selon un modèle de Nelson-Siegel à trois facteurs plus un bruit propre à chaque maturité.
- Les taux sont en %, pour 10 maturités de 3M à 30Y, sur 1 500 jours ouvrés.
- Quelques cotations manquent.

## Consigne
```python
def yield_changes(yields) -> pd.DataFrame: ...
def fit_pca(changes, n_components=None) -> PCA: ...
def aligned_components(pca, tenors) -> pd.DataFrame: ...
def n_components_for(pca, threshold) -> int: ...
def factor_scores(changes, pca, components) -> pd.DataFrame: ...
def reconstruct(changes, pca, k) -> pd.DataFrame: ...
```
1. **`yield_changes`** : variations quotidiennes en **points de base**. Les lignes incomplètes sont retirées : on ne bouche pas les trous.
2. **`fit_pca`** : `sklearn.decomposition.PCA` ajustée sur les variations. Elles sont centrées, mais **pas réduites**.
   - `ValueError` s'il y a des `NaN`.
3. **`aligned_components`** : un `DataFrame` avec une ligne par composante (`PC1`, `PC2`…) et une colonne par maturité. On impose une convention de signe :
   - **PC1** : la somme des coefficients est positive. Un score positif signifie que les taux montent.
   - **PC2** : le coefficient de la maturité la plus longue dépasse celui de la plus courte. Un score positif signifie que la courbe se pentifie.
   - **PC3** : le coefficient de la maturité du milieu (indice `len // 2`) dépasse la moyenne des deux extrêmes.
   - `ValueError` si le nombre de maturités ne correspond pas à celui de la PCA.
4. **`n_components_for`** : plus petit `k` tel que les `k` premières composantes expliquent au moins `threshold` de la variance.
   - `ValueError` si `threshold` n'est pas dans `]0, 1]`.
5. **`factor_scores`** : variations centrées par `pca.mean_`, puis projetées sur les lignes de `components`. Les colonnes portent les noms des composantes.
6. **`reconstruct`** : variations reconstruites avec les `k` premières composantes, moyenne rajoutée.
   - `ValueError` si `k` est hors de `[1, n_components]`.

## Contraintes
- scikit-learn, pandas et NumPy.
- Tolérances : `1e-8` contre une décomposition de la matrice de covariance, `1e-3` sur les valeurs citées.

## Exemples
```
changes = yield_changes(yields)          -> (1487, 10)
fit_pca(changes).explained_variance_ratio_[:3] -> [0.9255, 0.0483, 0.0116]
aligned_components(pca, tenors).loc["PC2"]     -> -0.486 (3M) ... +0.405 (30Y)
n_components_for(pca, 0.95) -> 2
RMSE de reconstruct(changes, pca, 3)     -> 0.817 bp
```

## Pistes de réflexion
- Si on bouche une cotation manquante par la valeur de la veille, quelles variations fabrique-t-on ?
- Faut-il réduire les variations avant la PCA quand toutes les maturités sont dans la même unité ?
- Deux versions de scikit-learn peuvent donner des vecteurs propres de signes opposés. Pourquoi une convention est-elle indispensable pour un desk ?
- Combien de facteurs faut-il couvrir ? Que reste-t-il dans le résidu après trois composantes ?
