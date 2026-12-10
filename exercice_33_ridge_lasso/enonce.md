# Exercice 33 : Ridge et Lasso avec `TimeSeriesSplit`

**Niveau :** ★★ · **Temps cible :** 45 min

## Contexte
Un gérant quantitatif dispose de 15 signaux quotidiens (valorisation, carry, momentum…) et veut prédire le rendement de l'indice sur les 5 jours suivants. Son stagiaire annonce un R² de 16 % en validation croisée. Avant d'allouer du capital, on refait la validation correctement : chronologique, avec une régularisation choisie hors échantillon.

## Données
`data/signals.csv` est **simulé** par `data/make_data.py` (seed fixe).
- **Signaux** : `f01` à `f15`, très persistants et exprimés dans des unités très différentes. Seuls trois d'entre eux ont un vrai pouvoir prédictif.
- **Cible** : `y_fwd5`, la somme des rendements de `t+1` à `t+5`. Deux cibles consécutives partagent donc 4 jours, et les 5 dernières lignes n'ont pas de cible.

## Consigne
```python
def prepare_xy(df, target="y_fwd5") -> tuple[pd.DataFrame, pd.Series]: ...
def build_model(kind, alpha) -> Pipeline: ...
def time_series_cv_scores(model, X, y, n_splits=5, gap=0) -> np.ndarray: ...
def select_alpha(X, y, kind, alphas, n_splits=5, gap=0) -> tuple[float, dict[float, float]]: ...
def lasso_selected_features(X, y, alpha) -> list[str]: ...
```
1. **`prepare_xy`** : la cible d'un côté, toutes les autres colonnes en features de l'autre.
   - Retirer les lignes incomplètes sans changer l'ordre.
   - `ValueError` si la cible est absente.
2. **`build_model`** : un `Pipeline` qui enchaîne `StandardScaler` puis `Ridge(alpha)` ou `Lasso(alpha)`, selon que `kind` vaut `"ridge"` ou `"lasso"`.
   - `ValueError` si `kind` est inconnu ou si `alpha <= 0`.
3. **`time_series_cv_scores`** : R² hors échantillon de chaque pli de `TimeSeriesSplit(n_splits, gap=gap)`, dans l'ordre.
   - Le modèle est **cloné** puis réentraîné sur chaque pli d'entraînement.
4. **`select_alpha`** : R² moyen des plis pour chaque `alpha`. Renvoie le meilleur `alpha` et le dictionnaire `{alpha: R² moyen}`.
   - En cas d'égalité, garder le plus grand `alpha`, c'est-à-dire le modèle le plus régularisé.
   - `ValueError` si la liste est vide.
5. **`lasso_selected_features`** : noms des features dont le coefficient est non nul, une fois le pipeline Lasso entraîné sur tout `(X, y)`. Ils sont renvoyés dans l'ordre des colonnes.

## Contraintes
- scikit-learn, pandas et NumPy. `KFold(shuffle=True)` est interdit dans votre code.
- Tolérances : `rel = 1e-10` contre une validation écrite à la main, `1e-3` sur les R² cités.

## Exemples
```
X, y = prepare_xy(df)  -> X : (2495, 15)
time_series_cv_scores(build_model("ridge", 10), X, y, 5, gap=5).mean() -> -0.043
KFold(5, shuffle=True) sur le même modèle                        -> +0.160   (mirage)
select_alpha(X, y, "lasso", [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 5, gap=5) -> (0.001, {... 0.001: 0.0318 ...})
lasso_selected_features(X, y, 2e-3) -> ['f02', 'f07', 'f09', 'f11']
```

## Pistes de réflexion
- Pourquoi mélanger les dates gonfle-t-il le R² quand les cibles se chevauchent et que les signaux sont persistants ?
- Combien de lignes faut-il laisser entre la fin de l'entraînement et le début du test ?
- Pourquoi la standardisation doit-elle être **dans** le pipeline, et pas appliquée une fois sur tout le jeu ?
- Sans standardisation, que devient la pénalité du Lasso pour un signal exprimé en dixièmes plutôt qu'en unités ?
- Un R² hors échantillon de 3 % sur des rendements, est-ce peu ?
