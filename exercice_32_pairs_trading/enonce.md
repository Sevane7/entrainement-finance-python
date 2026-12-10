# Exercice 32 : pairs trading, cointégration et z-score

**Niveau :** ★★★ · **Temps cible :** 60 min

## Contexte
Un desk d'arbitrage statistique cherche des paires d'actions dont l'écart revient vers sa moyenne. L'analyste doit d'abord vérifier que la paire est **cointégrée** (test d'Engle-Granger), puis traduire le z-score de l'écart en positions avec des seuils d'entrée et de sortie. Le danger : deux actions sans aucun lien peuvent sembler très liées par hasard (régression fallacieuse).

## Données
`data/prices.csv` contient trois actions **fictives**, simulées par `data/make_data.py` (seeds fixes), sur 1 500 jours ouvrés. On travaille sur les log-prix.
- `AAA` et `BBB` sont cointégrées par construction.
- `CCC` est indépendante de `AAA`.

## Consigne
```python
def hedge_ratio(y, x) -> tuple[float, float]: ...
def adf_stat(series, lags=0) -> float: ...
def engle_granger(y, x, lags=0) -> dict: ...
def rolling_zscore(spread, window) -> pd.Series: ...
def pairs_positions(z, entry=2.0, exit=0.5) -> pd.Series: ...
def pairs_pnl(y_prices, x_prices, positions, beta) -> pd.Series: ...
```
1. **`hedge_ratio`** : régression MCO `y = α + β x + e`, sur les dates communes aux deux séries sans `NaN`.
   - Renvoie `(α, β)`.
   - `ValueError` s'il y a moins de 3 dates communes ou si `x` est constant.
2. **`adf_stat`** : statistique `t` de `γ` dans la régression **sans constante** `Δe_t = γ e_{t−1} + Σ_{i=1..lags} φ_i Δe_{t−i} + ε`.
   - On utilise l'écart-type MCO usuel, avec `n − nombre de régresseurs` degrés de liberté.
   - `ValueError` si `lags < 0` ou si la série est trop courte.
3. **`engle_granger`** : calcule les résidus de `hedge_ratio`, puis leur `adf_stat`. Renvoie un dictionnaire :
   - `alpha`, `beta`, `adf_stat` ;
   - `cointegrated` : vrai si `adf_stat < EG_CRITICAL_5PCT`, qui vaut −3,34 ;
   - `half_life` : demi-vie en jours, déduite de l'AR(1) du résidu. Elle vaut `−ln 2 / ln(1 + γ̂)`, avec `γ̂` estimé sans retard, et `inf` si `γ̂ >= 0`.
4. **`rolling_zscore`** : z-score sur une fenêtre glissante qui inclut `t`, avec un écart-type `ddof=1`.
   - Vaut `NaN` si l'écart-type est nul.
   - `ValueError` si `window < 2`.
5. **`pairs_positions`** : machine à états, avec une position par date.
   - Elle passe à −1 (vendre le spread) si `z > entry`, et à +1 si `z < −entry`.
   - Une position −1 est soldée quand `z <= exit` ; une position +1 quand `z >= −exit`.
   - Si `z` franchit le seuil d'entrée opposé, la position bascule directement de l'un à l'autre.
   - Un `z` manquant (`NaN`) coupe la position.
   - `ValueError` si on n'a pas `0 <= exit < entry`.
6. **`pairs_pnl`** : rendement quotidien égal à la position de la veille multipliée par `(r_y − β r_x)`, en rendements simples. Il vaut 0 à la première date.
   - `ValueError` si les trois index diffèrent.

## Contraintes
- NumPy et pandas. `statsmodels` n'est pas autorisé : la régression ADF s'écrit à la main.
- Une boucle est permise dans `pairs_positions` (c'est une machine à états).
- Tolérances : `rel = 1e-10` sur les statistiques, `1e-3` sur les valeurs des données.

## Exemples
```
engle_granger(log BBB, log AAA) -> beta 0.808, adf_stat -6.98, cointegrated True, half_life 10.6
engle_granger(log CCC, log AAA) -> beta 0.961, adf_stat -3.26, cointegrated False   (R² = 0.65)
pairs_positions(z=[0, 2.5, 1.5, 0.6, 0.4, -2.1], 2, 0.5) -> [0, -1, -1, -1, 0, 1]
```

## Pistes de réflexion
- Pourquoi la valeur critique de Dickey-Fuller (−2,86) ne convient-elle pas à des résidus **estimés** ?
- Un R² de 0,65 entre deux marches aléatoires indépendantes : est-ce surprenant ?
- Entre les seuils d'entrée et de sortie, faut-il garder la position ? Pourquoi deux seuils plutôt qu'un ?
- Le `β` estimé sur toute la période est-il connu au début du backtest ? Comment l'éviter en production ?
