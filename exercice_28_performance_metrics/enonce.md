# Exercice 28 : métriques de performance

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Avant tout comité d'investissement, l'analyste quant produit la fiche de performance d'une stratégie : rendement annualisé, volatilité, Sharpe, Sortino, drawdown maximal et ratio de Calmar. Les conventions varient d'une maison à l'autre et les erreurs sont fréquentes. On compare ici le S&P 500 et un ETF d'obligations longues américaines (TLT), de 2005 à 2024.

## Données
`data/prices.csv` : clôtures ajustées du S&P 500 (`sp500`) et de TLT (`tlt`), téléchargées avec `data/download_data.py` (yfinance). Les tests travaillent sur `prices.pct_change().iloc[1:]`.

## Consigne
```python
def annualized_return(returns, periods_per_year=252) -> float: ...
def annualized_volatility(returns, periods_per_year=252) -> float: ...
def sharpe_ratio(returns, rf=0.0, periods_per_year=252) -> float: ...
def sortino_ratio(returns, rf=0.0, periods_per_year=252) -> float: ...
def max_drawdown(returns) -> tuple[float, date | None, date | None, date | None]: ...
def calmar_ratio(returns, periods_per_year=252) -> float: ...
def performance_summary(returns: pd.DataFrame, rf=0.0, periods_per_year=252) -> pd.DataFrame: ...
```
Toutes les fonctions prennent des rendements simples périodiques. Les `NaN` sont ignorés. `ValueError` si la série est vide ou contient un rendement `< −100 %`.
1. **`annualized_return`** : rendement **composé** annualisé, `∏(1 + r)^(ppy/n) − 1`. Il vaut `−1.0` en cas de perte totale.
2. **`annualized_volatility`** : écart-type avec `ddof=1`, multiplié par `√ppy`. Il faut au moins 2 rendements.
3. **`sharpe_ratio`** :
   - `rf` est un taux **annuel composé**, converti en taux par période par `(1 + rf)^(1/ppy) − 1`.
   - Sharpe = moyenne des excès / écart-type (`ddof=1`) des excès × `√ppy`.
   - Renvoie `NaN` si l'écart-type est nul.
4. **`sortino_ratio`** :
   - Sortino = moyenne des excès / écart de baisse × `√ppy`.
   - L'écart de baisse vaut `√(moyenne(min(excès, 0)²))`, la moyenne étant prise sur **toutes** les périodes.
   - Renvoie `inf` s'il n'y a aucun excès négatif et que la moyenne est positive.
5. **`max_drawdown`** : renvoie `(mdd, pic, creux, retour)`.
   - La richesse part de 1 **avant** le premier rendement.
   - `mdd <= 0` est la plus forte baisse depuis un plus haut.
   - `pic` est la dernière date où la richesse était à ce plus haut, ou `None` si le plus haut est le capital initial.
   - `creux` est la date du point bas.
   - `retour` est la première date où la richesse retrouve le niveau du pic, ou `None` si elle ne le retrouve pas.
   - Sans aucune baisse, renvoie `(0.0, None, None, None)`.
6. **`calmar_ratio`** : `CAGR / |mdd|`, ou `inf` sans drawdown.
7. **`performance_summary`** : un `DataFrame` avec une ligne par actif et les colonnes `cagr, vol, sharpe, sortino, max_drawdown, calmar`, dans cet ordre.

## Contraintes
- pandas et NumPy uniquement.
- Tolérances : `rel = 1e-12` sur les petits cas, `5e-4` sur les valeurs historiques.

## Exemples
```
annualized_return(pd.Series([1.0, -0.5]), periods_per_year=2) -> 0.0   (et non 0.25 × 2)
max_drawdown(rendements du S&P 500)
  -> (-0.5678, Timestamp('2007-10-09'), Timestamp('2009-03-09'), Timestamp('2013-03-28'))
performance_summary(rendements, rf=0.02).loc["sp500"]
  -> cagr 0.0828, vol 0.1917, sharpe 0.408, sortino 0.567, max_drawdown -0.5678, calmar 0.146
```

## Pistes de réflexion
- Pourquoi `mean × 252` surestime-t-il le rendement réellement obtenu par l'investisseur ?
- Un taux sans risque de 2 % par an, combien cela fait-il par jour ?
- Si la stratégie perd dès le premier jour, depuis quel niveau mesure-t-on la baisse ?
- Dans le Sortino, divise-t-on par le nombre de jours de baisse ou par le nombre total de jours ? Qu'est-ce que cela change ?
