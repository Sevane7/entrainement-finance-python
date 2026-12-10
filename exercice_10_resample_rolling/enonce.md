# Exercice 10 : barres hebdomadaires, volatilité glissante, rendements mensuels

**Niveau :** ★★ · **Temps cible :** 35 min

## Contexte
Le desk actions prépare son commentaire de marché du lundi. Il a besoin de bougies hebdomadaires du CAC 40, d'une volatilité réalisée glissante à comparer au VCAC, et d'un tableau des rendements mensuels de quelques grandes valeurs.

Les données sont réelles, téléchargées une fois avec yfinance par `data/download_data.py` :
- `data/cac40_daily.csv` : OHLCV journalier du CAC 40 de 2018 à 2024 ;
- `data/closes_long.csv` : clôtures ajustées de MC.PA, AIR.PA, TTE.PA et SAN.PA au format long (`date, ticker, close`).

## Consigne
```python
def weekly_ohlc(daily: pd.DataFrame) -> pd.DataFrame: ...
def rolling_volatility(close: pd.Series, window: int = 20, periods_per_year: int = 252) -> pd.Series: ...
def monthly_returns_by_ticker(long: pd.DataFrame) -> pd.DataFrame: ...
```
1. **`weekly_ohlc`** : une barre par semaine, étiquetée **par le vendredi**, même si le vendredi est férié. Calculez l'ouverture, le plus haut, le plus bas, la clôture et le volume de la semaine. Les semaines sans séance n'apparaissent pas. L'entrée n'est pas forcément triée.
2. **`rolling_volatility`** : écart-type (ddof = 1) des `window` derniers **log-rendements**, annualisé. Même index que `close`, NaN tant qu'il n'y a pas `window` rendements. `window < 2` : `ValueError`.
3. **`monthly_returns_by_ticker`** : rendement d'un mois = dernière clôture du mois / dernière clôture du mois précédent − 1. Index : fins de mois. Une colonne par ticker. Le premier mois vaut NaN. L'entrée n'est pas triée.

## Contraintes
- pandas et numpy, sans boucle Python sur les dates ni sur les tickers.
- Tolérance : `rel = 1e-12` sur les cas construits à la main.

## Exemples
```
Barres du lundi 3 au jeudi 6 avril 2023 (vendredi saint férié) -> une barre étiquetée 2023-04-07
rolling_volatility(close, window=3) -> les 3 premières valeurs sont NaN
A : 31/01 = 100, 15/02 = 130, 29/02 = 110  -> rendement de février = +10 %
```

## Pistes de réflexion
- Que renvoie `resample` pour une semaine sans aucune donnée ? Et `"sum"` sur une semaine vide ?
- Combien de prix faut-il pour obtenir `window` rendements ?
- Le rendement de février se calcule-t-il à partir du premier prix de février ?
- `groupby("ticker")` puis `resample` : dans quel ordre, et pourquoi ne pas faire `pct_change` directement sur les données journalières ?
