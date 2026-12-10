# Exercice 30 : croisement de moyennes mobiles, backtest sans look-ahead

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Un trader propose une stratégie « golden cross » sur le CAC 40 : être investi quand la moyenne mobile courte est au-dessus de la longue, rester en cash sinon. Avant d'y croire, on demande un backtest propre. Le piège classique est le **look-ahead** : utiliser le prix de clôture du jour pour décider d'une position censée rapporter le rendement de ce même jour.

## Données
`data/cac40.csv` : clôtures quotidiennes du CAC 40 de 2000 à 2024, téléchargées par `data/download_data.py` (yfinance).
- C'est un indice **prix**, hors dividendes, ce qui pénalise le buy-and-hold d'environ 3 % par an.
- Le cash ne rapporte rien.

## Consigne
```python
def crossover_signal(prices, short, long) -> pd.Series: ...
def strategy_returns(prices, signal) -> pd.Series: ...
def count_trades(signal) -> int: ...
def backtest(prices, short, long) -> pd.DataFrame: ...
def in_out_of_sample(prices, pairs, split) -> pd.DataFrame: ...
```
1. **`crossover_signal`** : signal décidé à la clôture du jour `t`.
   - Il vaut 1 si `SMA(short) > SMA(long)` strictement, sinon 0. Il vaut aussi 0 tant que la moyenne longue n'est pas définie.
   - `ValueError` si on n'a pas `1 <= short < long` avec des entiers, ou si un prix est manquant ou `<= 0`.
2. **`strategy_returns`** : rendement de la stratégie le jour `t`, égal à la position décidée la veille multipliée par le rendement simple du jour.
   - La première date vaut 0. L'index est celui de `prices`.
   - `ValueError` si les index diffèrent.
3. **`count_trades`** : nombre d'entrées et de sorties de position. On part sans position, donc un signal qui vaut 1 dès le départ compte pour une entrée.
4. **`backtest`** : `DataFrame` avec les colonnes, dans cet ordre :
   - `price` et `signal` ;
   - `position` : l'exposition détenue **pendant** la journée ;
   - `strategy_return` ;
   - `equity` et `buy_hold` : les richesses, qui partent de 1.
5. **`in_out_of_sample`** : Sharpe annualisé de chaque couple `(short, long)` avant `split` (`sharpe_in`) et à partir de `split` (`sharpe_out`).
   - Sharpe sans taux sans risque, avec `ddof=1` et `√252`.
   - L'index est un `MultiIndex` dont les niveaux s'appellent `short` et `long`.

## Contraintes
- pandas et NumPy, sans boucle sur les dates.
- Tolérances : `1e-12` sur les petits cas, `1e-3` sur les Sharpe.
- Un test choque le prix d'un jour et vérifie que la position de ce jour ne change pas.

## Exemples
```
crossover_signal(pd.Series([10, 11, 12, 11, 10, 9, 10, 12]), 2, 3) -> [0, 0, 1, 1, 0, 0, 0, 1]
backtest(cac, 50, 200)["equity"].iloc[-1]  -> 1.5025    (buy-and-hold : 1.2473)
count_trades(backtest(cac, 50, 200)["signal"]) -> 32
in_out_of_sample(cac, ..., "2013-01-01").loc[(20, 200)] -> sharpe_in 0.315, sharpe_out 0.177
```

## Pistes de réflexion
- Un signal calculé avec la clôture du jour `t` peut-il servir au rendement de `t−1` à `t` ?
- Avec look-ahead, le 5/20 affiche un Sharpe de 0,65. Que vaut-il sans ?
- Pour évaluer la période après `split`, faut-il recalculer les moyennes mobiles à partir de `split` ?
- Que vous apprend l'écart entre le meilleur couple in-sample et le meilleur out-of-sample ?
