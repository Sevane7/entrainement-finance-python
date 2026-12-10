# Exercice 27 : VWAP, TWAP, spread et déséquilibre du carnet

**Niveau :** ★★ · **Temps cible :** 45 min

## Contexte
Un client institutionnel a acheté 200 000 actions dans la journée et conteste la qualité d'exécution. Pour lui répondre, l'équipe d'exécution doit calculer les benchmarks standards (VWAP et TWAP de la séance), le spread moyen et le déséquilibre du carnet. Le jeu de données est la séance simulée d'une action du CAC 40.

## Données
Les données sont simulées par `data/make_data.py` (seed fixe) ; ce ne sont pas des données de marché réelles.
- **`quotes.csv`** : colonnes `ts, bid, ask, bid_size, ask_size`, triées par `ts`.
  - Plusieurs cotations peuvent avoir le même horodatage ; c'est alors la dernière qui compte.
- **`trades.csv`** : colonnes `ts, price, size, condition`.
  - `condition` est vide pour une transaction normale, `A` pour les fixings d'ouverture et de clôture, `X` pour une transaction annulée par la bourse.
- Lecture avec la fonction fournie `load_csv`.

## Consigne
```python
def vwap(trades, start=None, end=None, include_auctions=False) -> float: ...
def interval_vwap(trades, freq="30min", include_auctions=False) -> pd.Series: ...
def twap(quotes, start, end) -> float: ...
def time_weighted_spread_bps(quotes, start, end) -> float: ...
def book_imbalance(quotes) -> pd.Series: ...
def slippage_bps(exec_price, benchmark, side) -> float: ...
```
1. **`vwap`** : prix moyen pondéré par les volumes sur l'intervalle **semi-ouvert** `[start, end)`.
   - Les transactions `X` sont toujours exclues. Les fixings `A` sont exclus sauf si `include_auctions=True`.
   - Renvoie `NaN` s'il n'y a aucun volume.
2. **`interval_vwap`** : VWAP par tranche de `freq`, indexé par le début de la tranche. Une tranche sans transaction vaut `NaN`, pas 0.
3. **`twap`** : moyenne du mid `(bid + ask) / 2` pondérée par le **temps** sur `[start, end)`.
   - Une cotation est en vigueur de son horodatage jusqu'à la cotation suivante, ou jusqu'à `end`.
   - La cotation en vigueur à `start` est la dernière dont l'horodatage est `<= start`.
   - `ValueError` si aucune cotation n'est en vigueur à `start`, ou si `end <= start`.
4. **`time_weighted_spread_bps`** : spread relatif `(ask − bid) / mid × 10⁴`, avec la même pondération que le TWAP.
5. **`book_imbalance`** : `(bid_size − ask_size) / (bid_size + ask_size)` pour chaque cotation, ou `NaN` si les deux tailles sont nulles. Même index que `quotes`.
6. **`slippage_bps`** : écart entre le prix d'exécution et le benchmark en points de base.
   - Il est **positif quand l'exécution est défavorable** : acheter au-dessus du benchmark, ou vendre en dessous.
   - `ValueError` si `side` n'est pas `'buy'` ou `'sell'`, ou si un prix est `<= 0`.

## Contraintes
- pandas et NumPy. Pas de boucle Python sur les lignes.
- Tolérances : `rel = 1e-12` sur les petits cas calculés à la main. Le TWAP de la séance est comparé à un échantillonnage toutes les 100 ms, à `1e-3` près.

## Exemples
```
vwap(trades)                         -> 799.781
vwap(trades, include_auctions=True)  -> 797.424
twap(quotes, 09:00, 17:30)           -> 798.955   (moyenne simple des mids : 799.693)
time_weighted_spread_bps(quotes, 09:00, 17:30) -> 2.063
slippage_bps(101.0, 100.0, "buy")    -> 100.0
```

## Pistes de réflexion
- Pourquoi la moyenne simple des mids n'est-elle pas un TWAP ? Quelles périodes surpondère-t-elle ?
- Que faire de deux cotations publiées à la même milliseconde ?
- Le VWAP du client inclut-il les fixings ? Selon le cas, l'exécution peut paraître bonne ou mauvaise.
- Comment une seule transaction annulée de 5 000 titres à un prix aberrant peut-elle fausser le VWAP ?
