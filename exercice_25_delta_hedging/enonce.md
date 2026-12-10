# Exercice 25 : delta-hedging simulé

**Niveau :** ★★★ · **Temps cible :** 50 min

## Contexte
Le desk vient de vendre un call à la monnaie au prix Black-Scholes et le couvre en delta. En théorie, la couverture continue réplique parfaitement l'option. En pratique, on rebalance un nombre fini de fois et la volatilité réalisée n'est pas celle du pricing. Le responsable du desk veut mesurer ces deux sources de P&L.

## Consigne
`bs_call_price`, `bs_call_delta` et `simulate_gbm` sont fournis dans `exercice.py`.
```python
def delta_hedge_pnl(paths, k, r, sigma, maturity, premium=None) -> np.ndarray: ...
def hedging_error_by_frequency(s0, k, r, sigma, maturity, frequencies, n_paths, seed, mu=None) -> dict[int, float]: ...
def convergence_order(errors: dict[int, float]) -> float: ...
```
1. **`delta_hedge_pnl`** : un vendeur de call encaisse `premium` en 0. Par défaut, c'est le prix BS calculé avec le spot de départ de chaque trajectoire.
   - À chaque date `t_0, …, t_{n−1}` de la grille, il ajuste sa position en actions au delta BS, calculé avec `sigma` et le temps restant. Le compte cash finance les achats d'actions et est capitalisé au taux `r` entre deux dates.
   - À `T`, il livre le payoff. Renvoyer le P&L final **en valeur à `T`** de chaque trajectoire, dans un tableau `(n_paths,)`.
   - Une trajectoire seule de forme `(n_steps + 1,)` est acceptée.
   - `ValueError` si la grille a moins de 2 dates, si un prix est non fini ou `<= 0`, ou si `k`, `sigma` ou `maturity` sont `<= 0`.
2. **`hedging_error_by_frequency`** : écart-type (`ddof=1`) du P&L pour chaque nombre de rebalancements de `frequencies`.
   - Les trajectoires sont simulées **une seule fois** avec `simulate_gbm(s0, mu, sigma, maturity, max(frequencies), n_paths, seed)`, avec `mu = r` par défaut. Chaque fréquence en est un sous-échantillon.
   - `ValueError` si une fréquence n'est pas un entier `>= 1` ou ne divise pas la plus grande.
3. **`convergence_order`** : pente de la régression de `log(erreur)` sur `log(n)`. `ValueError` avec moins de 2 points.

## Contraintes
- NumPy et SciPy. La boucle sur les dates est autorisée, mais pas la boucle sur les trajectoires : 20 000 trajectoires de 252 pas doivent passer en moins d'une seconde.
- Tolérances : `rel = 1e-12` sur les cas calculés à la main. Moyenne du P&L à `±0.03` près, sur 20 000 trajectoires.

## Exemples
```
hedging_error_by_frequency(100, 100, 0.05, 0.2, 1.0, [4, 12, 21, 63, 252], 20_000, seed=1)
  -> {4: 3.21, 12: 1.94, 21: 1.47, 63: 0.87, 252: 0.44}
convergence_order(ci-dessus) -> -0.48
P&L moyen, couverture à 20 % alors que la vol réalisée est de 30 % -> environ -3.96
```

## Pistes de réflexion
- Que vaut le compte cash juste après la première couverture ? Est-il positif ou négatif ?
- Pourquoi le drift réel `mu` du sous-jacent ne change-t-il presque pas le P&L moyen ?
- Faut-il calculer un delta à la date `T` ?
- Quel lien entre le P&L d'un vendeur couvert, son gamma et l'écart entre volatilité réalisée et volatilité implicite ?
