# Exercice 20 : options asiatiques et à barrière

**Niveau :** ★★★ · **Temps cible :** 50 min

## Contexte
Un client corporate veut couvrir ses achats de pétrole sur l'année : le structureur lui propose un **call asiatique** sur la moyenne mensuelle, moins cher qu'un call vanille. Pour réduire encore la prime, il étudie une version **à barrière désactivante**. Il faut pricer les deux par Monte Carlo et expliquer au client l'écart avec les formules de manuel.

## Consigne
```python
def asian_call_mc(s0, k, r, sigma, maturity, n_steps, n_paths, seed,
                  average="arithmetic") -> tuple[float, float]: ...
def barrier_call_mc(s0, k, barrier, r, sigma, maturity, n_steps, n_paths, seed,
                    kind="down-and-out") -> tuple[float, float]: ...
```
Modèle de Black-Scholes sans dividende, simulation sous la mesure risque-neutre aux dates `t_i = i · maturity / n_steps`, `i = 1..n_steps`, avec `np.random.default_rng(seed)`. Chaque fonction renvoie `(prix, erreur_type)`.

1. **`asian_call_mc`** : payoff `max(A − K, 0)`, où `A` est la moyenne **arithmétique** ou **géométrique** des prix aux dates `t_1 … t_n`. Le prix initial `s0` n'entre pas dans la moyenne.
2. **`barrier_call_mc`** : call européen de strike `K`, activé (`…-in`) ou désactivé (`…-out`) si la barrière est touchée. La barrière est surveillée **aux dates discrètes** `t_0 … t_n`, `s0` compris. Elle est touchée si `S <= H` pour une barrière basse (`down`), ou si `S >= H` pour une barrière haute (`up`).

Paramètres invalides (type de moyenne ou de barrière inconnu, `n_steps < 1`, `n_paths < 2`, `sigma`, `s0`, `maturity` ou `barrier` non strictement positifs) : `ValueError`.

## Contraintes
- numpy uniquement, sans boucle sur les pas ni sur les trajectoires.
- Les tests comparent le prix de l'asiatique géométrique à sa formule fermée et le down-and-out à la formule à barrière continue, à 4 erreurs-types près.

## Exemples
```
asian_call_mc(100, 100, 0.03, 0.25, 1.0, 52, 100_000, seed=3)  -> (≈ 6.48, ≈ 0.03)
Call vanille Black-Scholes, mêmes paramètres                    -> 11.35
barrier_call_mc(80, 100, 85, ..., kind="down-and-out")          -> (0.0, 0.0)   # déjà désactivé
```

## Pistes de réflexion
- Pourquoi un asiatique est-il moins cher qu'un vanille ? Quelle est la volatilité « effective » de la moyenne ?
- In + Out = ? Sur les **mêmes** trajectoires, cette relation doit être exacte.
- Une barrière surveillée 12 fois par an désactive-t-elle plus ou moins souvent qu'une barrière surveillée en continu ? Dans quel sens le prix du knock-out est-il biaisé ?
- La moyenne géométrique de prix log-normaux est log-normale : comment s'en servir comme variable de contrôle pour l'asiatique arithmétique ?
