# Exercice 19 : option européenne par Monte Carlo, réduction de variance

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Avant de pricer des exotiques, le desk valide son moteur Monte Carlo sur des options vanilles, où le prix exact est connu. Le chef de desk ne regarde pas que le prix : il veut une **erreur-type honnête**, et des techniques qui la réduisent sans augmenter le nombre de tirages.

## Consigne
```python
def mc_european(s0: float, k: float, r: float, sigma: float, maturity: float, n_paths: int,
                seed: int, option: str = "call", method: str = "plain") -> tuple[float, float]: ...
```
Pricez un call ou un put européen dans le modèle de Black-Scholes (sans dividende) en simulant directement `S_T`. Renvoyez `(prix, erreur_type)`.

- `method="plain"` : estimateur Monte Carlo standard avec `n_paths` tirages.
- `method="antithetic"` : `n_paths / 2` chocs gaussiens et leurs opposés, soit `n_paths` trajectoires au total. `n_paths` doit être pair.
- `method="control"` : variable de contrôle = le sous-jacent à maturité, actualisé, dont l'espérance est connue. Le coefficient optimal est estimé sur l'échantillon.

`np.random.default_rng(seed)` est utilisé : même seed, même résultat. Lève `ValueError` si la méthode ou le type d'option est inconnu, si `n_paths < 2` ou si `s0`, `k`, `sigma` ou `maturity` ne sont pas strictement positifs.

## Contraintes
- numpy uniquement, sans boucle. Pas de formule de Black-Scholes dans votre code : les tests l'utilisent comme référence.
- Tolérances : le prix doit tomber à moins de 4 erreurs-types de Black-Scholes. L'erreur-type annoncée doit correspondre, à ±15 % près, à la dispersion réelle des prix observée sur 300 seeds.
- Efficacité attendue à nombre de tirages égal : l'erreur-type antithétique est au moins 15 % plus petite, celle avec contrôle au moins 40 % plus petite.

## Exemples
```
mc_european(100, 105, 0.03, 0.2, 1.0, 200_000, seed=1)                    -> (≈ 7.08, ≈ 0.028)
mc_european(100, 105, 0.03, 0.2, 1.0, 200_000, seed=1, method="control")  -> (≈ 7.11, ≈ 0.014)
```

## Pistes de réflexion
- Sous quelle mesure simule-t-on pour pricer ? Quel drift utiliser ?
- Avec les variables antithétiques, les `n_paths` tirages sont-ils indépendants ? Sur quelles quantités indépendantes calculer l'erreur-type ?
- Quelle variable, d'espérance connue sous la mesure risque-neutre, est très corrélée au payoff d'un call ?
- Pourquoi la variable de contrôle aide-t-elle beaucoup pour un call dans la monnaie et peu pour un call très en dehors ?
