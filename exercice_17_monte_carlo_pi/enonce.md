# Exercice 17 : estimer π, et mesurer la vitesse de convergence

**Niveau :** ★ · **Temps cible :** 30 min

## Contexte
Avant de pricer des produits exotiques par Monte Carlo, le responsable de l'équipe quant veut vérifier que vous savez **quantifier l'erreur** d'une simulation, et pas seulement produire un nombre. Le classique : estimer π, puis montrer que l'erreur décroît en 1/√N.

## Consigne
```python
def estimate_pi_with_se(n: int, seed: int, batch_size: int = 1_000_000) -> tuple[float, float]: ...
def estimate_pi(n: int, seed: int) -> float: ...
def rmse_by_sample_size(ns: list[int], n_reps: int, seed: int) -> np.ndarray: ...
def convergence_rate(ns: list[int], errors: np.ndarray) -> float: ...
```
1. **`estimate_pi_with_se`** : tirez `n` points uniformes dans le carré unité et estimez π à partir de la proportion qui tombe dans le quart de disque. Renvoyez aussi l'**erreur-type** de l'estimation, calculée sur l'échantillon. La mémoire doit rester bornée même pour `n` = 20 millions : traitez les points par lots de `batch_size`. `n < 2` : `ValueError`.
2. **`estimate_pi`** : la même estimation, sans l'erreur-type.
3. **`rmse_by_sample_size`** : pour chaque `n` de `ns`, l'erreur quadratique moyenne par rapport à `np.pi` sur `n_reps` estimations **indépendantes**.
4. **`convergence_rate`** : l'exposant `b` de la loi `erreur ≈ a · nᵇ`, estimé par régression linéaire en log-log. Moins de 2 points, ou longueurs différentes : `ValueError`.

## Contraintes
- numpy uniquement, `np.random.default_rng(seed)` : même seed, même résultat.
- Pic mémoire inférieur à 80 Mo pour 20 millions de points (mesuré avec `tracemalloc`).
- Tolérances : l'estimation doit tomber à moins de 4 erreurs-types de π, et le RMSE à ±20 % de sa valeur théorique.

## Exemples
```
estimate_pi_with_se(1_000_000, seed=0)  -> (≈ 3.1416, ≈ 0.0016)
convergence_rate([10, 100, 1000], 3 / np.sqrt([10, 100, 1000]))  -> -0.5
```

## Pistes de réflexion
- L'indicatrice « le point est dans le disque » suit une loi de Bernoulli : quelle est sa variance ?
- Pour gagner une décimale de précision, par combien faut-il multiplier N ?
- Comment obtenir `n_reps` flux aléatoires vraiment indépendants à partir d'une seule seed ? (`SeedSequence.spawn`)
- Pourquoi est-il dangereux d'utiliser `seed, seed + 1, seed + 2…` avec certains générateurs ?
