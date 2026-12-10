# Exercice 23 : arbre binomial CRR, options européennes et américaines

**Niveau :** ★★★ · **Temps cible :** 45 min

## Contexte
Les options sur actions individuelles cotées à Eurex sont **américaines**, et aucune formule fermée n'existe pour le put. Le desk utilise un arbre de Cox-Ross-Rubinstein. On vous demande de le recoder, de le valider sur les cas européens, puis d'en extraire les grecques.

## Consigne
```python
def crr_price(s, k, maturity, r, sigma, n_steps, option="call", american=False, q=0.0) -> float: ...
def crr_delta_gamma(s, k, maturity, r, sigma, n_steps, option="call",
                    american=False, q=0.0) -> tuple[float, float]: ...
```
1. **`crr_price`** : arbre recombinant à `n_steps` pas, avec un facteur de hausse `u = exp(σ √dt)`, un facteur de baisse `d = 1/u`, un dividende continu `q` et une probabilité risque-neutre à déterminer. Version européenne ou américaine, avec exercice possible à chaque nœud.
   - Si la probabilité risque-neutre n'est pas dans `]0, 1[` : `ValueError`. Le pas est trop grand et l'arbre admettrait un arbitrage.
   - Entrées invalides (`s`, `k`, `maturity` ou `sigma` non strictement positifs, `n_steps < 1`, type d'option inconnu) : `ValueError`.
2. **`crr_delta_gamma`** : delta et gamma calculés **à partir des nœuds de l'arbre** (étapes 1 et 2), sans recalculer d'arbre décalé. `n_steps < 2` : `ValueError`.

## Contraintes
- numpy, sans boucle sur les nœuds : une seule boucle sur les pas de temps, et des opérations vectorielles sur chaque tranche.
- 5 000 pas en moins de 2 s.
- Tolérances : `abs = 0.01` par rapport à Black-Scholes avec 2 000 pas, `abs = 1e-3` sur le put américain de référence.

## Exemples
```
crr_price(100, 100, 1.0, 0.05, 0.2, 2000, "call")                 -> ≈ 10.4496   (BS : 10.4506)
crr_price(100, 100, 1.0, 0.05, 0.2, 5000, "put", american=True)   -> ≈ 6.0902
crr_price(40, 100, 1.0, 0.05, 0.2, 300, "put", american=True)     -> 60.0        (exercice immédiat)
```

## Pistes de réflexion
- Pourquoi un call américain sur une action **sans dividende** vaut-il exactement le call européen ? L'arbre le retrouve-t-il au centime près ?
- La parité call-put est-elle vérifiée exactement dans l'arbre, quel que soit le nombre de pas ? Pourquoi ?
- Avec `σ = 1 %`, `r = 20 %` et un seul pas d'un an, que vaut la probabilité « risque-neutre » ? Quel arbitrage cela révèle-t-il ?
- Quelle mémoire faut-il réellement pour 5 000 pas : tout l'arbre, ou une seule tranche à la fois ?
