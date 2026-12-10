# Exercice 13 : anniversaires, Monty Hall, ruine du joueur

**Niveau :** ★★ · **Temps cible :** 45 min

## Contexte
Les entretiens de trading (prop shops, market making) commencent presque toujours par des « brainteasers » de probabilité. La méthode attendue : calculer la réponse exacte, la vérifier par simulation, et savoir dire si l'écart observé est normal.

## Consigne
```python
def birthday_exact(n: int, days: int = 365) -> float: ...
def birthday_simulated(n: int, n_sims: int, seed: int, days: int = 365) -> float: ...
def smallest_group_for(prob: float, days: int = 365) -> int: ...
def monty_hall_simulated(n_sims: int, switch: bool, seed: int, n_doors: int = 3) -> float: ...
def gambler_ruin_exact(i: int, n: int, p: float) -> float: ...
def gambler_ruin_simulated(i: int, n: int, p: float, n_sims: int, seed: int) -> float: ...
```
1. **Anniversaires** : la probabilité qu'au moins deux personnes parmi `n` aient le même anniversaire, avec `days` jours équiprobables. Calculez-la exactement, puis par simulation. `smallest_group_for(prob)` renvoie le plus petit groupe pour lequel cette probabilité atteint `prob`. Entrées hors domaine : `ValueError`.
2. **Monty Hall à `n_doors` portes** : une voiture et des chèvres. Le joueur choisit une porte. L'animateur, qui sait où est la voiture, ouvre **une** porte perdante parmi les autres. Si `switch`, le joueur prend au hasard une autre porte encore fermée. Renvoyez la probabilité de gain simulée. `n_doors < 3` : `ValueError`.
3. **Ruine du joueur** : le joueur part avec `i` €, gagne 1 € avec probabilité `p` et en perd 1 sinon. Il s'arrête à 0 € ou à `n` €. Renvoyez la probabilité d'atteindre `n` : la valeur exacte, puis une simulation. Paramètres hors domaine (`i` hors de `[0, n]`, `n < 1`, `p` hors de `[0, 1]`) : `ValueError`.

## Contraintes
- numpy et Python standard. Utilisez `np.random.default_rng(seed)` : même seed, même résultat.
- Simulations **vectorisées** : 200 000 groupes de 40 personnes en moins de 3 s.
- Les tests acceptent un écart de 4 erreurs-types autour de la valeur exacte.
- `gambler_ruin_exact` doit rester exact et fini pour `n = 5000`, et pour `p` aussi proche de 0,5 qu'on veut.

## Exemples
```
birthday_exact(23)               -> 0.5073
smallest_group_for(0.5)          -> 23
monty_hall_simulated(300_000, switch=True, seed=11)  -> ≈ 0.667
gambler_ruin_exact(5, 10, 0.5)   -> 0.5
```

## Pistes de réflexion
- Est-il plus simple de calculer la probabilité de l'événement ou celle de son complément ?
- Avec 4 portes, que gagne-t-on à changer ? Raisonnez en conditionnant sur le premier choix.
- La formule fermée de la ruine du joueur contient `r**n` : que vaut `1.5 ** 5000` en flottant ? Et `(1 - r**i) / (1 - r**n)` quand `r` vaut presque 1 ?
- Un résultat de simulation à 0,6655 pour une valeur exacte de 2/3 : est-ce un bug ? Combien vaut l'erreur-type ?
