# Exercice 15 : bootstrap du Sharpe ratio

**Niveau :** ★★★ · **Temps cible :** 40 min

## Contexte
Un gérant présente au comité d'investissement une stratégie au Sharpe de 0,8 sur 8 ans. Le risk manager pose la question qui fâche : « Quel est l'intervalle de confiance ? » Les rendements de la stratégie sont légèrement autocorrélés (signaux de momentum, positions conservées plusieurs jours).

Pas de fichier de données : les tests simulent des rendements i.i.d. et autocorrélés (AR(1)) avec une seed fixe.

## Consigne
```python
def sharpe_ratio(returns: np.ndarray, rf_annual: float = 0.0, periods_per_year: int = 252) -> float: ...
def bootstrap_sharpe_ci(returns: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
                        block_size: int = 1, rf_annual: float = 0.0,
                        periods_per_year: int = 252) -> tuple[float, float]: ...
```
1. **`sharpe_ratio`** : Sharpe **annualisé** de rendements périodiques en excès du taux sans risque. `rf_annual` est un taux annuel, à ramener à la période. Écart-type avec `ddof = 1`. Les NaN sont ignorés. Renvoie NaN s'il reste moins de 2 observations ou si la volatilité est nulle.
2. **`bootstrap_sharpe_ci`** : intervalle de confiance **percentile** de niveau `1 − alpha`, obtenu par **bootstrap circulaire par blocs** :
   - chaque échantillon a la longueur de la série d'origine (NaN retirés) ;
   - il est construit en concaténant des blocs de `block_size` observations consécutives, qui démarrent à des positions aléatoires ;
   - un bloc qui dépasse la fin de la série reprend au début ;
   - `block_size = 1` correspond au bootstrap i.i.d. classique ;
   - `np.random.default_rng(seed)` est utilisé, donc même seed, même intervalle.
   - Lève `ValueError` si `alpha` n'est pas dans ]0, 1[, si `n_boot < 1`, si `block_size` n'est pas dans [1, T] ou s'il y a moins de 2 observations.

## Contraintes
- numpy uniquement, bootstrap **vectorisé** : 5 000 rééchantillonnages de 2 500 rendements en moins de 3 s.
- Tolérance des tests : largeur de l'intervalle à ±15 % de la largeur asymptotique, pour des rendements i.i.d.

## Exemples
```
r = np.random.default_rng(42).normal(0.0005, 0.01, 2000)   # Sharpe théorique : 0.79
sharpe_ratio(r)                                  -> -0.08   (oui : 8 ans de données, et le signe est faux)
bootstrap_sharpe_ci(r, n_boot=4000, seed=2)      -> environ (-0.76, 0.59)
```

## Pistes de réflexion
- Avec un Sharpe de 0,8 sur 8 ans, peut-on rejeter un Sharpe nul ? Combien d'années faudrait-il ?
- Que détruit le tirage d'observations isolées quand les rendements sont autocorrélés ? Dans quel sens se trompe l'intervalle ?
- Comment tirer `n_boot` échantillons d'un coup avec de l'indexation avancée, sans boucle sur les rééchantillonnages ?
- Pourquoi un intervalle à 80 % est-il forcément inclus dans l'intervalle à 95 % calculé avec la même seed ?
