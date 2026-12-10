# Exercice 18 : trajectoires de mouvement brownien géométrique

**Niveau :** ★★ · **Temps cible :** 30 min

## Contexte
Le moteur de simulation du desk exotiques génère des trajectoires de sous-jacent sous le modèle de Black-Scholes. Un audit a relevé deux problèmes : des prix **négatifs** apparaissent quand le pas de temps est grossier, et l'espérance simulée ne correspond pas à la théorie. On vous demande de réécrire le générateur.

## Consigne
```python
def time_grid(maturity: float, n_steps: int) -> np.ndarray: ...
def gbm_paths(s0: float, mu: float, sigma: float, maturity: float, n_steps: int,
              n_paths: int, seed: int, antithetic: bool = False) -> np.ndarray: ...
def realized_volatility(paths: np.ndarray, dt: float) -> np.ndarray: ...
```
1. **`time_grid`** : grille régulière `0, dt, …, maturity` de `n_steps + 1` points. `maturity <= 0` ou `n_steps < 1` : `ValueError`.
2. **`gbm_paths`** : `n_paths` trajectoires de `dS = μ S dt + σ S dW`, dans un tableau `(n_paths, n_steps + 1)` dont la colonne 0 vaut `s0`. La simulation doit être **sans biais quel que soit le pas** : une loi de `S_T` identique avec 1 pas ou 100 pas, et des prix toujours strictement positifs.
   - Les chocs sont tirés avec `np.random.default_rng(seed)`.
   - Avec `antithetic=True`, la seconde moitié des trajectoires reprend les chocs de la première moitié, de signe opposé. `n_paths` doit alors être pair.
   - Lève `ValueError` si `s0 <= 0`, `sigma < 0`, `n_paths < 1`, ainsi que dans les cas de `time_grid`.
3. **`realized_volatility`** : volatilité annualisée de chaque trajectoire, calculée à partir de l'écart-type (ddof = 1) de ses log-rendements. Moins de 2 rendements, ou `dt <= 0` : `ValueError`.

## Contraintes
- numpy uniquement, **aucune boucle** sur les pas de temps ni sur les trajectoires.
- Tolérances : moyenne de `S_T` à moins de 4 erreurs-types de la théorie, médiane à 0,5 % près.

## Exemples
```
gbm_paths(100, 0.08, 0.25, 2.0, 50, 1000, seed=0).shape  -> (1000, 51)
Moyenne de S_T sur 400 000 trajectoires                 -> ≈ 100 · e^(0.08·2) = 117.35
Médiane de S_T                                          -> ≈ 100 · e^((0.08 - 0.25²/2)·2) = 110.11
```

## Pistes de réflexion
- Appliquez le lemme d'Itô à `log S` : quel est son drift ? Pourquoi n'est-ce pas `μ` ?
- Avec σ = 150 % et un seul pas d'un an, que donne `S (1 + μ dt + σ √dt Z)` quand `Z = −1` ?
- Pourquoi la moyenne et la médiane de `S_T` diffèrent-elles ? Laquelle intervient dans le prix d'une option ?
- Avec `np.cumsum`, comment construire toutes les trajectoires d'un coup ?
