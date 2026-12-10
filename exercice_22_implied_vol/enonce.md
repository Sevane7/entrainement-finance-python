# Exercice 22 : volatilité implicite

**Niveau :** ★★★ · **Temps cible :** 45 min

## Contexte
Chaque matin, le desk de volatilité reconstruit sa nappe de volatilité implicite à partir de milliers de prix d'options cotés. Certaines cotations sont aberrantes : prix sous l'intrinsèque, options très loin de la monnaie, maturités de quelques jours. Le solveur ne doit jamais planter, et surtout jamais renvoyer une volatilité fausse sans prévenir.

`bs_price` et `bs_vega` sont **fournis** dans `exercice.py` : c'est l'exercice 21.

## Consigne
```python
def price_bounds(s, k, maturity, r, option="call", q=0.0) -> tuple[float, float]: ...
def implied_vol_bisection(price, s, k, maturity, r, option="call", q=0.0,
                          lo=1e-8, hi=10.0, tol=1e-10, max_iter=200) -> float: ...
def implied_vol_newton(price, s, k, maturity, r, option="call", q=0.0,
                       sigma0=0.2, tol=1e-10, max_iter=50) -> float: ...
def implied_vol(price, s, k, maturity, r, option="call", q=0.0) -> float: ...
```
1. **`price_bounds`** : bornes de non-arbitrage `(inf, sup)` du prix d'un call ou d'un put européen, avec dividende continu.
2. Règles communes aux trois solveurs :
   - si le prix n'est pas dans `[inf, sup[` : `ValueError` (tolérance de `1e-12` sur la borne inférieure) ;
   - si `maturity <= 0` : `ValueError` ;
   - si le prix est égal à la borne inférieure, la volatilité implicite vaut `0.0`.
3. **`implied_vol_bisection`** : dichotomie entre `lo` et `hi`.
4. **`implied_vol_newton`** : Newton-Raphson à partir de `sigma0`. Lève `RuntimeError` si la vega devient inférieure à `1e-12`, si `sigma` sort de `]0, 10]`, ou si la convergence n'est pas atteinte en `max_iter` itérations. **Ne jamais renvoyer une valeur non convergée.**
5. **`implied_vol`** : solveur robuste, à précision `1e-6`, sur toute la grille des tests : strikes de 50 à 200, maturités de 1 semaine à 5 ans, volatilités de 5 % à 200 %. Utilisez Newton quand il est sûr, avec un point de départ bien choisi, et repliez-vous sur la dichotomie sinon.

## Contraintes
- Python standard et `scipy.stats.norm`. `scipy.optimize` est **interdit** : l'exercice consiste à écrire les solveurs.
- Tolérances : `abs = 1e-6` sur la volatilité retrouvée.

## Exemples
```
p = bs_price(100, 105, 0.5, 0.01, 0.27)
implied_vol_newton(p, 100, 105, 0.5, 0.01)       -> 0.27
implied_vol(5.0, 110, 100, 1.0, 0.05, "call")    -> ValueError   (intrinsèque actualisée ≈ 14.88)
implied_vol_newton(p_otm, 100, 180, 0.25, 0.02, sigma0=0.05) -> RuntimeError
```

## Pistes de réflexion
- Le prix est une fonction croissante de σ : qu'est-ce qui garantit la convergence de la dichotomie, et en combien d'itérations atteint-on `1e-10` ?
- Que vaut la vega d'une option très loin de la monnaie quand σ est petit ? Que fait alors un pas de Newton ?
- La fonction σ ↦ prix a un point d'inflexion. Pourquoi est-ce un bon point de départ pour Newton ? (Manaster-Koehler)
- Une volatilité implicite peut-elle être calculée pour une option dont le prix ne contient plus d'information (vega ≈ 0) ? Que doit afficher la nappe dans ce cas ?
