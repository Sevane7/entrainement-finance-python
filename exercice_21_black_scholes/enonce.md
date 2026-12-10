# Exercice 21 : Black-Scholes, grecques et parité call-put

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Premier jour au desk de dérivés actions : on vous demande de recoder le pricer de référence. Il servira à contrôler le système de risque, qui publie des grecques dans des conventions variées. Un test de parité call-put permettra aussi de repérer les cotations incohérentes.

## Consigne
```python
def bs_price(s, k, maturity, r, sigma, option="call", q=0.0) -> float: ...
def bs_greeks(s, k, maturity, r, sigma, option="call", q=0.0) -> dict[str, float]: ...
def put_call_parity_gap(call, put, s, k, maturity, r, q=0.0) -> float: ...
```
1. **`bs_price`** : prix d'un call ou d'un put européen dans le modèle de Black-Scholes-Merton, avec un taux de dividende continu `q`. Les cas limites `maturity = 0` et `sigma = 0` renvoient la bonne limite, sans division par zéro. Le prix doit aussi tendre continûment vers cette limite quand `sigma → 0`. Lève `ValueError` si `s <= 0`, `k <= 0`, `maturity < 0`, `sigma < 0` ou si le type d'option est inconnu.
2. **`bs_greeks`** : renvoie `{"delta", "gamma", "vega", "theta", "rho"}`. Conventions imposées :
   - `vega` et `rho` pour une variation de **1,00** (100 %) de la volatilité ou du taux ;
   - `theta` **par an**, au sens de la dérivée par rapport au **temps qui passe**.
   - `maturity == 0` ou `sigma == 0` : `ValueError`.
3. **`put_call_parity_gap`** : écart entre `C − P` et sa valeur sans arbitrage. Il est positif si le call est trop cher par rapport au put.

## Contraintes
- Python standard et `scipy.stats.norm`, pas de bibliothèque de pricing.
- Tolérances : `rel = 1e-12` sur les prix de référence. Les grecques sont comparées à des différences finies centrées, avec `rel` entre `1e-6` et `1e-3`.

## Exemples
```
bs_price(100, 100, 1.0, 0.05, 0.2, "call")  -> 10.450583572185565
bs_price(100, 100, 1.0, 0.05, 0.2, "put")   -> 5.573526022256971
bs_greeks(100, 100, 1.0, 0.05, 0.2)["vega"] -> 37.524...   (soit 0.375 par point de vol)
bs_price(100, 100, 1.0, 0.05, 0.0, "call")  -> 4.877...    (pas 0)
```

## Pistes de réflexion
- Quand la volatilité est nulle, le sous-jacent suit son forward de façon certaine : que vaut alors le call ?
- Le paramètre `maturity` est un temps **restant** : quel est le lien entre `∂V/∂T` et le theta qui fait perdre de l'argent à l'acheteur chaque nuit ?
- Les systèmes de risque publient souvent le vega « pour 1 % » et le theta « par jour » : comment passe-t-on d'une convention à l'autre ?
- Comment la parité call-put s'écrit-elle avec un dividende continu ?
