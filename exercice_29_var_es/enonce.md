# Exercice 29 : VaR et Expected Shortfall

**Niveau :** ★★★ · **Temps cible :** 50 min

## Contexte
Le département des risques calcule chaque jour la VaR et l'Expected Shortfall (ES) des portefeuilles. Le régulateur exige de vérifier a posteriori la qualité du modèle : en comptant les jours où la perte a dépassé la VaR de la veille (les « exceptions »). On applique ici trois méthodes au S&P 500 de 2005 à 2024, puis on teste la VaR historique.

## Données
`data/sp500.csv` : clôtures du S&P 500, téléchargées par `data/download_data.py` (yfinance). Les tests travaillent sur `close.pct_change().dropna()`.

## Consigne
```python
def historical_var(returns, alpha=0.99) -> float: ...
def historical_es(returns, alpha=0.99) -> float: ...
def parametric_var(returns, alpha=0.99) -> float: ...
def parametric_es(returns, alpha=0.99) -> float: ...
def monte_carlo_var_es(weights, mu, cov, alpha=0.99, horizon=1, n_sims=100_000, seed=0) -> tuple[float, float]: ...
def rolling_var_exceptions(returns, window=250, alpha=0.99) -> pd.DataFrame: ...
```
**Conventions communes à toutes les fonctions**
- `alpha` est un **niveau de confiance**, par exemple 0.99. `ValueError` s'il n'est pas dans `]0.5, 1[` : 0.01 est une erreur classique.
- La VaR et l'ES sont des **pertes exprimées en nombres positifs**. Les `NaN` sont ignorés. `ValueError` s'il ne reste aucun rendement.

1. **`historical_var`** : on trie les rendements, `r_(1)` étant le pire.
   - `VaR = −r_(k)`, avec `k = ⌈n (1 − alpha)⌉` et au moins 1. Avec 500 observations à 99 %, c'est la 5e pire perte.
2. **`historical_es`** : moyenne des `k` pires pertes, avec le même `k`.
3. **`parametric_var` / `parametric_es`** : formules gaussiennes, avec la moyenne et l'écart-type (`ddof=1`) de l'échantillon.
   - `VaR = −(μ + σ z_{1−α})`
   - `ES = −μ + σ φ(z_α) / (1 − α)`
4. **`monte_carlo_var_es`** : portefeuille de poids `weights`, dont les rendements d'actifs suivent `N(horizon·mu, horizon·cov)`. `mu` et `cov` sont journaliers.
   - Simuler `n_sims` scénarios avec `np.random.default_rng(seed)`, puis appliquer la convention historique.
   - Une matrice **semi-définie** positive, par exemple deux actifs parfaitement corrélés, doit être acceptée.
   - `ValueError` si les dimensions sont incohérentes, ou si la matrice n'est ni symétrique ni semi-définie positive.
5. **`rolling_var_exceptions`** : à chaque date `t` à partir de la position `window`, calculer la VaR historique sur les `window` rendements **précédents**.
   - Renvoyer un `DataFrame` indexé par ces dates, avec les colonnes `var` et `exception` (booléen : perte du jour `> var`).
   - `ValueError` s'il n'y a pas plus de `window` rendements.

## Contraintes
- NumPy, pandas, `scipy.stats.norm`. Pas de boucle Python sur les dates dans le backtest : 5 000 dates doivent passer en moins d'une seconde.
- Tolérances : `rel = 1e-12` sur les formules ; `rel = 1e-2` pour le Monte Carlo à 200 000 scénarios.

## Exemples
```
historical_var(sp500, 0.99) -> 0.0347     historical_es(sp500, 0.99) -> 0.0515
parametric_var(sp500, 0.99) -> 0.0277     (la gaussienne sous-estime de 20 %)
rolling_var_exceptions(sp500, 250, 0.99)["exception"].sum() -> 75   (48 attendues)
```

## Pistes de réflexion
- Avec 1 000 observations à 99 %, `1000 * (1 - 0.99)` vaut-il exactement 10 en flottant ?
- Pourquoi l'ES est-elle toujours au moins égale à la VaR ?
- Pourquoi la gaussienne est-elle plus prudente que l'historique à 95 % mais moins prudente à 99 % ?
- Pourquoi Cholesky échoue-t-il sur une matrice de covariance pourtant valide ?
- La VaR utilisée pour juger la perte du jour `t` peut-elle contenir le rendement de `t` ?
