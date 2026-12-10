# Exercice 31 : coûts de transaction et turnover

**Niveau :** ★★★ · **Temps cible :** 45 min

## Contexte
Une stratégie systématique affiche un beau Sharpe brut, mais le desk d'exécution demande combien elle échange réellement, et à partir de quel coût par transaction elle ne gagne plus rien. Pour le savoir, il faut mesurer correctement le turnover. L'erreur fréquente consiste à oublier que les poids **dérivent** avec les prix entre deux rebalancements.

## Conventions
- `weights` : une ligne par date, une colonne par actif. La ligne `t` contient les poids **cibles** fixés à la clôture de `t`, qui portent sur le rendement du jour `t+1`.
- `returns` : rendements simples des actifs, avec le même index et les mêmes colonnes que `weights`.
- La part non investie, `1 − Σ poids`, est du cash à rendement nul. Les poids peuvent être négatifs (positions vendeuses).
- `ValueError` si les index ou les colonnes diffèrent, ou s'il y a des `NaN`.

## Consigne
```python
def portfolio_returns(weights, returns) -> pd.Series: ...
def drifted_weights(weights, returns) -> pd.DataFrame: ...
def turnover(weights, returns) -> pd.Series: ...
def net_returns(weights, returns, cost_bps) -> pd.Series: ...
def breakeven_cost_bps(weights, returns) -> float: ...
def rebalanced_weights(target, returns, rebalance_dates) -> pd.DataFrame: ...
```
1. **`portfolio_returns`** : rendement brut du jour `t`, égal à `Σ w_{t−1} · r_t`. Il vaut 0 à la première date.
2. **`drifted_weights`** : poids **juste avant** le rebalancement de la clôture `t`, c'est-à-dire les poids de `t−1` déformés par les rendements de `t`. La première ligne vaut 0, car le portefeuille part de 100 % cash.
3. **`turnover`** : `Σ |w_t − w̃_t|`, où `w̃_t` sont les poids dérivés. La constitution initiale compte.
4. **`net_returns`** : rendement brut du jour `t` moins `cost_bps × 10⁻⁴ × turnover_t`. `ValueError` si `cost_bps < 0`.
5. **`breakeven_cost_bps`** : coût en bps pour lequel le rendement net moyen est nul. Renvoie `inf` si le turnover est nul.
6. **`rebalanced_weights`** : chemin des poids détenus après chaque clôture, pour un portefeuille ramené à `target` aux dates `rebalance_dates` et laissé dériver entre deux.
   - La première date est toujours un rebalancement.
   - `ValueError` si `target` n'est pas indexé par les colonnes de `returns`.

## Contraintes
- pandas et NumPy. Les fonctions 1 à 5 sont sans boucle. Une boucle sur les dates est permise dans `rebalanced_weights`.
- Tolérance : `rel = 1e-12` sur les cas calculés à la main.

## Exemples
```
weights = [[.5, .5], [.5, .5], [1, 0]]   returns = [[0, 0], [.1, -.1], [0, .2]]
portfolio_returns -> [0, 0, 0.1]
drifted_weights   -> [[0, 0], [.55, .45], [.4545, .5455]]
turnover          -> [1.0, 0.1, 1.0909]
60/40 rééquilibré chaque jour : turnover annuel 1.32 ; chaque fin de mois : 0.29
```

## Pistes de réflexion
- Un 60/40 rééquilibré chaque jour garde des poids cibles constants : son turnover est-il nul ?
- Que devient le poids d'une action qui double quand le reste du portefeuille est en cash ?
- À quelle date est payé le coût de la transaction faite à la clôture de `t` ?
- Comment le turnover d'une stratégie long-short se compare-t-il à son exposition ?
