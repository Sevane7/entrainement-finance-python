# Exercice 34 : classification de direction, Pipeline, et pourquoi l'accuracy trompe

**Niveau :** ★★ · **Temps cible :** 45 min

## Contexte
Question d'entretien classique : « Votre modèle prédit la direction du S&P 500 avec 52,6 % d'accuracy. Est-ce bien ? » Pour y répondre, on construit le jeu de données sans regarder le futur, on entraîne une régression logistique dans un `Pipeline` avec une validation chronologique, puis on compare les métriques à des références simples.

## Données
`data/sp500.csv` : clôtures du S&P 500 de 2000 à 2024, téléchargées par `data/download_data.py` (yfinance).

## Consigne
```python
def make_direction_dataset(prices, lags=5, vol_window=20) -> tuple[pd.DataFrame, pd.Series, pd.Series]: ...
def build_classifier(C=1.0) -> Pipeline: ...
def walk_forward_proba(model, X, y, n_splits=5) -> pd.Series: ...
def evaluate(y_true, proba, threshold=0.5) -> dict[str, float]: ...
def strategy_returns(proba, fwd_return, threshold=0.5) -> pd.Series: ...
```
1. **`make_direction_dataset`** : chaque ligne `t` n'utilise que l'information connue à la clôture `t`.
   - `ret_1` est le log-rendement de `t−1` à `t`, `ret_2` celui de la veille, et ainsi de suite jusqu'à `ret_{lags}`.
   - `vol_{vol_window}` est l'écart-type (`ddof=1`) des `vol_window` derniers log-rendements, `t` inclus.
   - `y = 1` si le rendement de `t` à `t+1` est strictement positif, sinon 0. `fwd_return` est ce rendement simple.
   - Les lignes incomplètes sont retirées. Les trois objets renvoyés ont le même index.
   - `ValueError` si `lags < 1`, si `vol_window < 2`, ou si un prix est manquant ou `<= 0`.
2. **`build_classifier`** : `Pipeline` qui enchaîne `StandardScaler` puis `LogisticRegression(C=C)`. `ValueError` si `C <= 0`.
3. **`walk_forward_proba`** : probabilité de **hausse** prédite pour chaque pli de test de `TimeSeriesSplit(n_splits)`.
   - Le modèle est cloné et réentraîné sur chaque pli.
   - Renvoie une `Series` indexée par les dates de test.
4. **`evaluate`** : la prédiction est une hausse si `proba > threshold`, au sens strict. Calculer, sur les dates de `proba` :
   - `accuracy` ;
   - `baseline_accuracy`, l'accuracy d'un modèle qui prédit toujours la classe majoritaire ;
   - `balanced_accuracy` ;
   - `roc_auc` ;
   - `up_rate_predicted`, la part de hausses prédites.
5. **`strategy_returns`** : investi si `proba > threshold`, sinon en cash. Le rendement d'une ligne est la position multipliée par le `fwd_return` de **la même ligne**.

## Contraintes
- scikit-learn, pandas et NumPy.
- Tolérances : `1e-6` contre une validation écrite à la main, `1e-3` sur les métriques citées.

## Exemples
```
X, y, fwd = make_direction_dataset(prices) -> X : (6268, 6), y.mean() = 0.536
evaluate(y, walk_forward_proba(build_classifier(), X, y))
  -> accuracy 0.526, baseline_accuracy 0.545, balanced_accuracy 0.506, roc_auc 0.513
Sharpe de strategy_returns : 0.87   (buy-and-hold sur les mêmes dates : 0.51)
```

## Pistes de réflexion
- Que vaut l'accuracy d'un modèle qui répond toujours « hausse » ? Et si les hausses représentent 54 % des jours ?
- Que mesure l'AUC que l'accuracy ne mesure pas ?
- Un AUC de 0,999 en validation : bonne nouvelle ou bug ?
- `fwd_return` est déjà le rendement du lendemain : faut-il encore décaler la position ?
- Comment une stratégie peut-elle battre le buy-and-hold en Sharpe avec une accuracy plus faible ?
