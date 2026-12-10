# Exercice 16 : tests d'hypothèse sur les rendements

**Niveau :** ★★★ · **Temps cible :** 45 min

## Contexte
En entretien quant, on vous demande souvent de **réimplémenter** un test statistique plutôt que d'appeler une boîte noire, puis d'interpréter son résultat sur de vraies données : les rendements du S&P 500 ont-ils une espérance non nulle ? Sont-ils gaussiens, comme le suppose Black-Scholes ?

Les données sont réelles : `data/closes.csv`, clôtures du S&P 500 et de l'EUR/USD de 2010 à 2024, téléchargées une fois avec yfinance par `data/download_data.py`. Les deux marchés n'ont **pas le même calendrier** : chaque colonne contient des NaN les jours où son marché est fermé.

## Consigne
```python
def log_returns_by_column(closes: pd.DataFrame) -> dict[str, np.ndarray]: ...
def t_test_mean(returns: np.ndarray, mu0: float = 0.0) -> tuple[float, float]: ...
def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]: ...
def ks_test_normal(returns: np.ndarray) -> tuple[float, float]: ...
```
1. **`log_returns_by_column`** : log-rendements de chaque colonne, calculés d'une date de cotation de ce marché à la suivante. Le jour férié d'un marché ne doit produire ni NaN, ni rendement nul artificiel.
2. **`t_test_mean`** : test de Student **bilatéral** de H0 : E[r] = `mu0`. Renvoie `(t, p_value)`.
3. **`welch_t_test`** : test **bilatéral** d'égalité des moyennes de deux échantillons de tailles et de variances différentes. Renvoie `(t, ddl, p_value)`.
4. **`ks_test_normal`** : standardisez les rendements avec leur moyenne et leur écart-type empiriques (ddof = 1), puis calculez la statistique D de Kolmogorov-Smirnov contre N(0, 1) et sa p-value exacte. Renvoie `(D, p_value)`.

Pour les trois tests, les NaN sont ignorés. Moins de 2 observations, ou un échantillon constant : `ValueError`.

## Contraintes
- numpy et `scipy.stats` **uniquement pour les lois** (`stats.t`, `stats.norm`, `stats.kstwo`). Les fonctions toutes faites `ttest_1samp`, `ttest_ind` et `kstest` sont **interdites** (vérifié par les tests, qui les utilisent comme référence).
- Tolérances : `rel = 1e-10` sur les statistiques, `rel = 1e-8` sur les p-values du t-test.

## Exemples
```
x = np.random.default_rng(0).normal(3, 2, 400)
ks_test_normal(x)                  -> (D ≈ 0.03, p ≈ 0.8)   # gaussien : on ne rejette pas
ks_test_normal(rendements S&P 500) -> (D ≈ 0.10, p < 1e-30) # queues épaisses
```

## Pistes de réflexion
- La fonction de répartition empirique est une fonction en escalier : où, par rapport à chaque marche, l'écart avec la loi normale peut-il être maximal ?
- Combien de degrés de liberté pour le test de Welch ? Que se passe-t-il si l'on suppose les variances égales alors qu'un échantillon est 4 fois plus volatil ?
- Les p-values du KS sont-elles exactes lorsque la moyenne et l'écart-type ont été estimés sur le même échantillon ? (Cherchez « test de Lilliefors ».)
- Sur 15 ans d'un marché très haussier, le drift journalier n'est significatif qu'à 5 %, pas à 1 %. Qu'est-ce que cela dit de la difficulté d'estimer une espérance de rendement, comparée à une volatilité ?
