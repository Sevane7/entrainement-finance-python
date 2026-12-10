# Exercice 11 : trades et cotations avec `merge_asof`

**Niveau :** ★★★ · **Temps cible :** 40 min

## Contexte
L'équipe TCA (*transaction cost analysis*) veut mesurer le coût réel des exécutions sur trois valeurs du CAC 40. Pour chaque trade, il faut retrouver la fourchette (bid/ask) **en vigueur au moment du trade**, sans jamais utiliser d'information postérieure, puis en déduire le sens du trade et le spread effectif.

Les données sont **simulées** par `data/make_data.py` (seed fixe) : une séance du 15/03/2024, environ 31 000 cotations dans `data/quotes.csv` et 7 800 trades dans `data/trades.csv`. Lisez-les avec `parse_dates=["timestamp"]`.

## Consigne
```python
def attach_quotes(trades: pd.DataFrame, quotes: pd.DataFrame, tolerance: str = "10s") -> pd.DataFrame: ...
def trade_sign(enriched: pd.DataFrame, rel_tol: float = 1e-9) -> pd.Series: ...
def effective_spread_bps(enriched: pd.DataFrame) -> pd.Series: ...
```
1. **`attach_quotes`** : ajoute à chaque trade les colonnes `bid`, `ask`, `mid` et `quote_time`. La cotation retenue est la dernière cotation **valide** du **même ticker**, **strictement antérieure** au trade et vieille d'au plus `tolerance`. Sinon, ces colonnes valent NaN ou NaT. Une cotation est invalide si `bid <= 0` ou `bid >= ask`. Le résultat garde l'ordre et l'index de `trades`, et les entrées ne sont pas modifiées.
2. **`trade_sign`** : `+1` si le prix est au-dessus du mid (achat initié), `-1` s'il est en dessous, et `0` s'il est au mid à `rel_tol` près en relatif, ou si le trade n'a pas de cotation. Renvoie une série d'entiers.
3. **`effective_spread_bps`** : moyenne, par ticker, de `2 × |prix − mid| / mid`, exprimée en points de base. Les trades sans cotation sont ignorés et la série est triée par ticker.

## Contraintes
- pandas et numpy. Aucune boucle Python sur les trades : 7 800 trades et 31 000 cotations doivent se traiter en moins d'une seconde.

## Exemples
```
Cotations A : 10:00:00 (9.9/10.1), 10:00:01 (9.8/10.2), 10:00:02 (10.0/10.0)
Trade A à 10:00:01 -> cotation de 10:00:00   (celle de 10:00:01 n'est pas strictement antérieure)
Trade A à 10:00:03 -> cotation de 10:00:01   (celle de 10:00:02 est bloquée : bid == ask)
trade_sign : prix 0.1 + 0.2, mid 0.3 -> 0
```

## Pistes de réflexion
- Que demande `merge_asof` sur l'ordre des lignes ? Comment le respecter sans perdre l'ordre d'origine ?
- Pourquoi une cotation horodatée au même instant que le trade est-elle suspecte ?
- Une cotation de 5 minutes représente-t-elle encore le marché ?
- Pourquoi `price == mid` ne suffit-il pas ?
