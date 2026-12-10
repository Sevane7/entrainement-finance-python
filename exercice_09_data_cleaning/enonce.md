# Exercice 09 : nettoyage d'un fichier de prix

**Niveau :** ★★ · **Temps cible :** 45 min

## Contexte
Un stagiaire a concaténé des exports de trois fournisseurs de données (un européen, un américain, un japonais) pour un backtest sur MC.PA, AIR.PA et AAPL en 2023. Le fichier `data/raw_prices.csv` est inutilisable en l'état. Votre manager veut un tableau propre **et** un rapport qui chiffre les corrections, pour pouvoir les contester.

Les données sont **simulées** par `data/make_data.py` (seed fixe), pour que les défauts soient connus et vérifiables.

## Consigne
```python
def to_paris_date(timestamps: pd.Series) -> pd.Series: ...
def clean_prices(raw: pd.DataFrame, spike_threshold: float = 0.2,
                 ffill_limit: int = 1) -> tuple[pd.DataFrame, dict[str, int]]: ...
```
**`to_paris_date`** : les horodatages sont au format ISO 8601 avec des fuseaux différents. La date de référence d'une clôture est **sa date calendaire à Paris**. Renvoyez des dates sans fuseau, à minuit.

**`clean_prices`** applique les règles suivantes, dans cet ordre :
1. Normaliser les tickers : sans espaces superflus, en majuscules.
2. Doublons (même ticker, même date de Paris) : garder **la ligne qui apparaît en dernier dans le fichier**, car les fournisseurs envoient leurs corrections après coup.
3. Une clôture nulle ou négative devient NaN.
4. **Pic isolé** : une clôture devient NaN si le log-rendement depuis la clôture valide précédente du même titre dépasse `spike_threshold` en valeur absolue **et** si le log-rendement vers la clôture valide suivante le dépasse aussi, **en sens inverse**.
5. Passer au format large : index = dates triées (toutes les dates présentes dans le fichier), une colonne par ticker en ordre alphabétique.
6. Combler un trou en propageant la dernière valeur, sur au plus `ffill_limit` lignes consécutives (`0` : aucun remplissage). `ffill_limit < 0` : `ValueError`.

Le rapport compte des lignes : `duplicates` (lignes supprimées à l'étape 2), `missing` (clôtures déjà absentes après l'étape 2), `non_positive` (étape 3) et `spikes` (étape 4).

## Contraintes
- pandas et numpy. Pas de boucle Python sur les lignes.
- Ne modifiez pas `raw`.

## Exemples
```
to_paris_date(pd.Series(["2023-03-02 06:00:00+09:00"]))  -> 2023-03-01
clean_prices(pd.read_csv("data/raw_prices.csv"))[1]
-> {"duplicates": 12, "missing": 15, "non_positive": 6, "spikes": 5}
```

## Pistes de réflexion
- Que fait `pd.to_datetime` face à des formats et des fuseaux mélangés ? Que perd-on en tronquant la chaîne aux 10 premiers caractères ?
- Un filtre « |rendement| > 20 % » distingue-t-il une erreur de virgule d'un vrai krach après un profit warning ?
- Que se passe-t-il si vous propagez les valeurs **avant** de passer au format large ?
- Les jours fériés ne sont pas les mêmes à Paris et à New York : quelles lignes du tableau large sont alors incomplètes ?
