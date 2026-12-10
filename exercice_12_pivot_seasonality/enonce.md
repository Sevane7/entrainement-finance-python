# Exercice 12 : calendrier des rendements, saisonnalité, rendements futurs

**Niveau :** ★★ · **Temps cible :** 40 min

## Contexte
Un client institutionnel demande au vendeur si le dicton « *Sell in May and go away* » tient sur le S&P 500. Le vendeur vous demande le tableau classique des rendements mensuels (années × mois), des statistiques de saisonnalité, et la cible de rendement futur dont l'équipe quant a besoin pour ses modèles.

Les données sont réelles : `data/sp500_close.csv`, clôtures du S&P 500 de 1990 à fin 2024, téléchargées une fois avec yfinance par `data/download_data.py`.

## Consigne
```python
def monthly_returns_table(close: pd.Series) -> pd.DataFrame: ...
def to_long(table: pd.DataFrame) -> pd.Series: ...
def seasonality(table: pd.DataFrame) -> pd.DataFrame: ...
def forward_returns(close: pd.Series, horizon: int) -> pd.Series: ...
def weekday_effect(close: pd.Series) -> pd.Series: ...
```
1. **`monthly_returns_table`** : rendement d'un mois = dernière clôture du mois / dernière clôture du mois précédent − 1. Un mois sans données, ou dont le mois précédent n'a pas de données, vaut NaN. Le tableau a pour index les années (`int`) et pour colonnes les mois `1` à `12`, puis une colonne `"Annual"` : le rendement **composé** des mois disponibles (NaN s'il n'y en a aucun). L'entrée n'est pas forcément triée.
2. **`to_long`** : passe le tableau au format long, une série à MultiIndex `(year, month)`, sans la colonne `"Annual"` et sans NaN.
3. **`seasonality`** : pour chaque mois calendaire (index `1..12`), donne `mean`, `median`, `hit_ratio` (part des rendements strictement positifs) et `count`.
4. **`forward_returns`** : rendement des `horizon` séances suivantes, **porté par la date de départ** t. Les dernières dates valent NaN. `horizon < 1` : `ValueError`.
5. **`weekday_effect`** : rendement journalier moyen, regroupé selon le jour de la semaine **où le rendement est réalisé**. Index : `"Monday"` à `"Friday"`.

## Contraintes
- pandas et numpy, sans boucle Python sur les dates.
- Tolérances : `rel = 1e-10` pour les comparaisons sur le S&P 500.

## Exemples
```
Clôtures fin de mois : déc. 22 = 100, janv. 23 = 110, févr. 23 = 99, mars absent, avr. 23 = 108.9
table.loc[2023, [1, 2, 3, 4]]  -> [0.10, -0.10, NaN, NaN]
table.loc[2023, "Annual"]      -> -0.01
forward_returns([100, 110, 121], horizon=1) -> [0.10, 0.10, NaN]
```

## Pistes de réflexion
- Additionner des rendements mensuels donne-t-il le rendement annuel ?
- `shift(1)` ou `shift(-1)` : lequel regarde vers le futur ? Lequel introduirait un *look-ahead bias* utilisé comme variable explicative ?
- Le rendement du lundi est-il calculé entre vendredi et lundi, ou entre lundi et mardi ?
- `pivot` ou `pivot_table` : lequel ne pardonne pas les doublons, et est-ce une bonne chose ici ?
