# Exercice 02 : dictionnaires, `Counter`, regroupements

**Niveau :** ★ · **Temps cible :** 30 min

## Contexte
En fin de journée, le middle-office reçoit un export brut des exécutions du desk actions : la saisie a été faite à la main par plusieurs traders, et le format n'est pas homogène. Avant le rapprochement avec le broker, on vous demande un agrégat par valeur. Deux petits échauffements précèdent la question principale.

## Consigne
```python
def char_frequencies(text: str) -> dict[str, int]: ...
def group_anagrams(words: list[str]) -> list[list[str]]: ...
def group_trades_by_ticker(trades: list[dict]) -> dict[str, dict]: ...
```

1. **`char_frequencies`** : nombre d'occurrences de chaque lettre (y compris les lettres accentuées), sans tenir compte de la casse et en ignorant chiffres, espaces et ponctuation. Le dictionnaire est ordonné par fréquence décroissante, puis par ordre alphabétique.
2. **`group_anagrams`** : regroupe les mots qui sont anagrammes les uns des autres, sans tenir compte de la casse. Les groupes apparaissent dans l'ordre de leur premier mot, et chaque mot est conservé tel qu'il a été saisi.
3. **`group_trades_by_ticker`** : chaque trade est un dictionnaire `{"ticker", "side", "qty", "price"}`. Pour chaque valeur, renvoyez :
   - `net_qty` : quantité nette (achats positifs, ventes négatives) ;
   - `gross_qty` : volume total échangé ;
   - `vwap` : prix moyen pondéré par les volumes, calculé sur **tous** les trades ;
   - `n_trades` : nombre d'exécutions.

   Le dictionnaire renvoyé est trié par ticker. Une valeur de `side` inconnue, ou une quantité nulle ou négative, lève `ValueError`. La liste d'entrée ne doit pas être modifiée.

## Contraintes
- Python standard (`collections` autorisé). Pas de pandas.
- Complexité attendue : O(n) pour les fréquences et les trades, O(n·k log k) pour les anagrammes (k = longueur d'un mot).

## Exemples
```
char_frequencies("CAC 40, cac!")  -> {"c": 4, "a": 2}
group_anagrams(["Tea", "eat", "ATE", "tan"]) -> [["Tea", "eat", "ATE"], ["tan"]]

group_trades_by_ticker([
  {"ticker": "AAPL", "side": "BUY", "qty": 10, "price": 190.0},
  {"ticker": "aapl", "side": "BUY", "qty": 30, "price": 194.0},
])
-> {"AAPL": {"net_qty": 40, "gross_qty": 40, "vwap": 193.0, "n_trades": 2}}
```

## Pistes de réflexion
- Regardez attentivement les données d'exemple des tests : sont-elles toutes saisies de la même façon ?
- Quelle clé de dictionnaire est identique pour deux anagrammes ? Est-elle hachable ?
- Que doit valoir le VWAP d'un titre acheté puis entièrement revendu dans la journée ?
