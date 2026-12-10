# Exercice 24 : convergence de l'arbre CRR vers Black-Scholes

**Niveau :** ★★★ · **Temps cible :** 40 min

## Contexte
Le pricer d'options américaines du desk (l'arbre CRR de l'exercice 23) est lent : 5 000 pas par option. Le responsable des systèmes veut savoir combien de pas sont vraiment nécessaires et s'il existe une astuce pour converger plus vite. On mène l'étude sur des options européennes, où la réponse exacte est connue.

`bs_price` et `crr_price` (européen) sont **fournis** dans `exercice.py`.

## Consigne
```python
def crr_errors(s, k, maturity, r, sigma, steps, option="call") -> np.ndarray: ...
def convergence_order(steps, abs_errors) -> float: ...
def odd_even_average(s, k, maturity, r, sigma, n_steps, option="call") -> float: ...
def richardson_price(s, k, maturity, r, sigma, n_steps, option="call") -> float: ...
```
1. **`crr_errors`** : erreur **signée** `CRR(n) − BS` pour chaque `n` de `steps`.
2. **`convergence_order`** : l'exposant `b` de `|erreur| ≈ a · nᵇ`, par régression en log-log. Les erreurs peuvent être négatives. Moins de 2 points, longueurs différentes ou erreur nulle : `ValueError`.
3. **`odd_even_average`** : moyenne des prix CRR à `n` et à `n + 1` pas. `n_steps < 1` : `ValueError`.
4. **`richardson_price`** : combinez les prix lissés à `n` et à `2n` pas pour annuler le terme d'erreur dominant, en supposant qu'il est proportionnel à `1/n`.

Ensuite, **à l'écrit** (en commentaire ou à voix haute, comme en entretien) : combien de pas faut-il pour une erreur inférieure à 0,1 centime sur l'option à la monnaie ? Et avec Richardson ?

## Contraintes
- numpy uniquement.
- Tolérances : ordre de convergence `−1 ± 0,05` pour CRR à la monnaie, `−2 ± 0,2` après Richardson. Erreur de Richardson inférieure à `1e-4` dès `n = 100`.

## Exemples
```
crr_errors(100, 100, 1, 0.05, 0.2, [100, 101])  -> [-0.0200, +0.0174]   # signe alterné
odd_even_average(100, 100, 1, 0.05, 0.2, 100)   -> erreur ≈ -0.0013
richardson_price(100, 100, 1, 0.05, 0.2, 100)   -> erreur ≈ 3e-5
```

## Pistes de réflexion
- Pourquoi l'erreur change-t-elle de signe entre `n` pair et `n` impair quand `K = S` ? Où tombe le strike par rapport aux nœuds terminaux ?
- Si `C(n) ≈ C* + a/n`, quelle combinaison de `C(n)` et `C(2n)` élimine `a` ?
- Pourquoi la même astuce marche-t-elle mal pour `K = 110` ? Tracez l'erreur en fonction de `n` pour le voir.
- Quelles variantes d'arbre corrigent ce problème ? (Leisen-Reimer, arbre centré sur le strike)
