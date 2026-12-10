# Exercice 14 : espérance et variance, calcul exact vs simulation

**Niveau :** ★★ · **Temps cible :** 45 min

## Contexte
Deuxième série de questions classiques en entretien de market making : des jeux de dés et de pièces, que l'on vous demande de *pricer* de tête, puis de vérifier par le code. On finit par la loi log-normale, qui est au cœur de Black-Scholes.

## Consigne
```python
def dice_sum_distribution(n_dice: int, faces: int = 6) -> dict[int, Fraction]: ...
def mean_and_variance(dist: dict[int, Fraction]) -> tuple[Fraction, Fraction]: ...
def expected_max_of_dice(n_dice: int, faces: int = 6) -> Fraction: ...
def expected_flips_until(pattern: str) -> Fraction: ...
def simulate_flips_until(pattern: str, n_sims: int, seed: int) -> float: ...
def lognormal_moments(mu: float, sigma: float) -> tuple[float, float]: ...
```
1. **`dice_sum_distribution`** : loi **exacte** (`fractions.Fraction`) de la somme de `n_dice` dés équilibrés, clés triées. Avec 0 dé, la somme vaut 0 à coup sûr. `n_dice < 0` : `ValueError`. Doit rester rapide pour 30 dés.
2. **`mean_and_variance`** : espérance et variance exactes d'une loi discrète `{valeur: proba}`. Si les probabilités ne somment pas à 1 : `ValueError`.
3. **`expected_max_of_dice`** : espérance exacte du plus grand de `n_dice` dés.
4. **`expected_flips_until`** : nombre moyen de lancers d'une pièce équilibrée jusqu'à la première apparition du motif (`"H"` pile, `"T"` face), par exemple `"HTH"`. Motif vide ou caractère invalide : `ValueError`. **`simulate_flips_until`** donne la même quantité par simulation.
5. **`lognormal_moments`** : espérance et variance de `exp(X)` quand `X ~ N(mu, sigma²)`. `sigma < 0` : `ValueError`. Le résultat doit rester précis quand `sigma` est minuscule (1e-8).

## Contraintes
- Python standard (`fractions`, `math`) pour les calculs exacts, numpy pour les simulations.
- Tolérances des tests : égalité **exacte** pour les `Fraction`, `rel = 0.03` pour les simulations de lancers.

## Exemples
```
dice_sum_distribution(2)[7]       -> Fraction(1, 6)
expected_max_of_dice(2)           -> Fraction(161, 36)
expected_flips_until("HT")        -> 4
expected_flips_until("HH")        -> 6
```

## Pistes de réflexion
- Pour n'importe quelle variable entière positive, comment exprimer l'espérance à partir des probabilités `P(M >= k)` ?
- Pourquoi attend-on plus longtemps « HH » que « HT », alors que les deux paires ont la même probabilité ? Pensez à ce qui se passe après un échec partiel.
- Comment écrire `exp(s²) − 1` sans perte de précision quand `s²` vaut 1e-16 ?
- Si `log(S_T)` est gaussien de moyenne `mu`, la moyenne de `S_T` vaut-elle `exp(mu)` ?
