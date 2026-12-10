# Exercice 01 : Fibonacci et complexité

**Niveau :** ★ · **Temps cible :** 25 min

## Contexte
Grand classique du premier entretien technique (desk quant, équipe strats). L'interlocuteur ne veut pas seulement le résultat : il veut voir si vous savez passer d'un algorithme exponentiel à un algorithme logarithmique, et justifier chaque complexité.

## Consigne
Avec la convention F(0) = 0 et F(1) = 1, écrivez quatre fonctions qui renvoient F(n) :

```python
def fib_recursive(n: int) -> int: ...   # récursion naïve
def fib_memo(n: int) -> int: ...        # récursion + mémoïsation
def fib_iterative(n: int) -> int: ...   # boucle, mémoire O(1)
def fib_matrix(n: int) -> int: ...      # exponentiation rapide de matrice 2x2
```

Pour chacune, notez en commentaire la complexité en temps et en mémoire.

Validation des entrées, identique pour les quatre fonctions :
- `n` qui n'est pas un `int` (y compris `2.0`) : `TypeError`
- `n < 0` : `ValueError`

## Contraintes
- Python standard uniquement (pas de numpy : vous verrez pourquoi).
- Le résultat doit être un `int` **exact**, même pour n = 200 000.
- `fib_memo` doit fonctionner pour n = 2000.
- `fib_matrix(200_000)` en moins de 2 secondes.

## Exemples
```
fib_iterative(10)  -> 55
fib_matrix(100)    -> 354224848179261915075
fib_recursive(-3)  -> ValueError
```

## Pistes de réflexion
- Combien d'appels fait `fib_recursive(30)` ? Quel rapport avec le nombre d'or ?
- Que se passe-t-il avec la pile d'appels quand on mémoïse « naïvement » pour un n de quelques milliers ?
- Que vaut `[[1,1],[1,0]]` à la puissance n ? Comment calculer x^n avec environ log2(n) multiplications ?
- Question bonus d'entretien : pourquoi la formule de Binet en flottants donne-t-elle un résultat faux pour n ≈ 80 ?
