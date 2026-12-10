"""Solution de référence — exercice 14 : espérance, variance, lois usuelles."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def dice_sum_distribution(n_dice: int, faces: int = 6) -> dict[int, Fraction]:
    """Loi exacte de la somme de n_dice dés équilibrés à `faces` faces (convolutions successives)."""
    if n_dice < 0 or faces < 1:
        raise ValueError("n_dice >= 0 et faces >= 1 requis")
    dist = {0: Fraction(1)}
    face_p = Fraction(1, faces)
    for _ in range(n_dice):
        new: dict[int, Fraction] = {}
        for total, p in dist.items():
            for f in range(1, faces + 1):
                new[total + f] = new.get(total + f, Fraction(0)) + p * face_p
        dist = new
    return dict(sorted(dist.items()))


def mean_and_variance(dist: dict[int, Fraction]) -> tuple[Fraction, Fraction]:
    """Espérance et variance exactes d'une loi discrète {valeur: proba}."""
    total = sum(dist.values(), Fraction(0))
    if total != 1:
        raise ValueError("les probabilités doivent sommer à 1")
    mean = sum((Fraction(x) * p for x, p in dist.items()), Fraction(0))
    var = sum(((x - mean) ** 2 * p for x, p in dist.items()), Fraction(0))
    return mean, var


def expected_max_of_dice(n_dice: int, faces: int = 6) -> Fraction:
    """E[max] de n_dice dés : somme sur k de P(max >= k)."""
    if n_dice < 1 or faces < 1:
        raise ValueError("n_dice >= 1 et faces >= 1 requis")
    return sum((1 - Fraction(k - 1, faces) ** n_dice for k in range(1, faces + 1)), Fraction(0))


def expected_flips_until(pattern: str) -> Fraction:
    """Nombre moyen de lancers d'une pièce équilibrée avant d'obtenir `pattern` (formule de Conway)."""
    if not pattern or set(pattern) - {"H", "T"}:
        raise ValueError("pattern doit être une chaîne non vide de H et T")
    m = len(pattern)
    return Fraction(sum(2**k for k in range(1, m + 1) if pattern[:k] == pattern[m - k :]))


def simulate_flips_until(pattern: str, n_sims: int, seed: int) -> float:
    """Moyenne empirique du nombre de lancers avant `pattern`."""
    if not pattern or set(pattern) - {"H", "T"} or n_sims < 1:
        raise ValueError("paramètres invalides")
    rng = np.random.default_rng(seed)
    target = int(pattern.replace("H", "1").replace("T", "0"), 2)
    mask = (1 << len(pattern)) - 1
    state = np.zeros(n_sims, dtype=np.int64)
    count = np.zeros(n_sims, dtype=np.int64)
    done = np.zeros(n_sims, dtype=bool)
    while not done.all():
        active = ~done
        bits = rng.integers(0, 2, active.sum())
        state[active] = ((state[active] << 1) | bits) & mask
        count[active] += 1
        done |= (count >= len(pattern)) & (state == target)
    return float(count.mean())


def lognormal_moments(mu: float, sigma: float) -> tuple[float, float]:
    """Espérance et variance de exp(X), X ~ N(mu, sigma^2)."""
    if sigma < 0:
        raise ValueError("sigma doit être positif")
    mean = math.exp(mu + sigma**2 / 2)
    var = math.expm1(sigma**2) * math.exp(2 * mu + sigma**2)
    return mean, var
