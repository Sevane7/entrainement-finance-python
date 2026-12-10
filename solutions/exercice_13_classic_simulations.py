"""Solution de référence — exercice 13 : problèmes classiques, exact vs simulation."""
from __future__ import annotations

import numpy as np


def birthday_exact(n: int, days: int = 365) -> float:
    """P(au moins deux personnes partagent un anniversaire) parmi n, jours équiprobables."""
    if n < 0 or days < 1:
        raise ValueError("n >= 0 et days >= 1 requis")
    if n > days:
        return 1.0
    p_distinct = 1.0
    for k in range(n):
        p_distinct *= (days - k) / days
    return 1.0 - p_distinct


def birthday_simulated(n: int, n_sims: int, seed: int, days: int = 365) -> float:
    """Estimation Monte Carlo de birthday_exact (vectorisée)."""
    if n < 0 or n_sims < 1 or days < 1:
        raise ValueError("paramètres invalides")
    if n < 2:
        return 0.0
    draws = np.sort(np.random.default_rng(seed).integers(0, days, size=(n_sims, n)), axis=1)
    return float(np.mean(np.any(draws[:, 1:] == draws[:, :-1], axis=1)))


def smallest_group_for(prob: float, days: int = 365) -> int:
    """Plus petit n tel que birthday_exact(n, days) >= prob."""
    if not 0 <= prob <= 1:
        raise ValueError("prob doit être dans [0, 1]")
    if prob == 1:
        # Certitude seulement au-delà de `days` (pigeonhole) ; en flottant, 1 - p
        # s'arrondit à 1.0 bien avant (dès n = 153 pour 365 jours).
        return days + 1
    n = 0
    while birthday_exact(n, days) < prob:
        n += 1
    return n


def monty_hall_simulated(n_sims: int, switch: bool, seed: int, n_doors: int = 3) -> float:
    """Probabilité de gain simulée ; l'hôte ouvre une porte perdante non choisie, le joueur change au hasard s'il switch."""
    if n_doors < 3 or n_sims < 1:
        raise ValueError("n_doors >= 3 et n_sims >= 1 requis")
    rng = np.random.default_rng(seed)
    car = rng.integers(0, n_doors, n_sims)
    pick = rng.integers(0, n_doors, n_sims)
    if not switch:
        return float(np.mean(car == pick))
    # Après ouverture d'une porte perdante, il reste n_doors - 2 portes fermées non choisies ;
    # si la voiture n'est pas derrière le choix initial, elle est parmi elles.
    new_pick_is_car = rng.integers(0, n_doors - 2, n_sims) == 0
    return float(np.mean((car != pick) & new_pick_is_car))


def gambler_ruin_exact(i: int, n: int, p: float) -> float:
    """P(atteindre n avant 0) en partant de i, gain +1 avec proba p, perte -1 sinon. Stable pour n grand."""
    if not (0 <= i <= n and n >= 1 and 0 <= p <= 1):
        raise ValueError("paramètres invalides")
    if i in (0, n):
        return float(i == n)
    if p == 0:
        return 0.0
    if p == 1:
        return 1.0
    if abs(p - 0.5) < 1e-12:
        return i / n
    r = (1 - p) / p
    if r < 1:
        return float((1 - r**i) / (1 - r**n))
    # r > 1 : on divise par r^n pour éviter l'overflow.
    inv = 1 / r
    return float((inv ** (n - i) - inv**n) / (1 - inv**n))


def gambler_ruin_simulated(i: int, n: int, p: float, n_sims: int, seed: int) -> float:
    """Estimation Monte Carlo de gambler_ruin_exact (toutes les trajectoires avancent ensemble)."""
    if not (0 <= i <= n and n >= 1 and 0 <= p <= 1) or n_sims < 1:
        raise ValueError("paramètres invalides")
    rng = np.random.default_rng(seed)
    wealth = np.full(n_sims, i)
    active = (wealth > 0) & (wealth < n)
    while active.any():
        steps = np.where(rng.random(active.sum()) < p, 1, -1)
        wealth[active] += steps
        active = (wealth > 0) & (wealth < n)
    return float(np.mean(wealth == n))
