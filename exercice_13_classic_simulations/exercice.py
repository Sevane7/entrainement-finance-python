"""Exercice 13 : anniversaires, Monty Hall, ruine du joueur (exact vs simulation). Voir enonce.md."""
from __future__ import annotations


def birthday_exact(n: int, days: int = 365) -> float:
    """Probabilité qu'au moins deux personnes parmi n partagent un anniversaire. ValueError si n < 0."""
    raise NotImplementedError


def birthday_simulated(n: int, n_sims: int, seed: int, days: int = 365) -> float:
    """Estimation Monte Carlo (vectorisée, np.random.default_rng(seed)) de birthday_exact."""
    raise NotImplementedError


def smallest_group_for(prob: float, days: int = 365) -> int:
    """Plus petit n tel que la probabilité d'anniversaire commun soit >= prob. ValueError si prob hors [0, 1]."""
    raise NotImplementedError


def monty_hall_simulated(n_sims: int, switch: bool, seed: int, n_doors: int = 3) -> float:
    """Probabilité de gagner, simulée, en changeant (switch=True) ou non. ValueError si n_doors < 3."""
    raise NotImplementedError


def gambler_ruin_exact(i: int, n: int, p: float) -> float:
    """Probabilité d'atteindre n avant 0 en partant de i (pas +1 avec proba p, -1 sinon)."""
    raise NotImplementedError


def gambler_ruin_simulated(i: int, n: int, p: float, n_sims: int, seed: int) -> float:
    """Estimation Monte Carlo de gambler_ruin_exact."""
    raise NotImplementedError
