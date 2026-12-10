"""Exercice 14 : espérance, variance, lois usuelles : calcul exact vs simulation. Voir enonce.md."""
from __future__ import annotations

from fractions import Fraction


def dice_sum_distribution(n_dice: int, faces: int = 6) -> dict[int, Fraction]:
    """Loi exacte {somme: probabilité} de n_dice dés équilibrés, clés triées. ValueError si n_dice < 0."""
    raise NotImplementedError


def mean_and_variance(dist: dict[int, Fraction]) -> tuple[Fraction, Fraction]:
    """Espérance et variance exactes d'une loi discrète. ValueError si les probabilités ne somment pas à 1."""
    raise NotImplementedError


def expected_max_of_dice(n_dice: int, faces: int = 6) -> Fraction:
    """Espérance exacte du maximum de n_dice dés équilibrés."""
    raise NotImplementedError


def expected_flips_until(pattern: str) -> Fraction:
    """Nombre moyen de lancers d'une pièce équilibrée jusqu'à la première apparition de `pattern` ("H"/"T")."""
    raise NotImplementedError


def simulate_flips_until(pattern: str, n_sims: int, seed: int) -> float:
    """Estimation Monte Carlo de expected_flips_until (np.random.default_rng(seed))."""
    raise NotImplementedError


def lognormal_moments(mu: float, sigma: float) -> tuple[float, float]:
    """Espérance et variance de exp(X) avec X ~ N(mu, sigma²). ValueError si sigma < 0."""
    raise NotImplementedError
