"""Exercice 23 : arbre binomial de Cox-Ross-Rubinstein. Voir enonce.md."""
from __future__ import annotations


def crr_price(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int,
    option: str = "call", american: bool = False, q: float = 0.0,
) -> float:
    """Prix d'un call ou d'un put, européen ou américain, par arbre CRR à n_steps pas.

    ValueError si paramètres invalides ou si la probabilité risque-neutre sort de ]0, 1[.
    """
    raise NotImplementedError


def crr_delta_gamma(
    s: float, k: float, maturity: float, r: float, sigma: float, n_steps: int,
    option: str = "call", american: bool = False, q: float = 0.0,
) -> tuple[float, float]:
    """Delta et gamma lus dans les premiers nœuds de l'arbre. ValueError si n_steps < 2."""
    raise NotImplementedError
