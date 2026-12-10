"""Exercice 17 : estimation de pi par Monte Carlo et vitesse de convergence. Voir enonce.md."""
from __future__ import annotations

import numpy as np


def estimate_pi_with_se(n: int, seed: int, batch_size: int = 1_000_000) -> tuple[float, float]:
    """Estime pi avec n points uniformes dans [0, 1]² ; retourne (estimation, erreur-type estimée).

    Mémoire bornée quel que soit n (traitement par lots). ValueError si n < 2.
    """
    raise NotImplementedError


def estimate_pi(n: int, seed: int) -> float:
    """Estimation de pi seule (même valeur que estimate_pi_with_se(n, seed)[0])."""
    raise NotImplementedError


def rmse_by_sample_size(ns: list[int], n_reps: int, seed: int) -> np.ndarray:
    """Erreur quadratique moyenne (vs np.pi) de l'estimateur pour chaque n, sur n_reps répétitions indépendantes."""
    raise NotImplementedError


def convergence_rate(ns: list[int], errors: np.ndarray) -> float:
    """Exposant b de la loi erreur ≈ a · n^b, estimé par régression log-log. ValueError si < 2 points."""
    raise NotImplementedError
