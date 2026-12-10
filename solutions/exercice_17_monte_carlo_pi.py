"""Solution de référence — exercice 17 : estimation de pi et convergence en 1/sqrt(N)."""
from __future__ import annotations

import numpy as np

BATCH = 1_000_000


def estimate_pi_with_se(n: int, seed: int, batch_size: int = BATCH) -> tuple[float, float]:
    """Estimation de pi (quart de disque) et son erreur-type, par lots pour borner la mémoire."""
    if n < 2 or batch_size < 1:
        raise ValueError("n >= 2 et batch_size >= 1 requis")
    rng = np.random.default_rng(seed)
    hits = 0
    remaining = n
    while remaining:
        m = min(batch_size, remaining)
        xy = rng.random((m, 2))
        hits += int(np.count_nonzero((xy * xy).sum(axis=1) <= 1.0))
        remaining -= m
    p = hits / n
    se = 4 * np.sqrt(p * (1 - p) / (n - 1))  # écart-type ddof=1 d'une indicatrice / sqrt(n)
    return 4 * p, float(se)


def estimate_pi(n: int, seed: int) -> float:
    """Estimation de pi avec n points uniformes."""
    return estimate_pi_with_se(n, seed)[0]


def rmse_by_sample_size(ns: list[int], n_reps: int, seed: int) -> np.ndarray:
    """RMSE de l'estimateur pour chaque taille n, sur n_reps répétitions indépendantes."""
    if n_reps < 1:
        raise ValueError("n_reps >= 1 requis")
    seeds = np.random.SeedSequence(seed).spawn(len(ns) * n_reps)
    out = np.empty(len(ns))
    for i, n in enumerate(ns):
        errs = [estimate_pi(n, np.random.default_rng(seeds[i * n_reps + j]).integers(2**63)) - np.pi
                for j in range(n_reps)]
        out[i] = np.sqrt(np.mean(np.square(errs)))
    return out


def convergence_rate(ns: list[int], errors: np.ndarray) -> float:
    """Pente de la régression log(erreur) = a + b log(n) : on attend b ≈ -1/2."""
    if len(ns) < 2 or len(ns) != len(errors):
        raise ValueError("au moins 2 points de même longueur requis")
    slope, _ = np.polyfit(np.log(ns), np.log(errors), 1)
    return float(slope)
