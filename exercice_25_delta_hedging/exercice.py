"""Exercice 25 : delta-hedging simulé. Voir enonce.md."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


# --- Fourni : ne pas modifier (exercices 18 et 21) ---------------------------

def bs_call_price(s, k: float, tau, r: float, sigma: float):
    """Prix BS d'un call européen, vectorisé en s et tau (tau = temps restant, tau = 0 -> payoff)."""
    s = np.asarray(s, dtype=float)
    tau = np.asarray(tau, dtype=float)
    out = np.maximum(s - k, 0.0)
    live = np.broadcast_to(tau > 0, np.broadcast(s, tau).shape)
    if np.any(live):
        s_b, t_b = np.broadcast_arrays(s, tau)
        s_l, t_l = s_b[live], t_b[live]
        d1 = (np.log(s_l / k) + (r + 0.5 * sigma**2) * t_l) / (sigma * np.sqrt(t_l))
        d2 = d1 - sigma * np.sqrt(t_l)
        out = np.array(np.broadcast_to(out, s_b.shape), dtype=float)
        out[live] = s_l * norm.cdf(d1) - k * np.exp(-r * t_l) * norm.cdf(d2)
    return out if out.ndim else float(out)


def bs_call_delta(s, k: float, tau: float, r: float, sigma: float):
    """Delta BS d'un call européen, vectorisé en s (tau > 0 requis)."""
    if tau <= 0:
        raise ValueError("delta non défini à maturité")
    s = np.asarray(s, dtype=float)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * tau) / (sigma * math.sqrt(tau))
    return norm.cdf(d1)


def simulate_gbm(s0: float, mu: float, sigma: float, maturity: float, n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """Trajectoires GBM exactes (n_paths, n_steps + 1), colonne 0 = s0."""
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_inc = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
    return s0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_inc, axis=1)], axis=1))


# --- À écrire ----------------------------------------------------------------

def delta_hedge_pnl(
    paths: np.ndarray,
    k: float,
    r: float,
    sigma: float,
    maturity: float,
    premium: float | None = None,
) -> np.ndarray:
    """P&L final, en valeur à la date T, d'un vendeur de call couvert en delta.

    paths : (n_paths, n_steps + 1) ou (n_steps + 1,), colonne 0 = date 0, dernière colonne = T.
    Rebalancement à chaque date de la grille sauf T ; compte cash rémunéré (ou financé) au taux r.
    premium : prime encaissée en 0 ; par défaut le prix BS de chaque trajectoire avec `sigma`.
    Renvoie un tableau (n_paths,). ValueError si la grille a moins de 2 dates, si un prix est
    non fini ou <= 0, ou si k, sigma, maturity <= 0.
    """
    raise NotImplementedError


def hedging_error_by_frequency(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    maturity: float,
    frequencies: list[int],
    n_paths: int,
    seed: int,
    mu: float | None = None,
) -> dict[int, float]:
    """{n: écart-type (ddof=1) du P&L de couverture avec n rebalancements}.

    Trajectoires simulées une seule fois avec `simulate_gbm` (drift mu, r par défaut) sur la grille
    la plus fine, puis sous-échantillonnées. ValueError si une fréquence n'est pas un entier >= 1
    ou ne divise pas la plus grande.
    """
    raise NotImplementedError


def convergence_order(errors: dict[int, float]) -> float:
    """Pente de la régression de log(erreur) sur log(n). ValueError si moins de 2 points."""
    raise NotImplementedError
