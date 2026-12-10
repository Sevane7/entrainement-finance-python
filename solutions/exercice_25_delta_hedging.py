"""Solution de référence — exercice 25 : delta-hedging simulé."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


# --- Fourni dans le squelette -------------------------------------------------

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


# --- À écrire -----------------------------------------------------------------

def delta_hedge_pnl(
    paths: np.ndarray,
    k: float,
    r: float,
    sigma: float,
    maturity: float,
    premium: float | None = None,
) -> np.ndarray:
    """P&L final (en valeur à T) d'un vendeur de call qui couvre en delta à chaque date de la grille."""
    paths = np.asarray(paths, dtype=float)
    if paths.ndim == 1:
        paths = paths[None, :]
    if paths.ndim != 2 or paths.shape[1] < 2 or paths.shape[0] < 1:
        raise ValueError("paths doit être de forme (n_paths, n_steps + 1) avec n_steps >= 1")
    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError("prix finis et strictement positifs requis")
    if maturity <= 0 or sigma <= 0 or k <= 0:
        raise ValueError("maturity, sigma et k doivent être > 0")
    n_steps = paths.shape[1] - 1
    dt = maturity / n_steps
    growth = math.exp(r * dt)
    s0 = paths[:, 0]
    if premium is None:
        premium = bs_call_price(s0, k, maturity, r, sigma)
    cash = np.broadcast_to(np.asarray(premium, dtype=float), s0.shape).copy()
    delta = np.zeros_like(s0)
    for i in range(n_steps):
        s = paths[:, i]
        new_delta = bs_call_delta(s, k, maturity - i * dt, r, sigma)
        cash -= (new_delta - delta) * s
        delta = new_delta
        cash *= growth
    s_t = paths[:, -1]
    return cash + delta * s_t - np.maximum(s_t - k, 0.0)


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
    """Écart-type (ddof=1) du P&L de couverture pour chaque nombre de rebalancements.

    Toutes les fréquences sont évaluées sur les mêmes trajectoires, simulées sur la grille la plus fine.
    """
    if not frequencies or any(int(f) != f or f < 1 for f in frequencies):
        raise ValueError("fréquences entières >= 1 requises")
    n_max = max(frequencies)
    if any(n_max % f for f in frequencies):
        raise ValueError("chaque fréquence doit diviser la plus grande")
    drift = r if mu is None else mu
    paths = simulate_gbm(s0, drift, sigma, maturity, n_max, n_paths, seed)
    out = {}
    for f in frequencies:
        sub = paths[:, :: n_max // f]
        out[int(f)] = float(np.std(delta_hedge_pnl(sub, k, r, sigma, maturity), ddof=1))
    return out


def convergence_order(errors: dict[int, float]) -> float:
    """Pente de log(erreur) en fonction de log(n) (moindres carrés)."""
    if len(errors) < 2:
        raise ValueError("au moins deux points requis")
    n = np.array(sorted(errors), dtype=float)
    e = np.array([errors[int(x)] for x in n], dtype=float)
    if np.any(e <= 0):
        raise ValueError("erreurs strictement positives requises")
    return float(np.polyfit(np.log(n), np.log(e), 1)[0])
