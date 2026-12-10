"""Solution de référence — exercice 19 : option européenne par Monte Carlo et réduction de variance."""
from __future__ import annotations

import numpy as np

METHODS = ("plain", "antithetic", "control")


def _payoff(st: np.ndarray, k: float, option: str) -> np.ndarray:
    if option == "call":
        return np.maximum(st - k, 0.0)
    if option == "put":
        return np.maximum(k - st, 0.0)
    raise ValueError("option doit valoir 'call' ou 'put'")


def mc_european(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    seed: int,
    option: str = "call",
    method: str = "plain",
) -> tuple[float, float]:
    """Prix Monte Carlo (mesure risque-neutre) et erreur-type, selon la méthode de réduction de variance."""
    if method not in METHODS:
        raise ValueError(f"method doit être dans {METHODS}")
    if s0 <= 0 or k <= 0 or sigma <= 0 or maturity <= 0 or n_paths < 2:
        raise ValueError("paramètres invalides")
    if method == "antithetic" and n_paths % 2:
        raise ValueError("n_paths doit être pair en mode antithétique")
    _payoff(np.array([s0]), k, option)  # valide `option` avant tout calcul

    rng = np.random.default_rng(seed)
    disc = np.exp(-r * maturity)
    drift = (r - 0.5 * sigma**2) * maturity
    vol = sigma * np.sqrt(maturity)

    if method == "antithetic":
        z = rng.standard_normal(n_paths // 2)
        y_plus = disc * _payoff(s0 * np.exp(drift + vol * z), k, option)
        y_minus = disc * _payoff(s0 * np.exp(drift - vol * z), k, option)
        samples = 0.5 * (y_plus + y_minus)  # paires i.i.d. : l'erreur-type se calcule sur elles
    else:
        st = s0 * np.exp(drift + vol * rng.standard_normal(n_paths))
        samples = disc * _payoff(st, k, option)
        if method == "control":
            x = disc * st  # E[x] = s0 sous la mesure risque-neutre
            b = np.cov(samples, x, ddof=1)[0, 1] / x.var(ddof=1)
            samples = samples - b * (x - s0)
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(samples.size))
