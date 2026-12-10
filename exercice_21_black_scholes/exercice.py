"""Exercice 21 : Black-Scholes : prix, grecques, parité call-put. Voir enonce.md."""
from __future__ import annotations


def bs_price(s: float, k: float, maturity: float, r: float, sigma: float, option: str = "call", q: float = 0.0) -> float:
    """Prix Black-Scholes-Merton d'un call ou d'un put européen (dividende continu q).

    Gère maturity = 0 et sigma = 0. ValueError si s <= 0, k <= 0, maturity < 0, sigma < 0 ou option inconnue.
    """
    raise NotImplementedError


def bs_greeks(
    s: float, k: float, maturity: float, r: float, sigma: float, option: str = "call", q: float = 0.0
) -> dict[str, float]:
    """Grecques {"delta", "gamma", "vega", "theta", "rho"}.

    vega et rho pour une variation de 1.00 (100 %) ; theta par an, au sens dV/dt (temps qui passe).
    ValueError si maturity == 0 ou sigma == 0.
    """
    raise NotImplementedError


def put_call_parity_gap(
    call: float, put: float, s: float, k: float, maturity: float, r: float, q: float = 0.0
) -> float:
    """Écart à la parité call-put (0 en l'absence d'arbitrage ; > 0 si le call est trop cher)."""
    raise NotImplementedError
