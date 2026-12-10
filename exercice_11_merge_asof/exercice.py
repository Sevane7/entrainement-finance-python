"""Exercice 11 : jointures temporelles trades / cotations (merge_asof). Voir enonce.md."""
from __future__ import annotations

import pandas as pd


def attach_quotes(trades: pd.DataFrame, quotes: pd.DataFrame, tolerance: str = "10s") -> pd.DataFrame:
    """Ajoute à chaque trade la cotation en vigueur : colonnes bid, ask, mid, quote_time.

    Cotation retenue : la dernière cotation valide du même ticker, strictement antérieure
    au trade et datant d'au plus `tolerance`. Sinon NaN / NaT.
    Ordre et index de `trades` conservés ; entrées non modifiées.
    """
    raise NotImplementedError


def trade_sign(enriched: pd.DataFrame, rel_tol: float = 1e-9) -> pd.Series:
    """Signe de chaque trade : +1 (prix > mid), -1 (prix < mid), 0 (au mid à rel_tol près, ou sans cotation)."""
    raise NotImplementedError


def effective_spread_bps(enriched: pd.DataFrame) -> pd.Series:
    """Spread effectif moyen par ticker en points de base, trié par ticker (trades sans cotation ignorés)."""
    raise NotImplementedError
