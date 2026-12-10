"""Solution de référence — exercice 11 : jointures temporelles trades / cotations."""
from __future__ import annotations

import numpy as np
import pandas as pd


def attach_quotes(trades: pd.DataFrame, quotes: pd.DataFrame, tolerance: str = "10s") -> pd.DataFrame:
    """Associe à chaque trade la dernière cotation valide du même titre, strictement antérieure et non périmée."""
    valid = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])]
    q = valid.assign(quote_time=valid["timestamp"]).sort_values("timestamp", kind="stable")
    t = trades.assign(_pos=np.arange(len(trades))).sort_values("timestamp", kind="stable")
    merged = pd.merge_asof(
        t,
        q[["timestamp", "ticker", "bid", "ask", "quote_time"]],
        on="timestamp",
        by="ticker",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(tolerance),
    )
    merged["mid"] = (merged["bid"] + merged["ask"]) / 2
    merged = merged.sort_values("_pos").drop(columns="_pos")
    merged.index = trades.index
    return merged


def trade_sign(enriched: pd.DataFrame, rel_tol: float = 1e-9) -> pd.Series:
    """+1 si prix > mid (achat initié), -1 si prix < mid, 0 au mid (à rel_tol près) ou sans cotation."""
    diff = enriched["price"] - enriched["mid"]
    at_mid = diff.abs() <= rel_tol * enriched["mid"].abs()
    sign = np.sign(diff).where(~at_mid, 0.0).fillna(0.0)
    return sign.astype(int)


def effective_spread_bps(enriched: pd.DataFrame) -> pd.Series:
    """Spread effectif moyen par titre, en points de base : moyenne de 2 |prix - mid| / mid x 1e4."""
    spread = 2 * (enriched["price"] - enriched["mid"]).abs() / enriched["mid"] * 1e4
    return spread.groupby(enriched["ticker"]).mean().sort_index()
