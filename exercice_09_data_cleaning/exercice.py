"""Exercice 09 : nettoyage d'un fichier de prix brut. Voir enonce.md."""
from __future__ import annotations

import pandas as pd


def to_paris_date(timestamps: pd.Series) -> pd.Series:
    """Convertit des horodatages ISO 8601 à fuseaux mélangés en dates de Paris.

    Retour : Series datetime64 sans fuseau, normalisée à minuit.
    """
    raise NotImplementedError


def clean_prices(
    raw: pd.DataFrame, spike_threshold: float = 0.2, ffill_limit: int = 1
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Nettoie `raw` (colonnes timestamp, ticker, close).

    Retourne (wide, report) :
    - wide : index = dates de Paris triées, une colonne par ticker (ordre alphabétique) ;
    - report : {"duplicates", "missing", "non_positive", "spikes"} (nombres de lignes).
    ValueError si ffill_limit < 0. `raw` n'est pas modifié.
    """
    raise NotImplementedError
