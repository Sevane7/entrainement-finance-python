"""Exercice 12 : pivot, MultiIndex, shift : calendrier des rendements et saisonnalité. Voir enonce.md."""
from __future__ import annotations

import pandas as pd


def monthly_returns_table(close: pd.Series) -> pd.DataFrame:
    """Tableau des rendements mensuels : index = année (int), colonnes = 1..12 puis "Annual".

    "Annual" = rendement composé des mois disponibles de l'année (NaN si aucun).
    """
    raise NotImplementedError


def to_long(table: pd.DataFrame) -> pd.Series:
    """Série des rendements mensuels à MultiIndex (year, month), sans la colonne "Annual" ni les NaN."""
    raise NotImplementedError


def seasonality(table: pd.DataFrame) -> pd.DataFrame:
    """Par mois calendaire (index 1..12) : colonnes mean, median, hit_ratio, count."""
    raise NotImplementedError


def forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    """Rendement des `horizon` séances suivantes, porté par la date de départ. ValueError si horizon < 1."""
    raise NotImplementedError


def weekday_effect(close: pd.Series) -> pd.Series:
    """Rendement journalier moyen par jour de réalisation, index "Monday".."Friday"."""
    raise NotImplementedError
