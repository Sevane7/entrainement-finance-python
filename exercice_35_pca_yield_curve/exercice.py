"""Exercice 35 : PCA sur la courbe des taux. Voir enonce.md."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def yield_changes(yields: pd.DataFrame) -> pd.DataFrame:
    """Variations quotidiennes en points de base (taux fournis en %), lignes incomplètes retirées."""
    raise NotImplementedError


def fit_pca(changes: pd.DataFrame, n_components: int | None = None) -> PCA:
    """PCA scikit-learn ajustée sur les variations (centrées, non réduites). ValueError si NaN."""
    raise NotImplementedError


def aligned_components(pca: PCA, tenors: list[str]) -> pd.DataFrame:
    """Vecteurs propres en lignes (PC1, PC2, ...), colonnes = maturités, avec la convention de signe :

    PC1 : somme des coefficients > 0 ; PC2 : maturité la plus longue > la plus courte ;
    PC3 : maturité du milieu (indice len // 2) > moyenne des deux extrêmes.
    ValueError si le nombre de maturités ne correspond pas.
    """
    raise NotImplementedError


def n_components_for(pca: PCA, threshold: float) -> int:
    """Plus petit k tel que les k premières composantes expliquent au moins `threshold` de la variance.

    ValueError si threshold hors de ]0, 1] ou s'il n'est pas atteint.
    """
    raise NotImplementedError


def factor_scores(changes: pd.DataFrame, pca: PCA, components: pd.DataFrame) -> pd.DataFrame:
    """Variations centrées par la moyenne de la PCA, projetées sur les lignes de `components`."""
    raise NotImplementedError


def reconstruct(changes: pd.DataFrame, pca: PCA, k: int) -> pd.DataFrame:
    """Variations reconstruites avec les k premières composantes (moyenne rajoutée). ValueError si k hors bornes."""
    raise NotImplementedError
