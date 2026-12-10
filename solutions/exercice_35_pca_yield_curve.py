"""Solution de référence — exercice 35 : PCA sur la courbe des taux."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def yield_changes(yields: pd.DataFrame) -> pd.DataFrame:
    """Variations quotidiennes en points de base (taux en %), lignes incomplètes retirées.

    Une cotation manquante rend inutilisables les deux variations qui l'entourent : on ne bouche pas les trous.
    """
    return (yields.diff() * 100.0).dropna()


def fit_pca(changes: pd.DataFrame, n_components: int | None = None) -> PCA:
    """PCA scikit-learn sur les variations (centrées par PCA, PAS réduites : toutes sont en bp)."""
    if changes.isna().to_numpy().any():
        raise ValueError("valeurs manquantes")
    return PCA(n_components=n_components).fit(changes.to_numpy())


def aligned_components(pca: PCA, tenors: list[str]) -> pd.DataFrame:
    """Vecteurs propres (lignes PC1, PC2, ...) avec une convention de signe fixe.

    PC1 : somme des coefficients > 0 (niveau : tous les taux montent).
    PC2 : coefficient de la plus longue maturité > celui de la plus courte (pentification).
    PC3 : coefficient de la maturité du milieu > moyenne des deux extrêmes (bosse vers le haut).
    """
    comp = pca.components_.copy()
    if comp.shape[1] != len(tenors):
        raise ValueError("nombre de maturités incohérent")
    mid = len(tenors) // 2
    tests = [
        lambda v: v.sum(),
        lambda v: v[-1] - v[0],
        lambda v: v[mid] - 0.5 * (v[0] + v[-1]),
    ]
    for i, test in enumerate(tests[: comp.shape[0]]):
        if test(comp[i]) < 0:
            comp[i] = -comp[i]
    return pd.DataFrame(comp, index=[f"PC{i + 1}" for i in range(comp.shape[0])], columns=list(tenors))


def n_components_for(pca: PCA, threshold: float) -> int:
    """Plus petit k tel que les k premières composantes expliquent au moins `threshold` de la variance."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold dans ]0, 1]")
    cum = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(cum, threshold - 1e-12) + 1)
    if k > len(cum):
        raise ValueError("seuil non atteint avec les composantes disponibles")
    return k


def factor_scores(changes: pd.DataFrame, pca: PCA, components: pd.DataFrame) -> pd.DataFrame:
    """Scores des facteurs : variations centrées (moyenne de la PCA) projetées sur `components`."""
    centered = changes.to_numpy() - pca.mean_
    return pd.DataFrame(centered @ components.to_numpy().T, index=changes.index, columns=components.index)


def reconstruct(changes: pd.DataFrame, pca: PCA, k: int) -> pd.DataFrame:
    """Variations reconstruites avec les k premières composantes (moyenne rajoutée)."""
    if not 1 <= k <= pca.n_components_:
        raise ValueError("k hors bornes")
    comp = pca.components_[:k]
    centered = changes.to_numpy() - pca.mean_
    approx = centered @ comp.T @ comp + pca.mean_
    return pd.DataFrame(approx, index=changes.index, columns=changes.columns)
