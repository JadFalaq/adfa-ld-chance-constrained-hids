"""Chaîne de prétraitement ajustée sur un seul jeu d'entraînement, réutilisable dans chaque pli."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from hids.features import permutation_null, select_top, transform_counts


def support_mask(X, minimum):
    """Colonnes non nulles dans au moins `minimum` traces de X."""
    return np.asarray((csr_matrix(X) != 0).sum(axis=0)).ravel() >= minimum


@dataclass
class Preprocessor:
    columns: np.ndarray
    transformation: str
    scale: np.ndarray | None

    def transform(self, X, totals):
        transformed = transform_counts(csr_matrix(X)[:, self.columns], self.transformation, totals).toarray()
        return transformed if self.scale is None else transformed / self.scale


def fit_preprocessor(X_train, y_binary, totals_train, K, transformation, standardize, min_support, seed, null=None):
    """Tout est ajusté sur X_train : filtre de support, sélection, standardisation.

    K=None garde toutes les colonnes passant le filtre (unigramme). `null` réutilise permutation_null de ce même
    X_train, car l'IM sur comptes bruts ne dépend pas de la transformation.
    """
    allowed = support_mask(X_train, min_support)
    if K is None:
        columns = np.flatnonzero(allowed)
    else:
        scores, perm_max, perm_mean = null if null is not None else permutation_null(X_train, y_binary, seed)
        columns = select_top(scores, perm_max, perm_mean, K, allowed)
    preprocessor = Preprocessor(columns, transformation, None)
    if standardize:
        spread = preprocessor.transform(X_train, totals_train).std(axis=0, ddof=1)
        preprocessor.scale = np.where(spread > 0, spread, 1.0)
    return preprocessor
