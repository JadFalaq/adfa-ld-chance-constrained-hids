"""Diagnostics sur les traces : similarité de Jaccard, composantes, sous-échantillonnage."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from hids.data import NORMAL_CLASS


def jaccard_matrix(X):
    """Jaccard entre toutes les lignes de X binarisée. Deux lignes vides valent 0 par convention."""
    binary = csr_matrix(X, dtype=bool).astype(np.int32)
    intersection = (binary @ binary.T).toarray().astype(np.float64)
    sizes = np.diag(intersection)
    union = sizes[:, None] + sizes[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def nearest_neighbour_similarity(similarity, mask):
    """Similarité maximale de chaque ligne parmi les colonnes où `mask` (lignes × colonnes) est vrai."""
    return np.where(mask, similarity, -np.inf).max(axis=1)


def similarity_components(similarity, tau):
    """Étiquettes des composantes du graphe reliant les paires de similarité >= tau."""
    return connected_components(csr_matrix(similarity >= tau), directed=False)[1]


def subsample_normals(train_index, is_normal, frac, rng):
    """Garde toutes les attaques et la fraction `frac` des normales, en tirage sans remise emboîté.

    Avec un même état de `rng`, une fraction plus petite est incluse dans une plus grande.
    """
    train_index = np.asarray(train_index)
    normals = train_index[is_normal[train_index]]
    attacks = train_index[~is_normal[train_index]]
    shuffled = rng.permutation(normals)
    kept = shuffled[: int(np.floor(frac * len(normals)))]
    return np.sort(np.concatenate([attacks, kept]))


def canonical_groups(meta, X, tau=0.9):
    """Groupe de chaque trace : dossier pour une attaque, composante de Jaccard >= tau pour une normale."""
    is_normal = (meta["classe"] == NORMAL_CLASS).to_numpy()
    groups = meta["dossier"].to_numpy(dtype=object).copy()
    labels = similarity_components(jaccard_matrix(X[is_normal]), tau)
    groups[is_normal] = [f"normal_{label}" for label in labels]
    return groups
