"""Matrices de features : une ligne par trace, une colonne par n-gramme retenu."""
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, diags, issparse
from sklearn.feature_selection import mutual_info_classif

from hids.ngrams import ngrams_of, read_tokens


def matrix_from_counters(counters, features):
    """Matrice CSR des fréquences de `features` (n-grammes ordonnés) pour chaque Counter."""
    columns = {gram: j for j, gram in enumerate(features)}
    data, indices, indptr = [], [], [0]
    for counter in counters:
        row = sorted((columns[gram], count) for gram, count in counter.items() if gram in columns)
        indices.extend(j for j, _ in row)
        data.extend(count for _, count in row)
        indptr.append(len(indices))
    return csr_matrix(
        (np.array(data, dtype=np.int32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)),
        shape=(len(indptr) - 1, len(columns)),
    )


def build_matrix(paths, features, n):
    """Une ligne par trace : une trace de moins de n appels donne une ligne vide."""
    return matrix_from_counters((Counter(ngrams_of(read_tokens(p), n)) for p in paths), features)


TRANSFORMS = ("raw", "sqrt", "log1p", "relative")
N_PERMUTATIONS = 20
MI_QUANTILE = 95


def _canonical_order(X, y):
    """Ordre des lignes qui ne dépend que de leur contenu : les permutations n'en dépendent donc pas."""
    X = csr_matrix(X)
    X.sort_indices()
    keys = [
        (int(y[i]), tuple(X.indices[X.indptr[i]:X.indptr[i + 1]].tolist()), tuple(X.data[X.indptr[i]:X.indptr[i + 1]].tolist()))
        for i in range(X.shape[0])
    ]
    return sorted(range(X.shape[0]), key=keys.__getitem__)


def mutual_information_scores(X_train, y_binary, seed):
    """Renvoie (IM de chaque colonne, seuil) : seuil = quantile 95 % de l'IM sous étiquettes permutées,

    toutes colonnes et permutations confondues.
    """
    y = np.asarray(y_binary)
    order = _canonical_order(X_train, y)
    X = csr_matrix(X_train)[order]
    y = y[order]
    scores = mutual_info_classif(X, y, discrete_features=True, random_state=0, n_jobs=-1)
    rng = np.random.default_rng(seed)
    permuted = [
        mutual_info_classif(X, rng.permutation(y), discrete_features=True, random_state=0, n_jobs=-1)
        for _ in range(N_PERMUTATIONS)
    ]
    return scores, float(np.percentile(np.concatenate(permuted), MI_QUANTILE))


def select_top(scores, threshold, K):
    """Indices des K meilleures colonnes parmi celles dépassant le seuil. Égalités : plus petit indice."""
    eligible = np.flatnonzero(scores > threshold)
    ranked = eligible[np.lexsort((eligible, -scores[eligible]))]
    return ranked[:K]


def reduce_features(X_train, y_binary, K, seed):
    """Sélection par information mutuelle, fonction pure du train fourni, utilisable dans un pli.

    Renvoie (indices, valeurs d'IM de toutes les colonnes, seuil, K_eff), K_eff <= K.
    """
    scores, threshold = mutual_information_scores(X_train, y_binary, seed)
    indices = select_top(scores, threshold, K)
    return indices, scores, threshold, len(indices)


def transform_counts(X, kind, ngram_totals=None):
    """raw, sqrt, log1p, ou relative : comptes divisés par le nombre total de n-grammes de la trace, L - n + 1.

    Les zéros restent nuls : la matrice reste creuse.
    """
    X = csr_matrix(X, dtype=np.float64, copy=True) if not issparse(X) else X.tocsr().astype(np.float64, copy=True)
    if kind == "raw":
        return X
    if kind == "sqrt":
        X.data = np.sqrt(X.data)
        return X
    if kind == "log1p":
        X.data = np.log1p(X.data)
        return X
    if kind == "relative":
        if ngram_totals is None:
            raise ValueError("relative demande ngram_totals (L - n + 1 par trace)")
        totals = np.asarray(ngram_totals, dtype=float)
        if np.any(totals <= 0):
            raise ValueError("ngram_totals doit être strictement positif")
        return csr_matrix(diags(1 / totals) @ X)
    raise ValueError(f"Transformation inconnue : {kind!r} (attendues : {', '.join(TRANSFORMS)})")
