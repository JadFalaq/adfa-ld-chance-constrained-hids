"""Matrices de features : une ligne par trace, une colonne par n-gramme retenu."""
from collections import Counter

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags, issparse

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


def discrete_mutual_information(X, y):
    """IM de chaque colonne avec y binaire, en nats, identique à mutual_info_classif(discrete_features=True).

    Calcul vectorisé sur les cases non nulles de la table de contingence, la valeur 0 étant déduite par complément.
    """
    X = csc_matrix(X)
    X.sum_duplicates()
    X.eliminate_zeros()
    y = np.asarray(y).astype(bool)
    n, d = X.shape
    p_pos = y.mean()
    columns = np.repeat(np.arange(d), np.diff(X.indptr))
    labels = y[X.indices].astype(np.int64)
    # Une ligne par triplet (colonne, valeur, classe).
    _, value_ids = np.unique(np.column_stack([columns, X.data]), axis=0, return_inverse=True)
    value_ids = value_ids.ravel()
    n_values = int(value_ids.max()) + 1 if len(value_ids) else 0
    value_total = np.bincount(value_ids, minlength=n_values).astype(float)
    value_pos = np.bincount(value_ids, weights=labels, minlength=n_values)
    value_column = np.zeros(n_values, dtype=np.int64)
    value_column[value_ids] = columns

    def term(count, total, class_total):
        with np.errstate(divide="ignore", invalid="ignore"):
            values = count / n * np.log(count * n / (total * class_total))
        return np.where(count > 0, values, 0.0)

    n_pos = p_pos * n
    n_neg = n - n_pos
    scores = np.bincount(
        value_column, weights=term(value_pos, value_total, n_pos) + term(value_total - value_pos, value_total, n_neg), minlength=d
    )
    zero_pos = n_pos - np.bincount(columns, weights=labels, minlength=d)
    zero_total = n - np.diff(X.indptr).astype(float)
    scores = scores + term(zero_pos, zero_total, n_pos) + term(zero_total - zero_pos, zero_total, n_neg)
    return np.maximum(scores, 0.0)


def permutation_null(X_train, y_binary, seed):
    """Renvoie (IM, maximum et moyenne de l'IM permutée, par colonne), sur 20 permutations des étiquettes."""
    y = np.asarray(y_binary)
    order = _canonical_order(X_train, y)
    X = csr_matrix(X_train)[order]
    y = y[order]
    scores = discrete_mutual_information(X, y)
    rng = np.random.default_rng(seed)
    permuted = np.vstack([discrete_mutual_information(X, rng.permutation(y)) for _ in range(N_PERMUTATIONS)])
    return scores, permuted.max(axis=0), permuted.mean(axis=0)


def select_top(scores, perm_max, perm_mean, K, allowed=None):
    """Éligible si l'IM dépasse le maximum de ses valeurs permutées ; K meilleurs scores IM - moyenne permutée.

    Égalités : plus petit indice. `allowed` restreint aux colonnes passant le filtre de support.
    """
    eligible = scores > perm_max
    if allowed is not None:
        eligible = eligible & allowed
    eligible = np.flatnonzero(eligible)
    corrected = scores[eligible] - perm_mean[eligible]
    return eligible[np.lexsort((eligible, -corrected))][:K]


def reduce_features(X_train, y_binary, K, seed):
    """Sélection par information mutuelle avec null de permutation par colonne, fonction pure du train fourni.

    Renvoie (indices, IM de toutes les colonnes, maximum permuté par colonne, K_eff), K_eff <= K.
    """
    scores, perm_max, perm_mean = permutation_null(X_train, y_binary, seed)
    indices = select_top(scores, perm_max, perm_mean, K)
    return indices, scores, perm_max, len(indices)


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
