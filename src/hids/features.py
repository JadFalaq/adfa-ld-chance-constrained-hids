"""Matrices de features : une ligne par trace, une colonne par n-gramme retenu."""
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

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
