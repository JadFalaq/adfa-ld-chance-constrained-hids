"""Métriques discrètes sur les appels système et divergences entre distributions d'appels."""
import numpy as np
from rapidfuzz.distance import Levenshtein

from hids.features import permutation_null

LAPLACE_ALPHA = 1.0


def overlap(a, b):
    """Distance Overlap : 0 si les appels sont égaux, 1 sinon."""
    return 0.0 if a == b else 1.0


def class_given_call(counts_by_class, alpha=LAPLACE_ALPHA):
    """P(classe | appel) estimée sur le train. Entrée : appels × classes. Lissage de Laplace alpha."""
    counts = np.asarray(counts_by_class, dtype=float) + alpha
    return counts / counts.sum(axis=1, keepdims=True)


def vdm_matrix(conditional, q=1):
    """VDM : (Σ_c |P(c|a) - P(c|b)|^q)^(1/q). La racine q-ième en fait une distance pour q = 1 et 2."""
    differences = np.abs(conditional[:, None, :] - conditional[None, :, :])
    return (differences**q).sum(axis=2) ** (1 / q)


def information_weights(presence, y_binary, seed):
    """Poids par appel : I(appel ; classe) moins la moyenne de sa valeur permutée, tronqué à 0."""
    scores, _, perm_mean = permutation_null(presence, y_binary, seed)
    return np.maximum(scores - perm_mean, 0.0)


def weighted_edit_distance(a, b, substitution):
    """Distance d'édition, insertion et suppression de coût 1, substitution lue dans la matrice sur indices.

    Une ligne de programmation dynamique est vectorisée : cur[j] = min(base[j], cur[j-1] + 1) s'écrit par un
    minimum cumulé sur base[j] - j.
    """
    a, b = np.asarray(a), np.asarray(b)
    columns = np.arange(len(b) + 1, dtype=float)
    previous = columns.copy()
    for i, value in enumerate(a, start=1):
        base = np.empty(len(b) + 1)
        base[0] = i
        base[1:] = np.minimum(previous[1:] + 1, previous[:-1] + substitution[value, b])
        previous = np.minimum.accumulate(base - columns) + columns
    return float(previous[-1])


def unit_edit_distance(a, b):
    """Levenshtein à coûts unitaires, sur séquences ou chaînes."""
    return Levenshtein.distance(a, b)


def smooth(counts, alpha=LAPLACE_ALPHA):
    """Fréquences lissées, une ligne par trace."""
    counts = np.asarray(counts, dtype=float) + alpha
    return counts / counts.sum(axis=-1, keepdims=True)


def kl_divergence(p, q):
    return np.sum(p * (np.log(p) - np.log(q)), axis=-1)


def js_divergence(p, q):
    middle = (p + q) / 2
    return 0.5 * kl_divergence(p, middle) + 0.5 * kl_divergence(q, middle)


def hellinger(p, q):
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=-1))


def pairwise(function, P, Q=None):
    """Matrice des valeurs de function entre les lignes de P et de Q."""
    Q = P if Q is None else Q
    return function(P[:, None, :], Q[None, :, :])


def gram_spectrum(distances, gamma):
    """Plus petite et plus grande valeur propre de la partie symétrique de exp(-gamma d)."""
    gram = np.exp(-gamma * distances)
    eigenvalues = np.linalg.eigvalsh((gram + gram.T) / 2)
    return float(eigenvalues[0]), float(eigenvalues[-1])
