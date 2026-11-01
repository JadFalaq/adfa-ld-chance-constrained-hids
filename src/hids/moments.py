"""Moments par classe, régularisation de Σ et diagnostics spectraux."""
import numpy as np
from scipy.sparse import issparse
from sklearn.covariance import ledoit_wolf_shrinkage

MAX_SPARSE_DIM = 2000


def class_moments(X, y):
    """Renvoie {classe : (mu, Sigma)}, Sigma avec ddof=1. Sparse accepté seulement si d <= 2000."""
    if issparse(X):
        if X.shape[1] > MAX_SPARSE_DIM:
            raise ValueError(f"Matrice creuse de {X.shape[1]} colonnes : densifier Sigma exige d <= {MAX_SPARSE_DIM}")
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    moments = {}
    for label in np.unique(y):
        rows = X[y == label]
        if len(rows) < 2:
            raise ValueError(f"Classe {label!r} : {len(rows)} trace(s), il en faut au moins 2 pour ddof=1")
        moments[label.item()] = (rows.mean(axis=0), np.atleast_2d(np.cov(rows, rowvar=False, ddof=1)))
    return moments


def regularize(Sigma, method, c=None, X=None):
    """Renvoie Sigma régularisée.

    ridge : Sigma + c·tr(Sigma)/d·I. ledoit_wolf : (1-s)·Sigma + s·tr(Sigma)/d·I, où l'intensité s
    est estimée sur X, les données ayant servi à Sigma.
    """
    Sigma = np.asarray(Sigma, dtype=float)
    d = Sigma.shape[0]
    target = np.trace(Sigma) / d
    if target <= 0:
        raise ValueError("tr(Sigma) doit être strictement positive")
    if method == "ridge":
        if c is None or c <= 0:
            raise ValueError("ridge demande c > 0")
        return Sigma + c * target * np.eye(d)
    if method == "ledoit_wolf":
        if X is None:
            raise ValueError("ledoit_wolf demande les données X")
        shrinkage = ledoit_wolf_shrinkage(np.asarray(X, dtype=float))
        return (1 - shrinkage) * Sigma + shrinkage * target * np.eye(d)
    raise ValueError(f"Méthode inconnue : {method!r} (attendues : ridge, ledoit_wolf)")


def report(Sigma):
    """Rang numérique (tolérance max(dim)·eps·lambda_max), valeurs propres extrêmes, conditionnement."""
    Sigma = np.asarray(Sigma, dtype=float)
    eigenvalues = np.linalg.eigvalsh((Sigma + Sigma.T) / 2)
    eig_max = float(eigenvalues[-1])
    tolerance = max(Sigma.shape) * np.finfo(float).eps * eig_max
    rank = int(np.sum(eigenvalues > tolerance))
    return {
        "rank": rank,
        "eig_min": float(eigenvalues[0]),
        "eig_max": eig_max,
        "condition": eig_max / float(eigenvalues[0]) if rank == Sigma.shape[0] else float("inf"),
    }


def cholesky_factor(Sigma_reg):
    """Facteur triangulaire inférieur L tel que Sigma_reg = L Lᵀ."""
    try:
        return np.linalg.cholesky(np.asarray(Sigma_reg, dtype=float))
    except np.linalg.LinAlgError as error:
        raise ValueError("Sigma_reg n'est pas définie positive : la régulariser d'abord") from error
