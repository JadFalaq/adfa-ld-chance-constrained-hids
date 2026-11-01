"""Indice de séparation : quand la contrainte de chance admet-elle une solution non triviale ?"""
import cvxpy as cp
import numpy as np

from hids.moments import cholesky_factor, regularize


def separation_index(mu_pos, Sigma_pos, mu_neg, Sigma_neg, ridge_c):
    """Renvoie delta* = max_w wᵀ(mu_pos - mu_neg) sous ||L_posᵀw|| + ||L_negᵀw|| <= 1.

    L_y est le facteur de Cholesky de Sigma_y régularisée (ridge, c = ridge_c). La contrainte de chance
    d'une règle kappa admet une solution w non nulle si et seulement si delta* > kappa. À covariances
    égales, delta* = D/2 avec D la distance de Mahalanobis ; dans le cas gaussien, Phi(delta*) est alors
    la meilleure précision par classe atteignable.
    """
    delta = np.asarray(mu_pos, dtype=float) - np.asarray(mu_neg, dtype=float)
    L_pos = cholesky_factor(regularize(Sigma_pos, "ridge", c=ridge_c))
    L_neg = cholesky_factor(regularize(Sigma_neg, "ridge", c=ridge_c))
    # delta* est homogène de degré 0 en (delta, L) : mise à l'échelle pour le solveur.
    scale = max(np.abs(L_pos).max(), np.abs(L_neg).max())
    w = cp.Variable(delta.size)
    problem = cp.Problem(
        cp.Maximize((delta / scale) @ w),
        [cp.norm2((L_pos / scale).T @ w) + cp.norm2((L_neg / scale).T @ w) <= 1],
    )
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Résolution non optimale de l'indice de séparation : statut {problem.status!r}")
    return float(problem.value)
