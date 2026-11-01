"""Classifieurs à contrainte de chance, SVM de référence et LS-PSVC provisoire."""
import time

import cvxpy as cp
import numpy as np
from scipy.sparse import issparse
from scipy.stats import norm

from hids.moments import cholesky_factor, class_moments, regularize, report

MODES = ("svc", "class", "point", "hybrid", "ls")
KAPPA_RULES = ("gaussian", "cantelli")
CLASSES = (-1, 1)
DEFAULT_RIDGE_C = 1e-3


def _check_probability(p):
    if not 0.5 <= p < 1:
        raise ValueError(f"p doit être dans [0,5 ; 1[, le problème n'est convexe que si p >= 1/2 : {p}")


def kappa_gauss(p):
    _check_probability(p)
    return float(norm.ppf(p))


def kappa_cantelli(p):
    _check_probability(p)
    return float(np.sqrt(p / (1 - p)))


def _check_status(status, allow_inaccurate=False):
    if allow_inaccurate and status == cp.OPTIMAL_INACCURATE:
        return
    if status != cp.OPTIMAL:
        raise RuntimeError(f"Résolution non optimale : statut {status!r}")


class ChanceConstrainedClassifier:
    """Classifieur linéaire, y dans {+1 attaque, -1 normal}.

    Modes (D6) :
    - "svc" : min ½‖w‖² + C Σ ξ_i, y_i(wᵀx_i + b) >= 1 - ξ_i ;
    - "class" : min ½‖w‖² + C(ξ₊ + ξ₋), y(wᵀμ_y + b) >= 1 - ξ_y + κ‖L_yᵀw‖ pour chaque classe ;
    - "point" : y_i(wᵀx_i + b) >= 1 - ξ_i + κ‖L_{y_i}ᵀw‖ pour chaque trace ;
    - "hybrid" : hinge par trace plus le bloc "class", objectif ½‖w‖² + C Σ ξ_i + C(ξ₊ + ξ₋) ;
    - "ls" : LS-PSVC, DÉFINITION PROVISOIRE (D8), à remplacer par celle du cours :
      min ½‖w‖² + (γ/2) Σ_i [(1 - y_i(wᵀx_i + b))² + wᵀΣ_{y_i}w], résolu en forme fermée.

    κ vient de `kappa` s'il est donné, sinon de `kappa_rule` et de `p`. Σ_y est régularisée par
    ridge avec `ridge_c` ; `ridge_c=None` désactive la régularisation et refuse une Σ_y déficiente.

    Attributs après fit : w_, b_, objective_, status_, solve_time_, xi_, ainsi que mu_, Sigma_ et L_
    par classe quand le mode s'en sert. xi_ vaut {classe: ξ_y} pour class et hybrid (hybrid ajoute
    xi_points_), le vecteur des ξ_i pour svc et point, None pour ls.

    `allow_inaccurate=True` accepte le statut optimal_inaccurate, pour les analyses de sensibilité seulement.
    """

    def __init__(self, mode="class", C=1.0, p=0.9, kappa_rule="gaussian", kappa=None, ridge_c=DEFAULT_RIDGE_C, gamma=1.0, allow_inaccurate=False):
        if mode not in MODES:
            raise ValueError(f"Mode inconnu : {mode!r} (attendus : {', '.join(MODES)})")
        if kappa_rule not in KAPPA_RULES:
            raise ValueError(f"kappa_rule inconnue : {kappa_rule!r} (attendues : {', '.join(KAPPA_RULES)})")
        self.mode = mode
        self.C = C
        self.p = p
        self.kappa_rule = kappa_rule
        self.ridge_c = ridge_c
        self.gamma = gamma
        self.allow_inaccurate = allow_inaccurate
        if kappa is None:
            kappa = kappa_gauss(p) if kappa_rule == "gaussian" else kappa_cantelli(p)
        self.kappa = kappa

    def _fit_moments(self, X, y):
        self.mu_, self.Sigma_, self.L_ = {}, {}, {}
        for label, (mu, Sigma) in class_moments(X, y).items():
            if self.ridge_c is None:
                rank = report(Sigma)["rank"]
                if self.mode != "ls" and rank < Sigma.shape[0]:
                    raise ValueError(
                        f"Classe {label} : Sigma de rang {rank} < {Sigma.shape[0]}, une régularisation est nécessaire"
                    )
            else:
                Sigma = regularize(Sigma, "ridge", c=self.ridge_c)
            self.mu_[label] = mu
            self.Sigma_[label] = Sigma
            if self.mode != "ls":
                self.L_[label] = cholesky_factor(Sigma)

    def _class_block(self, w, b):
        xi = {label: cp.Variable(nonneg=True) for label in CLASSES}
        constraints = [
            label * (self.mu_[label] @ w + b) >= 1 - xi[label] + self.kappa * cp.norm2(self.L_[label].T @ w)
            for label in CLASSES
        ]
        return xi, constraints

    def build_problem(self, X, y):
        """Construit le problème cvxpy. Renvoie (problème, w, b, ξ)."""
        w = cp.Variable(X.shape[1])
        b = cp.Variable()
        regularizer = 0.5 * cp.sum_squares(w)
        if self.mode == "svc":
            xi = cp.Variable(len(y), nonneg=True)
            constraints = [cp.multiply(y, X @ w + b) >= 1 - xi]
            objective = regularizer + self.C * cp.sum(xi)
        elif self.mode == "class":
            xi, constraints = self._class_block(w, b)
            objective = regularizer + self.C * (xi[-1] + xi[1])
        elif self.mode == "point":
            xi = cp.Variable(len(y), nonneg=True)
            # Une seule norme par classe : pas de contrainte SOC par trace.
            constraints = []
            for label in CLASSES:
                rows = np.flatnonzero(y == label)
                robust_term = self.kappa * cp.norm2(self.L_[label].T @ w)
                constraints.append(label * (X[rows] @ w + b) >= 1 - xi[rows] + robust_term)
            objective = regularizer + self.C * cp.sum(xi)
        else:
            xi_points = cp.Variable(len(y), nonneg=True)
            xi, block = self._class_block(w, b)
            constraints = [cp.multiply(y, X @ w + b) >= 1 - xi_points, *block]
            objective = regularizer + self.C * (cp.sum(xi_points) + xi[-1] + xi[1])
            self._xi_points = xi_points
        return cp.Problem(cp.Minimize(objective), constraints), w, b, xi

    def _fit_least_squares(self, X, y):
        """Annule le gradient en (w, b) :

        (I + γ(XᵀX + n₊Σ₊ + n₋Σ₋)) w + γXᵀ1 b = γXᵀy   et   1ᵀX w + n b = 1ᵀy.
        """
        n, d = X.shape
        scatter = X.T @ X + sum(np.sum(y == label) * self.Sigma_[label] for label in CLASSES)
        totals = X.sum(axis=0)
        system = np.zeros((d + 1, d + 1))
        system[:d, :d] = np.eye(d) + self.gamma * scatter
        system[:d, d] = self.gamma * totals
        system[d, :d] = totals
        system[d, d] = n
        right = np.concatenate([self.gamma * (X.T @ y), [y.sum()]])
        solution = np.linalg.solve(system, right)
        return solution[:d], float(solution[d])

    def least_squares_objective(self, X, y, w, b):
        y = np.asarray(y)
        residuals = 1 - y * (X @ w + b)
        quadratic = sum(np.sum(y == label) * (w @ self.Sigma_[label] @ w) for label in CLASSES)
        return 0.5 * w @ w + 0.5 * self.gamma * (residuals @ residuals + quadratic)

    def fit(self, X, y):
        X = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y)
        if set(np.unique(y)) != set(CLASSES):
            raise ValueError("y doit contenir exactement les classes -1 et +1")
        if self.mode != "svc":
            self._fit_moments(X, y)

        if self.mode == "ls":
            start = time.perf_counter()
            self.w_, self.b_ = self._fit_least_squares(X, y)
            self.solve_time_ = time.perf_counter() - start
            self.objective_ = float(self.least_squares_objective(X, y, self.w_, self.b_))
            self.status_ = cp.OPTIMAL
            self.xi_ = None
            return self

        problem, w, b, xi = self.build_problem(X, y)
        problem.solve(solver=cp.CLARABEL)
        self.status_ = problem.status
        _check_status(problem.status, self.allow_inaccurate)
        self.objective_ = float(problem.value)
        self.solve_time_ = problem.solver_stats.solve_time
        self.w_ = np.asarray(w.value, dtype=float)
        self.b_ = float(b.value)
        if isinstance(xi, dict):
            self.xi_ = {label: float(variable.value) for label, variable in xi.items()}
            if self.mode == "hybrid":
                self.xi_points_ = np.asarray(self._xi_points.value, dtype=float)
        else:
            self.xi_ = np.asarray(xi.value, dtype=float)
        return self

    def decision_function(self, X):
        X = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        return X @ self.w_ + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def margin_satisfaction(self, X, y):
        """Renvoie {classe : S_y}, S_y = fraction des traces de y telles que y(wᵀx + b) >= 1 - ξ_y (D7).

        class et hybrid utilisent leur ξ_y appris. svc, point et ls n'ont pas de ξ_y de classe : on
        prend ξ_y = 0, S_y mesure alors la marge dure.
        """
        y = np.asarray(y)
        scores = self.decision_function(X)
        result = {}
        for label in CLASSES:
            slack = self.xi_[label] if self.mode in ("class", "hybrid") else 0.0
            mask = y == label
            result[label] = float(np.mean(label * scores[mask] >= 1 - slack)) if mask.any() else float("nan")
        return result
