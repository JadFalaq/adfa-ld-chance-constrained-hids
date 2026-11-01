"""Classifieurs à contrainte de chance, SVM de référence et LS-PSVC provisoire."""
import time

import cvxpy as cp
import numpy as np
from scipy.sparse import issparse
from scipy.stats import norm

from hids.moments import cholesky_factor, class_moments, regularize, report

MODES = ("svc", "class", "point", "hybrid", "ls", "class_cal")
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


def stratified_split(y, fit_fraction, seed, groups=None):
    """Renvoie (indices de A, indices de B), triés, stratifiés par classe.

    Avec `groups`, un groupe entier va dans A ou dans B : la fraction n'est alors qu'approchée.
    """
    if not 0 < fit_fraction < 1:
        raise ValueError(f"fit_fraction doit être dans ]0 ; 1[ : {fit_fraction}")
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    in_a = np.zeros(len(y), dtype=bool)
    if groups is None:
        for label in CLASSES:
            rows = rng.permutation(np.flatnonzero(y == label))
            in_a[rows[: int(np.floor(fit_fraction * len(rows)))]] = True
    else:
        groups = np.asarray(groups)
        assigned = {}
        for label in CLASSES:
            rows = np.flatnonzero(y == label)
            target = fit_fraction * len(rows)
            count = sum(np.sum(groups[rows] == group) for group, side in assigned.items() if side)
            for group in rng.permutation(np.unique(groups[rows])):
                group = group.item()
                if group in assigned:
                    continue
                assigned[group] = bool(count < target)
                if assigned[group]:
                    count += int(np.sum(groups[rows] == group))
        in_a = np.array([assigned[group.item()] for group in groups])
    part_a, part_b = np.flatnonzero(in_a), np.flatnonzero(~in_a)
    for label in CLASSES:
        if np.sum(y[part_a] == label) < 2 or np.sum(y[part_b] == label) < 2:
            raise ValueError(f"Découpage insuffisant pour la classe {label} : il faut au moins 2 traces de chaque côté")
    return part_a, part_b


class ChanceConstrainedClassifier:
    """Classifieur linéaire, y dans {+1 attaque, -1 normal}.

    Modes (D6) :
    - "svc" : min ½‖w‖² + C Σ ξ_i, y_i(wᵀx_i + b) >= 1 - ξ_i ;
    - "class" : min ½‖w‖² + C(ξ₊ + ξ₋), y(wᵀμ_y + b) >= 1 - ξ_y + κ‖L_yᵀw‖ pour chaque classe ;
    - "point" : y_i(wᵀx_i + b) >= 1 - ξ_i + κ‖L_{y_i}ᵀw‖ pour chaque trace ;
    - "hybrid" : hinge par trace plus le bloc "class", objectif ½‖w‖² + C Σ ξ_i + C(ξ₊ + ξ₋) ;
    - "class_cal" : direction apprise par "class" sur une partie A, seuil et échelle calibrés sur la partie B,
      indépendante. Avec u = wᵀx sur B, a_y et s_y (ddof=1) par classe : delta_ho = (a₊-a₋)/(s₊+s₋).
      Faisable si et seulement si delta_ho > κ. Sinon degenere_ est vrai et w = 0, b = 0, sans exception ;
    - "ls" : LS-PSVC, DÉFINITION PROVISOIRE (D8), à remplacer par celle du cours :
      min ½‖w‖² + (γ/2) Σ_i [(1 - y_i(wᵀx_i + b))² + wᵀΣ_{y_i}w], résolu en forme fermée.

    κ vient de `kappa` s'il est donné, sinon de `kappa_rule` et de `p`. Σ_y est régularisée par
    ridge avec `ridge_c` ; `ridge_c=None` désactive la régularisation et refuse une Σ_y déficiente.

    Attributs après fit : w_, b_, objective_, status_, solve_time_, xi_, ainsi que mu_, Sigma_ et L_
    par classe quand le mode s'en sert. xi_ vaut {classe: ξ_y} pour class et hybrid (hybrid ajoute
    xi_points_), le vecteur des ξ_i pour svc et point, None pour ls.

    `allow_inaccurate=True` accepte le statut optimal_inaccurate, pour les analyses de sensibilité seulement.
    """

    def __init__(self, mode="class", C=1.0, p=0.9, kappa_rule="gaussian", kappa=None, ridge_c=DEFAULT_RIDGE_C, gamma=1.0, allow_inaccurate=False, fit_fraction=0.5, seed=0):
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
        self.fit_fraction = fit_fraction
        self.seed = seed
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

    def _fit_calibrated(self, X, y, groups):
        part_a, part_b = stratified_split(y, self.fit_fraction, self.seed, groups)
        self.split_ = (part_a, part_b)
        direction = ChanceConstrainedClassifier(
            "class", C=self.C, p=self.p, kappa_rule=self.kappa_rule, kappa=self.kappa,
            ridge_c=self.ridge_c, allow_inaccurate=self.allow_inaccurate,
        ).fit(X[part_a], y[part_a])
        self.w_a_, self.b_a_ = direction.w_, direction.b_
        self.status_ = direction.status_
        self.solve_time_ = direction.solve_time_
        projection = X[part_b] @ direction.w_
        labels = y[part_b]
        a_pos, a_neg = projection[labels == 1].mean(), projection[labels == -1].mean()
        s_pos, s_neg = projection[labels == 1].std(ddof=1), projection[labels == -1].std(ddof=1)
        spread = s_pos + s_neg
        self.delta_ho_ = float((a_pos - a_neg) / spread) if spread > 0 else 0.0
        self.degenere_ = not self.delta_ho_ > self.kappa
        self.xi_ = {label: 0.0 for label in CLASSES}
        if self.degenere_:
            self.w_, self.b_ = np.zeros(X.shape[1]), 0.0
        else:
            # Marge de 1 pour les deux classes au niveau κ.
            offset = -(a_pos + a_neg) / 2 + self.kappa * (s_pos - s_neg) / 2
            gain = (a_pos - a_neg) / 2 - self.kappa * spread / 2
            self.w_, self.b_ = direction.w_ / gain, float(offset / gain)
        self.objective_ = float(0.5 * self.w_ @ self.w_)
        return self

    def fit(self, X, y, groups=None):
        X = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y)
        if set(np.unique(y)) != set(CLASSES):
            raise ValueError("y doit contenir exactement les classes -1 et +1")
        if self.mode == "class_cal":
            return self._fit_calibrated(X, y, groups)
        if groups is not None:
            raise ValueError("groups ne sert qu'au mode class_cal")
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

        class et hybrid utilisent leur ξ_y appris. svc, point, ls et class_cal n'ont pas de ξ_y de classe
        appris : on prend ξ_y = 0, S_y mesure alors la marge dure.
        """
        y = np.asarray(y)
        scores = self.decision_function(X)
        result = {}
        for label in CLASSES:
            slack = self.xi_[label] if self.mode in ("class", "hybrid") else 0.0
            mask = y == label
            result[label] = float(np.mean(label * scores[mask] >= 1 - slack)) if mask.any() else float("nan")
        return result
