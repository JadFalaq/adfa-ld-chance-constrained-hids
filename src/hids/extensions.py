"""Extensions EXPLORATOIRES : incertitude de sortie, insertion d'appels, stabilité selon le ridge."""
import cvxpy as cp
import numpy as np

from hids.models import _check_status, kappa_gauss
from hids.moments import cholesky_factor, class_moments, regularize

MAX_WINDOWS = 20
WIDTH = 76


def window_matrix(tokens, alphabet, width=WIDTH, maximum=MAX_WINDOWS):
    """Comptes par fenêtre, au plus `maximum` fenêtres régulièrement espacées. Trace courte : une fenêtre."""
    tokens = np.asarray(tokens)
    position = {call: index for index, call in enumerate(alphabet)}
    count = max(len(tokens) - width + 1, 1)
    starts = np.unique(np.linspace(0, count - 1, min(maximum, count)).astype(int))
    matrix = np.zeros((len(starts), len(alphabet)))
    for row, start in enumerate(starts):
        for call in tokens[start : start + width]:
            if int(call) in position:
                matrix[row, position[int(call)]] += 1
    return matrix


def output_ratio(windows, w, b):
    """(wᵀmu_x + b) / sqrt(wᵀSigma_x w), moments estimés sur les fenêtres. Variance nulle : infini signé."""
    scores = windows @ w + b
    spread = scores.std(ddof=1) if len(scores) > 1 else 0.0
    mean = scores.mean()
    if spread > 0:
        return float(mean / spread)
    return float(np.sign(mean) * np.inf) if mean != 0 else 0.0


def risk_coverage(ratios, y, kappas):
    """Décision attaque si ratio >= κ, normal si ratio <= -κ, sinon à examiner. Une ligne par κ croissant."""
    ratios, y = np.asarray(ratios), np.asarray(y)
    rows = []
    for kappa in sorted(kappas):
        decided = np.abs(ratios) >= kappa
        wrong = (np.sign(ratios[decided]) != y[decided])
        rows.append({"kappa": kappa, "couverture": float(decided.mean()), "risque": float(wrong.mean()) if decided.any() else float("nan")})
    return rows


def fit_insertion_robust(X, y, budget, p=0.9, C=100.0, ridge_c=1e-3):
    """Mode class avec contrainte robuste à l'insertion pour la classe +1, sur comptes bruts ou log :

    wᵀmu₊ + b - k rho(w) >= 1 - ξ₊ + κ‖L₊ᵀw‖, rho(w) = max(0, -min_j w_j). Insérer k appels fait au pire baisser
    le score de k rho(w). À k = 0, le problème est exactement le mode class.
    """
    kappa = kappa_gauss(p)
    moments = class_moments(X, y)
    d = X.shape[1]
    w, b = cp.Variable(d), cp.Variable()
    xi = {label: cp.Variable(nonneg=True) for label in (-1, 1)}
    constraints = []
    for label in (-1, 1):
        mu, Sigma = moments[label]
        L = cholesky_factor(regularize(Sigma, "ridge", c=ridge_c))
        left = label * (mu @ w + b)
        if label == 1 and budget > 0:
            rho = cp.Variable(nonneg=True)
            constraints.append(rho >= -w)
            left = left - budget * rho
        constraints.append(left >= 1 - xi[label] + kappa * cp.norm2(L.T @ w))
    problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + C * (xi[-1] + xi[1])), constraints)
    problem.solve(solver=cp.CLARABEL)
    _check_status(problem.status)
    return np.asarray(w.value), float(b.value), float(problem.value)


def insert_calls(tokens, source, fraction, rng):
    """Insère à des positions aléatoires un extrait contigu de `source`, de longueur fraction × len(tokens)."""
    tokens = list(tokens)
    budget = int(round(fraction * len(tokens)))
    if budget == 0 or not len(source):
        return tokens
    begin = int(rng.integers(max(len(source) - budget + 1, 1)))
    extract = list(source[begin : begin + budget])
    positions = sorted(rng.integers(0, len(tokens) + 1, size=len(extract)).tolist())
    result, previous = [], 0
    for position, call in zip(positions, extract):
        result += tokens[previous:position] + [call]
        previous = position
    return result + tokens[previous:]


def mean_pairwise_angle(directions):
    """Angle moyen, en radians, entre toutes les paires de directions."""
    units = [d / np.linalg.norm(d) for d in directions]
    angles = [np.arccos(np.clip(units[i] @ units[j], -1, 1)) for i in range(len(units)) for j in range(i + 1, len(units))]
    return float(np.mean(angles))
