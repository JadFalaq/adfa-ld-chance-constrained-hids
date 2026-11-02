"""Modèles de comptage par appel : Poisson, NB2, ZINB avec décalage, tests d'adéquation."""
from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit, gammaln, xlogy
from scipy.stats import chi2, nbinom, norm, poisson

MAX_LOG_R = 20.0


@dataclass
class Fit:
    model: str
    converged: bool
    log_lik: float
    n_params: int
    mu: np.ndarray
    r: float = float("inf")
    pi0: float = 0.0

    @property
    def aic(self):
        return 2 * self.n_params - 2 * self.log_lik


def _offset(y, offset):
    return np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)


def fit_poisson(y, offset=None):
    """GLM Poisson, ordonnée seule et décalage."""
    y = np.asarray(y, dtype=float)
    result = sm.GLM(y, np.ones(len(y)), family=sm.families.Poisson(), offset=_offset(y, offset)).fit()
    mu = np.asarray(result.mu)
    return Fit("poisson", bool(result.converged), float(poisson.logpmf(y, mu).sum()), 1, mu)


def _nb_logpmf(y, mu, r):
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + -r * np.log1p(mu / r) + xlogy(y, mu / (r + mu))


def fit_nb(y, offset=None):
    """NB2 par maximum de vraisemblance, variance = mu + mu²/r. r est borné, un r à la borne équivaut à Poisson."""
    y = np.asarray(y, dtype=float)
    off = _offset(y, offset)
    start = np.log(max(y.sum(), 1e-3) / np.exp(off).sum())

    def objective(theta):
        return -_nb_logpmf(y, np.exp(theta[0] + off), np.exp(theta[1])).sum()

    result = minimize(objective, [start, 1.0], method="L-BFGS-B", bounds=[(None, None), (-8.0, MAX_LOG_R)])
    return Fit("nb", bool(result.success), float(-result.fun), 2, np.exp(result.x[0] + off), r=float(np.exp(result.x[1])))


def fit_zinb(y, offset=None):
    """ZINB à probabilité de zéro structurel constante pi0."""
    y = np.asarray(y, dtype=float)
    off = _offset(y, offset)
    positive = y > 0
    base = fit_nb(y, offset)
    start_beta = np.log(np.mean(base.mu / np.exp(off)))

    def objective(theta):
        mu = np.exp(theta[0] + off)
        r = np.exp(theta[1])
        pi0 = expit(theta[2])
        log_nb = _nb_logpmf(y, mu, r)
        values = np.where(positive, np.log1p(-pi0) + log_nb, np.logaddexp(np.log(pi0), np.log1p(-pi0) + log_nb))
        return -values.sum()

    best = None
    for start_pi in (-3.0, 0.0):
        result = minimize(objective, [start_beta, np.log(min(base.r, 1e4)), start_pi], method="L-BFGS-B",
                          bounds=[(None, None), (-8.0, MAX_LOG_R), (-20.0, 10.0)])
        if best is None or result.fun < best.fun:
            best = result
    return Fit("zinb", bool(best.success), float(-best.fun), 3, np.exp(best.x[0] + off), r=float(np.exp(best.x[1])), pi0=float(expit(best.x[2])))


def lrt_poisson_nb(poisson_fit, nb_fit):
    """Rapport de vraisemblance. r sur la frontière : loi nulle ½chi2_0 + ½chi2_1, donc p-valeur divisée par 2."""
    statistic = max(0.0, 2 * (nb_fit.log_lik - poisson_fit.log_lik))
    p_value = 0.5 * chi2.sf(statistic, 1) if statistic > 0 else 1.0
    return statistic, float(p_value)


def cameron_trivedi(y, mu):
    """Test unilatéral de surdispersion : ((y-mu)² - y)/mu régressé sur mu, sans constante. Renvoie (alpha, p)."""
    y = np.asarray(y, dtype=float)
    response = ((y - mu) ** 2 - y) / mu
    result = sm.OLS(response, mu).fit()
    return float(result.params[0]), float(norm.sf(result.tvalues[0]))


def predicted_pmf(fit, values):
    """Matrice traces × valeurs de P(Y = v) sous le modèle ajusté."""
    mu = fit.mu[:, None]
    values = np.asarray(values)[None, :]
    if fit.model == "poisson":
        return poisson.pmf(values, mu)
    r = fit.r
    pmf = nbinom.pmf(values, r, r / (r + mu))
    if fit.model == "zinb":
        pmf = (1 - fit.pi0) * pmf + fit.pi0 * (values == 0)
    return pmf


def pearson_gof(y, fit, min_expected=5.0):
    """Chi2 de Pearson sur les valeurs de y, classes rares regroupées jusqu'à un effectif attendu >= min_expected.

    Dernière classe : toutes les valeurs supérieures. Renvoie (statistique, degrés de liberté, p).
    """
    y = np.asarray(y).astype(int)
    support = np.arange(int(y.max()) + 1)
    expected = predicted_pmf(fit, support).sum(axis=0)
    observed = np.bincount(y, minlength=len(support)).astype(float)
    tail_expected = max(len(y) - expected.sum(), 0.0)
    bins_expected, bins_observed, current_e, current_o = [], [], 0.0, 0.0
    for e, o in zip(expected, observed):
        current_e += e
        current_o += o
        if current_e >= min_expected:
            bins_expected.append(current_e)
            bins_observed.append(current_o)
            current_e, current_o = 0.0, 0.0
    current_e += tail_expected
    if bins_expected:
        if current_e >= min_expected:
            bins_expected.append(current_e)
            bins_observed.append(current_o)
        else:
            bins_expected[-1] += current_e
            bins_observed[-1] += current_o
    dof = len(bins_expected) - 1 - fit.n_params
    if dof < 1:
        return float("nan"), dof, float("nan")
    bins_expected, bins_observed = np.array(bins_expected), np.array(bins_observed)
    statistic = float(((bins_observed - bins_expected) ** 2 / bins_expected).sum())
    return statistic, dof, float(chi2.sf(statistic, dof))


def zero_fraction(y, fit):
    """Renvoie (observée, prédite, |écart| en erreurs-types sous le modèle)."""
    y = np.asarray(y)
    p0 = predicted_pmf(fit, [0])[:, 0]
    observed = float(np.mean(y == 0))
    predicted = float(p0.mean())
    se = np.sqrt((p0 * (1 - p0)).sum()) / len(y)
    return observed, predicted, float(abs(observed - predicted) / se) if se > 0 else float("inf" if observed != predicted else 0.0)


def holm(p_values):
    """Correction de Holm. Les NaN restent NaN et ne comptent pas."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    order = valid[np.argsort(p_values[valid], kind="stable")]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def window_counts(tokens, calls, width=76, step=10):
    """Comptes de chaque appel dans les fenêtres d'UNE trace. Une trace plus courte que width ne donne rien."""
    tokens = np.asarray(tokens)
    starts = np.arange(0, len(tokens) - width + 1, step)
    counts = np.zeros((len(starts), len(calls)), dtype=int)
    for j, call in enumerate(calls):
        cumulative = np.concatenate([[0], np.cumsum(tokens == call)])
        counts[:, j] = cumulative[starts + width] - cumulative[starts]
    return counts
