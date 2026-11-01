import numpy as np
import pytest
from scipy.stats import norm

from hids.feasibility import separation_index
from hids.models import ChanceConstrainedClassifier as Model

TINY = 1e-9
N_MC = 2_000_000


def test_i_identity_covariance_half_distance():
    mu_pos, mu_neg = np.array([2.0, 1.0, -1.0]), np.array([-1.0, 1.0, 1.0])
    expected = np.linalg.norm(mu_pos - mu_neg) / 2
    assert separation_index(mu_pos, np.eye(3), mu_neg, np.eye(3), TINY) == pytest.approx(expected, abs=1e-6)


def test_ii_dimension_one_different_sigmas():
    delta = separation_index([3.0], [[4.0]], [0.5], [[0.25]], TINY)
    assert delta == pytest.approx(2.5 / (2.0 + 0.5), abs=1e-6)


def test_iii_phi_delta_is_lda_precision():
    rng = np.random.default_rng(42)
    mu_pos, mu_neg = np.array([1.5, 0.0, -0.5]), np.array([0.0, -0.5, 0.5])
    A = rng.normal(size=(3, 3))
    Sigma = A @ A.T + np.eye(3)
    target = norm.cdf(separation_index(mu_pos, Sigma, mu_neg, Sigma, TINY))
    w = np.linalg.solve(Sigma, mu_pos - mu_neg)
    threshold = w @ (mu_pos + mu_neg) / 2
    X = rng.multivariate_normal(mu_pos, Sigma, size=N_MC)
    precision = np.mean(X @ w >= threshold)
    assert abs(precision - target) <= 5 * np.sqrt(target * (1 - target) / N_MC)


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(1)
    mu_pos, mu_neg = np.array([4.0, 1.0, 0.0]), np.array([0.0, -1.0, 1.0])
    A = np.array([[1.0, 0.2, 0.0], [0.0, 1.2, 0.3], [0.0, 0.0, 0.8]])
    X = np.vstack([rng.normal(size=(5000, 3)) @ A + mu_pos, rng.normal(size=(5000, 3)) @ A + mu_neg])
    y = np.array([1] * 5000 + [-1] * 5000)
    model = Model("class", C=100.0, kappa=0.0, ridge_c=1e-3)
    model._fit_moments(X, y)
    delta = separation_index(model.mu_[1], np.cov(X[:5000], rowvar=False), model.mu_[-1], np.cov(X[5000:], rowvar=False), 1e-3)
    return X, y, delta


def test_iv_kappa_below_index_gives_nontrivial_w(blobs):
    X, y, delta = blobs
    model = Model("class", C=100.0, kappa=0.5 * delta, ridge_c=1e-3).fit(X, y)
    assert np.linalg.norm(model.w_) > 1e-3


def test_iv_kappa_above_index_is_degenerate(blobs):
    X, y, delta = blobs
    model = Model("class", C=100.0, kappa=1.2 * delta, ridge_c=1e-3).fit(X, y)
    assert np.linalg.norm(model.w_) < 1e-6
    assert model.xi_[-1] + model.xi_[1] == pytest.approx(2.0, abs=1e-5)
    assert model.xi_[-1] == pytest.approx(1.0, abs=1e-2) and model.xi_[1] == pytest.approx(1.0, abs=1e-2)
