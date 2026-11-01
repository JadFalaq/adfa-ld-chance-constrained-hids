import numpy as np
import pytest
from scipy.sparse import csr_matrix

from hids.moments import class_moments, cholesky_factor, regularize, report
from hids.simulate import sample, true_moments


def test_class_moments_hand_example_ddof1():
    X = np.array([[1.0, 2.0], [3.0, 6.0], [10.0, 0.0], [10.0, 4.0]])
    moments = class_moments(X, [0, 0, 1, 1])
    assert moments[0][0] == pytest.approx([2.0, 4.0])
    assert moments[0][1] == pytest.approx(np.array([[2.0, 4.0], [4.0, 8.0]]))
    assert moments[1][1] == pytest.approx(np.array([[0.0, 0.0], [0.0, 8.0]]))


def test_class_moments_sparse_equals_dense():
    X = np.random.default_rng(0).poisson(1, size=(20, 5)).astype(float)
    y = np.array([0, 1] * 10)
    dense, sparse = class_moments(X, y), class_moments(csr_matrix(X), y)
    assert sparse[1][1] == pytest.approx(dense[1][1])


def test_class_moments_rejects_large_sparse_and_singleton():
    with pytest.raises(ValueError, match="2000"):
        class_moments(csr_matrix((3, 2001)), [0, 0, 0])
    assert 0 in class_moments(csr_matrix((3, 2000)), [0, 0, 0])
    with pytest.raises(ValueError, match="au moins 2"):
        class_moments(np.zeros((3, 2)), [0, 0, 1])


def test_fixed_length_dirichlet_multinomial_rank_at_most_d_minus_1():
    params = {"alpha": np.array([1.0, 2.0, 3.0, 4.0]), "T": 50}
    assert report(true_moments("dirichlet_multinomial", params)[1])["rank"] == 3
    X = sample("dirichlet_multinomial", params, 5000, np.random.default_rng(0))
    assert report(np.cov(X, rowvar=False, ddof=1))["rank"] <= 3


def test_variable_length_dirichlet_multinomial_recovers_full_rank():
    params = {"alpha": np.array([1.0, 2.0, 3.0, 4.0]), "T": [10, 90]}
    assert report(true_moments("dirichlet_multinomial", params)[1])["rank"] == 4


@pytest.mark.parametrize("n,d", [(5, 20), (10, 11), (2, 3)])
def test_empirical_covariance_rank_at_most_n_minus_1(n, d):
    X = np.random.default_rng(0).normal(size=(n, d))
    assert report(np.cov(X, rowvar=False, ddof=1))["rank"] == n - 1


@pytest.mark.parametrize("c", [1e-3, 0.1, 1.0, 10.0])
@pytest.mark.parametrize("n,d", [(5, 20), (100, 8)])
def test_ridge_condition_bounded(c, n, d):
    # Soit λ_i >= 0 les valeurs propres de Σ, t = tr(Σ) = Σ_i λ_i > 0 et δ = c·t/d > 0.
    # Σ + δI a pour valeurs propres λ_i + δ, donc κ = (λ_max + δ) / (λ_min + δ).
    # Comme λ_min >= 0 : κ <= (λ_max + δ) / δ = 1 + λ_max / δ = 1 + (λ_max / t)·(d / c).
    # Comme tous les λ_i sont >= 0 : λ_max <= t, d'où κ <= 1 + d/c.
    # Égalité si et seulement si λ_min = 0 et λ_max = t, c'est-à-dire si Σ est de rang 1.
    X = np.random.default_rng(0).normal(size=(n, d))
    Sigma = np.cov(X, rowvar=False, ddof=1)
    assert report(regularize(Sigma, "ridge", c=c))["condition"] <= 1 + d / c


def test_ridge_bound_is_tight_for_rank_one():
    v = np.array([1.0, 2.0, 2.0])
    Sigma = np.outer(v, v)
    assert report(regularize(Sigma, "ridge", c=0.5))["condition"] == pytest.approx(1 + 3 / 0.5)


def test_ridge_formula_and_errors():
    Sigma = np.diag([1.0, 3.0])
    assert regularize(Sigma, "ridge", c=0.5) == pytest.approx(np.diag([2.0, 4.0]))
    with pytest.raises(ValueError):
        regularize(Sigma, "ridge")
    with pytest.raises(ValueError):
        regularize(Sigma, "autre", c=1.0)
    with pytest.raises(ValueError):
        regularize(np.zeros((2, 2)), "ridge", c=1.0)
    with pytest.raises(ValueError):
        regularize(Sigma, "ledoit_wolf")


@pytest.mark.parametrize("n,d", [(10, 40), (40, 40), (200, 10)])
def test_ledoit_wolf_is_positive_definite(n, d):
    X = np.random.default_rng(0).normal(size=(n, d))
    Sigma = np.cov(X, rowvar=False, ddof=1)
    regularized = regularize(Sigma, "ledoit_wolf", X=X)
    result = report(regularized)
    assert result["rank"] == d and result["eig_min"] > 0
    assert np.trace(regularized) == pytest.approx(np.trace(Sigma))
    if n <= d:
        assert report(Sigma)["rank"] < d


def test_report_values():
    result = report(np.diag([4.0, 1.0]))
    assert result == {"rank": 2, "eig_min": 1.0, "eig_max": 4.0, "condition": 4.0}
    assert report(np.diag([4.0, 0.0]))["condition"] == float("inf")


def test_cholesky_factor():
    Sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
    L = cholesky_factor(Sigma)
    assert L @ L.T == pytest.approx(Sigma)
    assert L[0, 1] == 0
    with pytest.raises(ValueError, match="définie positive"):
        cholesky_factor(np.diag([1.0, 0.0]))
