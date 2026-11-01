import numpy as np
import pytest

from hids.simulate import LAWS, base_params, make_two_class, perturb_params, sample, true_moments

N_DRAWS = 200_000
N_SE = 5
PARAMS = {
    "gaussian": {"mean": np.array([1.0, -2.0, 4.0]), "cov": np.array([[2.0, 0.6, 0.0], [0.6, 1.0, -0.3], [0.0, -0.3, 3.0]])},
    "poisson": {"lam": np.array([0.5, 2.0, 7.0])},
    "negbin": {"lam": np.array([0.5, 2.0, 7.0]), "r": np.array([1.0, 3.0, 2.0])},
    "zinb": {"lam": np.array([0.5, 2.0, 7.0]), "r": np.array([1.0, 3.0, 2.0]), "pi0": 0.3},
    "dirichlet_multinomial": {"alpha": np.array([2.0, 3.0, 5.0]), "T": 30},
}
VARIABLE_T = {"alpha": np.array([2.0, 3.0, 5.0]), "T": [10, 30, 80]}
CASES = [*PARAMS.items(), ("dirichlet_multinomial", VARIABLE_T)]
IDS = [*PARAMS, "dirichlet_multinomial_T_variable"]


def standard_errors(X):
    """Erreurs-types calculées, avec Z = X - moyenne empirique et N tirages :

    SE(moyenne_j)  = sqrt(s_jj / N)
    SE(s_ij)       = sqrt((m22_ij - s_ij²) / N + (s_ii s_jj + s_ij²) / (N (N-1)))
    où m22_ij = moyenne de Z_i² Z_j². Pour i = j, m22_jj est le moment centré d'ordre 4.
    C'est la variance exacte de la covariance empirique, évaluée aux moments empiriques.
    """
    N = len(X)
    Z = X - X.mean(axis=0)
    S = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    variances = np.diag(S)
    m22 = (Z**2).T @ (Z**2) / N
    se_cov = np.sqrt((m22 - S**2) / N + (np.outer(variances, variances) + S**2) / (N * (N - 1)))
    return np.sqrt(variances / N), se_cov


def test_standard_error_formula_matches_gaussian_theory():
    # Pour une gaussienne, Var(s²) = 2σ⁴/(N-1) : avec σ² = 4, SE(s²) ≈ 4·sqrt(2/N).
    X = np.random.default_rng(1).normal(0, 2, size=(N_DRAWS, 1))
    _, se_cov = standard_errors(X)
    assert se_cov[0, 0] == pytest.approx(4 * np.sqrt(2 / N_DRAWS), rel=0.02)


@pytest.mark.parametrize("law,params", CASES, ids=IDS)
def test_empirical_moments_converge(law, params):
    X = sample(law, params, N_DRAWS, np.random.default_rng(42))
    mu, Sigma = true_moments(law, params)
    se_mean, se_cov = standard_errors(X)
    assert np.all(np.abs(X.mean(axis=0) - mu) <= N_SE * se_mean)
    assert np.all(np.abs(np.cov(X, rowvar=False, ddof=1) - Sigma) <= N_SE * se_cov)


def test_negbin_variance_nb2():
    lam, r = np.array([2.0, 10.0]), np.array([4.0, 0.5])
    _, Sigma = true_moments("negbin", {"lam": lam, "r": r})
    assert np.diag(Sigma) == pytest.approx([2 + 4 / 4, 10 + 100 / 0.5])
    assert Sigma[0, 1] == 0


def test_zinb_moments():
    mu, Sigma = true_moments("zinb", {"lam": np.array([4.0]), "r": np.array([2.0]), "pi0": 0.25})
    # E = 0,75·4 ; Var = 0,75·(4 + 16/2) + 0,25·0,75·16 = 9 + 3
    assert mu == pytest.approx([3.0])
    assert Sigma[0, 0] == pytest.approx(12.0)


def test_zinb_without_zeros_is_negbin():
    params = {"lam": np.array([3.0, 1.0]), "r": 2.0}
    _, zinb = true_moments("zinb", {**params, "pi0": 0.0})
    _, negbin = true_moments("negbin", params)
    assert zinb == pytest.approx(negbin)


def test_dirichlet_multinomial_formulas():
    alpha = np.array([1.0, 3.0])  # a0 = 4, p = (1/4, 3/4)
    mu, Sigma = true_moments("dirichlet_multinomial", {"alpha": alpha, "T": 10})
    inflation = (10 + 4) / (1 + 4)
    assert mu == pytest.approx([2.5, 7.5])
    assert Sigma[0, 0] == pytest.approx(10 * 0.25 * 0.75 * inflation)
    assert Sigma[0, 1] == pytest.approx(-10 * 0.25 * 0.75 * inflation)


def test_dirichlet_multinomial_fixed_length_sums_to_T():
    X = sample("dirichlet_multinomial", PARAMS["dirichlet_multinomial"], 100, np.random.default_rng(0))
    assert set(X.sum(axis=1)) == {30}


def test_dirichlet_multinomial_variable_length_values():
    X = sample("dirichlet_multinomial", VARIABLE_T, 2000, np.random.default_rng(0))
    assert set(X.sum(axis=1)) == {10, 30, 80}


def test_perturb_mean_shift():
    for law in ("poisson", "negbin", "zinb", "gaussian"):
        params = PARAMS[law]
        before, _ = true_moments(law, params)
        after, _ = true_moments(law, perturb_params(law, params, "mean_shift", 0.5))
        assert after == pytest.approx(before * 1.5)


def test_perturb_mean_shift_dirichlet_scales_T_and_rejects_non_integer():
    params = PARAMS["dirichlet_multinomial"]
    new = perturb_params("dirichlet_multinomial", params, "mean_shift", 1 / 3)
    assert new["T"] == 40
    assert true_moments("dirichlet_multinomial", new)[0] == pytest.approx(true_moments("dirichlet_multinomial", params)[0] * 4 / 3)
    with pytest.raises(ValueError, match="non entière"):
        perturb_params("dirichlet_multinomial", params, "mean_shift", 0.01)


def test_perturb_overdispersion_negbin_recomputes_variance():
    params = {"lam": np.array([2.0, 6.0]), "r": np.array([4.0, 3.0])}
    new = perturb_params("negbin", params, "overdispersion", 1.0)
    mu, Sigma = true_moments("negbin", new)
    assert mu == pytest.approx(params["lam"])
    assert np.diag(Sigma) == pytest.approx([2 + 4 / 2, 6 + 36 / 1.5])


def test_perturb_overdispersion_zinb():
    params = PARAMS["zinb"]
    new = perturb_params("zinb", params, "overdispersion", 1.0)
    assert new["r"] == pytest.approx(params["r"] / 2)
    assert new["pi0"] == params["pi0"]


def test_perturb_overdispersion_dirichlet_keeps_p_and_inflates_variance():
    params = PARAMS["dirichlet_multinomial"]
    new = perturb_params("dirichlet_multinomial", params, "overdispersion", 1.0)
    assert new["alpha"].sum() == pytest.approx(5.0)
    assert new["alpha"] / new["alpha"].sum() == pytest.approx(params["alpha"] / params["alpha"].sum())
    assert np.all(np.diag(true_moments("dirichlet_multinomial", new)[1]) > np.diag(true_moments("dirichlet_multinomial", params)[1]))


@pytest.mark.parametrize("law", ["gaussian", "poisson"])
def test_perturb_overdispersion_rejected(law):
    with pytest.raises(ValueError, match="overdispersion"):
        perturb_params(law, PARAMS[law], "overdispersion", 0.5)


def test_perturb_rejects_unknown_and_leaves_input_intact():
    params = {"lam": np.array([1.0]), "r": 2.0}
    perturb_params("negbin", params, "overdispersion", 1.0)
    assert params["r"] == 2.0
    with pytest.raises(ValueError):
        perturb_params("negbin", params, "autre", 1.0)
    with pytest.raises(ValueError):
        perturb_params("autre", params, "mean_shift", 1.0)
    with pytest.raises(ValueError):
        perturb_params("negbin", params, "mean_shift", -1.0)


@pytest.mark.parametrize("law,params", CASES, ids=IDS)
def test_same_seed_same_draws(law, params):
    first = sample(law, params, 50, np.random.default_rng(9))
    assert np.array_equal(first, sample(law, params, 50, np.random.default_rng(9)))
    assert not np.array_equal(first, sample(law, params, 50, np.random.default_rng(10)))


@pytest.mark.parametrize("law", LAWS)
def test_make_two_class(law):
    first = make_two_class(law, 4, 0.5, np.random.default_rng(3), n=200)
    second = make_two_class(law, 4, 0.5, np.random.default_rng(3), n=200)
    X, y, params = first
    assert X.shape == (400, 4) and (y == -1).sum() == 200 and (y == 1).sum() == 200
    assert np.array_equal(X, second[0])
    assert not np.allclose(true_moments(law, params[-1])[0], true_moments(law, params[1])[0])


def test_make_two_class_mean_shift_is_multiplicative():
    _, _, params = make_two_class("poisson", 3, 0.5, np.random.default_rng(0), n=5)
    assert true_moments("poisson", params[1])[0] == pytest.approx(true_moments("poisson", params[-1])[0] * 1.5)


def test_unknown_law_rejected():
    rng = np.random.default_rng(0)
    for call in (lambda: sample("autre", {}, 1, rng), lambda: true_moments("autre", {}), lambda: base_params("autre", 2)):
        with pytest.raises(ValueError):
            call()
