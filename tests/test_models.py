import cvxpy as cp
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.svm import SVC

from hids.models import ChanceConstrainedClassifier as Model
from hids.models import _check_status, kappa_cantelli, kappa_gauss

N_MC = 2_000_000
N_SE = 5


def two_blobs(n, d, seed, shift=2.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2 * n, d))
    X[:n] += shift
    y = np.array([1] * n + [-1] * n)
    return X, y


def solve_dual(model, X, y, kappa, C):
    """Dual du mode point, pour la vérification seulement."""
    n, d = X.shape
    alpha = cp.Variable(n)
    z = cp.Variable((n, d))
    terms = [alpha[i] * y[i] * X[i] - kappa * model.L_[int(y[i])] @ z[i] for i in range(n)]
    w = sum(terms)
    constraints = [alpha >= 0, alpha <= C, y @ alpha == 0]
    constraints += [cp.norm2(z[i]) <= alpha[i] for i in range(n)]
    problem = cp.Problem(cp.Maximize(cp.sum(alpha) - 0.5 * cp.sum_squares(w)), constraints)
    problem.solve(solver=cp.CLARABEL)
    assert problem.status == cp.OPTIMAL
    return problem.value, alpha.value, z.value


def dual_residuals(model, X, y, kappa, C):
    dual_value, alpha, z = solve_dual(model, X, y, kappa, C)
    w, b, xi = model.w_, model.b_, model.xi_
    norms = np.array([np.linalg.norm(model.L_[int(label)].T @ w) for label in y])
    slack = y * (X @ w + b) - 1 + xi - kappa * norms
    conic_defects, angles = [], []
    for i, label in enumerate(y):
        if alpha[i] > 1e-6:
            u = model.L_[int(label)].T @ w
            conic_defects.append(float(alpha[i] * np.linalg.norm(u) - z[i] @ u))
            orthogonal = z[i] - (z[i] @ u) / (u @ u) * u
            angles.append(float(np.arctan2(np.linalg.norm(orthogonal), z[i] @ u)))
    recovered = sum(alpha[i] * y[i] * X[i] - kappa * model.L_[int(y[i])] @ z[i] for i in range(len(y)))
    return {
        "gap": abs(model.objective_ - dual_value) / max(1.0, abs(model.objective_)),
        "complementarity_alpha": float(np.abs(alpha * slack).max()),
        "complementarity_xi": float(np.abs((C - alpha) * xi).max()),
        "conic_defects": conic_defects,
        "angles": angles,
        "w_error": float(np.abs(recovered - w).max()),
        "primal_feasibility": float(max(0.0, (-slack).max())),
    }


def test_a_kappa_zero_matches_sklearn_svc():
    X, y = two_blobs(30, 4, 0, shift=1.0)
    C = 1.5
    model = Model("point", C=C, kappa=0.0).fit(X, y)
    reference = SVC(kernel="linear", C=C, tol=1e-8).fit(X, y)
    w, b = reference.coef_[0], reference.intercept_[0]
    objective = 0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum()
    assert model.w_ == pytest.approx(w, abs=1e-4)
    assert model.b_ == pytest.approx(b, abs=1e-4)
    assert model.objective_ == pytest.approx(objective, abs=1e-4)


def test_svc_mode_equals_point_with_kappa_zero():
    X, y = two_blobs(20, 3, 1, shift=1.0)
    assert Model("svc", C=1.0).fit(X, y).w_ == pytest.approx(Model("point", C=1.0, kappa=0.0).fit(X, y).w_, abs=1e-5)


def test_b_primal_dual_gap_and_kkt():
    X, y = two_blobs(6, 3, 5)
    kappa, C = 1.5, 2.0
    model = Model("point", C=C, kappa=kappa).fit(X, y)
    assert np.linalg.norm(model.w_) > 1e-3
    residuals = dual_residuals(model, X, y, kappa, C)
    assert residuals["gap"] < 1e-6
    assert residuals["complementarity_alpha"] < 1e-6
    assert residuals["complementarity_xi"] < 1e-6
    assert max(residuals["conic_defects"]) < 1e-6
    assert min(residuals["conic_defects"]) >= -1e-9
    # Pour ||z_i|| = alpha_i, g_i = alpha_i ||u_i|| (1 - cos theta) ~ alpha_i ||u_i|| theta^2 / 2, donc
    # l'angle theta croît comme la racine du défaut de complémentarité ; et comme 1/2||w||^2 est
    # fortement convexe de module 1, l'erreur sur w est aussi de l'ordre de la racine de l'écart
    # primal-dual. Une tolérance de 1e-6 sur un angle exigerait un défaut de 1e-12, hors de portée
    # de Clarabel.
    assert max(residuals["angles"]) < 1e-4
    assert residuals["w_error"] < 1e-4


@pytest.mark.parametrize("p", [0.8, 0.9, 0.95])
def test_c_proposition_1(p):
    rng = np.random.default_rng(int(p * 100))
    mu = np.array([1.0, -1.0, 0.5])
    A = rng.normal(size=(3, 3))
    Sigma = A @ A.T + np.eye(3)
    X = rng.multivariate_normal(mu, Sigma, size=N_MC)
    w = np.array([0.7, -0.2, 1.1])
    sigma = np.sqrt(w @ Sigma @ w)
    # Contrainte tendue pour y = +1, ξ = 0 : wᵀμ + b = 1 + κσ.
    tight = lambda kappa: 1 + kappa * sigma - w @ mu  # noqa: E731
    frequency = np.mean(X @ w + tight(kappa_gauss(p)) >= 1)
    assert abs(frequency - p) <= N_SE * np.sqrt(p * (1 - p) / N_MC)
    assert np.mean(X @ w + tight(kappa_cantelli(p)) >= 1) >= p


def test_d_two_point_counterexample():
    t = norm.ppf(0.9)
    low_probability = 1 / (1 + t**2)
    values = np.array([-t, 1 / t])
    probabilities = np.array([low_probability, 1 - low_probability])
    assert values @ probabilities == pytest.approx(0)
    assert values**2 @ probabilities == pytest.approx(1)
    threshold = -t + 1e-9
    frequency = probabilities[values >= threshold].sum()
    assert frequency == pytest.approx(0.6216, abs=5e-5)
    assert frequency < 0.9


@pytest.mark.parametrize("function", [kappa_gauss, kappa_cantelli])
@pytest.mark.parametrize("p", [0.49, 1.0, -0.1])
def test_e_invalid_p_raises(function, p):
    with pytest.raises(ValueError, match="convexe"):
        function(p)


def test_e_model_rejects_low_p_unless_kappa_given():
    with pytest.raises(ValueError):
        Model("class", p=0.4)


def test_kappa_values():
    assert kappa_gauss(0.5) == pytest.approx(0)
    assert kappa_gauss(0.9) == pytest.approx(1.2815516)
    assert kappa_cantelli(0.5) == pytest.approx(1)
    assert kappa_cantelli(0.9) == pytest.approx(3)


def test_f_class_negligible_sigma_closed_form():
    rng = np.random.default_rng(0)
    mu_plus, mu_minus = np.array([3.0, 1.0, -1.0]), np.array([-1.0, 2.0, 0.5])
    X = np.vstack([mu_plus + 1e-7 * rng.normal(size=(20, 3)), mu_minus + 1e-7 * rng.normal(size=(20, 3))])
    y = np.array([1] * 20 + [-1] * 20)
    model = Model("class", C=1e4, kappa=2.0, ridge_c=1e-6).fit(X, y)
    delta = model.mu_[1] - model.mu_[-1]
    w = 2 * delta / (delta @ delta)
    assert model.w_ == pytest.approx(w, abs=1e-4)
    assert model.b_ == pytest.approx(-w @ (model.mu_[1] + model.mu_[-1]) / 2, abs=1e-4)
    assert model.xi_[1] == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("mode", ["class", "point"])
def test_g_objective_monotone_in_kappa(mode):
    X, y = two_blobs(15, 3, 2)
    values = [Model(mode, C=1.0, kappa=k).fit(X, y).objective_ for k in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)]
    # 1e-7 : précision du solveur (tolérances Clarabel de l'ordre de 1e-8), pas une marge statistique.
    assert all(later >= earlier - 1e-7 for earlier, later in zip(values, values[1:]))


@pytest.mark.parametrize("mode", ["class", "point"])
@pytest.mark.parametrize("p", [0.8, 0.9, 0.95])
def test_g_cantelli_objective_at_least_gaussian(mode, p):
    X, y = two_blobs(15, 3, 3)
    assert kappa_cantelli(p) >= kappa_gauss(p)
    gaussian = Model(mode, C=1.0, p=p, kappa_rule="gaussian").fit(X, y).objective_
    cantelli = Model(mode, C=1.0, p=p, kappa_rule="cantelli").fit(X, y).objective_
    assert cantelli >= gaussian - 1e-7


def test_h_least_squares_closed_form_matches_scipy():
    X, y = two_blobs(25, 4, 4, shift=1.0)
    model = Model("ls", gamma=0.7).fit(X, y)
    result = minimize(
        lambda v: model.least_squares_objective(X, y, v[:-1], v[-1]),
        np.zeros(5),
        method="BFGS",
        options={"gtol": 1e-7},
    )
    assert model.w_ == pytest.approx(result.x[:-1], abs=1e-4)
    assert model.b_ == pytest.approx(result.x[-1], abs=1e-4)
    assert model.objective_ == pytest.approx(result.fun, abs=1e-8)
    assert model.objective_ <= result.fun + 1e-8


def test_h_least_squares_docstring_says_provisional():
    assert "PROVISOIRE" in Model.__doc__


def test_i_rank_deficient_sigma():
    X, y = two_blobs(4, 12, 6)
    model = Model("class", C=1.0, kappa=1.0).fit(X, y)
    assert model.status_ == cp.OPTIMAL
    with pytest.raises(ValueError, match="régularisation"):
        Model("class", C=1.0, kappa=1.0, ridge_c=None).fit(X, y)


@pytest.mark.parametrize("mode", ["svc", "class", "point", "hybrid", "ls"])
def test_j_deterministic(mode):
    X, y = two_blobs(15, 3, 7)
    first, second = Model(mode, C=1.0).fit(X, y), Model(mode, C=1.0).fit(X, y)
    assert np.array_equal(first.w_, second.w_)
    assert first.b_ == second.b_


def test_point_mode_uses_two_blocks_not_one_soc_per_trace():
    X, y = two_blobs(40, 3, 8)
    model = Model("point", kappa=1.0)
    model._fit_moments(X, y)
    problem, *_ = model.build_problem(X, y)
    assert len(problem.constraints) == 2


def test_hybrid_satisfies_both_constraint_blocks():
    X, y = two_blobs(15, 3, 9, shift=1.0)
    model = Model("hybrid", C=1.0, kappa=1.0).fit(X, y)
    margins = y * model.decision_function(X)
    assert np.all(margins >= 1 - model.xi_points_ - 1e-6)
    for label in (-1, 1):
        robust = np.linalg.norm(model.L_[label].T @ model.w_)
        assert label * (model.mu_[label] @ model.w_ + model.b_) >= 1 - model.xi_[label] + robust - 1e-6


def test_class_xi_is_dictionary_and_attributes_set():
    X, y = two_blobs(15, 3, 10)
    model = Model("class", C=1.0, kappa=1.0).fit(X, y)
    assert set(model.xi_) == {-1, 1}
    assert model.status_ == cp.OPTIMAL and model.solve_time_ >= 0 and model.objective_ > 0


def test_margin_satisfaction_hand_example():
    model = Model("svc")
    model.w_, model.b_ = np.array([1.0]), 0.0
    X = np.array([[2.0], [0.5], [-2.0], [-0.5]])
    y = np.array([1, 1, -1, -1])
    assert model.margin_satisfaction(X, y) == {-1: 0.5, 1: 0.5}
    classed = Model("class", kappa=0.0)
    classed.w_, classed.b_ = np.array([1.0]), 0.0
    classed.xi_ = {1: 0.5, -1: 0.0}
    assert classed.margin_satisfaction(X, y) == {-1: 0.5, 1: 1.0}


def test_predict_matches_decision_sign():
    X, y = two_blobs(15, 3, 11, shift=4.0)
    model = Model("svc", C=1.0).fit(X, y)
    assert np.array_equal(model.predict(X), np.where(model.decision_function(X) >= 0, 1, -1))
    assert np.mean(model.predict(X) == y) == 1.0


def test_non_optimal_status_raises():
    _check_status(cp.OPTIMAL)
    with pytest.raises(RuntimeError, match="optimal_inaccurate"):
        _check_status(cp.OPTIMAL_INACCURATE)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        Model("autre")
    with pytest.raises(ValueError):
        Model("class", kappa_rule="autre")
    with pytest.raises(ValueError):
        Model("svc").fit(np.zeros((2, 1)), [1, 1])


@pytest.mark.parametrize("p", [0.8, 0.9])
def test_k_guarantee_after_fit_gaussian_class_mode(p):
    rng = np.random.default_rng(int(p * 100))
    N, M = 50_000, 200_000
    mu = {1: np.array([1.5, 0.5, -0.5]), -1: np.array([-0.5, -0.5, 0.5])}
    Sigma = {1: np.array([[1.0, 0.2, 0.0], [0.2, 1.5, 0.3], [0.0, 0.3, 0.8]]), -1: np.diag([1.2, 0.7, 1.0])}
    X = np.vstack([rng.multivariate_normal(mu[label], Sigma[label], size=N) for label in (1, -1)])
    y = np.array([1] * N + [-1] * N)
    model = Model("class", C=1.0, p=p, kappa_rule="gaussian", ridge_c=1e-3).fit(X, y)
    fresh = np.vstack([rng.multivariate_normal(mu[label], Sigma[label], size=M) for label in (1, -1)])
    labels = np.array([1] * M + [-1] * M)
    satisfaction = model.margin_satisfaction(fresh, labels)
    for label in (1, -1):
        assert satisfaction[label] >= p - 0.01
        if model.xi_[label] > 1e-6:
            assert abs(satisfaction[label] - p) <= 0.01


@pytest.mark.parametrize("p", [0.8, 0.9, 0.95])
def test_cantelli_rule_coincides_with_explicit_kappa(p):
    X, y = two_blobs(30, 3, 12, shift=4.0)
    by_rule = Model("class", C=1.0, p=p, kappa_rule="cantelli").fit(X, y)
    by_value = Model("class", C=1.0, kappa=np.sqrt(p / (1 - p))).fit(X, y)
    assert by_rule.w_ == pytest.approx(by_value.w_, abs=1e-8)
    assert by_rule.b_ == pytest.approx(by_value.b_, abs=1e-8)
    assert by_rule.objective_ == pytest.approx(by_value.objective_, abs=1e-8)


def gaussian_pair(rng, n):
    mu = {1: np.array([5.0, 1.0, 0.0]), -1: np.array([-3.0, -1.0, 1.0])}
    Sigma = {1: np.array([[1.0, 0.2, 0.0], [0.2, 1.5, 0.3], [0.0, 0.3, 0.8]]), -1: np.diag([1.5, 0.7, 1.0])}
    X = np.vstack([rng.multivariate_normal(mu[label], Sigma[label], size=n) for label in (1, -1)])
    return X, np.array([1] * n + [-1] * n)


@pytest.mark.parametrize("p", [0.8, 0.9, 0.95])
def test_cal_i_frequency_with_large_calibration_part(p):
    rng = np.random.default_rng(int(p * 100))
    N_B, M = 10**6, 10**6
    X, y = gaussian_pair(rng, N_B + 1000)
    model = Model("class_cal", C=100.0, p=p, fit_fraction=1000 / (N_B + 1000), seed=1).fit(X, y)
    assert not model.degenere_
    fresh, labels = gaussian_pair(rng, M)
    satisfaction = model.margin_satisfaction(fresh, labels)
    tolerance = 5 * np.sqrt(p * (1 - p) / M)
    assert abs(satisfaction[1] - p) <= tolerance
    assert abs(satisfaction[-1] - p) <= tolerance


def test_cal_margins_are_one_at_level_kappa():
    X, y = gaussian_pair(np.random.default_rng(0), 2000)
    model = Model("class_cal", C=100.0, p=0.9, seed=2).fit(X, y)
    _, part_b = model.split_
    scores = model.decision_function(X[part_b])
    for label in (1, -1):
        values = label * scores[y[part_b] == label]
        assert values.mean() - model.kappa * values.std(ddof=1) == pytest.approx(1.0, abs=1e-9)


def test_cal_ii_degenerate_without_exception():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 3))
    X[:200] += 0.1
    y = np.array([1] * 200 + [-1] * 200)
    model = Model("class_cal", C=100.0, p=0.95, seed=1).fit(X, y)
    assert model.delta_ho_ <= model.kappa and model.degenere_
    assert np.all(model.w_ == 0) and model.b_ == 0
    assert model.margin_satisfaction(X, y) == {-1: 0.0, 1: 0.0}


def test_cal_iii_deterministic():
    X, y = gaussian_pair(np.random.default_rng(4), 300)
    first, second = (Model("class_cal", C=100.0, p=0.9, seed=7).fit(X, y) for _ in range(2))
    assert np.array_equal(first.w_, second.w_) and first.b_ == second.b_
    assert np.array_equal(first.split_[0], second.split_[0])


def test_cal_iv_scale_invariant_predictions():
    X, y = gaussian_pair(np.random.default_rng(5), 500)
    fresh, _ = gaussian_pair(np.random.default_rng(6), 2000)
    base = Model("class_cal", C=100.0, p=0.9, seed=7).fit(X, y)
    scaled = Model("class_cal", C=100.0, p=0.9, seed=7).fit(10.0 * X, y)
    assert np.array_equal(base.predict(fresh), scaled.predict(10.0 * fresh))


def test_cal_v_groups_never_on_both_sides():
    X, y = gaussian_pair(np.random.default_rng(8), 200)
    groups = np.array([f"g{i % 12}" for i in range(400)])
    model = Model("class_cal", C=100.0, p=0.8, seed=9).fit(X, y, groups=groups)
    part_a, part_b = model.split_
    assert not set(groups[part_a]) & set(groups[part_b])


def test_cal_vi_split_disjoint_and_stratified():
    X, y = gaussian_pair(np.random.default_rng(10), 300)
    y[:100] = -1
    part_a, part_b = Model("class_cal", C=100.0, p=0.8, fit_fraction=0.7, seed=3).fit(X, y).split_
    assert not set(part_a) & set(part_b)
    assert len(part_a) + len(part_b) == len(y)
    assert np.sum(y[part_a] == 1) == int(0.7 * 200)
    assert np.sum(y[part_a] == -1) == int(0.7 * 400)


def test_groups_refused_for_other_modes():
    X, y = gaussian_pair(np.random.default_rng(11), 20)
    with pytest.raises(ValueError, match="class_cal"):
        Model("class", kappa=1.0).fit(X, y, groups=np.arange(40))
