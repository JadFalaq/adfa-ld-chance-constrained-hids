import numpy as np
import pytest

from hids.extensions import fit_insertion_robust, insert_calls, mean_pairwise_angle, output_ratio, risk_coverage, window_matrix
from hids.models import ChanceConstrainedClassifier as Model
from hids.training import recall_at_threshold, threshold_at_fpr


def blobs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    low, high = np.array([8.0, 8.0, 1.0, 1.0]), np.array([1.0, 1.0, 8.0, 8.0])
    X = np.vstack([rng.poisson(high, size=(n, 4)), rng.poisson(low, size=(n, 4))]).astype(float)
    return X, np.array([1] * n + [-1] * n)


def test_budget_zero_is_exactly_class():
    X, y = blobs()
    w, b, objective = fit_insertion_robust(X, y, 0.0, ridge_c=1e-2)
    model = Model("class", C=100.0, p=0.9, ridge_c=1e-2).fit(X, y)
    assert w == pytest.approx(model.w_, abs=1e-6) and b == pytest.approx(model.b_, abs=1e-6)
    assert objective == pytest.approx(model.objective_, abs=1e-6)


def test_objective_nondecreasing_in_budget():
    X, y = blobs()
    values = [fit_insertion_robust(X, y, k, ridge_c=1e-2)[2] for k in (0.0, 0.5, 2.0, 5.0)]
    assert all(later >= earlier - 1e-7 for earlier, later in zip(values, values[1:]))


def test_insertion_length_and_order_preserved():
    tokens = list(range(100))
    rng = np.random.default_rng(1)
    result = insert_calls(tokens, [999] * 50, 0.1, rng)
    assert len(result) == 110 and result.count(999) == 10
    assert [t for t in result if t != 999] == tokens
    assert insert_calls(tokens, [999], 0.0, rng) == tokens


def test_simulated_attack_recall_nonincreasing_with_budget():
    rng = np.random.default_rng(2)
    normal_tokens = [rng.integers(0, 2, size=300).tolist() for _ in range(100)]
    attack_tokens = [rng.integers(2, 4, size=300).tolist() for _ in range(100)]

    def counts(traces):
        return np.array([np.bincount(t, minlength=4) / len(t) for t in traces])

    w = np.array([-1.0, -1.0, 1.0, 1.0])
    train = counts(normal_tokens) @ w
    held = counts([rng.integers(0, 3, size=300).tolist() for _ in range(200)]) @ w
    threshold = threshold_at_fpr(held)
    recalls = []
    for budget in (0.0, 0.5, 2.0, 8.0):
        modified = [insert_calls(t, normal_tokens[i], budget, rng) if budget <= 1 else insert_calls(t, normal_tokens[i] * 10, budget, rng) for i, t in enumerate(attack_tokens)]
        recalls.append(recall_at_threshold(counts(modified) @ w, threshold))
    assert train.mean() < 0
    assert all(later <= earlier + 1e-9 for earlier, later in zip(recalls, recalls[1:]))
    assert recalls[-1] < recalls[0]


def test_risk_coverage_monotone():
    rng = np.random.default_rng(3)
    y = np.array([1, -1] * 500)
    ratios = y * 2 + rng.normal(size=1000)
    rows = risk_coverage(ratios, y, [0.5, 1, 2, 3, 4])
    coverage = [row["couverture"] for row in rows]
    assert coverage == sorted(coverage, reverse=True)
    assert rows[-1]["risque"] <= rows[0]["risque"]


def test_output_ratio_and_windows():
    assert output_ratio(np.array([[1.0], [3.0]]), np.array([1.0]), 0.0) == pytest.approx(2.0 / np.std([1, 3], ddof=1))
    assert output_ratio(np.array([[2.0]]), np.array([1.0]), 0.0) == np.inf
    matrix = window_matrix([1, 2, 1], [1, 2], width=2, maximum=20)
    assert matrix.tolist() == [[1, 1], [1, 1]]


def test_stability_angle_decreases_with_sample_size():
    def angle(n):
        directions = []
        for seed in range(5):
            X, y = blobs(n, seed)
            directions.append(Model("class", C=100.0, p=0.8, ridge_c=1e-3).fit(X, y).w_)
        return mean_pairwise_angle(directions)

    assert angle(2000) < angle(50)
