from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from hids.evaluate import average_precision, clopper_pearson_upper, fold_average_precision

ROOT = Path(__file__).resolve().parents[1]


def test_fold_average_precision_is_mean_of_fold_aps_and_scale_free():
    rng = np.random.default_rng(0)
    folds = []
    for scale in (1.0, 50.0):
        positive = np.array([True] * 20 + [False] * 80)
        scores = scale * (positive * 1.0 + rng.normal(size=100))
        folds.append((scores, positive, np.arange(100)))
    expected = np.mean([average_precision_score(p, s) for s, p, _ in folds])
    point, (low, high) = fold_average_precision(folds, np.random.default_rng(1), n_boot=200)
    assert point == pytest.approx(expected)
    assert low <= point <= high
    rescaled = [(s / s.std(), p, g) for s, p, g in folds]
    assert fold_average_precision(rescaled, np.random.default_rng(1))[0] == pytest.approx(point)


def test_bootstrap_reproducible_with_seed():
    rng = np.random.default_rng(2)
    positive = np.array([True] * 10 + [False] * 30)
    folds = [(rng.normal(size=40) + positive, positive, np.repeat(np.arange(20), 2))]
    first = fold_average_precision(folds, np.random.default_rng(5), n_boot=100)
    assert first == fold_average_precision(folds, np.random.default_rng(5), n_boot=100)


def test_extra_metrics_script_reads_no_sealed_data():
    source = (ROOT / "scripts" / "15_extra_metrics.py").read_text(encoding="utf-8")
    code = source.split('"""', 2)[2]
    assert "load_test" not in code and "final_cache" not in code


def test_average_precision_matches_sklearn_with_ties():
    rng = np.random.default_rng(3)
    for _ in range(20):
        positive = rng.random(300) < 0.2
        scores = np.round(rng.normal(size=300) + positive, 1)
        assert average_precision(positive, scores) == pytest.approx(average_precision_score(positive, scores), abs=1e-12)


def test_clopper_pearson_upper_zero_failures_matches_guide():
    # Guide étudiant : 0 fausse alarme sur n cas, borne 1 - delta^(1/n) ; environ 299 cas pour 1 %.
    assert clopper_pearson_upper(0, 299) == pytest.approx(1 - 0.05 ** (1 / 299))
    assert clopper_pearson_upper(0, 299) < 0.01 < clopper_pearson_upper(0, 298)
    assert clopper_pearson_upper(0, 2995) < 0.001


def test_clopper_pearson_upper_above_estimate_and_monotone():
    assert 0.05 < clopper_pearson_upper(5, 100) < 0.12
    assert clopper_pearson_upper(5, 100) > clopper_pearson_upper(4, 100)
    assert clopper_pearson_upper(10, 10) == 1.0


def test_figures_script_reads_no_sealed_data():
    source = (ROOT / "scripts" / "19_figures.py").read_text(encoding="utf-8")
    assert "load_test" not in source and "final_cache" not in source
