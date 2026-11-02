import numpy as np
import pytest
from scipy.sparse import csr_matrix

from hids.metrics_discrete import (
    class_given_call, gram_spectrum, hellinger, information_weights, js_divergence, kl_divergence, overlap, pairwise, smooth,
    unit_edit_distance, vdm_matrix, weighted_edit_distance,
)


@pytest.fixture
def vdm_input():
    return class_given_call(np.random.default_rng(0).integers(0, 50, size=(12, 7)))


@pytest.mark.parametrize("q", [1, 2])
def test_vdm_symmetric_zero_diagonal_triangle(vdm_input, q):
    d = vdm_matrix(vdm_input, q)
    assert np.array_equal(d, d.T)
    assert np.all(np.diag(d) == 0)
    assert np.all(d[:, None, :] <= d[:, :, None] + d[None, :, :].transpose(0, 1, 2) + 1e-12)


def test_laplace_alpha():
    assert class_given_call([[0, 2]], alpha=1).tolist() == [[0.25, 0.75]]


def test_overlap():
    assert overlap(3, 3) == 0 and overlap(3, 4) == 1


def test_js_bounded_hellinger_range_kl_asymmetric():
    rng = np.random.default_rng(1)
    P, Q = smooth(rng.integers(0, 30, size=(50, 8))), smooth(rng.integers(0, 30, size=(50, 8)))
    assert np.all(js_divergence(P, Q) <= np.log(2) + 1e-12)
    assert js_divergence(np.array([1 - 1e-12, 1e-12]), np.array([1e-12, 1 - 1e-12])) == pytest.approx(np.log(2), abs=1e-6)
    h = hellinger(P, Q)
    assert np.all((h >= 0) & (h <= 1))
    assert not np.allclose(kl_divergence(P, Q), kl_divergence(Q, P))


def test_edit_distance_unit_is_levenshtein():
    assert unit_edit_distance("kitten", "sitting") == 3
    a = np.array([ord(c) - 97 for c in "kitten"])
    b = np.array([ord(c) - 97 for c in "sitting"])
    substitution = 1.0 - np.eye(26)
    assert weighted_edit_distance(a, b, substitution) == 3


def test_edit_distance_uses_substitution_cost():
    substitution = np.array([[0.0, 0.2], [0.2, 0.0]])
    assert weighted_edit_distance([0], [1], substitution) == pytest.approx(0.2)
    assert weighted_edit_distance([0, 0], [1], substitution) == pytest.approx(1.2)


def test_information_weights_nonnegative_and_reproducible():
    rng = np.random.default_rng(2)
    y = np.array([0, 1] * 100)
    X = rng.integers(0, 2, size=(200, 10)).astype(float)
    X[:, 0] = y
    first = information_weights(csr_matrix(X), y, 7)
    assert np.all(first >= 0) and first[0] == first.max() and first[0] > 0
    assert np.array_equal(first, information_weights(csr_matrix(X), y, 7))


def test_js_and_hellinger_kernels_positive_semidefinite():
    P = smooth(np.random.default_rng(3).integers(0, 100, size=(100, 30)))
    for function in (js_divergence, hellinger):
        low, high = gram_spectrum(pairwise(function, P), 1.0)
        assert low >= -1e-8 * high
