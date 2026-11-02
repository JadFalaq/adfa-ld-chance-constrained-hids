import numpy as np
import pytest

from hids.counts_tests import fit_nb, fit_poisson, fit_zinb, holm, lrt_poisson_nb, pearson_gof, window_counts, zero_fraction

N = 500
SIMULATIONS = 200


def test_lrt_size_on_poisson():
    rng = np.random.default_rng(1)
    rejected = 0
    for _ in range(SIMULATIONS):
        y = rng.poisson(5.0, size=N)
        rejected += lrt_poisson_nb(fit_poisson(y), fit_nb(y))[1] < 0.05
    assert 0.02 <= rejected / SIMULATIONS <= 0.09


def test_lrt_power_on_nb_r2():
    rng = np.random.default_rng(2)
    rejected = 0
    for _ in range(SIMULATIONS):
        y = rng.negative_binomial(2.0, 2.0 / (2.0 + 5.0), size=N)
        rejected += lrt_poisson_nb(fit_poisson(y), fit_nb(y))[1] < 0.05
    assert rejected / SIMULATIONS > 0.95


def test_nb_recovers_r_with_offset():
    rng = np.random.default_rng(3)
    lengths = rng.integers(100, 2000, size=5000)
    mu = 0.01 * lengths
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    fit = fit_nb(y, np.log(lengths))
    assert fit.converged and abs(fit.r - 2.0) <= 0.15 * 2.0
    assert np.mean(fit.mu / lengths) == pytest.approx(0.01, rel=0.05)


def test_zinb_recovers_pi0():
    rng = np.random.default_rng(4)
    counts = rng.negative_binomial(3.0, 3.0 / (3.0 + 6.0), size=N * 10)
    y = np.where(rng.random(N * 10) < 0.3, 0, counts)
    fit = fit_zinb(y)
    assert fit.converged and abs(fit.pi0 - 0.3) <= 0.05


def test_pearson_size_under_null():
    rng = np.random.default_rng(5)
    rejected = 0
    for _ in range(SIMULATIONS):
        y = rng.poisson(4.0, size=N)
        rejected += pearson_gof(y, fit_poisson(y))[2] < 0.05
    assert 0.02 <= rejected / SIMULATIONS <= 0.09


def test_zero_fraction_correct_on_simulated_data():
    rng = np.random.default_rng(6)
    y = rng.poisson(1.0, size=20000)
    observed, predicted, se = zero_fraction(y, fit_poisson(y))
    assert predicted == pytest.approx(np.exp(-1), abs=0.01)
    assert abs(observed - predicted) < 0.01 and se < 3
    zero_inflated = np.where(rng.random(20000) < 0.3, 0, y)
    assert zero_fraction(zero_inflated, fit_poisson(zero_inflated))[2] > 3
    assert zero_fraction(zero_inflated, fit_zinb(zero_inflated))[2] < 3


def test_holm_hand_example():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(holm([np.nan, 0.5])[0])


def test_windows_do_not_cross_and_count_correctly():
    tokens = [1, 2, 1, 1, 3, 1]
    assert window_counts(tokens, [1, 3], width=4, step=2).tolist() == [[3, 0], [3, 1]]
    assert len(window_counts([1, 2], [1], width=76, step=10)) == 0
