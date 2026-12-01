import numpy as np
import pytest
from scipy import stats

from bmtm.metrics import average_length, coverage, hdi, interval_score, mae


def test_hdi_normal_is_central():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200_000)
    lo, up = hdi(x, prob=0.9)
    z = stats.norm.ppf(0.95)
    assert lo == pytest.approx(-z, abs=0.02)
    assert up == pytest.approx(z, abs=0.02)


def test_hdi_exponential_starts_at_zero():
    rng = np.random.default_rng(1)
    x = rng.exponential(size=200_000)
    lo, up = hdi(x, prob=0.9)
    # Shortest 90% interval of Exp(1) is [0, -log(0.1)].
    assert lo == pytest.approx(0.0, abs=1e-3)
    assert up == pytest.approx(-np.log(0.1), abs=0.03)


def test_hdi_small_exact_example():
    x = np.array([0.0, 1.0, 1.1, 1.2, 5.0])
    # prob=0.6 -> m=3: candidate widths [1.2, 4.0]; shortest is [0, 1.2].
    lo, up = hdi(x, prob=0.6)
    assert (lo, up) == (0.0, 1.2)


def test_hdi_axis_and_nan():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((5000, 3))
    x[10, 1] = np.nan
    lo, up = hdi(x, prob=0.9, axis=0)
    assert lo.shape == (3,)
    assert np.isnan(lo[1]) and np.isnan(up[1])
    assert np.all(np.isfinite(lo[[0, 2]]))
    lo_t, up_t = hdi(x.T, prob=0.9, axis=1)
    np.testing.assert_array_equal(lo_t, lo)
    with pytest.raises(ValueError):
        hdi(x, prob=1.0)


def test_point_and_interval_metrics_by_hand():
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    est = np.array([1.5, 2.0, 2.0, 4.5])
    lower = np.array([0.0, 2.5, 2.0, 3.0])
    upper = np.array([2.0, 3.0, 2.5, 5.0])
    assert mae(est, truth) == pytest.approx((0.5 + 0 + 1 + 0.5) / 4)
    assert coverage(lower, upper, truth) == pytest.approx(2 / 4)
    assert average_length(lower, upper) == pytest.approx((2 + 0.5 + 0.5 + 2) / 4)
    alpha = 0.1
    # Group 2: truth 2.0 < l=2.5 -> 0.5 + 20 * 0.5 = 10.5.
    # Group 3: truth 3.0 > u=2.5 -> 0.5 + 20 * 0.5 = 10.5.
    expected = (2.0 + 10.5 + 10.5 + 2.0) / 4
    assert interval_score(lower, upper, truth, alpha=alpha) == pytest.approx(expected)
    assert interval_score(lower, upper, truth, alpha=0.5) == pytest.approx(
        (2.0 + 2.5 + 2.5 + 2.0) / 4
    )


def test_interval_boundaries_count_as_covered():
    assert coverage([1.0], [2.0], [1.0]) == 1.0
    assert coverage([1.0], [2.0], [2.0]) == 1.0
    assert interval_score([1.0], [2.0], [2.0]) == pytest.approx(1.0)


def test_nan_policies():
    truth = np.array([1.0, 2.0, np.nan])
    est = np.array([1.0, 3.0, 0.0])
    assert np.isnan(mae(est, truth))
    assert mae(est, truth, nan_policy="omit") == pytest.approx(0.5)
    with pytest.raises(ValueError):
        mae(est, truth, nan_policy="raise")
    lower = np.array([0.0, np.nan, 0.0])
    upper = np.array([2.0, 3.0, 1.0])
    t = np.array([1.0, 2.0, 5.0])
    assert np.isnan(coverage(lower, upper, t))
    assert coverage(lower, upper, t, nan_policy="omit") == pytest.approx(0.5)
    assert np.isnan(interval_score(lower, upper, t))
    assert interval_score(lower, upper, t, nan_policy="omit") == pytest.approx(
        (2.0 + (1.0 + 20 * 4.0)) / 2
    )
    assert np.isnan(mae([np.nan], [1.0], nan_policy="omit"))
    with pytest.raises(ValueError):
        mae(est, truth, nan_policy="drop")


def test_axis_argument():
    est = np.zeros((2, 3))
    truth = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 3.0]])
    np.testing.assert_allclose(mae(est, truth, axis=1), [2.0, 1.0])
