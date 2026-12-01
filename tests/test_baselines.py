import numpy as np
import pytest

from bmtm.baselines import rdd_effect, rdd_effect_by_group, reflected_kde
from bmtm.simulation import get_scenario, simulate


def test_reflected_kde_degenerate():
    assert np.isnan(reflected_kde([1.0], 1.0))
    assert np.isnan(reflected_kde([1.0, 1.0], 1.0))


def test_rdd_uniform_is_about_zero():
    rng = np.random.default_rng(1)
    est = [rdd_effect(rng.uniform(0, 100, 20000)) for _ in range(5)]
    # K * f with f = 1/10 inside each window: a jump of 0.01 would give 0.5.
    assert abs(np.mean(est)) < 0.25


def test_rdd_positive_with_mass_just_above_threshold():
    rng = np.random.default_rng(2)
    base = rng.uniform(0, 100, 20000)
    bunch = rng.uniform(50, 52, 1000)
    est = rdd_effect(np.concatenate([base, bunch]))
    assert est > 1.0


def test_rdd_window_endpoints():
    # 40 belongs to W-, 50 to W+, 60 to W+, 60.5 to neither.
    y = np.array([40.0, 45.0, 50.0, 60.0, 60.5])
    assert np.isfinite(rdd_effect(y))
    assert np.isnan(rdd_effect(np.array([39.9, 45.0, 50.0, 60.0])))


def test_rdd_by_group_on_simulation():
    d = simulate(get_scenario("A", n_groups=8), seed=0)
    est = rdd_effect_by_group(d.y, d.group)
    assert est.shape == (8,)
    assert np.all(np.isfinite(est))
    assert est[0] == rdd_effect(d.y[d.group == 0])
    with pytest.raises(ValueError):
        rdd_effect_by_group(d.y, d.group[:-1])


# ---------------------------------------------------------------------------
# Independent transcription of the construction of the paper's Table 1
# ---------------------------------------------------------------------------
def _reference_sample_kde(x: np.ndarray, t: float) -> float:
    """Direct transcription of the "sample" KDE, independent of the package."""
    n = x.size
    h = np.std(x, ddof=1) * n ** (-0.2)
    m, big_m = x.min(), x.max()
    total = 0.0
    for xi in x:
        for c in (xi, 2.0 * m - xi, 2.0 * big_m - xi):
            u = (t - c) / h
            total += np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi)
    return total / (n * h)


def _reference_sample_rdd(y: np.ndarray, k: float = 50.0, w: float = 10.0) -> float:
    left = y[(y >= k - w) & (y < k)]
    right = y[(y >= k) & (y <= k + w)]
    if left.size < 2 or right.size < 2:
        return float("nan")
    f_minus = _reference_sample_kde(left, left.max())
    f_plus = _reference_sample_kde(right, right.min())
    return k * (f_plus - f_minus)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rdd_sample_matches_reference(seed):
    d = simulate(get_scenario("B", n_groups=8), seed=seed)
    for g in range(8):
        yg = d.y[d.group == g]
        got = rdd_effect(yg)
        ref = _reference_sample_rdd(yg)
        if np.isnan(ref):
            assert np.isnan(got)
            continue
        assert got == pytest.approx(ref, rel=1e-12, abs=0.0)


def test_rdd_by_group_matches_single_group():
    rng = np.random.default_rng(5)
    y = rng.uniform(30, 70, 300)
    est = rdd_effect_by_group(y, np.repeat([0, 1], 150))
    assert est[1] == rdd_effect(y[150:])


def test_reflected_kde_matches_reference():
    rng = np.random.default_rng(3)
    x = rng.uniform(41, 49, 50)
    t = np.array([x.min(), 45.0, x.max()])
    got = reflected_kde(x, t)
    ref = [_reference_sample_kde(x, ti) for ti in t]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0)


def test_rdd_nan_cases():
    # Fewer than two observations in a window.
    assert np.isnan(rdd_effect(np.array([45.0, 55.0, 56.0])))
    assert np.isnan(rdd_effect(np.array([41.0, 42.0, 55.0])))
    # Zero standard deviation in a window.
    assert np.isnan(rdd_effect(np.array([45.0, 45.0, 55.0, 56.0])))
    assert np.isnan(rdd_effect(np.array([41.0, 42.0, 55.0, 55.0])))
    assert np.isfinite(rdd_effect(np.array([41.0, 42.0, 55.0, 56.0])))
