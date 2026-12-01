import warnings

import numpy as np
import pytest
from scipy import integrate, stats

from bmtm.distributions import sm_pdf
from bmtm.effects import effect, effect_draws
from bmtm.regions import Neighborhood

NK = Neighborhood(50, 10)
THETA = {"a": 3.5, "b": 39.0, "q": 1.5}
GAMMA = {"beta": 50.0, "omega": 3.0, "delta": 4.0}


def _cond_mean(pdf, lo, hi):
    m, _ = integrate.quad(pdf, lo, hi, epsrel=1e-12)
    f, _ = integrate.quad(lambda y: y * pdf(y), lo, hi, epsrel=1e-12)
    return f / m


def test_effect_matches_numerical_att():
    sn = lambda y: stats.skewnorm.pdf(y, 4.0, loc=50.0, scale=3.0)  # noqa: E731
    sm = lambda y: sm_pdf(y, 3.5, 39.0, 1.5)  # noqa: E731
    ref = _cond_mean(sn, 40, 60) - _cond_mean(sm, 40, 60)
    got = effect(THETA, GAMMA, NK, bunching_mean="truncated")
    assert got == pytest.approx(ref, rel=1e-6)


def test_effect_untruncated_bunching_term():
    sm = lambda y: sm_pdf(y, 3.5, 39.0, 1.5)  # noqa: E731
    ref = stats.skewnorm.mean(4.0, loc=50.0, scale=3.0) - _cond_mean(sm, 40, 60)
    got = effect(THETA, GAMMA, NK, bunching_mean="untruncated")
    assert got == pytest.approx(ref, rel=1e-6)
    assert effect(THETA, GAMMA, NK) == got  # the default
    # Wide neighborhood relative to omega: the two choices differ only slightly.
    truncated = effect(THETA, GAMMA, NK, bunching_mean="truncated")
    assert got == pytest.approx(truncated, abs=0.05)
    assert got > truncated  # right-skewed tail beyond N_K
    with pytest.raises(ValueError):
        effect(THETA, GAMMA, NK, bunching_mean="other")


def test_effect_accepts_tuples_and_objects():
    from types import SimpleNamespace

    a = effect((3.5, 39.0, 1.5), (50.0, 3.0, 4.0), NK)
    b = effect(SimpleNamespace(**THETA), SimpleNamespace(**GAMMA), NK)
    assert a == pytest.approx(b)
    with pytest.raises(KeyError):
        effect({"a": 1.0, "b": 1.0}, GAMMA, NK)


def test_effect_draws_theta_hat_broadcasts_over_draws():
    rng = np.random.default_rng(0)
    n_draws, n_groups = 6, 4
    theta_hat = {
        "a": rng.uniform(3, 4, n_groups),
        "b": rng.uniform(35, 42, n_groups),
        "q": rng.uniform(1, 2, n_groups),
    }
    gamma = {
        "beta": 50.0,
        "omega": rng.uniform(2, 4, (n_draws, n_groups)),
        "delta": rng.uniform(2, 6, (n_draws, n_groups)),
    }
    d = effect_draws(theta_hat, gamma, NK)
    assert d.shape == (n_draws, n_groups)
    i, j = 3, 2
    ref = effect(
        {k: v[j] for k, v in theta_hat.items()},
        {"beta": 50.0, "omega": gamma["omega"][i, j], "delta": gamma["delta"][i, j]},
        NK,
    )
    assert d[i, j] == pytest.approx(ref, rel=1e-12)

    # Full theta draws are accepted as well.
    theta_draws = {
        k: np.broadcast_to(v, (n_draws, n_groups)) for k, v in theta_hat.items()
    }
    np.testing.assert_allclose(effect_draws(theta_draws, gamma, NK), d)


def test_effect_draws_shape_validation():
    gamma = {"beta": 50.0, "omega": np.ones((5, 3)), "delta": np.ones((5, 3))}
    with pytest.raises(ValueError):
        effect_draws({"a": np.ones(4), "b": np.ones(4), "q": np.ones(4)}, gamma, NK)
    with pytest.raises(ValueError):
        effect_draws(THETA, GAMMA, NK)


def _theta_gamma_draws(rng, n_theta, n_gamma, n_groups):
    theta = {
        "a": rng.uniform(3, 4, (n_theta, n_groups)),
        "b": rng.uniform(35, 42, (n_theta, n_groups)),
        "q": rng.uniform(1, 2, (n_theta, n_groups)),
    }
    gamma = {
        "beta": 50.0,
        "omega": rng.uniform(2, 4, (n_gamma, n_groups)),
        "delta": rng.uniform(2, 6, (n_gamma, n_groups)),
    }
    return theta, gamma


def _pointwise(theta, gamma, s_theta, s_gamma, j):
    return effect(
        {k: v[s_theta, j] for k, v in theta.items()},
        {
            "beta": 50.0,
            "omega": gamma["omega"][s_gamma, j],
            "delta": gamma["delta"][s_gamma, j],
        },
        NK,
    )


def test_effect_draws_pairs_theta_and_gamma_draws_by_index():
    rng = np.random.default_rng(1)
    theta, gamma = _theta_gamma_draws(rng, 7, 7, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = effect_draws(theta, gamma, NK)
    assert d.shape == (7, 3)
    for s in range(7):
        for j in range(3):
            assert d[s, j] == pytest.approx(
                _pointwise(theta, gamma, s, s, j), rel=1e-12
            )
    # Single group: 1-d draws on both sides.
    d1 = effect_draws(
        {k: v[:, 0] for k, v in theta.items()},
        {"beta": 50.0, "omega": gamma["omega"][:, 0], "delta": gamma["delta"][:, 0]},
        NK,
    )
    np.testing.assert_allclose(d1, d[:, 0], rtol=1e-14)
    # Draws differ from theta_hat at the same gamma draws.
    th = {k: v.mean(axis=0) for k, v in theta.items()}
    assert not np.allclose(effect_draws(th, gamma, NK), d)


@pytest.mark.parametrize("n_theta,n_gamma", [(3, 8), (8, 3)])
def test_effect_draws_cycles_the_shorter_draws(n_theta, n_gamma):
    rng = np.random.default_rng(2)
    theta, gamma = _theta_gamma_draws(rng, n_theta, n_gamma, 2)
    with pytest.warns(UserWarning, match="repeating the shorter set"):
        d = effect_draws(theta, gamma, NK)
    n = max(n_theta, n_gamma)
    assert d.shape == (n, 2)
    for s in range(n):
        for j in range(2):
            ref = _pointwise(theta, gamma, s % n_theta, s % n_gamma, j)
            assert d[s, j] == pytest.approx(ref, rel=1e-12)


def test_effect_draws_rejects_theta_draws_of_unequal_length():
    rng = np.random.default_rng(3)
    theta, gamma = _theta_gamma_draws(rng, 4, 4, 2)
    theta["q"] = theta["q"][:3]
    with pytest.raises(ValueError, match="different lengths"):
        effect_draws(theta, gamma, NK)


def test_effect_default_bunching_mean():
    import inspect

    from bmtm.effects import DEFAULT_BUNCHING_MEAN

    assert DEFAULT_BUNCHING_MEAN == "untruncated"
    for fn in (effect, effect_draws):
        default = inspect.signature(fn).parameters["bunching_mean"].default
        assert default == "untruncated"
