"""Slow end-to-end tests of BMTM and HBMTM on a small simulated dataset."""

from __future__ import annotations

import numpy as np
import pytest

from bmtm import BMTM, HBMTM, SamplerConfig
from bmtm.simulation import get_scenario, simulate

pytestmark = pytest.mark.slow

SAMPLER = SamplerConfig(chains=2, warmup=500, draws=500, seed=11)


@pytest.fixture(scope="module")
def data():
    cfg = get_scenario("A", n_groups=5, cluster_sizes=(300,))
    return simulate(cfg, seed=3)


def _check(post, data, min_covered):
    summ = post.summary(prob=0.9)
    assert summ.shape[0] == 5
    assert np.isfinite(summ[["effect_median", "hdi_lower", "hdi_upper"]]).all().all()
    truth = data.true_effect
    covered = (summ["hdi_lower"] <= truth) & (truth <= summ["hdi_upper"])
    assert covered.sum() >= min_covered, (summ, truth)
    assert np.mean(np.abs(summ["effect_median"] - truth)) < 1.5
    assert (post.diagnostics["max_rhat"] < 1.1).all(), post.diagnostics


def test_bmtm_end_to_end(data):
    post = BMTM(data.neighborhood, sampler=SAMPLER).fit_by_group(data.y, data.group)
    assert post.effect_draws.shape == (SAMPLER.n_draws, 5)
    _check(post, data, min_covered=4)


def test_hbmtm_end_to_end(data):
    post = HBMTM(data.neighborhood, sampler=SAMPLER).fit(data.y, data.group)
    assert post.effect_draws.shape == (SAMPLER.n_draws, 5)
    # Partial pooling with only five groups shrinks the effects towards their
    # common mean, so coverage is checked more loosely than for BMTM.
    _check(post, data, min_covered=3)
    np.testing.assert_allclose(post.params["beta"], 50.0)


def test_parallel_chains_do_not_change_the_draws(data):
    # Every chain runs in its own CmdStan process with its own chain id, so
    # running the chains one after another gives bit-identical draws.
    keep = np.isin(data.group, [0, 1])
    y, group = data.y[keep], data.group[keep]
    posts = []
    for parallel in (1, 4):
        smp = SamplerConfig(
            chains=4, warmup=200, draws=200, seed=5, parallel_chains=parallel
        )
        posts.append(BMTM(data.neighborhood, sampler=smp).fit_by_group(y, group))
    a, b = posts
    np.testing.assert_array_equal(a.effect_draws, b.effect_draws)
    for k, v in a.params.items():
        np.testing.assert_array_equal(v, b.params[k], err_msg=k)
    np.testing.assert_array_equal(a.theta_hat.to_numpy(), b.theta_hat.to_numpy())


SMALL = SamplerConfig(chains=2, warmup=150, draws=150, seed=21)
OPTIONS = [
    (bm, et)
    for bm in ("untruncated", "truncated")
    for et in ("draws", "posterior_mean")
]


@pytest.fixture(scope="module")
def small_data(data):
    keep = np.isin(data.group, [0, 1])
    return data.y[keep], data.group[keep]


@pytest.fixture(scope="module")
def fits(small_data):
    """All option combinations of both models (cached for the module)."""
    y, group = small_data
    nk = get_scenario("A").neighborhood
    out = {}
    for cls in (BMTM, HBMTM):
        for bm, et in OPTIONS:
            model = cls(nk, sampler=SMALL, bunching_mean=bm, effect_theta=et)
            if cls is BMTM:
                out[cls.__name__, bm, et] = model.fit_by_group(y, group)
            else:
                out[cls.__name__, bm, et] = model.fit(y, group)
    return out


@pytest.mark.parametrize("model", ["BMTM", "HBMTM"])
@pytest.mark.parametrize("bm,et", OPTIONS)
def test_all_option_combinations_run(fits, model, bm, et):
    from bmtm import effect_draws

    post = fits[model, bm, et]
    assert post.effect_draws.shape == (SMALL.n_draws, 2)
    assert np.isfinite(post.effect_draws).all()
    assert (post.bunching_mean, post.effect_theta) == (bm, et)
    p = post.params
    gamma = {k: p[k] for k in ("beta", "omega", "delta")}
    on_theta_hat = effect_draws(
        {k: post.theta_hat[k].to_numpy() for k in "abq"},
        gamma,
        post.neighborhood,
        bunching_mean=bm,
    )
    if et == "posterior_mean":
        np.testing.assert_allclose(post.effect_draws, on_theta_hat)
    else:
        assert not np.allclose(post.effect_draws, on_theta_hat)
        # Same medians up to the first-step posterior spread of theta.
        np.testing.assert_allclose(
            np.median(post.effect_draws, axis=0),
            np.median(on_theta_hat, axis=0),
            atol=1.0,
        )
    # bunching_mean and effect_theta only change Delta, not the fits.
    ref = fits[model, "untruncated", "draws"]
    for k, v in p.items():
        np.testing.assert_array_equal(v, ref.params[k], err_msg=k)
    np.testing.assert_array_equal(post.theta_hat.to_numpy(), ref.theta_hat.to_numpy())
