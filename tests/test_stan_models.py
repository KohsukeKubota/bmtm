"""Slow tests: compilation and parameter recovery of the four Stan models.

Data are synthesised here with small self-contained helpers (no dependency on
``bmtm.simulation``). Each fit uses 2 chains and a few hundred draws.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bmtm import priors
from bmtm._stan import MODEL_NAMES, compile_model, sample

pytestmark = pytest.mark.slow

K, H = 50.0, 10.0
L, U = K - H, K + H
MCMC = dict(chains=2, warmup=400, draws=400, adapt_delta=0.9, parallel_chains=2)


# --------------------------------------------------------------------------
# Synthetic data helpers
# --------------------------------------------------------------------------
def sm_cdf(y, a, b, q):
    return 1.0 - (1.0 + (y / b) ** a) ** (-q)


def sm_ppf(u, a, b, q):
    return b * ((1.0 - u) ** (-1.0 / q) - 1.0) ** (1.0 / a)


def sm_outside(rng, n, a, b, q, intervals):
    """Draw n SM variates conditioned to lie outside the given intervals."""
    out = np.empty(0)
    while out.size < n:
        y = sm_ppf(rng.uniform(size=2 * n), a, b, q)
        keep = np.ones(y.size, dtype=bool)
        for lo, hi in intervals:
            keep &= ~((y >= lo) & (y <= hi))
        out = np.concatenate([out, y[keep]])
    return out[:n]


def sm_between(rng, n, a, b, q, lo, hi):
    """Draw n SM variates truncated to [lo, hi] by inversion."""
    u = rng.uniform(sm_cdf(lo, a, b, q), sm_cdf(hi, a, b, q), size=n)
    return sm_ppf(u, a, b, q)


def skewnorm_between(rng, n, beta, omega, delta, lo, hi):
    """Draw n skew-normal variates truncated to [lo, hi] by inversion."""
    dist = stats.skewnorm(delta, loc=beta, scale=omega)
    u = rng.uniform(dist.cdf(lo), dist.cdf(hi), size=n)
    return np.clip(dist.ppf(u), lo, hi)


def truncated_mixture(rng, n, pi, gamma, theta):
    """Draw from the N_K-truncated mixture used by the inside models."""
    z = rng.uniform(size=n) < pi
    y = np.empty(n)
    y[z] = skewnorm_between(rng, int(z.sum()), *gamma, L, U)
    y[~z] = sm_between(rng, int((~z).sum()), *theta, L, U)
    return y


def assert_converged(fit, max_rhat=1.05):
    assert fit.max_rhat < max_rhat, fit.max_rhat
    assert fit.num_divergent <= 0.01 * fit.chains * fit.draws_per_chain


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def models():
    return {name: compile_model(name) for name in MODEL_NAMES}


def test_all_models_compile(models):
    for name, model in models.items():
        assert model.exe_file is not None, name
    # A second call reuses the cached executable.
    assert compile_model("outside_sm").exe_file == models["outside_sm"].exe_file


def test_outside_sm_recovers_parameters(models):
    rng = np.random.default_rng(1)
    a, b, q = 3.5, 39.0, 1.5
    y = sm_outside(rng, 3000, a, b, q, [(L, U)])
    data = {
        "N": y.size,
        "y": y,
        "L": L,
        "U": U,
        **priors.paper_simulation_bmtm().outside.to_stan_data(),
    }
    fit = sample(models["outside_sm"], data, seed=11, **MCMC)
    assert_converged(fit)
    assert fit["a"].shape == (MCMC["chains"] * MCMC["draws"],)
    for name, truth in (("a", a), ("b", b), ("q", q)):
        est = np.median(fit[name])
        assert abs(est - truth) / truth < 0.25, (name, est, truth)


def test_outside_sm_hier_recovers_parameters(models):
    rng = np.random.default_rng(2)
    G, n_g = 8, 250
    theta = np.column_stack(
        [
            np.exp(rng.normal(np.log(3.5), 0.1, G)),
            np.exp(rng.normal(np.log(39.0), 0.05, G)),
            np.exp(rng.normal(np.log(1.5), 0.1, G)),
        ]
    )
    y = np.concatenate([sm_outside(rng, n_g, *t, [(L, U)]) for t in theta])
    group = np.repeat(np.arange(1, G + 1), n_g)
    data = {
        "N": y.size,
        "y": y,
        "G": G,
        "group": group,
        "L": L,
        "U": U,
        **priors.paper_simulation_hbmtm().outside.to_stan_data(),
    }
    fit = sample(models["outside_sm_hier"], data, seed=12, **MCMC)
    assert_converged(fit)
    assert fit["a"].shape == (MCMC["chains"] * MCMC["draws"], G)
    for j, name in enumerate(("a", "b", "q")):
        est = np.median(fit[name], axis=0)
        rel = np.abs(est - theta[:, j]) / theta[:, j]
        assert np.all(rel < 0.3), (name, est, theta[:, j])


def test_inside_mix_recovers_parameters(models):
    rng = np.random.default_rng(3)
    theta = (3.5, 39.0, 1.5)
    omega, delta, pi = 3.0, 4.0, 0.3
    y = truncated_mixture(rng, 1000, pi, (K, omega, delta), theta)
    data = {
        "N": y.size,
        "y": y,
        "K": K,
        "L": L,
        "U": U,
        "a_hat": theta[0],
        "b_hat": theta[1],
        "q_hat": theta[2],
        **priors.paper_simulation_bmtm().inside.to_stan_data(),
    }
    fit = sample(models["inside_mix"], data, seed=13, **MCMC)
    assert_converged(fit)
    assert np.all(fit["beta"] == K)
    assert abs(np.median(fit["pi"]) - pi) < 0.08
    assert abs(np.median(fit["omega"]) - omega) / omega < 0.3
    assert abs(np.median(fit["delta"]) - delta) < 2.5


def _hier_inside_data(rng):
    G, n_g = 4, 400
    theta = np.array(
        [[3.3, 37.0, 1.4], [3.5, 39.0, 1.5], [3.8, 41.0, 1.7], [3.5, 40.0, 1.5]]
    )
    omega = np.array([2.5, 3.0, 3.5, 3.0])
    delta = np.array([1.5, 2.0, 2.5, 2.0])
    pi = np.array([0.2, 0.3, 0.4, 0.25])
    beta = np.full(G, K)
    ys = [
        truncated_mixture(rng, n_g, pi[g], (beta[g], omega[g], delta[g]), theta[g])
        for g in range(G)
    ]
    data = {
        "N": G * n_g,
        "y": np.concatenate(ys),
        "G": G,
        "group": np.repeat(np.arange(1, G + 1), n_g),
        "K": K,
        "L": L,
        "U": U,
        "a_hat": theta[:, 0],
        "b_hat": theta[:, 1],
        "q_hat": theta[:, 2],
        **priors.paper_simulation_hbmtm().inside.to_stan_data(),
    }
    return data, omega, delta, pi


def test_inside_mix_hier_recovers_parameters(models):
    rng = np.random.default_rng(4)
    data, omega, delta, pi = _hier_inside_data(rng)
    fit = sample(models["inside_mix_hier"], data, seed=14, **MCMC)
    assert_converged(fit)
    n = MCMC["chains"] * MCMC["draws"]
    for name in ("beta", "omega", "delta", "pi"):
        assert fit[name].shape == (n, data["G"])
    assert np.all(fit["beta"] == K)
    assert np.all(np.abs(np.median(fit["pi"], axis=0) - pi) < 0.1)
    assert np.all(np.abs(np.median(fit["omega"], axis=0) - omega) / omega < 0.35)
    assert np.all(np.abs(np.median(fit["delta"], axis=0) - delta) < 2.0)


def _shuffle_with_empty_group(rng, data, empty):
    """Shuffle the observations and add a group label without observations.

    Groups ``>= empty`` are shifted up by one, so label ``empty`` is unused
    and ``G`` grows by one.
    """
    group = np.asarray(data["group"])
    group = group + (group >= empty)
    perm = rng.permutation(group.size)
    out = dict(data)
    out["y"] = np.asarray(data["y"])[perm]
    out["group"] = group[perm]
    out["G"] = data["G"] + 1
    for k in ("a_hat", "b_hat", "q_hat"):
        if k in data:
            out[k] = np.insert(np.asarray(data[k]), empty - 1, np.asarray(data[k])[0])
    return out


def test_outside_sm_hier_unsorted_labels_and_empty_group(models):
    rng = np.random.default_rng(22)
    G, n_g = 6, 250
    theta = np.column_stack(
        [
            np.exp(rng.normal(np.log(3.5), 0.1, G)),
            np.exp(rng.normal(np.log(39.0), 0.05, G)),
            np.exp(rng.normal(np.log(1.5), 0.1, G)),
        ]
    )
    y = np.concatenate([sm_outside(rng, n_g, *t, [(L, U)]) for t in theta])
    data = {
        "N": y.size,
        "y": y,
        "G": G,
        "group": np.repeat(np.arange(1, G + 1), n_g),
        "L": L,
        "U": U,
        **priors.paper_simulation_hbmtm().outside.to_stan_data(),
    }
    empty = 3
    data = _shuffle_with_empty_group(rng, data, empty)
    assert np.any(np.diff(data["group"]) < 0)
    fit = sample(models["outside_sm_hier"], data, seed=22, **MCMC)
    assert_converged(fit)
    with_data = [g for g in range(G + 1) if g != empty - 1]
    for j, name in enumerate(("a", "b", "q")):
        est = np.median(fit[name], axis=0)
        assert np.all(np.isfinite(est))
        rel = np.abs(est[with_data] - theta[:, j]) / theta[:, j]
        assert np.all(rel < 0.3), (name, est, theta[:, j])


def test_inside_mix_hier_unsorted_labels_and_empty_group(models):
    rng = np.random.default_rng(23)
    data, omega, delta, pi = _hier_inside_data(rng)
    empty = 2
    data = _shuffle_with_empty_group(rng, data, empty)
    assert np.any(np.diff(data["group"]) < 0)
    fit = sample(models["inside_mix_hier"], data, seed=23, **MCMC)
    assert_converged(fit)
    with_data = [g for g in range(data["G"]) if g != empty - 1]
    assert np.all(np.isfinite(np.median(fit["pi"], axis=0)))
    assert np.all(np.abs(np.median(fit["pi"], axis=0)[with_data] - pi) < 0.1)
    est_omega = np.median(fit["omega"], axis=0)[with_data]
    assert np.all(np.abs(est_omega - omega) / omega < 0.35)
    assert np.all(np.abs(np.median(fit["delta"], axis=0)[with_data] - delta) < 2.0)
