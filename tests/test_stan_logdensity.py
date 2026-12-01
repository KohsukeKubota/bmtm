"""Slow tests: the log density of every Stan model matches an independent
numpy / scipy implementation.

The reference follows the conventions of CmdStan's ``log_prob`` with
``jacobian=True``: the log density is evaluated at the unconstrained
parameters, includes the log Jacobian of every constraining transform
(``log x`` for ``<lower=0>`` parameters) and drops the constants of ``~``
statements (``x ~ normal(m, s)`` contributes ``-(x - m)^2 / (2 s^2)``).
Statements written as ``target +=`` keep all their terms.

The data are a small scenario A data set with an additional group without
observations (hierarchical models), and the parameter points are drawn from
the priors (some with tripled scales).

The outside models evaluate ``sum log1p_exp(a (log y - log b))`` with
``bernoulli_logit_glm_lpmf``, which replaces ``log1p_exp(x)`` by ``x`` for
``x > 20``; the comparison allows for exactly that difference,
``(q + 1) log1p(exp(-x))`` per such observation (below ``2.1e-9 (q + 1)``).
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from scipy import special

from bmtm import priors
from bmtm._stan import MODEL_NAMES, compile_model
from bmtm.simulation import get_scenario, simulate

pytestmark = pytest.mark.slow

RTOL = 1e-10
N_POINTS = 8
GLM_CUTOFF = 20.0


# --------------------------------------------------------------------------
# Independent reference
# --------------------------------------------------------------------------
def _kernel(x, loc, scale):
    """Normal log kernel of a ``~`` statement (constants dropped)."""
    return float(np.sum(-0.5 * ((np.asarray(x, dtype=float) - loc) / scale) ** 2))


def _sm_x(y, a, b):
    return a * (np.log(y) - np.log(b))


def _sm_logpdf(y, a, b, q):
    """Singh-Maddala log density ``a q y^(a-1) / b^a / (1 + (y/b)^a)^(q+1)``."""
    return (
        np.log(a)
        + np.log(q)
        + (a - 1) * np.log(y)
        - a * np.log(b)
        - (q + 1) * np.logaddexp(0.0, _sm_x(y, a, b))
    )


def _sm_log_sf(y, a, b, q):
    """log(1 - G(y)) = -q log(1 + (y / b)^a)."""
    return -q * np.logaddexp(0.0, _sm_x(y, a, b))


def _sm_log_mass_outside(L, U, a, b, q):
    """log[G(L) + 1 - G(U)], the SM mass outside [L, U] (L > 0)."""
    log_cdf_lower = np.log(-np.expm1(_sm_log_sf(L, a, b, q)))
    return np.logaddexp(log_cdf_lower, _sm_log_sf(U, a, b, q))


def _sm_log_mass_between(L, U, a, b, q):
    """log[G(U) - G(L)]."""
    return np.log(np.exp(_sm_log_sf(L, a, b, q)) - np.exp(_sm_log_sf(U, a, b, q)))


def _skewnorm_logpdf(y, beta, omega, delta):
    z = (y - beta) / omega
    return (
        np.log(2.0)
        - np.log(omega)
        - 0.5 * z**2
        - 0.5 * np.log(2.0 * np.pi)
        + special.log_ndtr(delta * z)
    )


def _glm_allowance(y, a, b, q):
    """Difference of Stan's GLM evaluation from the exact SM log density."""
    x = _sm_x(y, a, b)
    big = x > GLM_CUTOFF
    return float(np.sum(((q + 1) * np.log1p(np.exp(-x)))[big]))


def _positive(u):
    """Constrained value and log Jacobian of a ``<lower=0>`` parameter."""
    return np.exp(u), float(np.sum(u))


def ref_outside_sm(data, p):
    y = np.asarray(data["y"], dtype=float)
    lp = sum(
        _kernel(p[f"log_{k}"], data[f"log_{k}_loc"], data[f"log_{k}_scale"])
        for k in "abq"
    )
    a, b, q = (np.exp(p[f"log_{k}"]) for k in "abq")
    lp += float(np.sum(_sm_logpdf(y, a, b, q)))
    lp -= y.size * float(_sm_log_mass_outside(data["L"], data["U"], a, b, q))
    return lp, _glm_allowance(y, a, b, q)


def ref_outside_sm_hier(data, p):
    y = np.asarray(data["y"], dtype=float)
    g = np.asarray(data["group"]) - 1
    n_g = np.bincount(g, minlength=int(data["G"]))
    lp, theta = 0.0, {}
    for k in "abq":
        sigma, log_jac = _positive(p[f"log_sigma_{k}"])
        lp += log_jac
        lp += _kernel(p[f"mu_{k}"], data[f"mu_{k}_loc"], data[f"mu_{k}_scale"])
        lp += _kernel(sigma, data[f"sigma_{k}_loc"], data[f"sigma_{k}_scale"])
        lp += _kernel(p[f"z_{k}"], 0.0, 1.0)
        theta[k] = np.exp(p[f"mu_{k}"] + sigma * np.asarray(p[f"z_{k}"]))
    a, b, q = theta["a"], theta["b"], theta["q"]
    lp += float(np.sum(_sm_logpdf(y, a[g], b[g], q[g])))
    lp -= float(np.sum(n_g * _sm_log_mass_outside(data["L"], data["U"], a, b, q)))
    return lp, _glm_allowance(y, a[g], b[g], q[g])


def _log_mix(y, g, K, L, U, omega, delta, logit_pi, a_hat, b_hat, q_hat):
    """sum_i log[pi f(y_i) + (1 - pi) g(y_i | theta_hat) / (G(U) - G(L))]."""
    log_f = _skewnorm_logpdf(y, K, omega[g], delta[g])
    log_g = _sm_logpdf(y, a_hat[g], b_hat[g], q_hat[g]) - _sm_log_mass_between(
        L, U, a_hat, b_hat, q_hat
    )[g]
    return float(
        np.sum(
            np.logaddexp(
                special.log_expit(logit_pi[g]) + log_f,
                special.log_expit(-logit_pi[g]) + log_g,
            )
        )
    )


def ref_inside_mix(data, p):
    y = np.asarray(data["y"], dtype=float)
    omega, lp = _positive(p["log_omega"])
    lp += _kernel(omega, data["omega_loc"], data["omega_scale"])
    lp += _kernel(p["delta"], data["delta_loc"], data["delta_scale"])
    lp += _kernel(p["logit_pi"], data["logit_pi_loc"], data["logit_pi_scale"])
    g = np.zeros(y.size, dtype=int)
    theta_hat = [np.array([data[k]]) for k in ("a_hat", "b_hat", "q_hat")]
    lp += _log_mix(
        y,
        g,
        data["K"],
        data["L"],
        data["U"],
        np.array([omega]),
        np.array([p["delta"]]),
        np.array([p["logit_pi"]]),
        *theta_hat,
    )
    return lp, 0.0


def ref_inside_mix_hier(data, p):
    y = np.asarray(data["y"], dtype=float)
    g = np.asarray(data["group"]) - 1
    lp, eff = 0.0, {}
    for k in ("omega", "delta", "pi"):
        sigma, log_jac = _positive(p[f"log_sigma_{k}"])
        lp += log_jac
        lp += _kernel(p[f"mu_{k}"], data[f"mu_{k}_loc"], data[f"mu_{k}_scale"])
        lp += _kernel(sigma, data[f"sigma_{k}_loc"], data[f"sigma_{k}_scale"])
        lp += _kernel(p[f"z_{k}"], 0.0, 1.0)
        eff[k] = p[f"mu_{k}"] + sigma * np.asarray(p[f"z_{k}"])
    theta_hat = [np.asarray(data[k], dtype=float) for k in ("a_hat", "b_hat", "q_hat")]
    lp += _log_mix(
        y,
        g,
        data["K"],
        data["L"],
        data["U"],
        np.exp(eff["omega"]),
        eff["delta"],
        eff["pi"],
        *theta_hat,
    )
    return lp, 0.0


REFERENCE = {
    "outside_sm": ref_outside_sm,
    "outside_sm_hier": ref_outside_sm_hier,
    "inside_mix": ref_inside_mix,
    "inside_mix_hier": ref_inside_mix_hier,
}


# --------------------------------------------------------------------------
# Data and parameter points
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def datasets():
    sim = simulate(get_scenario("A", n_groups=4), seed=5)
    nk = sim.neighborhood
    L, U, K = nk.lower, nk.upper, float(nk.threshold)
    tp = sim.true_params
    inside = nk.contains(sim.y)
    # Hierarchical data: groups 1..4 plus a fifth group without observations.
    G = sim.n_groups + 1
    theta_hat = {k: np.append(tp[k], tp[k][0]) for k in ("a", "b", "q")}
    g0 = sim.group == 0
    return {
        "outside_sm": {
            "N": int(np.sum(g0 & ~inside)),
            "y": sim.y[g0 & ~inside],
            "L": L,
            "U": U,
            **priors.paper_simulation_bmtm().outside.to_stan_data(),
        },
        "outside_sm_hier": {
            "N": int(np.sum(~inside)),
            "y": sim.y[~inside],
            "G": G,
            "group": sim.group[~inside] + 1,
            "L": L,
            "U": U,
            **priors.paper_simulation_hbmtm().outside.to_stan_data(),
        },
        "inside_mix": {
            "N": int(np.sum(g0 & inside)),
            "y": sim.y[g0 & inside],
            "K": K,
            "L": L,
            "U": U,
            "a_hat": float(tp["a"][0]),
            "b_hat": float(tp["b"][0]),
            "q_hat": float(tp["q"][0]),
            **priors.paper_simulation_bmtm().inside.to_stan_data(),
        },
        "inside_mix_hier": {
            "N": int(np.sum(inside)),
            "y": sim.y[inside],
            "G": G,
            "group": sim.group[inside] + 1,
            "K": K,
            "L": L,
            "U": U,
            "a_hat": theta_hat["a"],
            "b_hat": theta_hat["b"],
            "q_hat": theta_hat["q"],
            **priors.paper_simulation_hbmtm().inside.to_stan_data(),
        },
    }


def _positive_draw(rng, loc, scale):
    while True:
        x = rng.normal(loc, scale)
        if x > 0:
            return float(x)


def _point(name, data, rng, w):
    """A point from the priors with scales multiplied by ``w``.

    Returns the constrained parameters (for CmdStan) and the reference
    parameterization (``log`` of the positive parameters).
    """
    if name == "outside_sm":
        p = {
            f"log_{k}": rng.normal(data[f"log_{k}_loc"], w * data[f"log_{k}_scale"])
            for k in "abq"
        }
        return p, p
    if name == "inside_mix":
        omega = _positive_draw(rng, data["omega_loc"], w * data["omega_scale"])
        delta = rng.normal(data["delta_loc"], w * data["delta_scale"])
        logit_pi = rng.normal(data["logit_pi_loc"], w * data["logit_pi_scale"])
        return (
            {"omega": omega, "delta": delta, "logit_pi": logit_pi},
            {"log_omega": np.log(omega), "delta": delta, "logit_pi": logit_pi},
        )
    keys = "abq" if name == "outside_sm_hier" else ("omega", "delta", "pi")
    G = int(data["G"])
    stan, ref = {}, {}
    for k in keys:
        mu = rng.normal(data[f"mu_{k}_loc"], w * data[f"mu_{k}_scale"])
        sigma_loc, sigma_scale = data[f"sigma_{k}_loc"], data[f"sigma_{k}_scale"]
        sigma = _positive_draw(rng, sigma_loc, w * sigma_scale)
        z = rng.normal(0.0, w, G)
        stan.update({f"mu_{k}": mu, f"sigma_{k}": sigma, f"z_{k}": z})
        ref.update({f"mu_{k}": mu, f"log_sigma_{k}": np.log(sigma), f"z_{k}": z})
    return stan, ref


def _jsonable(d):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


# --------------------------------------------------------------------------
# Test
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_log_density_matches_reference(name, datasets, tmp_path):
    from cmdstanpy.utils import get_logger

    get_logger().setLevel(logging.ERROR)
    model = compile_model(name)
    data = datasets[name]
    data_file = tmp_path / "data.json"
    data_file.write_text(json.dumps(_jsonable(data)), encoding="utf-8")
    rng = np.random.default_rng(list(MODEL_NAMES).index(name))
    worst = 0.0
    for j in range(N_POINTS):
        stan_p, ref_p = _point(name, data, rng, 1.0 if j < N_POINTS // 2 else 3.0)
        lp_stan = float(
            model.log_prob(
                _jsonable(stan_p), data=str(data_file), jacobian=True, sig_figs=18
            ).iloc[0, 0]
        )
        lp_ref, allowance = REFERENCE[name](data, ref_p)
        assert np.isfinite(lp_ref) and np.isfinite(lp_stan)
        excess = max(abs(lp_stan - lp_ref) - allowance, 0.0) / abs(lp_ref)
        worst = max(worst, excess)
        assert excess <= RTOL, (name, j, lp_stan, lp_ref, allowance)
    print(f"{name}: max relative difference {worst:.2e} over {N_POINTS} points")
