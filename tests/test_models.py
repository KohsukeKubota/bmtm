"""Fast tests of BMTM / HBMTM / Posterior with the Stan runner mocked out."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from bmtm import BMTM, HBMTM, Neighborhood, SamplerConfig, effect_draws
from bmtm import models as models_mod
from bmtm._stan import StanDraws
from bmtm.models import derive_seed, map_groups

SAMPLER = SamplerConfig(chains=2, warmup=10, draws=25, seed=7)
S = SAMPLER.n_draws
NB = Neighborhood(50.0, 10.0)
THETA = {"a": 3.5, "b": 40.0, "q": 1.5}


class FakeStan:
    """Stand-in for ``models._run`` returning deterministic fake draws."""

    def __init__(self):
        self.calls: list[tuple[str, dict, int]] = []
        self.draws: list[dict[str, np.ndarray]] = []

    def __call__(self, name, data, sampler, seed):
        self.calls.append((name, data, seed))
        rng = np.random.default_rng(seed)
        n = sampler.chains * sampler.draws
        shape = (n, data["G"]) if "G" in data else (n,)

        def around(x, sd=0.01):
            return x * np.exp(sd * rng.standard_normal(shape))

        if name.startswith("outside"):
            draws = {k: around(v) for k, v in THETA.items()}
        else:
            draws = {
                "beta": np.full(shape, data["K"]),
                "omega": around(3.0),
                "delta": around(2.0),
                "pi": np.full(shape, 0.3),
            }
        self.draws.append(draws)
        return StanDraws(
            draws=draws,
            chains=sampler.chains,
            draws_per_chain=sampler.draws,
            num_divergent=0,
            max_rhat=1.0,
            min_ess_bulk=100.0,
        )


@pytest.fixture
def fake(monkeypatch):
    f = FakeStan()
    monkeypatch.setattr(models_mod, "_run", f)
    return f


def toy_data(labels=("b", "a", "c"), n=40, seed=0):
    rng = np.random.default_rng(seed)
    y, g = [], []
    for lab in labels:
        y.append(rng.uniform(1, 120, size=n))
        g += [lab] * n
    return np.concatenate(y), np.array(g, dtype=object)


# --------------------------------------------------------------------------
# Group labels and seeds
# --------------------------------------------------------------------------
def test_map_groups_sorts_labels():
    labels, idx = map_groups(["z", "a", "m", "a"])
    assert labels.tolist() == ["a", "m", "z"]
    assert idx.tolist() == [2, 0, 1, 0]
    assert labels.dtype.kind == "U"


def test_map_groups_numpy_and_mixed_labels():
    labels, idx = map_groups(np.array([3, 1, 2, 3]))
    assert labels.tolist() == [1, 2, 3] and labels.dtype.kind == "i"
    assert idx.tolist() == [2, 0, 1, 2]
    labels, idx = map_groups([("x", 2), ("x", 1), ("x", 2)])
    assert labels.dtype == object and labels.shape == (2,)
    assert labels.tolist() == [("x", 1), ("x", 2)]
    assert idx.tolist() == [1, 0, 1]
    # Unorderable labels fall back to (type name, repr).
    labels, _ = map_groups([1, "a", 2])
    assert labels.tolist() == [1, 2, "a"]
    labels, _ = map_groups(pd.Series(["b", "a"]))
    assert labels.tolist() == ["a", "b"]


def test_derive_seed_deterministic_and_distinct():
    s = derive_seed(0, "BMTM", "outside", 0)
    assert s == derive_seed(0, "BMTM", "outside", 0)
    assert 0 <= s < 2**32
    seeds = {
        derive_seed(0, m, st, g)
        for m in ("BMTM", "HBMTM")
        for st in ("outside", "inside")
        for g in range(5)
    }
    assert len(seeds) == 2 * 2 * 5
    assert derive_seed(1, "BMTM", "outside") != derive_seed(0, "BMTM", "outside")
    # Child (model, step, 0, group) of SeedSequence(seed).
    child = np.random.SeedSequence(3, spawn_key=(1, 1, 0, 2))
    expected = int(child.generate_state(1, dtype=np.uint32)[0])
    assert derive_seed(3, "HBMTM", "inside", 2) == expected


def test_fit_seeds_are_reproducible(fake):
    y, g = toy_data()
    BMTM(NB, sampler=SAMPLER).fit_by_group(y, g)
    first = [c[2] for c in fake.calls]
    fake.calls.clear()
    BMTM(NB, sampler=SAMPLER).fit_by_group(y, g)
    assert [c[2] for c in fake.calls] == first
    assert len(set(first)) == len(first)
    expected = derive_seed(7, "BMTM", "inside", 1)
    assert first[3] == expected  # group "b" (index 1), inside step


def test_sampler_config_validation():
    with pytest.raises(ValueError):
        SamplerConfig(chains=0)
    with pytest.raises(ValueError):
        SamplerConfig(adapt_delta=1.0)
    assert SamplerConfig().n_draws == 12000


# --------------------------------------------------------------------------
# BMTM
# --------------------------------------------------------------------------
def test_bmtm_fit_by_group_shapes_and_data(fake):
    y, g = toy_data()
    post = BMTM(NB, sampler=SAMPLER).fit_by_group(y, g)
    assert post.groups.tolist() == ["a", "b", "c"]
    assert post.effect_draws.shape == (S, 3)
    assert list(post.theta_hat.columns) == ["a", "b", "q"]
    assert post.theta_hat.index.tolist() == ["a", "b", "c"]
    assert set(post.params) == {"beta", "omega", "delta", "pi"}
    assert post.neighborhood == NB
    assert len(post.diagnostics) == 6
    names = [c[0] for c in fake.calls]
    assert names == ["outside_sm", "inside_mix"] * 3
    # The outside fit of group "a" receives only that group's outside data.
    data_a = fake.calls[0][1]
    ya = y[g == "a"]
    np.testing.assert_array_equal(data_a["y"], ya[~NB.contains(ya)])
    assert (data_a["L"], data_a["U"]) == (40.0, 60.0)
    # Delta pairs draw s of gamma with draw s of the outside fit (default).
    p = post.params
    gamma_a = {k: p[k][:, 0] for k in ("beta", "omega", "delta")}
    theta_a = fake.draws[0]
    np.testing.assert_allclose(
        post.effect_draws[:, 0], effect_draws(theta_a, gamma_a, NB)
    )
    np.testing.assert_allclose(
        post.theta_hat.loc["a"].to_numpy(), [theta_a[k].mean() for k in "abq"]
    )
    assert post.model == "BMTM"
    assert post.effect_theta == "draws"
    assert post.bunching_mean == "untruncated"
    # The inside likelihood receives theta_hat.
    inside_a = fake.calls[1][1]
    assert inside_a["a_hat"] == post.theta_hat.loc["a", "a"]
    assert (inside_a["K"], inside_a["L"], inside_a["U"]) == (50.0, 40.0, 60.0)


def test_bmtm_effect_theta_posterior_mean(fake):
    y, g = toy_data()
    post = BMTM(NB, sampler=SAMPLER, effect_theta="posterior_mean").fit_by_group(y, g)
    th = post.theta_hat.loc["a"]
    p = post.params
    expected = effect_draws(
        dict(th),
        {"beta": p["beta"][:, 0], "omega": p["omega"][:, 0], "delta": p["delta"][:, 0]},
        NB,
    )
    np.testing.assert_allclose(post.effect_draws[:, 0], expected)
    assert post.effect_theta == "posterior_mean"


@pytest.mark.parametrize("cls", [BMTM, HBMTM])
def test_model_option_defaults_and_validation(cls):
    m = cls(NB)
    assert m.bunching_mean == "untruncated"
    assert m.effect_theta == "draws"
    with pytest.raises(ValueError):
        cls(NB, effect_theta="mean")
    with pytest.raises(ValueError):
        cls(NB, bunching_mean="half")


def test_bmtm_fit_single_group(fake):
    y, _ = toy_data(labels=("only",))
    post = BMTM(NB, sampler=SAMPLER).fit(y)
    assert post.groups.tolist() == [0]
    assert post.effect_draws.shape == (S, 1)


def test_bmtm_group_without_inside_data_is_nan(fake):
    y, g = toy_data(labels=("a", "b"))
    keep = ~((g == "b") & NB.contains(y))
    with pytest.warns(UserWarning, match="no observation in"):
        post = BMTM(NB, sampler=SAMPLER).fit_by_group(y[keep], g[keep])
    eff = post.effect_draws
    assert np.isnan(eff[:, 1]).all() and np.isfinite(eff[:, 0]).all()
    summ = post.summary()
    cols = ["effect_median", "hdi_lower", "hdi_upper"]
    assert np.isnan(summ.loc[1, cols].to_numpy(dtype=float)).all()
    assert summ.loc[1, "n_inside"] == 0
    assert len(post.diagnostics) == 3  # the skipped fit has no row


def test_bmtm_rejects_hierarchical_prior():
    from bmtm.priors import paper_simulation_hbmtm

    with pytest.raises(TypeError):
        BMTM(NB, prior=paper_simulation_hbmtm())


def test_outside_data_must_be_positive(fake):
    with pytest.raises(ValueError, match="positive"):
        BMTM(NB, sampler=SAMPLER).fit(np.array([-1.0, 45.0, 70.0]))


@pytest.mark.parametrize("cls", [BMTM, HBMTM])
def test_neighborhood_validation(cls):
    with pytest.raises(TypeError):
        cls([NB])
    with pytest.raises(TypeError):
        cls((40, 60))


# --------------------------------------------------------------------------
# HBMTM
# --------------------------------------------------------------------------
def test_hbmtm_fit_data_and_shapes(fake):
    y, g = toy_data(labels=(2, 0, 1), n=60)
    post = HBMTM(NB, sampler=SAMPLER).fit(y, g)
    assert post.groups.tolist() == [0, 1, 2]
    names = [c[0] for c in fake.calls]
    assert names == ["outside_sm_hier", "inside_mix_hier"]
    out = fake.calls[0][1]
    assert (out["L"], out["U"]) == (40.0, 60.0)
    assert out["G"] == 3 and min(out["group"]) >= 1 and max(out["group"]) <= 3
    assert np.all((out["y"] < 40) | (out["y"] > 60))
    inside = fake.calls[1][1]
    assert np.all((inside["y"] >= 40) & (inside["y"] <= 60))
    assert (inside["K"], inside["L"], inside["U"]) == (50.0, 40.0, 60.0)
    assert inside["a_hat"].shape == (3,)
    assert post.effect_draws.shape == (S, 3)
    assert post.params["omega"].shape == (S, 3)
    assert list(post.diagnostics["step"]) == ["outside", "inside"]
    summ = post.summary()
    assert len(summ) == 3
    # Observation counts.
    n_in = [int(np.sum((g == lab) & NB.contains(y))) for lab in (0, 1, 2)]
    assert summ["n_inside"].tolist() == n_in
    assert (summ["n_inside"] + summ["n_outside"]).tolist() == [60, 60, 60]


@pytest.mark.parametrize("effect_theta", ["draws", "posterior_mean"])
def test_hbmtm_effect_theta(fake, effect_theta):
    y, g = toy_data()
    post = HBMTM(NB, sampler=SAMPLER, effect_theta=effect_theta).fit(y, g)
    outside = fake.draws[0]
    np.testing.assert_allclose(
        post.theta_hat.to_numpy(),
        np.column_stack([outside[k].mean(axis=0) for k in "abq"]),
    )
    p = post.params
    gamma = {k: p[k] for k in ("beta", "omega", "delta")}
    if effect_theta == "draws":
        theta = outside  # (S, G) draws, group g in column g
    else:
        theta = {k: post.theta_hat[k].to_numpy() for k in "abq"}
    np.testing.assert_allclose(post.effect_draws, effect_draws(theta, gamma, NB))
    # theta_hat (not the draws) enters the inside likelihood.
    np.testing.assert_allclose(fake.calls[1][1]["a_hat"], post.theta_hat["a"])
    assert post.effect_theta == effect_theta


def test_hbmtm_group_without_inside_data_runs(fake):
    y, g = toy_data(labels=("a", "b"))
    keep = ~((g == "b") & NB.contains(y))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        post = HBMTM(NB, sampler=SAMPLER).fit(y[keep], g[keep])
    assert np.isfinite(post.effect_draws).all()
    data = fake.calls[1][1]
    assert set(data["group"]) == {1}
    assert data["G"] == 2


# --------------------------------------------------------------------------
# Posterior
# --------------------------------------------------------------------------
def test_summary_columns_and_values(fake):
    y, g = toy_data()
    post = BMTM(NB, sampler=SAMPLER).fit_by_group(y, g)
    summ = post.summary(prob=0.8)
    assert list(summ.columns) == [
        "group",
        "effect_median",
        "hdi_lower",
        "hdi_upper",
        "n_inside",
        "n_outside",
    ]
    assert summ.shape == (3, 6)
    eff = post.effect_draws
    np.testing.assert_allclose(summ["effect_median"], np.median(eff, axis=0))
    assert np.all(summ["hdi_lower"] <= summ["effect_median"])
    assert np.all(summ["effect_median"] <= summ["hdi_upper"])
    assert (summ["n_inside"] + summ["n_outside"]).tolist() == [40, 40, 40]
