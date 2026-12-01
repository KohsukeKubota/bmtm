import numpy as np
import pytest

from bmtm.effects import effect
from bmtm.simulation import (
    SCENARIOS,
    NormalPrior,
    get_scenario,
    simulate,
    simulate_replications,
    truncated_normal_rvs,
)


@pytest.fixture(scope="module")
def data_a():
    return simulate("A", seed=123)


def test_group_count_and_sizes(data_a):
    d = data_a
    assert d.n_groups == 100
    sizes = np.bincount(d.group, minlength=100)
    expected = np.repeat([50, 100, 200, 300], 25)
    np.testing.assert_array_equal(sizes, expected)
    np.testing.assert_array_equal(d.true_params["n"], expected)
    assert d.y.shape == d.group.shape == d.z.shape == (expected.sum(),)
    assert d.true_effect.shape == (100,)
    assert d.neighborhood.interval == (40.0, 60.0)


def test_cyclic_assignment():
    cfg = get_scenario("A", cluster_assignment="cyclic")
    np.testing.assert_array_equal(cfg.group_sizes()[:5], [50, 100, 200, 300, 50])
    with pytest.raises(ValueError):
        get_scenario("A", cluster_assignment="random").group_sizes()


def test_same_seed_reproduces_exactly(data_a):
    again = simulate("A", seed=123)
    np.testing.assert_array_equal(again.y, data_a.y)
    np.testing.assert_array_equal(again.z, data_a.z)
    np.testing.assert_array_equal(again.true_effect, data_a.true_effect)
    for k, v in data_a.true_params.items():
        np.testing.assert_array_equal(again.true_params[k], v)
    assert again.hyperparameters == data_a.hyperparameters


def test_different_seed_or_replication_differs(data_a):
    other = simulate("A", seed=124)
    assert not np.array_equal(other.y[:50], data_a.y[:50])
    rep1 = simulate("A", seed=123, replication=1)
    assert not np.array_equal(rep1.y[:50], data_a.y[:50])
    assert rep1.hyperparameters != data_a.hyperparameters


def test_replications_match_spawned_children():
    reps = list(simulate_replications(get_scenario("B", n_groups=8), 7, 3))
    assert [r.replication for r in reps] == [0, 1, 2]
    np.testing.assert_array_equal(
        reps[2].y, simulate(get_scenario("B", n_groups=8), 7, 2).y
    )
    child = np.random.SeedSequence(7).spawn(3)[2]
    assert child.spawn_key == (2,)


def test_does_not_touch_global_random_state():
    # Legacy global-state API is used on purpose to check it is left untouched.
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    simulate(get_scenario("A", n_groups=4), seed=1)
    np.testing.assert_array_equal(np.random.get_state()[1], before)  # noqa: NPY002


def test_true_effect_definition(data_a):
    p = data_a.true_params
    ref = effect(
        (p["a"], p["b"], p["q"]),
        (p["beta"], p["omega"], p["delta"]),
        data_a.neighborhood,
    )
    np.testing.assert_array_equal(data_a.true_effect, ref)
    assert np.all(np.isfinite(data_a.true_effect))
    np.testing.assert_array_equal(p["beta"], 50.0)


def test_parameter_constraints_and_scenarios():
    a = simulate("A", seed=5)
    b = simulate("B", seed=5)
    for d in (a, b):
        for k in ("a", "b", "q", "omega"):
            assert np.all(d.true_params[k] > 0)
        assert np.all((d.true_params["pi"] > 0) & (d.true_params["pi"] < 1))
    # Scenario B has sparser bunching (logit mean -4 vs -2).
    assert np.median(b.true_params["pi"]) < np.median(a.true_params["pi"])
    assert a.z.mean() == pytest.approx(np.mean(a.true_params["pi"][a.group]), abs=0.02)
    assert set(SCENARIOS) == {"A", "B"}
    with pytest.raises(ValueError):
        get_scenario("C")


def test_bunching_draws_concentrate_near_threshold(data_a):
    yb = data_a.y[data_a.z]
    assert np.mean(data_a.neighborhood.contains(yb)) > 0.99


def test_truncated_normal_positive():
    rng = np.random.default_rng(0)
    x = truncated_normal_rvs(0.2, 0.5, 0.0, rng, size=20000)
    assert x.min() > 0
    x2 = NormalPrior(0.0, 1.0, positive=True).sample(np.random.default_rng(1), 20000)
    # Half-normal mean is sqrt(2/pi).
    assert x2.mean() == pytest.approx(np.sqrt(2 / np.pi), abs=0.02)


def test_to_frame(data_a):
    df = data_a.to_frame()
    assert list(df.columns) == ["y", "group", "z"]
    assert len(df) == data_a.y.size


def test_scenarios_share_common_random_numbers():
    a = simulate(get_scenario("A", n_groups=8), seed=3)
    b = simulate(get_scenario("B", n_groups=8), seed=3)
    np.testing.assert_array_equal(a.true_effect, b.true_effect)
    assert not np.array_equal(a.true_params["pi"], b.true_params["pi"])


def test_module_and_function_are_both_importable():
    import importlib

    import bmtm

    module = importlib.import_module("bmtm.simulation")
    assert module.simulate is bmtm.simulate
    assert callable(bmtm.simulate)
