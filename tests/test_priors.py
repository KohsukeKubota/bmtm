"""Fast tests for the prior presets and their Stan data interface."""

from __future__ import annotations

import math
import re
from importlib import resources

import pytest

from bmtm import priors
from bmtm._stan import MODEL_NAMES, _stan_source, cache_dir

# Observation / design entries of each Stan data block (everything else must
# come from a prior dataclass).
OBSERVATION_KEYS = {
    "outside_sm": {"N", "y", "L", "U"},
    "outside_sm_hier": {"N", "y", "G", "group", "L", "U"},
    "inside_mix": {
        "N", "y", "K", "L", "U", "a_hat", "b_hat", "q_hat",
    },
    "inside_mix_hier": {
        "N", "y", "G", "group", "K", "L", "U", "a_hat", "b_hat", "q_hat",
    },
}

PRIOR_CLASS = {
    "outside_sm": priors.SinghMaddalaPrior,
    "outside_sm_hier": priors.HierSinghMaddalaPrior,
    "inside_mix": priors.SkewNormalMixPrior,
    "inside_mix_hier": priors.HierSkewNormalMixPrior,
}


def stan_data_names(name: str) -> set[str]:
    """Names declared in the ``data`` block of a packaged Stan model."""
    src = _stan_source(name)
    src = re.sub(r"//[^\n]*", "", src)
    block = re.search(r"^data\s*\{(.*?)^\}", src, flags=re.S | re.M)
    assert block is not None
    names = set()
    for stmt in block.group(1).split(";"):
        stmt = stmt.strip()
        if stmt:
            names.add(re.findall(r"[A-Za-z_]\w*", stmt)[-1])
    return names


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_stan_files_are_packaged(name):
    path = resources.files("bmtm").joinpath("stan", f"{name}.stan")
    assert path.is_file()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_to_stan_data_keys_match_data_block(name):
    prior_keys = set(PRIOR_CLASS[name]().to_stan_data())
    obs = OBSERVATION_KEYS[name]
    assert prior_keys.isdisjoint(obs)
    assert prior_keys | obs == stan_data_names(name)


@pytest.mark.parametrize(
    "preset",
    [
        priors.paper_simulation_bmtm,
        priors.paper_simulation_hbmtm,
    ],
)
def test_preset_keys_match_stan(preset):
    ps = preset()
    hier = isinstance(ps.outside, priors.HierSinghMaddalaPrior)
    out_name, in_name = (
        ("outside_sm_hier", "inside_mix_hier") if hier else ("outside_sm", "inside_mix")
    )
    assert isinstance(ps.inside, PRIOR_CLASS[in_name])
    assert set(ps.outside.to_stan_data()) | OBSERVATION_KEYS[out_name] == (
        stan_data_names(out_name)
    )
    assert set(ps.inside.to_stan_data()) | OBSERVATION_KEYS[in_name] == (
        stan_data_names(in_name)
    )


def test_paper_simulation_bmtm_values():
    ps = priors.paper_simulation_bmtm()
    assert ps.outside.to_stan_data() == {
        "log_a_loc": 0.0,
        "log_a_scale": 1.5,
        "log_b_loc": math.log(40.0),
        "log_b_scale": 1.0,
        "log_q_loc": 0.0,
        "log_q_scale": 1.5,
    }
    assert ps.inside.to_stan_data() == {
        "omega_loc": 0.0,
        "omega_scale": 10.0,
        "delta_loc": 0.0,
        "delta_scale": 2.0,
        "logit_pi_loc": 0.0,
        "logit_pi_scale": 1.5,
    }


def test_paper_simulation_hbmtm_values():
    ps = priors.paper_simulation_hbmtm()
    assert ps.outside.to_stan_data() == {
        "mu_a_loc": 0.0,
        "mu_a_scale": 2.5,
        "sigma_a_loc": 0.0,
        "sigma_a_scale": 1.0,
        "mu_b_loc": 3.0,
        "mu_b_scale": 2.0,
        "sigma_b_loc": 0.0,
        "sigma_b_scale": 1.0,
        "mu_q_loc": 0.0,
        "mu_q_scale": 2.5,
        "sigma_q_loc": 0.0,
        "sigma_q_scale": 1.0,
    }
    assert ps.inside.to_stan_data() == {
        "mu_omega_loc": 2.0,
        "mu_omega_scale": 1.0,
        "sigma_omega_loc": 0.0,
        "sigma_omega_scale": 1.0,
        "mu_delta_loc": 0.0,
        "mu_delta_scale": 1.0,
        "sigma_delta_loc": 0.0,
        "sigma_delta_scale": 1.0,
        "mu_pi_loc": 0.0,
        "mu_pi_scale": 1.5,
        "sigma_pi_loc": 0.0,
        "sigma_pi_scale": 1.0,
    }


def test_invalid_priors_raise():
    with pytest.raises(ValueError):
        priors.SinghMaddalaPrior(log_a_scale=0.0)
    with pytest.raises(ValueError):
        priors.HierSkewNormalMixPrior(mu_pi_scale=-1.0)
    with pytest.raises(ValueError):
        priors.SkewNormalMixPrior(omega_loc=float("nan"))


def test_unknown_model_name():
    with pytest.raises(ValueError):
        _stan_source("no_such_model")


def test_cache_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("BMTM_CACHE_DIR", str(tmp_path))
    assert cache_dir() == tmp_path
    monkeypatch.delenv("BMTM_CACHE_DIR")
    assert cache_dir().parts[-2:] == (".cache", "bmtm")
