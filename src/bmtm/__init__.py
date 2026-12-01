"""Bayesian mixture modeling for causal inference under threshold manipulation."""

from .baselines import rdd_effect, rdd_effect_by_group
from .effects import effect, effect_draws
from .metrics import average_length, coverage, hdi, interval_score, mae
from .models import BMTM, HBMTM, SamplerConfig
from .regions import Neighborhood
from .results import Posterior
from .simulation import SCENARIOS, ScenarioConfig, SimulatedData, simulate

__version__ = "0.1.0"

__all__ = [
    "BMTM",
    "HBMTM",
    "Neighborhood",
    "Posterior",
    "SCENARIOS",
    "SamplerConfig",
    "ScenarioConfig",
    "SimulatedData",
    "average_length",
    "coverage",
    "effect",
    "effect_draws",
    "hdi",
    "interval_score",
    "mae",
    "rdd_effect",
    "rdd_effect_by_group",
    "simulate",
]
