"""Minimal HBMTM example on simulated data (runs in well under a minute).

Simulates five groups from the scenario (A) data generating process of the
paper, fits the hierarchical model HBMTM with short chains and prints the
posterior median and 90% HDI of every group's effect next to the truth.

Run with::

    python examples/quickstart.py
"""

from dataclasses import replace

import bmtm
from bmtm.priors import paper_simulation_hbmtm

# Scenario (A) of the paper with 5 groups instead of 100 (sizes 50, 50, 100,
# 200, 300); the threshold is K = 50 and the neighborhood is [40, 60].
scenario = replace(bmtm.SCENARIOS["A"], n_groups=5)
data = bmtm.simulate(scenario, seed=1)

model = bmtm.HBMTM(
    data.neighborhood,
    prior=paper_simulation_hbmtm(),
    sampler=bmtm.SamplerConfig(chains=2, warmup=500, draws=500, seed=1),
)
posterior = model.fit(data.y, data.group)

summary = posterior.summary(prob=0.9)
summary["true_effect"] = data.true_effect[summary["group"].to_numpy()]
print(summary.to_string(index=False, float_format="%.3f"))
