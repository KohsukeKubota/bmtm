# Causal Inference Under Threshold Manipulation: Bayesian Mixture Modeling and Heterogeneous Treatment Effects

[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f4e79)](https://doi.org/10.1609/aaai.v40i43.40993)
[![arXiv](https://img.shields.io/badge/arXiv-2509.19814-b31b1b)](https://arxiv.org/abs/2509.19814)
[![CI](https://github.com/KohsukeKubota/bmtm/actions/workflows/ci.yml/badge.svg)](https://github.com/KohsukeKubota/bmtm/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**`bmtm`** estimates how a reward threshold changes spending when customers
bunch near the cutoff. The Python and Stan implementation fits a Bayesian
mixture model (BMTM) for one population or a hierarchical model (HBMTM)
for heterogeneous treatment effects across groups.

[Fit the five-group example](examples/quickstart.py) · [Compare models](#results-at-a-glance) · [Reproduce the simulations](#reproducing-the-paper) · [Cite the paper](#citation)

> Kohsuke Kubota, Shonosuke Sugasawa.
> **Causal Inference Under Threshold Manipulation: Bayesian Mixture Modeling and Heterogeneous Treatment Effects.**
> *AAAI 2026.* [[paper]](https://doi.org/10.1609/aaai.v40i43.40993) [[arXiv]](https://arxiv.org/abs/2509.19814) [[project page]](https://kkubota.com/publication/aaai2026causal/)

The code was written anew for this release, following the paper, rather than
taken from the research code behind the published experiments. It reproduces
the simulation results (Table 1 and Figures 1 and 3) within Monte Carlo
error.

## Why threshold manipulation matters

Reward programs, tax brackets and subsidies often pay out once an outcome `Y`
(spending, income, ...) reaches a known threshold `K`. People who are close to
the threshold push `Y` just above it, so the density of `Y` piles up right
above `K` (*bunching*). This breaks the continuity assumption behind
regression discontinuity designs, which therefore cannot measure how much the
threshold moved the outcome.

<p align="center">
  <img src="docs/images/teaser.png" width="560" alt="Observed distribution as a mixture of a non-bunching Singh-Maddala distribution and a bunching skew-normal distribution located at the threshold">
</p>

We model the observations near `K` as a mixture of a *non-bunching*
distribution (Singh-Maddala, unaffected by the threshold) and a *bunching*
distribution (skew-normal, located at `K`), and define the threshold effect
`Delta` as the difference of their means within the neighborhood
`N_K = [K - h, K + h]`, an effect on those who bunched, like the ATT.

| | What it does |
|---|---|
| **BMTM** | Two-step Bayesian estimation in Stan: the non-bunching distribution is fitted to the observations outside `N_K` with a truncation-adjusted likelihood, then the mixture is fitted inside `N_K`. Reports the posterior of `Delta`. |
| **HBMTM** | Hierarchical version for subgroups: group-level parameters share population distributions, so that small groups borrow strength and the heterogeneous effects `Delta_g` are estimated stably. |
| **RDD baseline** | The density-discontinuity baseline used for comparison in the paper. |

## Installation

The package needs Python 3.10 or later and [CmdStan](https://mc-stan.org/users/interfaces/cmdstan)
(through CmdStanPy). We use [uv](https://docs.astral.sh/uv/); `uv sync`
installs the exact versions recorded in `uv.lock`.

```sh
git clone https://github.com/KohsukeKubota/bmtm.git
cd bmtm
uv sync --extra experiments        # package, experiment extras and dev tools
uv run python -m cmdstanpy.install_cmdstan
```

With pip:

```sh
pip install "bmtm[experiments] @ git+https://github.com/KohsukeKubota/bmtm.git"
python -m cmdstanpy.install_cmdstan
```

The Stan models are compiled on first use and cached under `~/.cache/bmtm/`
(override with the environment variable `BMTM_CACHE_DIR`). The code runs on
Linux, macOS and Windows.

## Quickstart

```python
from dataclasses import replace

import bmtm
from bmtm.priors import paper_simulation_hbmtm

# Five groups from scenario (A) of the paper's simulation; K = 50, N_K = [40, 60].
data = bmtm.simulate(replace(bmtm.SCENARIOS["A"], n_groups=5), seed=1)

model = bmtm.HBMTM(
    data.neighborhood,
    prior=paper_simulation_hbmtm(),
    sampler=bmtm.SamplerConfig(chains=2, warmup=500, draws=500, seed=1),
)
posterior = model.fit(data.y, data.group)
print(posterior.summary(prob=0.9))           # median and 90% HDI of Delta_g
```

The full script is [`examples/quickstart.py`](examples/quickstart.py). It
runs in well under a minute (short chains) and prints the estimates next to
the true effects:

```
 group  effect_median  hdi_lower  hdi_upper  n_inside  n_outside  true_effect
     0          4.043      3.039      5.284        24         26        4.422
     1          3.971      1.347      5.306        14         36        4.826
     2          4.476      3.676      5.492        29         71        4.941
     3          3.613      2.815      4.362        63        137        4.391
     4          4.359      3.811      5.022       114        186        5.059
```

For a single population use `bmtm.BMTM(...).fit(y)`; `BMTM.fit_by_group`
fits every group independently (the BMTM column of Table 1). The RDD
baseline is `bmtm.rdd_effect`.

## Results at a glance

Table 1 of the paper compares the three methods on 100 groups of sizes 50 to
300, over 100 replications of two scenarios ((B) has fewer bunching
observations). HBMTM has by far the smallest error and the shortest intervals.
This implementation reproduces the paper's numbers within Monte Carlo error
(paper in parentheses; MAE of the median, coverage CP, average length AL and
interval score IS of the 90% HDI):

| Scenario | Method | MAE | CP | AL | IS |
|---|---|---|---|---|---|
| (A) | RDD | 3.52 (3.31) | – | – | – |
| (A) | BMTM | 0.80 (0.78) | 0.91 (0.91) | 4.13 (4.03) | 4.78 (4.65) |
| (A) | HBMTM | **0.35** (0.33) | 0.81 (0.84) | 1.17 (1.20) | **1.97** (1.85) |
| (B) | RDD | 4.45 (3.50) | – | – | – |
| (B) | BMTM | 1.83 (1.79) | 0.94 (0.94) | 9.14 (9.05) | 9.96 (9.88) |
| (B) | HBMTM | **0.42** (0.37) | 0.84 (0.88) | 1.55 (1.62) | **2.34** (2.15) |

Figure 3 of the paper shows why: in a single replication of scenario (B),
the group-wise BMTM estimates scatter with wide intervals, while HBMTM keeps
every group close to its true effect.

<p align="center">
  <img src="docs/images/figure3.png" width="560" alt="Group-wise true effects with the BMTM and HBMTM medians and 90% HDIs in one replication of scenario B">
</p>

## Repository layout

```
src/bmtm/             the package
  models.py           BMTM and HBMTM (two-step estimation, posterior of Delta)
  stan/               Stan models of the two steps, single-group and hierarchical
  priors.py           prior settings of Appendix B
  distributions.py    Singh-Maddala and skew-normal distributions
  effects.py          threshold effect Delta
  simulation.py       data-generating process of the simulation study (Appendix C)
  baselines.py        RDD baseline
  metrics.py          MAE, coverage, interval length and interval score
experiments/          scripts and configurations for Table 1 and Figures 1 and 3
examples/             quickstart script
tests/                unit tests and MCMC tests
```

## Reproducing the paper

The scripts live in [`experiments/`](experiments/README.md), need the
`experiments` extra and can be run from any directory.

| Paper | Command |
|---|---|
| Figure 1 (concept) | `python experiments/make_teaser.py` |
| Table 1 (simulation) | `python experiments/run_simulation.py --config scenario_a.yaml`<br>`python experiments/run_simulation.py --config scenario_b.yaml`<br>`python experiments/make_table1.py` |
| Figure 3 (scenario B, replication 0) | `python experiments/make_figure3.py` (after the scenario B run) |

The real-data application of Sec. 6 uses proprietary data and is not
included, nor are its extensions (several thresholds, group-specific
locations).

<details>
<summary>Running time and options</summary>

- Each replication fits 100 independent BMTM models and one HBMTM model, with
  4 chains of 3,000 warmup and 3,000 sampling iterations each. The full
  Table 1 study (100 replications per scenario) took about 13 hours on an
  8-core machine (one chain per core).
- Runs can be split with `--start/--end` and resume where they stopped.

</details>

## Implementation notes

- `Delta` is summarized by its posterior median and 90% highest density
  interval. Priors and simulation settings follow Appendices B and C
  (`bmtm.priors`, `experiments/configs/`).
- The RDD baseline fits a reflected Gaussian KDE (Scott's bandwidth) to the
  observations in `[K - 10, K)` and `[K, K + 10]` and reports `K (f+ - f-)`
  at the observations closest to `K`. Its estimates are heavy-tailed, so its
  replication-averaged MAE is noisy.
- `bunching_mean` and `effect_theta` select variants of the effect
  computation; the defaults reproduce the paper's results (see the
  docstrings).

## Development

```sh
uv sync --extra experiments
uv run ruff check .
uv run pytest -q --tb=short            # fast tests
uv run pytest -q --tb=short -m slow    # MCMC tests (needs CmdStan)
```

## Citation

If you use this package, please cite the paper:

```bibtex
@inproceedings{kubota2026causal,
  title         = {Causal Inference Under Threshold Manipulation: Bayesian
                   Mixture Modeling and Heterogeneous Treatment Effects},
  author        = {Kubota, Kohsuke and Sugasawa, Shonosuke},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume        = {40},
  number        = {43},
  pages         = {36688--36695},
  year          = {2026},
  doi           = {10.1609/aaai.v40i43.40993},
  eprint        = {2509.19814},
  archivePrefix = {arXiv},
}
```

Citation metadata for the software is in [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE)
