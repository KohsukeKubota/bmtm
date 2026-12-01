# Experiments

Scripts that reproduce the simulation results and figures of the paper. They
need the `experiments` extra (`uv sync --extra experiments` or
`pip install -e ".[experiments]"`) and can be run from any directory; config
names such as `scenario_a.yaml` are looked up in `experiments/configs/`.
Results go to `experiments/results/` and figures to `experiments/figures/`
unless `--out` is given.

| Script | Paper | Output |
|---|---|---|
| `run_simulation.py --config scenario_a.yaml` (and `scenario_b.yaml`) | Sec. 5 | `results/scenario_<a,b>/rep_###.npz` |
| `make_table1.py` | Table 1 | `results/table1.{md,tex,csv}` |
| `make_figure3.py` | Fig. 3 | `figures/figure3.{pdf,png}` |
| `make_teaser.py` | Fig. 1 | `figures/teaser.{pdf,png}` |

The real-data application of Sec. 6 and its extensions (several thresholds,
group-specific locations) are not included.

## `run_simulation.py`

Each replication simulates the data (G = 100 groups, K = 50), applies the RDD
baseline and BMTM to every group, fits HBMTM, and stores per-group true
effects, RDD estimates, posterior medians and 90% HDIs, and aggregated MCMC
diagnostics (no posterior draws). Replications run in parallel processes.
By default each fit runs its chains one after another (`--parallel-chains 1`)
and there is one worker per CPU core (`--workers` defaults to
`cpu_count // parallel_chains`), so no core waits for the slowest chain of a
fit. The draws do not depend on `--parallel-chains` (every chain is its own
CmdStan process with its own chain id), and the setting is not recorded in
`config.json`. With eight workers a single replication takes about four times
longer than with chains in parallel, and up to eight replications are lost
when a run is interrupted.

```sh
python experiments/run_simulation.py --config scenario_b.yaml --start 0 --end 20 --workers 4
# previous allocation (same results): 2 workers x 4 parallel chains
python experiments/run_simulation.py --config scenario_b.yaml --workers 2 --parallel-chains 4
```

- Existing `rep_###.npz` files are skipped, so the same command resumes an
  interrupted run. The settings are recorded in `config.json`; resuming with
  different settings into the same directory is refused.
- The config files also set the definition of the estimates:
  `bunching_mean` (used for the true effects of the DGP and for both models)
  and `effect_theta` (see the Notes of the top-level README). They are part of
  `config.json`.
- `--chains`, `--warmup`, `--draws`, `--adapt-delta`, `--seed` and
  `--n-groups` override the config file, e.g. for a quick check:

  ```sh
  python experiments/run_simulation.py --config scenario_b.yaml --end 1 \
      --chains 2 --warmup 300 --draws 300 --out /tmp/bmtm-check
  python experiments/make_table1.py --results /tmp/bmtm-check --scenarios B
  python experiments/make_figure3.py --results /tmp/bmtm-check --out /tmp/bmtm-check
  ```

## RDD baseline

`bmtm.rdd_effect` implements the construction behind the RDD values of the
paper's Table 1 (see its docstring and the implementation notes of the
top-level README).
The RDD estimates are heavy-tailed: with few observations in a window a single
group can be off by hundreds, so the replication-averaged MAE is noisy.

## `make_table1.py`

- Groups without an estimate are left out of that replication's average
  (`--nan-policy omit`, default) and counted.
- `--complete-rdd-only` leaves out, for all methods, every replication in
  which the RDD estimate of some group is `NaN`, and reports how many were
  left out (stdout, `table1.md`, `table1.tex`, column `n_excluded` of
  `table1.csv`). By default all replications are used.

## Running time

- `make_teaser.py`, `make_table1.py`, `make_figure3.py`: seconds.
- `run_simulation.py` with the Table 1 settings: per replication, 100 BMTM
  fits and one HBMTM fit (each 4 chains x 6,000 iterations). With the chains
  of each fit run one after another (`--parallel-chains 1`, the default), one
  replication takes about 6-7 minutes for BMTM and 16-25 minutes for HBMTM.
  The full Table 1 study (100 replications per scenario) took about 13 hours
  on an 8-core machine (one chain per core). Almost all of the time is spent
  in Stan gradient evaluations; with the default allocation (one worker per
  core) the cores stay busy until the last replications.
