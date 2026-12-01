"""Run the simulation study of the paper (Sec. 5, Table 1 and Fig. 3).

For every replication ``r`` in ``[start, end)``:

1. generate the data with :func:`bmtm.simulate` (scenario A or B, ``G = 100``);
2. apply the RDD baseline to every group (``rdd_window``);
3. fit BMTM separately to every group (``BMTM.fit_by_group``);
4. fit HBMTM to all groups;

with the options ``bunching_mean`` (for the true effects and both models) and
``effect_theta`` (both models) of the configuration file,

and write ``<out>/scenario_<a|b>/rep_<r>.npz`` with, per group, the true
effect, the RDD estimate, the posterior medians and HDIs of BMTM and HBMTM,
the numbers of observations inside / outside ``N_K``, and aggregated MCMC
diagnostics. Posterior draws and fit objects are not stored.

Existing replication files are skipped, so an interrupted run can be resumed
with the same command. A manifest ``config.json`` in the scenario directory
records the settings; resuming with different settings is refused.

Examples
--------
Full scenario A (100 replications, Table 1 settings)::

    python experiments/run_simulation.py --config scenario_a.yaml

Quick check (one replication, short chains)::

    python experiments/run_simulation.py --config scenario_b.yaml --end 1 \\
        --chains 2 --warmup 300 --draws 300 --out /tmp/bmtm-check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
from _common import (
    DEFAULT_RESULTS_DIR,
    SimulationConfig,
    load_config,
    replication_path,
    save_replication,
    scenario_dir,
    summarize_diagnostics,
    summary_by_group,
)

import bmtm

# Entropy tag that separates the MCMC seed streams from the DGP streams, which
# use ``SeedSequence(base_seed, spawn_key=(r,))``.
_MCMC_STREAM_TAG = 0x4D434D43


def mcmc_seeds(base_seed: int, replication: int) -> tuple[int, int]:
    """Deterministic 31-bit seeds for the BMTM and HBMTM fits of a replication."""
    ss = np.random.SeedSequence([_MCMC_STREAM_TAG, int(base_seed), int(replication)])
    s_bmtm, s_hbmtm = (int(x) & 0x7FFFFFFF for x in ss.generate_state(2, np.uint32))
    return s_bmtm, s_hbmtm


def scenario_config(cfg: SimulationConfig):
    """The :class:`bmtm.ScenarioConfig` of a run."""
    sc = bmtm.SCENARIOS[cfg.scenario]
    return replace(sc, n_groups=cfg.n_groups) if cfg.n_groups else sc


def _method_arrays(prefix: str, posterior, n_groups: int, prob):
    table = summary_by_group(posterior.summary(prob=prob), n_groups)
    diag = summarize_diagnostics(posterior.diagnostics)
    out = {
        f"{prefix}_median": table["effect_median"].to_numpy(dtype=float),
        f"{prefix}_lower": table["hdi_lower"].to_numpy(dtype=float),
        f"{prefix}_upper": table["hdi_upper"].to_numpy(dtype=float),
    }
    out.update({f"{prefix}_diag_{k}": v for k, v in diag.items()})
    return out, table


def run_replication(
    cfg: SimulationConfig, replication: int, out_dir: str, parallel_chains: int = 1
) -> str:
    """Run one replication and write its result file.

    Parameters
    ----------
    cfg : SimulationConfig
    replication : int
    out_dir : str
        Results root (the file goes to ``scenario_<x>/rep_<r>.npz``).
    parallel_chains : int, default 1
        Chains of each fit run in parallel. The draws do not depend on it
        (CmdStanPy runs every chain in its own process with its own chain id).

    Returns
    -------
    str
        A one-line progress message.
    """
    from bmtm import BMTM, HBMTM, SamplerConfig
    from bmtm.priors import paper_simulation_bmtm, paper_simulation_hbmtm

    path = replication_path(Path(out_dir), cfg.scenario, replication)
    data = bmtm.simulate(
        scenario_config(cfg),
        seed=cfg.base_seed,
        replication=replication,
        bunching_mean=cfg.bunching_mean,
    )
    nk = data.neighborhood
    n_groups = data.n_groups
    smp = cfg.sampler
    seed_bmtm, seed_hbmtm = mcmc_seeds(cfg.base_seed, replication)

    def sampler(seed: int) -> SamplerConfig:
        return SamplerConfig(
            chains=smp.chains,
            warmup=smp.warmup,
            draws=smp.draws,
            adapt_delta=smp.adapt_delta,
            seed=seed,
            parallel_chains=parallel_chains,
        )

    options = {
        "bunching_mean": cfg.bunching_mean,
        "effect_theta": cfg.effect_theta,
    }
    timings = {}
    t0 = time.perf_counter()
    rdd = bmtm.rdd_effect_by_group(
        data.y,
        data.group,
        threshold=nk.threshold,
        window=cfg.rdd_window,
        n_groups=n_groups,
    )
    timings["time_rdd"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    post_b = BMTM(
        nk, prior=paper_simulation_bmtm(), sampler=sampler(seed_bmtm), **options
    )
    post_b = post_b.fit_by_group(data.y, data.group)
    timings["time_bmtm"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    post_h = HBMTM(
        nk, prior=paper_simulation_hbmtm(), sampler=sampler(seed_hbmtm), **options
    )
    post_h = post_h.fit(data.y, data.group)
    timings["time_hbmtm"] = time.perf_counter() - t0

    arr_b, _ = _method_arrays("bmtm", post_b, n_groups, cfg.hdi_prob)
    arr_h, tab_h = _method_arrays("hbmtm", post_h, n_groups, cfg.hdi_prob)

    arrays = {
        "group": np.arange(n_groups),
        "n": data.true_params["n"],
        "cluster": data.true_params["cluster"],
        "pi": data.true_params["pi"],
        "true_effect": data.true_effect,
        "rdd": rdd,
        "n_inside": tab_h["n_inside"].to_numpy(dtype=float),
        "n_outside": tab_h["n_outside"].to_numpy(dtype=float),
        **arr_b,
        **arr_h,
        **timings,
    }
    meta = {
        "replication": int(replication),
        "scenario": cfg.scenario,
        "threshold": float(nk.threshold),
        "half_width": float(nk.half_width),
        "hdi_prob": cfg.hdi_prob,
        "seed_bmtm": seed_bmtm,
        "seed_hbmtm": seed_hbmtm,
        "config": cfg.to_dict(),
        "bmtm_version": bmtm.__version__,
    }
    save_replication(path, arrays, meta)
    return (
        f"rep {replication:03d}: BMTM {timings['time_bmtm']:.0f}s "
        f"(max R-hat {arr_b['bmtm_diag_max_rhat']:.3f}), "
        f"HBMTM {timings['time_hbmtm']:.0f}s "
        f"(max R-hat {arr_h['hbmtm_diag_max_rhat']:.3f}, "
        f"{arr_h['hbmtm_diag_divergent']:.0f} divergent)"
    )


def _check_manifest(cfg: SimulationConfig, out_dir: Path) -> None:
    d = scenario_dir(out_dir, cfg.scenario)
    d.mkdir(parents=True, exist_ok=True)
    manifest = d / "config.json"
    current = cfg.to_dict()
    # n_replications only bounds the loop; it may change between runs.
    current.pop("n_replications")
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        previous.pop("n_replications", None)
        if previous != current:
            raise SystemExit(
                f"{manifest} was written with different settings:\n"
                f"  existing: {previous}\n  current:  {current}\n"
                "Use another --out directory."
            )
    else:
        manifest.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def _warm_stan_cache() -> None:
    """Compile the Stan models once before the workers start."""
    from bmtm._stan import MODEL_NAMES, compile_model

    for name in MODEL_NAMES:
        compile_model(name)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", required=True, help="YAML file, e.g. scenario_a.yaml")
    p.add_argument("--start", type=int, default=0, help="first replication")
    p.add_argument(
        "--end",
        type=int,
        default=None,
        help="one past the last replication (default: n_replications)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel replications (default: cpu_count // parallel_chains)",
    )
    p.add_argument(
        "--parallel-chains",
        type=int,
        default=1,
        help="chains of each fit run in parallel (default 1: chains run one "
        "after another, so that every worker keeps one core busy); does not "
        "change the results",
    )
    p.add_argument(
        "--out",
        default=str(DEFAULT_RESULTS_DIR),
        help="results root (default: experiments/results)",
    )
    g = p.add_argument_group("overrides of the configuration file")
    g.add_argument("--chains", type=int)
    g.add_argument("--warmup", type=int)
    g.add_argument("--draws", type=int)
    g.add_argument("--adapt-delta", type=float)
    g.add_argument("--seed", type=int, dest="base_seed")
    g.add_argument("--n-groups", type=int, help="number of groups (quick checks)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config).with_overrides(
        chains=args.chains,
        warmup=args.warmup,
        draws=args.draws,
        adapt_delta=args.adapt_delta,
        base_seed=args.base_seed,
        n_groups=args.n_groups,
    )
    end = cfg.n_replications if args.end is None else args.end
    if not 0 <= args.start <= end:
        raise SystemExit("need 0 <= start <= end")
    out_dir = Path(args.out).expanduser().resolve()
    _check_manifest(cfg, out_dir)

    todo = [
        r
        for r in range(args.start, end)
        if not replication_path(out_dir, cfg.scenario, r).exists()
    ]
    skipped = (end - args.start) - len(todo)
    if args.parallel_chains < 1:
        raise SystemExit("--parallel-chains must be positive")
    # parallel_chains is not part of the manifest: it does not affect results.
    workers = args.workers or max(1, (os.cpu_count() or 1) // args.parallel_chains)
    workers = max(1, min(workers, len(todo) or 1))
    print(
        f"scenario {cfg.scenario}: replications [{args.start}, {end}), "
        f"{len(todo)} to run, {skipped} already done; {workers} worker(s); "
        f"output {scenario_dir(out_dir, cfg.scenario)}",
        flush=True,
    )
    if not todo:
        return 0
    _warm_stan_cache()

    failures = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_replication, cfg, r, str(out_dir), args.parallel_chains): r
            for r in todo
        }
        for done, fut in enumerate(as_completed(futures), start=1):
            r = futures[fut]
            try:
                msg = fut.result()
            except Exception:
                failures += 1
                msg = f"rep {r:03d}: FAILED\n{traceback.format_exc()}"
            elapsed = time.perf_counter() - t0
            print(f"[{done}/{len(todo)} {elapsed:.0f}s] {msg}", flush=True)
    if failures:
        print(f"{failures} replication(s) failed; rerun to retry them", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
