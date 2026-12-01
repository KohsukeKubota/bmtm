"""Build Table 1 of the paper from the replication files of run_simulation.py.

For each scenario and method, the per-replication metrics of Sec. 5 (MAE of
the posterior median, and CP, AL and IS of the HDI with
``alpha = 1 - hdi_prob``) are averaged over replications; the Monte Carlo
standard error is ``sd / sqrt(R)`` over replications. RDD has no interval.

Groups without a point estimate (RDD needs two observations on each side of
``K``, which a group of size 50 sometimes lacks) are left out of that
replication's average by default (``--nan-policy omit``); their number is
printed.

With ``--complete-rdd-only``, every replication in which the RDD estimate is
``NaN`` for at least one group is left out of the averages of all methods,
and the number of excluded replications is reported. By default all
replications are used.

Outputs ``table1.md``, ``table1.tex`` and ``table1.csv`` in ``--out`` and
prints the Markdown table.

Example::

    python experiments/make_table1.py --results experiments/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _common import (
    DEFAULT_RESULTS_DIR,
    INTERVAL_METHODS,
    METHODS,
    list_replications,
    load_replication,
)

import bmtm

METRICS = ("MAE", "CP", "AL", "IS")


def replication_metrics(
    arrays: dict[str, np.ndarray], alpha: float, nan_policy: str = "omit"
) -> dict[str, dict[str, float]]:
    """Metrics of one replication, keyed by method and metric name.

    Parameters
    ----------
    arrays : dict
        Contents of a replication file.
    alpha : float
        Miscoverage level of the HDI.
    nan_policy : {"propagate", "omit", "raise"}, default "omit"
        Treatment of groups with a ``NaN`` estimate (see :mod:`bmtm.metrics`).

    Returns
    -------
    dict
        ``{method: {metric: value}}``; interval metrics of RDD are ``NaN``.
        The extra metric ``NaN groups`` counts groups without a point
        estimate (RDD: fewer than two observations in a window; BMTM: no
        observation inside ``N_K``).
    """
    truth = arrays["true_effect"]
    out: dict[str, dict[str, float]] = {
        "RDD": {
            "MAE": float(bmtm.mae(arrays["rdd"], truth, nan_policy=nan_policy)),
            "CP": np.nan,
            "AL": np.nan,
            "IS": np.nan,
            "NaN groups": float(np.isnan(arrays["rdd"]).sum()),
        }
    }
    for method in INTERVAL_METHODS:
        key = method.lower()
        med, lo, up = (arrays[f"{key}_{s}"] for s in ("median", "lower", "upper"))
        out[method] = {
            "MAE": float(bmtm.mae(med, truth, nan_policy=nan_policy)),
            "CP": float(bmtm.coverage(lo, up, truth, nan_policy=nan_policy)),
            "AL": float(bmtm.average_length(lo, up, nan_policy=nan_policy)),
            "IS": float(
                bmtm.interval_score(lo, up, truth, alpha=alpha, nan_policy=nan_policy)
            ),
            "NaN groups": float(np.isnan(med).sum()),
        }
    return out


def collect(
    results_dir: Path,
    scenarios: list[str],
    nan_policy: str,
    complete_rdd_only: bool = False,
    excluded: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Long table of per-replication metrics.

    Parameters
    ----------
    results_dir : pathlib.Path
        Results root of ``run_simulation.py``.
    scenarios : list of str
    nan_policy : {"propagate", "omit", "raise"}
        See :func:`replication_metrics`.
    complete_rdd_only : bool, default False
        Skip replications in which the RDD estimate of any group is ``NaN``.
    excluded : dict, optional
        If given, filled with the number of skipped replications per scenario.

    Returns
    -------
    pandas.DataFrame
        Columns ``scenario``, ``replication``, ``method``, ``metric``, ``value``.
    """
    rows = []
    for scenario in scenarios:
        n_excluded = 0
        files = list_replications(results_dir, scenario)
        if not files:
            print(
                f"warning: no results for scenario {scenario} in {results_dir}",
                file=sys.stderr,
            )
        for path in files:
            arrays, meta = load_replication(path)
            if complete_rdd_only and np.isnan(arrays["rdd"]).any():
                n_excluded += 1
                continue
            alpha = 1.0 - float(meta.get("hdi_prob", 0.9))
            rep = int(meta.get("replication", -1))
            for method, vals in replication_metrics(arrays, alpha, nan_policy).items():
                for metric, value in vals.items():
                    rows.append((scenario, rep, method, metric, value))
        if excluded is not None:
            excluded[scenario] = n_excluded
    return pd.DataFrame(
        rows, columns=["scenario", "replication", "method", "metric", "value"]
    )


def aggregate(long: pd.DataFrame) -> pd.DataFrame:
    """Replication mean, Monte Carlo SE and count of finite replications.

    Returns
    -------
    pandas.DataFrame
        One row per (scenario, method, metric) with columns ``mean``, ``se``,
        ``n_rep`` (replications with a finite value) and ``n_nan``.
    """

    def stats(v: pd.Series) -> pd.Series:
        x = v.to_numpy(dtype=float)
        finite = x[np.isfinite(x)]
        n = finite.size
        return pd.Series(
            {
                "mean": finite.mean() if n else np.nan,
                "se": finite.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                "n_rep": n,
                "n_nan": x.size - n,
            }
        )

    if long.empty:
        return pd.DataFrame(columns=["scenario", "method", "metric", "mean", "se"])
    agg = (
        long.groupby(["scenario", "method", "metric"], sort=False)["value"]
        .apply(stats)
        .unstack()
        .reset_index()
    )
    agg["n_rep"] = agg["n_rep"].astype(int)
    agg["n_nan"] = agg["n_nan"].astype(int)
    return agg


def _cell(mean: float, se: float, digits: int, latex: bool, bold: bool) -> str:
    if not np.isfinite(mean):
        return "--"
    s = f"{mean:.{digits}f}"
    if latex and bold:
        s = rf"\textbf{{{s}}}"
    elif bold:
        s = f"**{s}**"
    if np.isfinite(se):
        se_s = f"({se:.{digits}f})"
        s += rf" {{\scriptsize {se_s}}}" if latex else f" {se_s}"
    return s


def _best(agg: pd.DataFrame, scenario: str, metric: str) -> str | None:
    sub = agg[(agg.scenario == scenario) & (agg.metric == metric)]
    sub = sub[np.isfinite(sub["mean"].astype(float))]
    return None if sub.empty else str(sub.loc[sub["mean"].idxmin(), "method"])


def _grid(agg: pd.DataFrame, scenarios, digits: int, latex: bool):
    for scenario in scenarios:
        best = {m: _best(agg, scenario, m) for m in ("MAE", "IS")}
        for method in METHODS:
            cells = []
            for metric in METRICS:
                row = agg[
                    (agg.scenario == scenario)
                    & (agg.method == method)
                    & (agg.metric == metric)
                ]
                mean = float(row["mean"].iloc[0]) if len(row) else np.nan
                se = float(row["se"].iloc[0]) if len(row) else np.nan
                cells.append(_cell(mean, se, digits, latex, best.get(metric) == method))
            yield scenario, method, cells


def to_markdown(agg: pd.DataFrame, scenarios, digits: int = 2) -> str:
    """Markdown version of Table 1 (mean with Monte Carlo SE in parentheses)."""
    lines = [
        "| Scenario | Method | MAE | CP | AL | IS |",
        "|---|---|---|---|---|---|",
    ]
    for scenario, method, cells in _grid(agg, scenarios, digits, latex=False):
        lines.append(f"| ({scenario}) | {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_latex(agg: pd.DataFrame, scenarios, digits: int = 2) -> str:
    """LaTeX ``tabular`` in the layout of the paper's Table 1."""
    lines = [
        r"\begin{tabular}{cccccc}",
        r"\hline",
        r"Scenario & Method & MAE & CP & AL & IS \\ \hline",
    ]
    for scenario in scenarios:
        rows = [r for r in _grid(agg, [scenario], digits, latex=True)]
        for i, (_, method, cells) in enumerate(rows):
            label = f"({scenario})" if i == len(rows) // 2 else ""
            lines.append(f"{label} & {method} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--results",
        default=str(DEFAULT_RESULTS_DIR),
        help="results root of run_simulation.py",
    )
    p.add_argument("--scenarios", nargs="+", default=["A", "B"])
    p.add_argument(
        "--out", default=None, help="output directory (default: the results root)"
    )
    p.add_argument("--digits", type=int, default=2)
    p.add_argument(
        "--nan-policy",
        choices=["propagate", "omit", "raise"],
        default="omit",
        help="how groups without an estimate enter a replication's metric "
        "(default: omit them and report their number)",
    )
    p.add_argument(
        "--complete-rdd-only",
        action="store_true",
        help="leave out, for all methods, every replication in which the RDD "
        "estimate of some group is NaN, and report how many were left out "
        "(default: use all replications)",
    )
    args = p.parse_args(argv)

    results = Path(args.results).expanduser().resolve()
    scenarios = [s.upper() for s in args.scenarios]
    excluded: dict[str, int] = {}
    long = collect(
        results,
        scenarios,
        args.nan_policy,
        complete_rdd_only=args.complete_rdd_only,
        excluded=excluded,
    )
    if long.empty:
        if any(excluded.values()):
            print(
                "every replication was excluded by --complete-rdd-only", file=sys.stderr
            )
        else:
            print("no replication files found", file=sys.stderr)
        return 1
    agg = aggregate(long)
    out = Path(args.out).expanduser().resolve() if args.out else results
    out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(agg, scenarios, args.digits)
    tex = to_latex(agg, scenarios, args.digits)
    if args.complete_rdd_only:
        note = "Replications excluded (RDD NaN in some group): " + ", ".join(
            f"({s}) {excluded.get(s, 0)}" for s in scenarios
        )
        md += f"\n{note}\n"
        tex += f"% {note}\n"
        agg["n_excluded"] = agg["scenario"].map(excluded).fillna(0).astype(int)
    (out / "table1.md").write_text(md, encoding="utf-8")
    (out / "table1.tex").write_text(tex, encoding="utf-8")
    agg.to_csv(out / "table1.csv", index=False)

    n_rep = long.groupby("scenario")["replication"].nunique()
    print(md)
    print("Replications: " + ", ".join(f"({s}) {n}" for s, n in n_rep.items()))
    if args.complete_rdd_only:
        print(note)
    missing = (
        long[long.metric == "NaN groups"]
        .groupby(["scenario", "method"], sort=False)["value"]
        .sum()
    )
    if missing.any():
        print("Groups without a point estimate, summed over replications:")
        print(missing[missing > 0].astype(int).to_string())
    nan = agg[(agg["n_nan"] > 0) & agg.metric.isin(["MAE", "CP", "AL", "IS"])]
    nan = nan[~((nan.method == "RDD") & nan.metric.isin(["CP", "AL", "IS"]))]
    if not nan.empty:
        print("Replications with a NaN metric (excluded from the mean):")
        print(nan[["scenario", "method", "metric", "n_nan"]].to_string(index=False))
    print(f"Wrote table1.md, table1.tex and table1.csv to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
