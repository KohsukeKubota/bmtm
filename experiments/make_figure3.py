"""Draw Fig. 3 of the paper: group-wise effects of BMTM and HBMTM in one replication.

For every group, the true ``Delta_g`` (black dots) and the posterior medians
with 90% HDIs of BMTM (blue triangles) and HBMTM (red squares) are shown.
Uses the result file of ``run_simulation.py`` (scenario B, replication 0 by
default) and writes ``figure3.pdf`` and ``figure3.png``.

Example::

    python experiments/make_figure3.py --results experiments/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from _common import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_RESULTS_DIR,
    load_replication,
    replication_path,
)


def plot_effects(arrays: dict[str, np.ndarray], ax=None, offset: float = 0.2):
    """Plot true effects and the BMTM / HBMTM intervals of one replication.

    Parameters
    ----------
    arrays : dict
        Contents of a replication file.
    ax : matplotlib.axes.Axes, optional
    offset : float, default 0.2
        Horizontal offset separating the two methods.

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(3.4, 2.3))
    g = np.arange(arrays["true_effect"].size) + 1
    styles = {
        "bmtm": ("BMTM", "tab:blue", "^", -offset),
        "hbmtm": ("HBMTM", "tab:red", "s", +offset),
    }
    for key, (label, color, marker, dx) in styles.items():
        med = arrays[f"{key}_median"]
        lo, up = arrays[f"{key}_lower"], arrays[f"{key}_upper"]
        ax.errorbar(
            g + dx,
            med,
            yerr=np.vstack([med - lo, up - med]),
            fmt=marker,
            color=color,
            ms=3,
            elinewidth=0.6,
            capsize=0,
            alpha=0.85,
            label=label,
        )
    ax.plot(
        g, arrays["true_effect"], "o", color="black", ms=3, label="True", zorder=3
    )
    ax.set_xlabel("Subgroup")
    ax.set_ylabel(r"$\Delta_g$")
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.legend(
        ncol=3,
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        handletextpad=0.2,
        columnspacing=1.0,
    )
    return ax


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--results",
        default=str(DEFAULT_RESULTS_DIR),
        help="results root of run_simulation.py",
    )
    p.add_argument("--scenario", default="B")
    p.add_argument("--replication", type=int, default=0)
    p.add_argument("--out", default=str(DEFAULT_FIGURES_DIR), help="output directory")
    p.add_argument("--name", default="figure3", help="output file stem")
    args = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = replication_path(
        Path(args.results).expanduser().resolve(), args.scenario, args.replication
    )
    if not path.exists():
        print(f"{path} does not exist; run run_simulation.py first", file=sys.stderr)
        return 1
    arrays, _ = load_replication(path)

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
    plot_effects(arrays, ax)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"Wrote {args.name}.pdf and {args.name}.png to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
