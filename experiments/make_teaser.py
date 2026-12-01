"""Draw Fig. 1 of the paper: the mixture model as a conceptual illustration.

Synthetic data are drawn from the mixture of eq. (mixture),
``p(y) = pi f(y | gamma) + (1 - pi) g(y | theta)``, with a Singh-Maddala
non-bunching component ``g`` and a skew-normal bunching component ``f``
located at the threshold ``K``. The figure shows the histogram of the data
(skyblue), the weighted components ``(1 - pi) g`` (green) and ``pi f``
(blue), the mixture (red) and the threshold. Writes ``teaser.pdf`` and
``teaser.png``.

Example::

    python experiments/make_teaser.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from _common import DEFAULT_FIGURES_DIR
from scipy import stats

from bmtm.distributions import sm_pdf, sm_rvs

# Illustrative parameters (close to the centre of the simulation DGP).
K = 50.0
THETA = {"a": 3.5, "b": 39.0, "q": 1.5}  # Singh-Maddala (non-bunching)
GAMMA = {"beta": K, "omega": 3.0, "delta": 4.0}  # skew-normal (bunching)
PI = 0.2  # weight of the bunching component


def draw_sample(n: int, seed: int) -> np.ndarray:
    """Draw ``n`` observations from the illustrative mixture."""
    z_ss, f_ss, g_ss = np.random.SeedSequence(seed).spawn(3)
    z = np.random.default_rng(z_ss).random(n) < PI
    y_f = stats.skewnorm.rvs(
        GAMMA["delta"],
        loc=GAMMA["beta"],
        scale=GAMMA["omega"],
        size=n,
        random_state=np.random.default_rng(f_ss),
    )
    y_g = sm_rvs(
        THETA["a"], THETA["b"], THETA["q"], size=n, rng=np.random.default_rng(g_ss)
    )
    return np.where(z, y_f, y_g)


def plot_teaser(y: np.ndarray, ax, x_max: float = 100.0):
    """Draw the histogram, both weighted components and the mixture."""
    x = np.linspace(0.0, x_max, 1001)
    g = (1 - PI) * sm_pdf(x, THETA["a"], THETA["b"], THETA["q"])
    f = PI * stats.skewnorm.pdf(
        x, GAMMA["delta"], loc=GAMMA["beta"], scale=GAMMA["omega"]
    )
    bins = np.arange(0.0, x_max + 2.0, 2.0)
    # Density with respect to the whole sample, so the curves match the bars.
    w = np.full(y.size, 1.0 / (y.size * np.diff(bins)[0]))
    ax.hist(
        y,
        bins=bins,
        weights=w,
        color="skyblue",
        edgecolor="steelblue",
        lw=0.4,
        label="Observed distribution",
    )
    ax.plot(x, f + g, color="red", lw=1.6, label="Mixture model")
    ax.plot(x, f, color="blue", lw=1.1, ls="--", label="Bunching distribution")
    ax.plot(x, g, color="green", lw=1.1, ls="--", label="Non-bunching distribution")
    ax.axvline(K, color="black", lw=1.0, ls=":", label="Threshold")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Y")
    ax.set_ylabel("Density")
    ax.legend(loc="upper left", frameon=True, fontsize=6.5)
    return ax


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(DEFAULT_FIGURES_DIR), help="output directory")
    p.add_argument("--n", type=int, default=4000, help="sample size")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
    plot_teaser(draw_sample(args.n, args.seed), ax)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"teaser.{ext}", dpi=300)
    plt.close(fig)
    print(f"Wrote teaser.pdf and teaser.png to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
