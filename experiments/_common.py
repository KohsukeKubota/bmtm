"""Shared helpers of the experiment scripts: paths, configuration and result files.

The scripts in this directory are run as ``python experiments/<script>.py``
from any working directory; relative paths given on the command line are
resolved against the current directory first and then against this directory.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

EXPERIMENTS_DIR = Path(__file__).resolve().parent
CONFIG_DIR = EXPERIMENTS_DIR / "configs"
DEFAULT_RESULTS_DIR = EXPERIMENTS_DIR / "results"
DEFAULT_FIGURES_DIR = EXPERIMENTS_DIR / "figures"

METHODS = ("RDD", "BMTM", "HBMTM")
INTERVAL_METHODS = ("BMTM", "HBMTM")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def resolve_input(path: str | os.PathLike) -> Path:
    """Resolve an existing input path given on the command line.

    Absolute paths and paths that exist relative to the current directory are
    returned as is; otherwise the path is looked up relative to
    ``experiments/`` and then ``experiments/configs/``.

    Parameters
    ----------
    path : str or os.PathLike

    Returns
    -------
    pathlib.Path

    Raises
    ------
    FileNotFoundError
        If none of the candidates exists.
    """
    p = Path(path).expanduser()
    candidates = [p] if p.is_absolute() else [p, EXPERIMENTS_DIR / p, CONFIG_DIR / p]
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(
        f"cannot find {path!s} (tried {[str(c) for c in candidates]})"
    )


def scenario_dir(results_dir: Path, scenario: str) -> Path:
    """Directory holding the replication files of one scenario."""
    return Path(results_dir) / f"scenario_{scenario.lower()}"


def replication_path(results_dir: Path, scenario: str, replication: int) -> Path:
    """Path of the result file of one replication."""
    return scenario_dir(results_dir, scenario) / f"rep_{replication:03d}.npz"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SamplerSettings:
    """NUTS settings used for every Stan fit of a replication."""

    chains: int = 4
    warmup: int = 3000
    draws: int = 3000
    adapt_delta: float = 0.8

    def __post_init__(self) -> None:
        if self.chains < 1 or self.warmup < 1 or self.draws < 1:
            raise ValueError("chains, warmup and draws must be positive")
        if not 0 < self.adapt_delta < 1:
            raise ValueError("adapt_delta must lie in (0, 1)")


@dataclass(frozen=True)
class SimulationConfig:
    """Settings of one simulation scenario (see ``configs/scenario_*.yaml``).

    Parameters
    ----------
    scenario : {"A", "B"}
        Scenario preset of :data:`bmtm.SCENARIOS`.
    n_replications : int
        Number of Monte Carlo replications.
    base_seed : int
        Root seed of the DGP and of the MCMC seeds.
    sampler : SamplerSettings
    rdd_window : float
        Window ``w`` of the RDD baseline.
    hdi_prob : float
        Probability content of the HDI.
    n_groups : int or None
        Number of groups; ``None`` keeps the preset (``G = 100``). Only meant
        for quick checks.
    bunching_mean : {"untruncated", "truncated"}
        Bunching term of ``Delta``, used for the true effects of the DGP and
        for the BMTM and HBMTM estimates alike.
    effect_theta : {"draws", "posterior_mean"}
        First-step ``theta`` used in the non-bunching term of the estimated
        ``Delta``.
    """

    scenario: str
    n_replications: int = 100
    base_seed: int = 0
    sampler: SamplerSettings = field(default_factory=SamplerSettings)
    rdd_window: float = 10.0
    hdi_prob: float = 0.9
    n_groups: int | None = None
    bunching_mean: str = "untruncated"
    effect_theta: str = "draws"

    def __post_init__(self) -> None:
        if self.scenario.upper() not in ("A", "B"):
            raise ValueError(f"scenario must be 'A' or 'B', got {self.scenario!r}")
        object.__setattr__(self, "scenario", self.scenario.upper())
        if self.n_replications < 1:
            raise ValueError("n_replications must be positive")
        if not 0 < self.hdi_prob < 1:
            raise ValueError("hdi_prob must lie in (0, 1)")
        if self.rdd_window <= 0:
            raise ValueError("rdd_window must be positive")
        if self.bunching_mean not in ("untruncated", "truncated"):
            raise ValueError(f"unknown bunching_mean {self.bunching_mean!r}")
        if self.effect_theta not in ("draws", "posterior_mean"):
            raise ValueError(f"unknown effect_theta {self.effect_theta!r}")

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form, used as the run manifest."""
        return asdict(self)

    def with_overrides(self, **overrides: Any) -> SimulationConfig:
        """Return a copy with top-level or sampler fields replaced.

        ``None`` values are ignored. Keys ``chains``, ``warmup``, ``draws`` and
        ``adapt_delta`` update :attr:`sampler`.
        """
        sampler_keys = {"chains", "warmup", "draws", "adapt_delta"}
        top = {k: v for k, v in overrides.items() if v is not None}
        smp = {k: top.pop(k) for k in list(top) if k in sampler_keys}
        cfg = replace(self, **top) if top else self
        if smp:
            cfg = replace(cfg, sampler=replace(cfg.sampler, **smp))
        return cfg


def config_from_mapping(raw: Mapping[str, Any]) -> SimulationConfig:
    """Build a :class:`SimulationConfig` from a parsed YAML mapping."""
    raw = dict(raw)
    known = {
        "scenario",
        "n_replications",
        "base_seed",
        "sampler",
        "rdd_window",
        "hdi_prob",
        "n_groups",
        "bunching_mean",
        "effect_theta",
    }
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
    sampler = SamplerSettings(**dict(raw.pop("sampler", None) or {}))
    return SimulationConfig(sampler=sampler, **raw)


def load_config(path: str | os.PathLike) -> SimulationConfig:
    """Read a scenario configuration from YAML.

    Parameters
    ----------
    path : str or os.PathLike
        A YAML file; a bare name such as ``scenario_a.yaml`` is looked up in
        ``experiments/configs/``.

    Returns
    -------
    SimulationConfig
    """
    import yaml

    with open(resolve_input(path), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path!s} does not contain a mapping")
    return config_from_mapping(raw)


# ---------------------------------------------------------------------------
# Replication result files
# ---------------------------------------------------------------------------
def save_replication(path: Path, arrays: Mapping[str, Any], meta: Mapping) -> None:
    """Write one replication result atomically.

    Parameters
    ----------
    path : pathlib.Path
        Destination ``.npz`` file.
    arrays : mapping of str to array_like
        Numeric results (no posterior draws).
    meta : mapping
        JSON-serializable metadata, stored under the key ``meta``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = {k: np.asarray(v) for k, v in arrays.items()}
    payload["meta"] = np.asarray(json.dumps(dict(meta), sort_keys=True))
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_replication(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read a file written by :func:`save_replication`.

    Returns
    -------
    arrays : dict of str to numpy.ndarray
    meta : dict
    """
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return arrays, meta


def list_replications(results_dir: Path, scenario: str) -> list[Path]:
    """Sorted replication files of one scenario (empty if none)."""
    d = scenario_dir(results_dir, scenario)
    return sorted(d.glob("rep_*.npz")) if d.is_dir() else []


# ---------------------------------------------------------------------------
# Posterior summaries
# ---------------------------------------------------------------------------
def summary_by_group(summary, n_groups: int):
    """Align a ``Posterior.summary()`` table with groups ``0, ..., G-1``.

    Parameters
    ----------
    summary : pandas.DataFrame
        Output of ``Posterior.summary`` (columns ``group``, ``effect_median``,
        ``hdi_lower``, ``hdi_upper``, ``n_inside``, ``n_outside``).
    n_groups : int

    Returns
    -------
    pandas.DataFrame
        Indexed by group ``0, ..., G-1``; missing groups are ``NaN``.
    """
    return summary.set_index("group").reindex(range(n_groups))


def summarize_diagnostics(diagnostics: Any) -> dict[str, float]:
    """Aggregate per-fit MCMC diagnostics into a few scalars.

    Accepts a ``pandas.DataFrame`` with one row per fit, a mapping from fit
    name to a mapping (or an object with attributes), or a sequence of such
    records. Columns are matched by name: one containing ``"diverg"``
    (divergent transitions), one containing ``"rhat"`` and one containing
    ``"ess"``.

    Returns
    -------
    dict
        ``n_fits``, ``divergent`` (total), ``max_rhat`` and ``min_ess``;
        ``NaN`` for quantities that are not found.
    """
    import pandas as pd

    def record(v: Any) -> dict[str, Any]:
        if isinstance(v, Mapping):
            return dict(v)
        names = ("num_divergent", "max_rhat", "min_ess_bulk")
        return {k: getattr(v, k) for k in names if hasattr(v, k)}

    if isinstance(diagnostics, pd.DataFrame):
        df = diagnostics
    elif isinstance(diagnostics, Mapping):
        df = pd.DataFrame.from_records([record(v) for v in diagnostics.values()])
    elif diagnostics is None:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame.from_records([record(v) for v in diagnostics])

    def column(token: str) -> np.ndarray | None:
        for c in df.columns:
            if token in str(c).lower().replace("_", "").replace("-", ""):
                return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        return None

    div, rhat, ess = column("diverg"), column("rhat"), column("ess")

    def agg(x: np.ndarray | None, fn) -> float:
        return float(fn(x)) if x is not None and x.size else float("nan")

    return {
        "n_fits": float(len(df)),
        "divergent": agg(div, np.nansum),
        "max_rhat": agg(rhat, np.nanmax),
        "min_ess": agg(ess, np.nanmin),
    }
