"""Data generating process of the simulation study (Sec. 5 and Appendix C).

Per replication:

1. Hyperparameters are drawn once::

       mu_omega ~ N(3, 0.1^2)     mu_delta ~ N(4, 0.1^2)
       mu_a ~ N(3.5, 0.1^2)       mu_b ~ N(39, 1)         mu_q ~ N(1.5, 0.1^2)
       sigma_b ~ N+(2, 1)         sigma_omega, sigma_delta ~ N+(0.5, 0.1^2)
       sigma_a, sigma_q ~ N+(0.2, 0.1^2)
       mu_pi, sigma_pi: scenario specific (A or B)

   where ``N+(m, s^2)`` is the normal distribution truncated to ``(0, inf)``.

2. Group parameters (``g = 1, ..., G``)::

       omega_g ~ N(mu_omega, sigma_omega^2)   delta_g ~ N(mu_delta, sigma_delta^2)
       a_g ~ N+(mu_a, sigma_a^2)   b_g ~ N+(mu_b, sigma_b^2)   q_g ~ N+(mu_q, sigma_q^2)
       logit(pi_g) ~ N(mu_pi, sigma_pi^2)      beta_g = K

3. Observations: ``Z_gi ~ Bernoulli(pi_g)``; ``Y_gi`` is drawn from the
   skew-normal ``SN(beta_g, omega_g, delta_g)`` if ``Z_gi = 1`` and from the
   Singh-Maddala ``SM(a_g, b_g, q_g)`` otherwise. ``pi_g`` is the weight of the
   bunching component.

Randomness comes only from ``numpy.random.SeedSequence(seed)``: replication
``r`` uses the child with spawn key ``(r,)``; inside a replication separate
streams are spawned for the hyperparameters and for each group, and each group
spawns separate streams for its parameters, its labels ``Z``, its bunching
draws and its non-bunching draws. Because the stream layout does not depend
on the scenario, scenarios (A) and (B) run with the same seed share every
draw except those involving ``pi_g`` (common random numbers); in particular
they have the same true effects ``Delta_g``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd
from scipy import special, stats

from .distributions import sm_rvs
from .effects import DEFAULT_BUNCHING_MEAN, BunchingMean, effect
from .regions import Neighborhood

__all__ = [
    "NormalPrior",
    "ScenarioConfig",
    "SimulatedData",
    "SCENARIOS",
    "get_scenario",
    "simulate",
    "simulate_replications",
]


@dataclass(frozen=True)
class NormalPrior:
    """Normal distribution ``N(loc, scale^2)``, optionally truncated to ``(0, inf)``.

    Parameters
    ----------
    loc : float
    scale : float
    positive : bool, default False
        If True, the distribution is ``N+(loc, scale^2)``: the normal
        distribution truncated below at 0.
    """

    loc: float
    scale: float
    positive: bool = False

    def sample(
        self, rng: np.random.Generator, size: int | tuple[int, ...] | None = None
    ) -> np.ndarray:
        """Draw from the distribution with the given generator."""
        if not self.positive:
            return rng.normal(self.loc, self.scale, size)
        return truncated_normal_rvs(self.loc, self.scale, 0.0, rng, size)


def truncated_normal_rvs(
    loc: float | np.ndarray,
    scale: float | np.ndarray,
    lower: float,
    rng: np.random.Generator,
    size: int | tuple[int, ...] | None = None,
) -> np.ndarray:
    """Draw from ``N(loc, scale^2)`` truncated to ``(lower, inf)`` by inversion.

    Parameters
    ----------
    loc, scale : float or numpy.ndarray
        Parameters of the parent normal distribution.
    lower : float
        Truncation point.
    rng : numpy.random.Generator
    size : int or tuple of int, optional

    Returns
    -------
    numpy.ndarray
    """
    loc = np.asarray(loc, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if size is None:
        size = np.broadcast_shapes(loc.shape, scale.shape)
    alpha = (lower - loc) / scale
    return stats.truncnorm.rvs(
        alpha, np.inf, loc=loc, scale=scale, size=size, random_state=rng
    )


@dataclass(frozen=True)
class ScenarioConfig:
    """Settings of one simulation scenario.

    Defaults reproduce the settings common to scenarios (A) and (B) in
    Appendix C; ``mu_pi`` and ``sigma_pi`` differ between scenarios.

    Parameters
    ----------
    name : str
    mu_pi, sigma_pi : NormalPrior
        Hyperpriors of the logit-normal mixing weight of the bunching component.
    threshold : float, default 50
        Threshold ``K``.
    half_width : float, default 10
        Half width ``h`` of ``N_K = [K - h, K + h]`` used for the true effect.
    n_groups : int, default 100
    cluster_sizes : tuple of int, default (50, 100, 200, 300)
        Sample size of every group in each cluster.
    cluster_assignment : {"block", "cyclic"}, default "block"
        ``"block"`` assigns consecutive groups to the same cluster
        (groups ``0..24`` to the first cluster when ``G = 100``); ``"cyclic"``
        assigns group ``g`` to cluster ``g mod n_clusters``.
    """

    name: str
    mu_pi: NormalPrior
    sigma_pi: NormalPrior
    threshold: float = 50.0
    half_width: float = 10.0
    n_groups: int = 100
    cluster_sizes: tuple[int, ...] = (50, 100, 200, 300)
    cluster_assignment: Literal["block", "cyclic"] = "block"
    mu_omega: NormalPrior = field(default=NormalPrior(3.0, 0.1))
    mu_delta: NormalPrior = field(default=NormalPrior(4.0, 0.1))
    mu_a: NormalPrior = field(default=NormalPrior(3.5, 0.1))
    mu_b: NormalPrior = field(default=NormalPrior(39.0, 1.0))
    mu_q: NormalPrior = field(default=NormalPrior(1.5, 0.1))
    sigma_b: NormalPrior = field(default=NormalPrior(2.0, 1.0, positive=True))
    sigma_omega: NormalPrior = field(default=NormalPrior(0.5, 0.1, positive=True))
    sigma_delta: NormalPrior = field(default=NormalPrior(0.5, 0.1, positive=True))
    sigma_a: NormalPrior = field(default=NormalPrior(0.2, 0.1, positive=True))
    sigma_q: NormalPrior = field(default=NormalPrior(0.2, 0.1, positive=True))

    @property
    def neighborhood(self) -> Neighborhood:
        """The neighborhood ``N_K``."""
        return Neighborhood(threshold=self.threshold, half_width=self.half_width)

    def group_clusters(self) -> np.ndarray:
        """Cluster index of every group."""
        g = np.arange(self.n_groups)
        k = len(self.cluster_sizes)
        if self.cluster_assignment == "block":
            return (g * k) // self.n_groups
        if self.cluster_assignment == "cyclic":
            return g % k
        raise ValueError(f"unknown cluster_assignment {self.cluster_assignment!r}")

    def group_sizes(self) -> np.ndarray:
        """Sample size ``n_g`` of every group."""
        return np.asarray(self.cluster_sizes, dtype=int)[self.group_clusters()]


SCENARIOS: dict[str, ScenarioConfig] = {
    "A": ScenarioConfig(
        name="A",
        mu_pi=NormalPrior(-2.0, 0.1),
        sigma_pi=NormalPrior(0.5, 0.1, positive=True),
    ),
    "B": ScenarioConfig(
        name="B",
        mu_pi=NormalPrior(-4.0, 0.1),
        sigma_pi=NormalPrior(1.5, 0.1, positive=True),
    ),
}


def get_scenario(scenario: str | ScenarioConfig, **overrides) -> ScenarioConfig:
    """Return a scenario preset (``"A"`` or ``"B"``), optionally modified.

    Parameters
    ----------
    scenario : {"A", "B"} or ScenarioConfig
    **overrides
        Fields to replace, e.g. ``n_groups=8``.

    Returns
    -------
    ScenarioConfig
    """
    if isinstance(scenario, str):
        try:
            cfg = SCENARIOS[scenario.upper()]
        except KeyError:
            raise ValueError(f"unknown scenario {scenario!r}") from None
    else:
        cfg = scenario
    return replace(cfg, **overrides) if overrides else cfg


@dataclass(frozen=True)
class SimulatedData:
    """One simulated dataset.

    Attributes
    ----------
    y : numpy.ndarray, shape (N,)
        Observations of all groups, concatenated group by group.
    group : numpy.ndarray of int, shape (N,)
        Group index (``0, ..., G-1``) of each observation.
    true_effect : numpy.ndarray, shape (G,)
        True ``Delta_g`` with the bunching term defined by
        :attr:`bunching_mean` (see :func:`bmtm.effects.effect`); the
        non-bunching term is always truncated to ``N_K``.
    true_params : dict of str to numpy.ndarray
        Group parameters ``a, b, q, beta, omega, delta, pi`` (each of shape
        ``(G,)``), plus ``n`` (group sizes) and ``cluster``.
    hyperparameters : dict of str to float
        Replication-level hyperparameters.
    z : numpy.ndarray of bool, shape (N,)
        Latent bunching indicators.
    neighborhood : Neighborhood
    scenario : ScenarioConfig
    seed : int
    replication : int
    bunching_mean : {"untruncated", "truncated"}
        Definition of the bunching term of :attr:`true_effect`.
    """

    y: np.ndarray
    group: np.ndarray
    true_effect: np.ndarray
    true_params: dict[str, np.ndarray]
    hyperparameters: dict[str, float]
    z: np.ndarray
    neighborhood: Neighborhood
    scenario: ScenarioConfig
    seed: int
    replication: int
    bunching_mean: str = DEFAULT_BUNCHING_MEAN

    @property
    def n_groups(self) -> int:
        """Number of groups ``G``."""
        return int(self.true_effect.shape[0])

    def to_frame(self) -> pd.DataFrame:
        """Observations as a DataFrame with columns ``y``, ``group``, ``z``."""
        return pd.DataFrame({"y": self.y, "group": self.group, "z": self.z})


_HYPER_NAMES = (
    "mu_omega",
    "mu_delta",
    "mu_a",
    "mu_b",
    "mu_q",
    "sigma_b",
    "sigma_omega",
    "sigma_delta",
    "sigma_a",
    "sigma_q",
    "mu_pi",
    "sigma_pi",
)

# Order of the per-group child streams.
_STREAM_PARAMS, _STREAM_LABELS, _STREAM_BUNCHING, _STREAM_NONBUNCHING = range(4)


def _draw_hyperparameters(cfg: ScenarioConfig, ss: np.random.SeedSequence) -> dict:
    children = ss.spawn(len(_HYPER_NAMES))
    out = {}
    for name, child in zip(_HYPER_NAMES, children, strict=True):
        prior: NormalPrior = getattr(cfg, name)
        out[name] = float(prior.sample(np.random.default_rng(child)))
    return out


def _draw_group_parameters(
    cfg: ScenarioConfig, hyper: dict, rng: np.random.Generator
) -> dict:
    omega = rng.normal(hyper["mu_omega"], hyper["sigma_omega"])
    if omega <= 0:
        raise RuntimeError(
            "drew a non-positive skew-normal scale omega_g; Appendix C specifies an "
            "untruncated normal for omega_g, which makes this extremely unlikely"
        )
    delta = rng.normal(hyper["mu_delta"], hyper["sigma_delta"])
    a = truncated_normal_rvs(hyper["mu_a"], hyper["sigma_a"], 0.0, rng)
    b = truncated_normal_rvs(hyper["mu_b"], hyper["sigma_b"], 0.0, rng)
    q = truncated_normal_rvs(hyper["mu_q"], hyper["sigma_q"], 0.0, rng)
    logit_pi = rng.normal(hyper["mu_pi"], hyper["sigma_pi"])
    return {
        "a": float(a),
        "b": float(b),
        "q": float(q),
        "beta": float(cfg.threshold),
        "omega": float(omega),
        "delta": float(delta),
        "pi": float(special.expit(logit_pi)),
    }


def simulate(
    scenario: str | ScenarioConfig = "A",
    seed: int = 0,
    replication: int = 0,
    bunching_mean: BunchingMean = DEFAULT_BUNCHING_MEAN,
) -> SimulatedData:
    """Generate one replication of the simulation DGP.

    Parameters
    ----------
    scenario : {"A", "B"} or ScenarioConfig, default "A"
        Scenario preset or a custom configuration.
    seed : int, default 0
        Root seed passed to ``numpy.random.SeedSequence``.
    replication : int, default 0
        Replication index; replication ``r`` uses the ``r``-th spawned child of
        the root seed sequence.
    bunching_mean : {"untruncated", "truncated"}, default "untruncated"
        Definition of the bunching term of the true effects ``Delta_g`` (see
        :func:`bmtm.effects.effect`). It does not change the data. Use the
        same value as for the estimates.

    Returns
    -------
    SimulatedData
    """
    cfg = get_scenario(scenario)
    if replication < 0:
        raise ValueError("replication must be non-negative")
    rep_ss = np.random.SeedSequence(seed, spawn_key=(int(replication),))
    hyper_ss, groups_ss = rep_ss.spawn(2)
    hyper = _draw_hyperparameters(cfg, hyper_ss)

    sizes = cfg.group_sizes()
    clusters = cfg.group_clusters()
    names = ("a", "b", "q", "beta", "omega", "delta", "pi")
    params = {k: np.empty(cfg.n_groups) for k in names}
    ys, zs, gs = [], [], []
    for g, g_ss in enumerate(groups_ss.spawn(cfg.n_groups)):
        rngs = [np.random.default_rng(s) for s in g_ss.spawn(4)]
        p = _draw_group_parameters(cfg, hyper, rngs[_STREAM_PARAMS])
        for k in names:
            params[k][g] = p[k]
        n = int(sizes[g])
        z = rngs[_STREAM_LABELS].random(n) < p["pi"]
        y_bunch = stats.skewnorm.rvs(
            p["delta"],
            loc=p["beta"],
            scale=p["omega"],
            size=n,
            random_state=rngs[_STREAM_BUNCHING],
        )
        y_non = sm_rvs(p["a"], p["b"], p["q"], size=n, rng=rngs[_STREAM_NONBUNCHING])
        ys.append(np.where(z, y_bunch, y_non))
        zs.append(z)
        gs.append(np.full(n, g, dtype=int))

    nk = cfg.neighborhood
    true_effect = effect(
        (params["a"], params["b"], params["q"]),
        (params["beta"], params["omega"], params["delta"]),
        nk,
        bunching_mean=bunching_mean,
    )
    true_params = dict(params)
    true_params["n"] = sizes.copy()
    true_params["cluster"] = clusters.copy()
    return SimulatedData(
        y=np.concatenate(ys),
        group=np.concatenate(gs),
        true_effect=np.asarray(true_effect),
        true_params=true_params,
        hyperparameters=hyper,
        z=np.concatenate(zs),
        neighborhood=nk,
        scenario=cfg,
        seed=int(seed),
        replication=int(replication),
        bunching_mean=bunching_mean,
    )


def simulate_replications(
    scenario: str | ScenarioConfig = "A",
    seed: int = 0,
    n_replications: int = 100,
    bunching_mean: BunchingMean = DEFAULT_BUNCHING_MEAN,
) -> Iterator[SimulatedData]:
    """Yield replications ``0, ..., n_replications - 1`` of :func:`simulate`.

    Parameters
    ----------
    scenario : {"A", "B"} or ScenarioConfig, default "A"
    seed : int, default 0
    n_replications : int, default 100
    bunching_mean : {"untruncated", "truncated"}, default "untruncated"

    Yields
    ------
    SimulatedData
    """
    for r in range(n_replications):
        yield simulate(
            scenario, seed=seed, replication=r, bunching_mean=bunching_mean
        )
