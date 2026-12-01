"""BMTM (paper Sec. 3) and HBMTM (paper Sec. 4) model classes.

Both models follow the paper's two-step estimation:

1. **Outside step.** The non-bunching Singh-Maddala distribution
   ``g(. | theta)`` is fitted to the observations outside the neighborhood
   ``N_K = [L, U]``, with the adjusted likelihood (eq. ``ad-likelihood``). The
   point estimate ``theta_hat`` is the posterior mean of ``(a, b, q)`` (the
   Dirac ``p*`` of the paper); in HBMTM there is one ``theta_hat_g`` per group.
2. **Inside step.** The mixture
   ``pi f(. | gamma) + (1 - pi) g(. | theta_hat) / [G(U) - G(L)]`` (eq.
   mixture, with the non-bunching component truncated to ``N_K``) is fitted
   to the observations inside ``N_K``. ``theta_hat`` enters this likelihood
   in every case. The bunching component is not truncated.

The threshold ATT ``Delta`` (eq. ATT) is then evaluated draw by draw with
:func:`bmtm.effects.effect_draws`. With ``effect_theta="draws"`` (default)
draw ``s`` of ``Delta`` combines draw ``s`` of ``gamma`` with draw ``s`` of the
first-step ``theta``; with ``effect_theta="posterior_mean"`` the non-bunching
term uses ``theta_hat``.

Notes
-----
The mass of ``f`` outside ``N_K`` is not part of the likelihood, so the inside
density integrates to ``pi [F(U) - F(L)] + 1 - pi`` over ``N_K``, and ``pi`` is
not the weight of a normalized density on ``N_K``. When ``f`` has almost all of
its mass on ``N_K`` it is close to the share of bunchers within ``N_K``. It is
not the population mixing weight ``pi_g`` of the data-generating process of
Appendix C; ``Delta`` does not depend on ``pi``.
"""

from __future__ import annotations

import functools
import time
import warnings
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from . import _stan
from .effects import DEFAULT_BUNCHING_MEAN, BunchingMean, effect_draws
from .priors import (
    HierSinghMaddalaPrior,
    HierSkewNormalMixPrior,
    PriorSet,
    SinghMaddalaPrior,
    SkewNormalMixPrior,
    paper_simulation_bmtm,
    paper_simulation_hbmtm,
)
from .regions import Neighborhood
from .results import Posterior, _label_array

__all__ = ["SamplerConfig", "BMTM", "HBMTM", "derive_seed", "map_groups"]

EffectTheta = Literal["draws", "posterior_mean"]
DEFAULT_EFFECT_THETA: EffectTheta = "draws"

# Namespaces of the seed derivation (first entry of the spawn key).
_MODEL_KEY = {"BMTM": 0, "HBMTM": 1}
_STEP_KEY = {"outside": 0, "inside": 1}
_INSIDE_PARAMS = ("beta", "omega", "delta", "pi")


@dataclass(frozen=True)
class SamplerConfig:
    """Settings of the NUTS sampler used for every Stan fit.

    The defaults are those of the paper's simulation study (Table 1).

    Parameters
    ----------
    chains : int, default 4
        Number of Markov chains.
    warmup : int, default 3000
        Warmup iterations per chain.
    draws : int, default 3000
        Post-warmup draws per chain.
    adapt_delta : float, default 0.8
        Target acceptance statistic of the NUTS adaptation.
    seed : int, default 0
        Root seed. The seed of every individual fit is derived from it with
        :func:`derive_seed`.
    parallel_chains : int, optional
        Chains run in parallel; ``None`` means ``chains``.
    """

    chains: int = 4
    warmup: int = 3000
    draws: int = 3000
    adapt_delta: float = 0.8
    seed: int = 0
    parallel_chains: int | None = None

    def __post_init__(self) -> None:
        for name in ("chains", "warmup", "draws"):
            value = getattr(self, name)
            minimum = 0 if name == "warmup" else 1
            if not isinstance(value, int | np.integer) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not 0 < self.adapt_delta < 1:
            raise ValueError("adapt_delta must lie in (0, 1)")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.parallel_chains is not None and self.parallel_chains < 1:
            raise ValueError("parallel_chains must be positive or None")

    @property
    def n_draws(self) -> int:
        """Total number of posterior draws ``chains * draws``."""
        return self.chains * self.draws


def derive_seed(seed: int, model: str, step: str, group: int = 0) -> int:
    """Derive the CmdStan seed of one fit from the root seed.

    The seed is the first 32-bit word of
    ``SeedSequence(seed, spawn_key=(model, step, 0, group))``, i.e. of the
    corresponding child of ``SeedSequence(seed)``. It is deterministic and the
    streams of different fits are independent. (The third entry of the spawn
    key is always 0; it is kept so that the seeds of the Table 1 runs do not
    change.)

    Parameters
    ----------
    seed : int
        Root seed (:attr:`SamplerConfig.seed`).
    model : {"BMTM", "HBMTM"}
        Model namespace.
    step : {"outside", "inside"}
        First (outside) or second (inside) step.
    group : int, default 0
        Index of the group in the sorted labels (0 for HBMTM, which fits all
        groups jointly).

    Returns
    -------
    int
        Seed in ``[0, 2**32 - 1]``.
    """
    key = (_MODEL_KEY[model], _STEP_KEY[step], 0, int(group))
    ss = np.random.SeedSequence(int(seed), spawn_key=key)
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def map_groups(groups: Iterable[Hashable]) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary hashable group labels to indices ``0, ..., G - 1``.

    Parameters
    ----------
    groups : iterable of hashable
        One label per observation.

    Returns
    -------
    labels : numpy.ndarray
        The distinct labels in sorted order (shape ``(G,)``). If the labels
        are not mutually orderable, they are sorted by
        ``(type name, repr)``.
    index : numpy.ndarray of int
        Zero-based index of each observation's label in ``labels``.
    """
    items = groups.tolist() if hasattr(groups, "tolist") else list(groups)
    items = [x.item() if isinstance(x, np.generic) else x for x in items]
    unique = set(items)
    try:
        ordered = sorted(unique)
    except TypeError:
        ordered = sorted(unique, key=lambda x: (type(x).__name__, repr(x)))
    lookup = {label: i for i, label in enumerate(ordered)}
    index = np.fromiter((lookup[x] for x in items), dtype=np.int64, count=len(items))
    return _label_array(ordered), index


def _as_data(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must be finite")
    return y


@functools.cache
def _model(name: str):
    return _stan.compile_model(name)


def _run(name: str, data: dict[str, Any], sampler: SamplerConfig, seed: int):
    """Run one Stan fit (the single entry point that tests may replace)."""
    return _stan.sample(
        _model(name),
        data,
        chains=sampler.chains,
        warmup=sampler.warmup,
        draws=sampler.draws,
        adapt_delta=sampler.adapt_delta,
        seed=seed,
        parallel_chains=sampler.parallel_chains or sampler.chains,
    )


def _fit(name, data, sampler, seed, diags, step, group):
    """Run one fit and append its row to the diagnostics table."""
    start = time.perf_counter()
    fit = _run(name, data, sampler, seed)
    diags.append(
        {
            "step": step,
            "group": group,
            "seed": int(seed),
            "num_divergent": int(fit.num_divergent),
            "max_rhat": float(fit.max_rhat),
            "min_ess_bulk": float(fit.min_ess_bulk),
            "seconds": time.perf_counter() - start,
        }
    )
    return fit


class _TwoStepModel:
    """Shared plumbing of BMTM and HBMTM."""

    _name: str

    def __init__(
        self,
        neighborhood,
        prior,
        sampler,
        bunching_mean: BunchingMean,
        effect_theta: EffectTheta,
    ) -> None:
        if bunching_mean not in ("truncated", "untruncated"):
            raise ValueError(
                "bunching_mean must be 'truncated' or 'untruncated', "
                f"got {bunching_mean!r}"
            )
        if effect_theta not in ("draws", "posterior_mean"):
            raise ValueError(
                "effect_theta must be 'draws' or 'posterior_mean', "
                f"got {effect_theta!r}"
            )
        if not isinstance(neighborhood, Neighborhood):
            raise TypeError(
                f"expected a Neighborhood, got {type(neighborhood).__name__}"
            )
        self.bunching_mean = bunching_mean
        self.effect_theta = effect_theta
        self.neighborhood = neighborhood
        self.prior = prior
        self.sampler = SamplerConfig() if sampler is None else sampler
        if not isinstance(self.sampler, SamplerConfig):
            raise TypeError("sampler must be a SamplerConfig")

    def _outside_mask(self, y: np.ndarray) -> np.ndarray:
        outside = ~self.neighborhood.contains(y)
        if np.any(y[outside] <= 0):
            raise ValueError(
                "observations outside the neighborhood must be positive "
                "(support of the Singh-Maddala distribution)"
            )
        return outside

    def _seed(self, step: str, group: int = 0) -> int:
        return derive_seed(self.sampler.seed, self._name, step, group)

    def _posterior_options(self) -> dict[str, Any]:
        return {
            "model": self._name,
            "bunching_mean": self.bunching_mean,
            "effect_theta": self.effect_theta,
        }

    def _inside_data(self) -> dict[str, float]:
        nb = self.neighborhood
        return {"K": float(nb.threshold), "L": nb.lower, "U": nb.upper}


class BMTM(_TwoStepModel):
    """Bayesian mixture model for threshold manipulation (paper Sec. 3).

    Parameters
    ----------
    neighborhood : Neighborhood
        Threshold neighborhood ``N_K``.
    prior : PriorSet, optional
        Priors with a :class:`~bmtm.priors.SinghMaddalaPrior` outside step and
        a :class:`~bmtm.priors.SkewNormalMixPrior` inside step. Defaults to
        :func:`~bmtm.priors.paper_simulation_bmtm` (Appendix B.1).
    sampler : SamplerConfig, optional
        Sampler settings; defaults to ``SamplerConfig()``.
    bunching_mean : {"untruncated", "truncated"}, default "untruncated"
        Definition of the bunching term of ``Delta`` (see
        :func:`bmtm.effects.effect`).
    effect_theta : {"draws", "posterior_mean"}, default "draws"
        ``theta`` of the non-bunching term of ``Delta``: the first-step
        posterior draws, matched to the second-step draws by index, or the
        posterior mean ``theta_hat``. The inside likelihood uses
        ``theta_hat`` in both cases. The first-step draws are discarded once
        ``Delta`` has been computed.

    Notes
    -----
    The bunching location is fixed at ``beta = K``. The estimated ``pi`` is
    the weight of the bunching density ``f``, which is not normalized on
    ``N_K`` (see the module notes); it is not the population mixing weight.
    """

    _name = "BMTM"

    def __init__(
        self,
        neighborhood: Neighborhood,
        prior: PriorSet | None = None,
        sampler: SamplerConfig | None = None,
        bunching_mean: BunchingMean = DEFAULT_BUNCHING_MEAN,
        effect_theta: EffectTheta = DEFAULT_EFFECT_THETA,
    ) -> None:
        prior = paper_simulation_bmtm() if prior is None else prior
        if not (
            isinstance(prior, PriorSet)
            and isinstance(prior.outside, SinghMaddalaPrior)
            and isinstance(prior.inside, SkewNormalMixPrior)
        ):
            raise TypeError(
                "BMTM needs a PriorSet of SinghMaddalaPrior and SkewNormalMixPrior"
            )
        super().__init__(neighborhood, prior, sampler, bunching_mean, effect_theta)

    def fit(self, y) -> Posterior:
        """Fit a single group.

        Parameters
        ----------
        y : array_like
            One-dimensional observations.

        Returns
        -------
        Posterior
            With a single group labelled ``0``.
        """
        y = _as_data(y)
        return self.fit_by_group(y, np.zeros(y.shape[0], dtype=np.int64))

    def fit_by_group(self, y, groups) -> Posterior:
        """Fit every group independently and stack the results.

        This is the BMTM of the paper's Table 1: a separate two-step fit per
        group, without pooling.

        Parameters
        ----------
        y : array_like
            One-dimensional observations.
        groups : array_like of hashable
            Group label of each observation; labels are sorted.

        Returns
        -------
        Posterior
            Groups whose neighborhood contains no observation get ``NaN``
            draws (with a warning).
        """
        y = _as_data(y)
        labels, gidx = map_groups(groups)
        if gidx.shape != y.shape:
            raise ValueError("y and groups must have the same length")
        n_groups, n_draws = labels.shape[0], self.sampler.n_draws
        outside = self._outside_mask(y)
        nb = self.neighborhood

        theta_hat = np.full((n_groups, 3), np.nan)
        n_outside = np.bincount(gidx[outside], minlength=n_groups)
        n_inside = np.zeros(n_groups, dtype=np.int64)
        eff = np.full((n_draws, n_groups), np.nan)
        params = {k: np.full((n_draws, n_groups), np.nan) for k in _INSIDE_PARAMS}
        diags: list[dict[str, Any]] = []

        for g in range(n_groups):
            yg = y[gidx == g]
            y_out = yg[outside[gidx == g]]
            if y_out.size == 0:
                warnings.warn(
                    f"group {labels[g]!r} has no observation outside the "
                    "neighborhood; its theta_hat is the prior mean",
                    stacklevel=2,
                )
            seed = self._seed("outside", g)
            data = {"N": int(y_out.size), "y": y_out, "L": nb.lower, "U": nb.upper}
            data.update(self.prior.outside.to_stan_data())
            fit = _fit(
                "outside_sm", data, self.sampler, seed, diags, "outside", labels[g]
            )
            theta_hat[g] = [float(np.mean(fit[k])) for k in ("a", "b", "q")]
            if self.effect_theta == "draws":
                theta_eff = {k: np.asarray(fit[k], dtype=float) for k in "abq"}
            else:
                theta_eff = dict(zip("abq", theta_hat[g], strict=True))
            del fit

            y_in = yg[nb.contains(yg)]
            n_inside[g] = y_in.size
            if y_in.size == 0:
                warnings.warn(
                    f"group {labels[g]!r} has no observation in "
                    f"[{nb.lower}, {nb.upper}]; its effect is NaN",
                    stacklevel=2,
                )
                continue
            seed = self._seed("inside", g)
            data = {
                "N": int(y_in.size),
                "y": y_in,
                **self._inside_data(),
                "a_hat": theta_hat[g, 0],
                "b_hat": theta_hat[g, 1],
                "q_hat": theta_hat[g, 2],
            }
            data.update(self.prior.inside.to_stan_data())
            fit = _fit(
                "inside_mix", data, self.sampler, seed, diags, "inside", labels[g]
            )
            for k in _INSIDE_PARAMS:
                params[k][:, g] = np.broadcast_to(fit[k], (n_draws,))
            gamma = {k: params[k][:, g] for k in ("beta", "omega", "delta")}
            eff[:, g] = effect_draws(
                theta_eff, gamma, nb, bunching_mean=self.bunching_mean
            )

        return Posterior(
            groups=labels,
            neighborhood=nb,
            effect_draws=eff,
            theta_hat=pd.DataFrame(theta_hat, index=labels, columns=["a", "b", "q"]),
            params=params,
            diagnostics=pd.DataFrame(diags),
            n_inside=n_inside,
            n_outside=n_outside,
            **self._posterior_options(),
        )


class HBMTM(_TwoStepModel):
    """Hierarchical Bayesian mixture model for threshold manipulation (Sec. 4).

    Parameters
    ----------
    neighborhood : Neighborhood
        Threshold neighborhood ``N_K``.
    prior : PriorSet, optional
        Hyperpriors with a :class:`~bmtm.priors.HierSinghMaddalaPrior` outside
        step and a :class:`~bmtm.priors.HierSkewNormalMixPrior` inside step.
        Defaults to :func:`~bmtm.priors.paper_simulation_hbmtm` (Appendix B.1).
    sampler : SamplerConfig, optional
        Sampler settings; defaults to ``SamplerConfig()``.
    bunching_mean : {"untruncated", "truncated"}, default "untruncated"
        Definition of the bunching term of ``Delta``.
    effect_theta : {"draws", "posterior_mean"}, default "draws"
        ``theta_g`` of the non-bunching term of ``Delta``: draw ``s`` of the
        joint first-step fit (per group) or ``theta_hat_g`` (see
        :class:`BMTM`).

    Notes
    -----
    Groups without observations inside the neighborhood (or outside it) are
    estimated from the hierarchical prior alone. The bunching location is
    fixed at ``beta_g = K``. ``pi_g`` is the weight of the unnormalized
    bunching density, as for :class:`BMTM`.
    """

    _name = "HBMTM"

    def __init__(
        self,
        neighborhood: Neighborhood,
        prior: PriorSet | None = None,
        sampler: SamplerConfig | None = None,
        bunching_mean: BunchingMean = DEFAULT_BUNCHING_MEAN,
        effect_theta: EffectTheta = DEFAULT_EFFECT_THETA,
    ) -> None:
        prior = paper_simulation_hbmtm() if prior is None else prior
        if not (
            isinstance(prior, PriorSet)
            and isinstance(prior.outside, HierSinghMaddalaPrior)
            and isinstance(prior.inside, HierSkewNormalMixPrior)
        ):
            raise TypeError(
                "HBMTM needs a PriorSet of HierSinghMaddalaPrior and "
                "HierSkewNormalMixPrior"
            )
        super().__init__(neighborhood, prior, sampler, bunching_mean, effect_theta)

    def fit(self, y, groups) -> Posterior:
        """Fit all groups jointly.

        Parameters
        ----------
        y : array_like
            One-dimensional observations.
        groups : array_like of hashable
            Group label of each observation; labels are sorted.

        Returns
        -------
        Posterior
        """
        y = _as_data(y)
        labels, gidx = map_groups(groups)
        if gidx.shape != y.shape:
            raise ValueError("y and groups must have the same length")
        n_groups, n_draws = labels.shape[0], self.sampler.n_draws
        outside = self._outside_mask(y)
        nb = self.neighborhood
        diags: list[dict[str, Any]] = []

        seed = self._seed("outside")
        data = {
            "N": int(outside.sum()),
            "y": y[outside],
            "G": n_groups,
            "group": (gidx[outside] + 1).tolist(),
            "L": nb.lower,
            "U": nb.upper,
        }
        data.update(self.prior.outside.to_stan_data())
        fit = _fit("outside_sm_hier", data, self.sampler, seed, diags, "outside", None)
        theta_draws = {
            k: np.reshape(np.asarray(fit[k], dtype=float), (-1, n_groups))
            for k in "abq"
        }
        del fit
        theta_hat = np.column_stack([np.mean(theta_draws[k], axis=0) for k in "abq"])
        if self.effect_theta == "draws":
            theta_eff = theta_draws
        else:
            theta_eff = dict(zip("abq", theta_hat.T, strict=True))
            del theta_draws

        mask = nb.contains(y)
        seed = self._seed("inside")
        data = {
            "N": int(mask.sum()),
            "y": y[mask],
            "G": n_groups,
            "group": (gidx[mask] + 1).tolist(),
            **self._inside_data(),
            "a_hat": theta_hat[:, 0],
            "b_hat": theta_hat[:, 1],
            "q_hat": theta_hat[:, 2],
        }
        data.update(self.prior.inside.to_stan_data())
        fit = _fit("inside_mix_hier", data, self.sampler, seed, diags, "inside", None)
        params = {
            k: np.reshape(np.asarray(fit[k], dtype=float), (n_draws, n_groups))
            for k in _INSIDE_PARAMS
        }
        eff = effect_draws(
            theta_eff,
            {k: params[k] for k in ("beta", "omega", "delta")},
            nb,
            bunching_mean=self.bunching_mean,
        )

        return Posterior(
            groups=labels,
            neighborhood=nb,
            effect_draws=eff,
            theta_hat=pd.DataFrame(theta_hat, index=labels, columns=["a", "b", "q"]),
            params=params,
            diagnostics=pd.DataFrame(diags),
            n_inside=np.bincount(gidx[mask], minlength=n_groups),
            n_outside=np.bincount(gidx[outside], minlength=n_groups),
            **self._posterior_options(),
        )
