"""Prior specifications for the BMTM / HBMTM Stan models.

Every prior hyperparameter is passed to Stan through the ``data`` block. Each
dataclass in this module holds the constants of one Stan model and converts
them to the corresponding Stan data entries with :meth:`to_stan_data`.

Conventions
-----------
* ``*_loc`` and ``*_scale`` are the mean and the standard deviation of a
  normal prior.
* For a positive quantity (``omega`` in the single-group second step and every
  random-effect standard deviation ``sigma_*``), the normal prior
  ``N+(loc, scale^2)`` is truncated at zero (the Stan parameter is declared
  with ``<lower=0>``).
* ``pi`` always denotes the weight of the **bunching** component.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

__all__ = [
    "SinghMaddalaPrior",
    "HierSinghMaddalaPrior",
    "SkewNormalMixPrior",
    "HierSkewNormalMixPrior",
    "PriorSet",
    "paper_simulation_bmtm",
    "paper_simulation_hbmtm",
]


def _check_scales(obj: object) -> None:
    for f in fields(obj):  # type: ignore[arg-type]
        value = getattr(obj, f.name)
        if not math.isfinite(value):
            raise ValueError(f"{f.name} must be finite, got {value!r}")
        if f.name.endswith("_scale") and value <= 0:
            raise ValueError(f"{f.name} must be positive, got {value!r}")


@dataclass(frozen=True)
class SinghMaddalaPrior:
    """Priors of the single-group first step (``outside_sm.stan``).

    ``log a ~ N(log_a_loc, log_a_scale^2)``, and likewise for ``b`` and ``q``.

    Parameters
    ----------
    log_a_loc, log_a_scale : float
        Mean and sd of the normal prior on ``log a`` (shape).
    log_b_loc, log_b_scale : float
        Mean and sd of the normal prior on ``log b`` (scale).
    log_q_loc, log_q_scale : float
        Mean and sd of the normal prior on ``log q`` (shape).
    """

    log_a_loc: float = 0.0
    log_a_scale: float = 1.5
    log_b_loc: float = math.log(40.0)
    log_b_scale: float = 1.0
    log_q_loc: float = 0.0
    log_q_scale: float = 1.5

    def __post_init__(self) -> None:
        _check_scales(self)

    def to_stan_data(self) -> dict[str, float]:
        """Return the prior entries of the Stan ``data`` block."""
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class HierSinghMaddalaPrior:
    """Hyperpriors of the hierarchical first step (``outside_sm_hier.stan``).

    ``log a_g ~ N(mu_a, sigma_a^2)`` with ``mu_a ~ N(mu_a_loc, mu_a_scale^2)``
    and ``sigma_a ~ N+(sigma_a_loc, sigma_a_scale^2)``; likewise for ``b`` and
    ``q``.

    Parameters
    ----------
    mu_a_loc, mu_a_scale, sigma_a_loc, sigma_a_scale : float
        Hyperprior constants for the random effect of ``log a``.
    mu_b_loc, mu_b_scale, sigma_b_loc, sigma_b_scale : float
        Hyperprior constants for the random effect of ``log b``.
    mu_q_loc, mu_q_scale, sigma_q_loc, sigma_q_scale : float
        Hyperprior constants for the random effect of ``log q``.
    """

    mu_a_loc: float = 0.0
    mu_a_scale: float = 2.5
    sigma_a_loc: float = 0.0
    sigma_a_scale: float = 1.0
    mu_b_loc: float = 3.0
    mu_b_scale: float = 2.0
    sigma_b_loc: float = 0.0
    sigma_b_scale: float = 1.0
    mu_q_loc: float = 0.0
    mu_q_scale: float = 2.5
    sigma_q_loc: float = 0.0
    sigma_q_scale: float = 1.0

    def __post_init__(self) -> None:
        _check_scales(self)

    def to_stan_data(self) -> dict[str, float]:
        """Return the prior entries of the Stan ``data`` block."""
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class SkewNormalMixPrior:
    """Priors of the single-group second step (``inside_mix.stan``).

    The bunching location is fixed at ``beta = K``;
    ``omega ~ N+(omega_loc, omega_scale^2)``,
    ``delta ~ N(delta_loc, delta_scale^2)`` and
    ``logit(pi) ~ N(logit_pi_loc, logit_pi_scale^2)``.

    Parameters
    ----------
    omega_loc, omega_scale : float
        Mean and sd of the zero-truncated normal prior on the skew-normal
        scale ``omega``.
    delta_loc, delta_scale : float
        Mean and sd of the normal prior on the skewness ``delta``.
    logit_pi_loc, logit_pi_scale : float
        Mean and sd of the normal prior on the logit of the bunching weight.
    """

    omega_loc: float = 0.0
    omega_scale: float = 10.0
    delta_loc: float = 0.0
    delta_scale: float = 2.0
    logit_pi_loc: float = 0.0
    logit_pi_scale: float = 1.5

    def __post_init__(self) -> None:
        _check_scales(self)

    def to_stan_data(self) -> dict[str, float]:
        """Return the prior entries of the Stan ``data`` block."""
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class HierSkewNormalMixPrior:
    """Hyperpriors of the hierarchical second step (``inside_mix_hier.stan``).

    ``log omega_g ~ N(mu_omega, sigma_omega^2)``,
    ``delta_g ~ N(mu_delta, sigma_delta^2)`` and
    ``logit(pi_g) ~ N(mu_pi, sigma_pi^2)``, with
    ``mu_* ~ N(mu_*_loc, mu_*_scale^2)`` and
    ``sigma_* ~ N+(sigma_*_loc, sigma_*_scale^2)``.

    The bunching location is fixed at ``beta_g = K``.

    Parameters
    ----------
    mu_omega_loc, mu_omega_scale, sigma_omega_loc, sigma_omega_scale : float
        Hyperprior constants for the random effect of ``log omega``.
    mu_delta_loc, mu_delta_scale, sigma_delta_loc, sigma_delta_scale : float
        Hyperprior constants for the random effect of ``delta``.
    mu_pi_loc, mu_pi_scale, sigma_pi_loc, sigma_pi_scale : float
        Hyperprior constants for the random effect of ``logit(pi)``.
    """

    mu_omega_loc: float = 2.0
    mu_omega_scale: float = 1.0
    sigma_omega_loc: float = 0.0
    sigma_omega_scale: float = 1.0
    mu_delta_loc: float = 0.0
    mu_delta_scale: float = 1.0
    sigma_delta_loc: float = 0.0
    sigma_delta_scale: float = 1.0
    mu_pi_loc: float = 0.0
    mu_pi_scale: float = 1.5
    sigma_pi_loc: float = 0.0
    sigma_pi_scale: float = 1.0

    def __post_init__(self) -> None:
        _check_scales(self)

    def to_stan_data(self) -> dict[str, float]:
        """Return the prior entries of the Stan ``data`` block."""
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class PriorSet:
    """Priors of both steps of one method.

    Parameters
    ----------
    outside : SinghMaddalaPrior or HierSinghMaddalaPrior
        First-step (non-bunching, outside the neighborhood) priors.
    inside : SkewNormalMixPrior or HierSkewNormalMixPrior
        Second-step (mixture inside the neighborhood) priors.
    """

    outside: SinghMaddalaPrior | HierSinghMaddalaPrior
    inside: SkewNormalMixPrior | HierSkewNormalMixPrior


def paper_simulation_bmtm() -> PriorSet:
    """BMTM priors of the simulation study (paper Appendix B.1).

    First step: ``log a ~ N(0, 1.5^2)``, ``log b ~ N(log 40, 1)``,
    ``log q ~ N(0, 1.5^2)``. The prior of the scale ``b`` is centered at
    ``log 40``, the order of the simulated scales (Appendix C).

    Second step: ``beta = K``, ``omega ~ N+(0, 10^2)``,
    ``delta ~ N(0, 2^2)``, ``logit(pi) ~ N(0, 1.5^2)``.

    Returns
    -------
    PriorSet
    """
    return PriorSet(
        outside=SinghMaddalaPrior(
            log_a_loc=0.0,
            log_a_scale=1.5,
            log_b_loc=math.log(40.0),
            log_b_scale=1.0,
            log_q_loc=0.0,
            log_q_scale=1.5,
        ),
        inside=SkewNormalMixPrior(
            omega_loc=0.0,
            omega_scale=10.0,
            delta_loc=0.0,
            delta_scale=2.0,
            logit_pi_loc=0.0,
            logit_pi_scale=1.5,
        ),
    )


def paper_simulation_hbmtm() -> PriorSet:
    """HBMTM priors of the simulation study (paper Appendix B.1).

    First step: ``mu_a ~ N(0, 2.5^2)``, ``mu_b ~ N(3, 2^2)``,
    ``mu_q ~ N(0, 2.5^2)``, ``sigma_a, sigma_b, sigma_q ~ N+(0, 1)``.

    Second step: ``mu_omega ~ N(2, 1)``, ``mu_delta ~ N(0, 1)``,
    ``mu_pi ~ N(0, 1.5^2)``, ``sigma_omega, sigma_delta, sigma_pi ~ N+(0, 1)``,
    and ``beta_g = K`` (``mu_beta = K``, ``sigma_beta = 0`` in the paper).

    Returns
    -------
    PriorSet
    """
    return PriorSet(
        outside=HierSinghMaddalaPrior(
            mu_a_loc=0.0,
            mu_a_scale=2.5,
            sigma_a_loc=0.0,
            sigma_a_scale=1.0,
            mu_b_loc=3.0,
            mu_b_scale=2.0,
            sigma_b_loc=0.0,
            sigma_b_scale=1.0,
            mu_q_loc=0.0,
            mu_q_scale=2.5,
            sigma_q_loc=0.0,
            sigma_q_scale=1.0,
        ),
        inside=HierSkewNormalMixPrior(
            mu_omega_loc=2.0,
            mu_omega_scale=1.0,
            sigma_omega_loc=0.0,
            sigma_omega_scale=1.0,
            mu_delta_loc=0.0,
            mu_delta_scale=1.0,
            sigma_delta_loc=0.0,
            sigma_delta_scale=1.0,
            mu_pi_loc=0.0,
            mu_pi_scale=1.5,
            sigma_pi_loc=0.0,
            sigma_pi_scale=1.0,
        ),
    )
