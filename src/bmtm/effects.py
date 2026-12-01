"""The threshold ATT functional ``Delta(Psi)`` of eq. (ATT).

``Delta(Psi)`` is the difference between the conditional means, within the
neighborhood ``N_K``, of the bunching component ``f(. | gamma)`` (skew-normal)
and of the non-bunching component ``g(. | theta)`` (Singh-Maddala)::

    Delta = E_f[Y | Y in N_K] - E_g[Y | Y in N_K]

The mixing weight ``pi`` does not enter ``Delta``. By default the bunching
term is the untruncated skew-normal mean ``E_f[Y]``, the approximation stated
right after eq. (ATT) (``bunching_mean="untruncated"``); eq. (ATT) itself is
available as ``bunching_mean="truncated"``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from .distributions import skewnorm_mean, skewnorm_mean_between, sm_mean_between
from .regions import Neighborhood

__all__ = ["effect", "effect_draws", "DEFAULT_BUNCHING_MEAN"]

BunchingMean = Literal["truncated", "untruncated"]
DEFAULT_BUNCHING_MEAN: BunchingMean = "untruncated"

_THETA_KEYS = ("a", "b", "q")
_GAMMA_KEYS = ("beta", "omega", "delta")


def _unpack(params, keys: tuple[str, str, str], name: str) -> list[np.ndarray]:
    if isinstance(params, Mapping):
        missing = [k for k in keys if k not in params]
        if missing:
            raise KeyError(f"{name} is missing keys {missing}")
        values = [params[k] for k in keys]
    elif hasattr(params, keys[0]) and not isinstance(params, np.ndarray):
        values = [getattr(params, k) for k in keys]
    elif isinstance(params, Sequence | np.ndarray) and len(params) == 3:
        values = list(params)
    else:
        raise TypeError(
            f"{name} must be a mapping or object with fields {keys}, "
            "or a length-3 sequence in that order"
        )
    return [np.asarray(v, dtype=float) for v in values]


def effect(
    theta,
    gamma,
    neighborhood: Neighborhood,
    bunching_mean: BunchingMean = DEFAULT_BUNCHING_MEAN,
) -> np.ndarray:
    """Evaluate ``Delta(Psi)`` of eq. (ATT), elementwise with broadcasting.

    Parameters
    ----------
    theta : mapping, object or sequence
        Singh-Maddala parameters ``(a, b, q)``: a mapping with keys
        ``"a", "b", "q"``, an object with those attributes, or a length-3
        sequence in that order. Each entry is array_like.
    gamma : mapping, object or sequence
        Skew-normal parameters ``(beta, omega, delta)`` in the same formats.
    neighborhood : Neighborhood
        The neighborhood ``N_K``.
    bunching_mean : {"untruncated", "truncated"}, default "untruncated"
        ``"untruncated"`` uses the untruncated skew-normal mean ``E_f[Y]`` for
        the bunching term (the approximation stated after eq. (ATT), valid
        when ``f`` has almost all of its mass on ``N_K``). ``"truncated"``
        follows eq. (ATT) literally: both terms are means conditional on
        ``N_K``. The non-bunching term is always truncated to ``N_K``.

    Returns
    -------
    numpy.ndarray
        ``Delta`` broadcast over the parameter arrays. ``NaN`` where a
        component has zero mass on ``N_K``.
    """
    a, b, q = _unpack(theta, _THETA_KEYS, "theta")
    beta, omega, delta = _unpack(gamma, _GAMMA_KEYS, "gamma")
    lo, hi = neighborhood.lower, neighborhood.upper
    if bunching_mean == "truncated":
        m_bunch = skewnorm_mean_between(beta, omega, delta, lo, hi)
    elif bunching_mean == "untruncated":
        m_bunch = skewnorm_mean(beta, omega, delta)
    else:
        raise ValueError(
            f"bunching_mean must be 'truncated' or 'untruncated', got {bunching_mean!r}"
        )
    m_non = sm_mean_between(a, b, q, lo, hi)
    return m_bunch - m_non


def _cycle(x: np.ndarray, n: int) -> np.ndarray:
    """Repeat ``x`` periodically along axis 0 to length ``n``."""
    if x.ndim == 0 or x.shape[0] == n:
        return x
    return x[np.arange(n) % x.shape[0]]


def effect_draws(
    theta,
    gamma_draws,
    neighborhood: Neighborhood,
    bunching_mean: BunchingMean = DEFAULT_BUNCHING_MEAN,
) -> np.ndarray:
    """Posterior draws of ``Delta(Psi)``.

    Parameters
    ----------
    theta : mapping, object or sequence
        Singh-Maddala parameters ``(a, b, q)``, either

        - a point estimate such as ``theta_hat`` (the first-step posterior
          mean), with entries of shape ``(n_groups,)`` or scalars; it is
          broadcast across the draw axis; or
        - first-step posterior draws, with entries of the same number of
          dimensions as ``gamma_draws``: ``(n_draws_theta, n_groups)`` (or
          ``(n_draws_theta,)`` without groups). Draw ``s`` of ``Delta`` uses
          draw ``s`` of ``theta`` and draw ``s`` of ``gamma_draws``.

        An entry is treated as draws exactly when it has as many dimensions
        as the draw shape of ``gamma_draws``.
    gamma_draws : mapping, object or sequence
        Skew-normal posterior draws ``(beta, omega, delta)`` with entries of
        shape ``(n_draws, n_groups)`` or ``(n_draws,)``. ``beta`` may be a
        scalar (e.g. fixed at ``K``).
    neighborhood : Neighborhood
        The neighborhood ``N_K``.
    bunching_mean : {"untruncated", "truncated"}, default "untruncated"
        See :func:`effect`.

    Returns
    -------
    numpy.ndarray
        Draws of ``Delta`` with shape ``(n_draws, n_groups)`` (or
        ``(n_draws,)``). If ``theta`` holds draws and ``n_draws_theta``
        differs from ``n_draws``, the shorter set of draws is repeated
        periodically to the length of the longer one (with a warning), so the
        first axis has length ``max(n_draws, n_draws_theta)``.

    Warns
    -----
    UserWarning
        If the numbers of ``theta`` and ``gamma`` draws differ.
    """
    a, b, q = _unpack(theta, _THETA_KEYS, "theta")
    beta, omega, delta = _unpack(gamma_draws, _GAMMA_KEYS, "gamma_draws")
    draw_shape = np.broadcast_shapes(beta.shape, omega.shape, delta.shape)
    if len(draw_shape) == 0:
        raise ValueError("gamma_draws must contain a draw axis")
    ndim = len(draw_shape)
    theta_draws = [v for v in (a, b, q) if v.ndim == ndim]
    n_gamma = draw_shape[0]
    if theta_draws:
        lengths = {v.shape[0] for v in theta_draws}
        if len(lengths) != 1:
            raise ValueError(f"theta draws have different lengths {sorted(lengths)}")
        n_theta = lengths.pop()
        if n_theta != n_gamma:
            n = max(n_theta, n_gamma)
            warnings.warn(
                f"{n_theta} theta draws and {n_gamma} gamma draws: repeating the "
                f"shorter set periodically to {n} draws",
                stacklevel=2,
            )
            a, b, q = (_cycle(v, n) if v.ndim == ndim else v for v in (a, b, q))
            beta, omega, delta = (
                _cycle(v, n) if v.ndim == ndim and v.shape[0] != 1 else v
                for v in (beta, omega, delta)
            )
            draw_shape = (n, *draw_shape[1:])
    out_shape = np.broadcast_shapes(draw_shape, a.shape, b.shape, q.shape)
    if out_shape != draw_shape:
        raise ValueError(
            f"theta with shapes {a.shape, b.shape, q.shape} does not broadcast "
            f"onto the draw shape {draw_shape}"
        )
    return effect(
        (a, b, q), (beta, omega, delta), neighborhood, bunching_mean=bunching_mean
    )
