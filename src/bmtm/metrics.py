"""Highest density intervals and the evaluation metrics of Sec. 5.

The averaging metrics follow the paper's definitions over groups
``g = 1, ..., G``::

    MAE = mean |Delta_g - Delta_hat_g|
    CP  = mean 1(l_g <= Delta_g <= u_g)
    AL  = mean (u_g - l_g)
    IS  = mean { (u_g - l_g) + 2/alpha (l_g - Delta_g) 1(Delta_g < l_g)
                             + 2/alpha (Delta_g - u_g) 1(Delta_g > u_g) }

Each takes ``nan_policy`` in ``{"propagate", "omit", "raise"}``; the default
``"propagate"`` returns ``NaN`` if any group's term is ``NaN``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["hdi", "mae", "coverage", "average_length", "interval_score"]

NanPolicy = Literal["propagate", "omit", "raise"]


def hdi(
    draws: ArrayLike, prob: float = 0.9, axis: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Highest density interval, computed as the shortest interval of draws.

    Among the intervals ``[x_(i), x_(i + m)]`` of the sorted draws with
    ``m = floor(prob * n)``, the shortest one is returned (ties are broken by
    the smallest ``i``). This is the usual sample-based HDI for unimodal
    posteriors.

    Parameters
    ----------
    draws : array_like
        Posterior draws.
    prob : float, default 0.9
        Probability content in ``(0, 1)``.
    axis : int, default 0
        Axis holding the draws.

    Returns
    -------
    lower, upper : numpy.ndarray
        Interval endpoints with ``axis`` removed. ``NaN`` for any slice that
        contains a ``NaN`` draw or has fewer than two draws.
    """
    if not 0 < prob < 1:
        raise ValueError("prob must lie in (0, 1)")
    x = np.moveaxis(np.asarray(draws, dtype=float), axis, 0)
    n = x.shape[0]
    rest = x.shape[1:]
    if n < 2:
        nan = np.full(rest, np.nan)
        return nan, nan.copy()
    has_nan = np.isnan(x).any(axis=0)
    xs = np.sort(x, axis=0)
    m = int(np.floor(prob * n))
    m = min(max(m, 1), n - 1)
    widths = xs[m:] - xs[: n - m]
    start = np.argmin(np.where(np.isnan(widths), np.inf, widths), axis=0)
    start = np.expand_dims(start, 0)
    lower = np.take_along_axis(xs, start, axis=0)[0]
    upper = np.take_along_axis(xs, start + m, axis=0)[0]
    lower = np.where(has_nan, np.nan, lower)
    upper = np.where(has_nan, np.nan, upper)
    return lower, upper


def _reduce(values: np.ndarray, nan_policy: NanPolicy, axis) -> np.ndarray:
    if nan_policy == "propagate":
        return np.mean(values, axis=axis)
    if nan_policy == "omit":
        with np.errstate(invalid="ignore"):
            cnt = np.sum(~np.isnan(values), axis=axis)
            tot = np.nansum(values, axis=axis)
            return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    if nan_policy == "raise":
        if np.isnan(values).any():
            raise ValueError("input contains NaN")
        return np.mean(values, axis=axis)
    raise ValueError(f"unknown nan_policy {nan_policy!r}")


def _floats(*args: ArrayLike) -> list[np.ndarray]:
    return np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in args))


def mae(
    estimate: ArrayLike,
    truth: ArrayLike,
    nan_policy: NanPolicy = "propagate",
    axis: int | None = None,
) -> np.ndarray:
    """Mean absolute error ``mean |truth - estimate|``.

    Parameters
    ----------
    estimate, truth : array_like
        Point estimates ``Delta_hat_g`` and true values ``Delta_g``.
    nan_policy : {"propagate", "omit", "raise"}, default "propagate"
        How to treat ``NaN`` terms.
    axis : int, optional
        Axis to average over; all elements by default.

    Returns
    -------
    numpy.ndarray
    """
    est, tru = _floats(estimate, truth)
    return _reduce(np.abs(tru - est), nan_policy, axis)


def coverage(
    lower: ArrayLike,
    upper: ArrayLike,
    truth: ArrayLike,
    nan_policy: NanPolicy = "propagate",
    axis: int | None = None,
) -> np.ndarray:
    """Coverage probability ``mean 1(l_g <= truth_g <= u_g)``.

    A term is ``NaN`` if any of its inputs is ``NaN``.

    Parameters
    ----------
    lower, upper, truth : array_like
        Interval bounds and true values.
    nan_policy : {"propagate", "omit", "raise"}, default "propagate"
    axis : int, optional

    Returns
    -------
    numpy.ndarray
    """
    lo, up, tru = _floats(lower, upper, truth)
    bad = np.isnan(lo) | np.isnan(up) | np.isnan(tru)
    hit = ((lo <= tru) & (tru <= up)).astype(float)
    return _reduce(np.where(bad, np.nan, hit), nan_policy, axis)


def average_length(
    lower: ArrayLike,
    upper: ArrayLike,
    nan_policy: NanPolicy = "propagate",
    axis: int | None = None,
) -> np.ndarray:
    """Average interval length ``mean (u_g - l_g)``.

    Parameters
    ----------
    lower, upper : array_like
    nan_policy : {"propagate", "omit", "raise"}, default "propagate"
    axis : int, optional

    Returns
    -------
    numpy.ndarray
    """
    lo, up = _floats(lower, upper)
    return _reduce(up - lo, nan_policy, axis)


def interval_score(
    lower: ArrayLike,
    upper: ArrayLike,
    truth: ArrayLike,
    alpha: float = 0.1,
    nan_policy: NanPolicy = "propagate",
    axis: int | None = None,
) -> np.ndarray:
    """Average interval score of Gneiting and Raftery (2007).

    Per group::

        (u - l) + 2/alpha (l - truth) 1(truth < l) + 2/alpha (truth - u) 1(truth > u)

    Parameters
    ----------
    lower, upper, truth : array_like
        Bounds of the ``100 (1 - alpha)%`` interval and the true values.
    alpha : float, default 0.1
        Nominal miscoverage level.
    nan_policy : {"propagate", "omit", "raise"}, default "propagate"
    axis : int, optional

    Returns
    -------
    numpy.ndarray
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    lo, up, tru = _floats(lower, upper, truth)
    with np.errstate(invalid="ignore"):
        score = (
            (up - lo)
            + (2.0 / alpha) * np.maximum(lo - tru, 0.0)
            + (2.0 / alpha) * np.maximum(tru - up, 0.0)
        )
    bad = np.isnan(lo) | np.isnan(up) | np.isnan(tru)
    return _reduce(np.where(bad, np.nan, score), nan_policy, axis)
