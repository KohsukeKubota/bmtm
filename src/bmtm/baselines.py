"""RDD-type density-discontinuity baseline used in Table 1 of the paper."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = ["reflected_kde", "rdd_effect", "rdd_effect_by_group"]


def reflected_kde(data: ArrayLike, x: ArrayLike) -> np.ndarray:
    """Gaussian KDE reflected at the sample minimum and maximum.

    Each data point ``X_i`` contributes Gaussian kernels centered at ``X_i``,
    ``2 m - X_i`` and ``2 M - X_i``, where ``m`` and ``M`` are the sample
    minimum and maximum. The bandwidth follows Scott's rule
    ``h = sigma_hat * n^(-1/5)`` (``sigma_hat`` is the sample standard
    deviation with ``ddof=1``). The estimate is::

        f_hat(t) = sum_i sum_{c in {X_i, 2m - X_i, 2M - X_i}} phi((t - c) / h) / (n h)

    and is not renormalized to ``[m, M]``.

    Parameters
    ----------
    data : array_like
        One-dimensional sample.
    x : array_like
        Evaluation points.

    Returns
    -------
    numpy.ndarray
        Density estimates at ``x``. ``NaN`` if fewer than two observations or
        a zero sample standard deviation.
    """
    data = np.asarray(data, dtype=float).ravel()
    x = np.asarray(x, dtype=float)
    n = data.size
    if n < 2:
        return np.full(x.shape, np.nan)
    sd = np.std(data, ddof=1)
    if not sd > 0:
        return np.full(x.shape, np.nan)
    lower = float(data.min())
    upper = float(data.max())
    h = sd * n ** (-1.0 / 5.0)
    centers = np.concatenate([data, 2.0 * lower - data, 2.0 * upper - data])
    z = (x[..., None] - centers) / h
    return stats.norm.pdf(z).sum(axis=-1) / (n * h)


def rdd_effect(y: ArrayLike, threshold: float = 50.0, window: float = 10.0) -> float:
    """Heuristic RDD baseline of the paper's Table 1.

    The windows are ``W- = [K - w, K)`` and ``W+ = [K, K + w]``. In each
    window, a Gaussian KDE with Scott's bandwidth
    ``h = sd(x, ddof=1) * n^(-1/5)``, reflected at the sample minimum and
    maximum of that window's observations and not renormalized (see
    :func:`reflected_kde`), is fitted to the observations falling in the
    window. ``f-`` is the left-window KDE evaluated at the largest left
    observation, ``f+`` is the right-window KDE evaluated at the smallest
    right observation, and the estimate is::

        Delta_hat = K * (f+ - f-)

    This is the construction that produced the RDD values of the paper's
    Table 1; the evaluation points are the observations closest to ``K``
    rather than ``K`` itself.

    Parameters
    ----------
    y : array_like
        Observations of one group.
    threshold : float, default 50
        Threshold ``K``.
    window : float, default 10
        Window width ``w`` on each side of ``K``.

    Returns
    -------
    float
        ``Delta_hat``; ``NaN`` if either window holds fewer than two
        observations or its observations have a zero standard deviation.

    Notes
    -----
    This is a heuristic baseline, not an estimator of eq. (ATT); it does not
    provide interval estimates. Its rationale: the density jump
    ``f+ - f-`` measures the excess mass per unit width that has piled up
    just above the threshold, and multiplying by ``K`` approximates the
    resulting upward shift of the mean when that mass is moved to ``K`` (an
    excess-mass relation in the spirit of Saez, 2010). The paper does not
    spell out the construction.
    """
    y = np.asarray(y, dtype=float).ravel()
    k, w = float(threshold), float(window)
    left = y[(y >= k - w) & (y < k)]
    right = y[(y >= k) & (y <= k + w)]
    if left.size < 2 or right.size < 2:
        return float("nan")
    f_minus = reflected_kde(left, left.max())
    f_plus = reflected_kde(right, right.min())
    return float(k * (f_plus - f_minus))


def rdd_effect_by_group(
    y: ArrayLike,
    group: ArrayLike,
    threshold: float = 50.0,
    window: float = 10.0,
    n_groups: int | None = None,
) -> np.ndarray:
    """Apply :func:`rdd_effect` separately to each group.

    Parameters
    ----------
    y : array_like
        Observations.
    group : array_like of int
        Group index ``0, ..., G-1`` of each observation.
    threshold, window : float
        See :func:`rdd_effect`.
    n_groups : int, optional
        Number of groups ``G``; defaults to ``max(group) + 1``.

    Returns
    -------
    numpy.ndarray, shape (G,)
        Group-wise estimates (``NaN`` for groups with too few observations).
    """
    y = np.asarray(y, dtype=float).ravel()
    group = np.asarray(group).ravel()
    if y.shape != group.shape:
        raise ValueError("y and group must have the same length")
    if n_groups is None:
        n_groups = int(group.max()) + 1 if group.size else 0
    return np.array(
        [rdd_effect(y[group == g], threshold, window) for g in range(n_groups)]
    )
