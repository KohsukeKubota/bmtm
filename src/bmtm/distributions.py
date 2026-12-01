"""Singh-Maddala and skew-normal helpers.

All functions broadcast over their arguments following NumPy rules, so they
can be evaluated on arrays of posterior draws (e.g. shape ``(n_draws,
n_groups)``) without Python loops.

Notation follows the paper:

* Singh-Maddala (non-bunching component) with shape ``a``, scale ``b`` and
  shape ``q``::

      g(y | a, b, q) = a q y^(a-1) / (b^a (1 + (y/b)^a)^(q+1)),   y > 0
      G(y | a, b, q) = 1 - (1 + (y/b)^a)^(-q)

* Skew-normal (bunching component) with location ``beta``, scale ``omega`` and
  skewness ``delta``::

      f(y | beta, omega, delta) = 2/omega phi(z) Phi(delta z),
      z = (y - beta) / omega
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import special, stats

__all__ = [
    "sm_logpdf",
    "sm_pdf",
    "sm_logcdf",
    "sm_cdf",
    "sm_logsf",
    "sm_sf",
    "sm_ppf",
    "sm_rvs",
    "sm_mass_between",
    "sm_mean_between",
    "skewnorm_cdf",
    "skewnorm_mass_between",
    "skewnorm_mean_between",
    "skewnorm_mean",
]


# ---------------------------------------------------------------------------
# Singh-Maddala
# ---------------------------------------------------------------------------


def _bcast(*args: ArrayLike) -> list[np.ndarray]:
    """Convert inputs to float arrays and broadcast them to a common shape."""
    return np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in args))


def _sm_log_t(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``log((y / b)^a)`` for ``y > 0`` and ``-inf`` for ``y <= 0``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        logy = np.where(y > 0, np.log(np.where(y > 0, y, 1.0)), -np.inf)
        return a * (logy - np.log(b))


def _sm_log1p_t(log_t: np.ndarray) -> np.ndarray:
    """Return ``log(1 + t)`` given ``log t`` (stable for large and small t)."""
    return np.logaddexp(0.0, log_t)


def sm_logpdf(y: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Log density of the Singh-Maddala distribution.

    Parameters
    ----------
    y : array_like
        Evaluation points. The density is zero (log density ``-inf``) for
        ``y <= 0``.
    a, b, q : array_like
        Shape, scale and shape parameters (all positive).

    Returns
    -------
    numpy.ndarray
        ``log g(y | a, b, q)`` broadcast over all inputs.
    """
    y, a, b, q = _bcast(y, a, b, q)
    log_t = _sm_log_t(y, a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        logy = np.log(np.where(y > 0, y, 1.0))
        out = (
            np.log(a)
            + np.log(q)
            + (a - 1.0) * logy
            - a * np.log(b)
            - (q + 1.0) * _sm_log1p_t(log_t)
        )
    return np.where(y > 0, out, -np.inf)


def sm_pdf(y: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Density of the Singh-Maddala distribution.

    See Also
    --------
    sm_logpdf
    """
    return np.exp(sm_logpdf(y, a, b, q))


def sm_logsf(y: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Log survival function ``log(1 - G(y))`` of the Singh-Maddala distribution.

    Parameters
    ----------
    y : array_like
        Evaluation points.
    a, b, q : array_like
        Shape, scale and shape parameters.

    Returns
    -------
    numpy.ndarray
        ``-q log(1 + (y/b)^a)``; equal to ``0`` for ``y <= 0``.
    """
    y, a, b, q = _bcast(y, a, b, q)
    return -q * _sm_log1p_t(_sm_log_t(y, a, b))


def sm_sf(y: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Survival function ``1 - G(y)`` of the Singh-Maddala distribution."""
    return np.exp(sm_logsf(y, a, b, q))


def sm_logcdf(y: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Log distribution function of the Singh-Maddala distribution.

    Computed as ``log(-expm1(log S(y)))`` to stay accurate in both tails.

    Parameters
    ----------
    y : array_like
        Evaluation points.
    a, b, q : array_like
        Shape, scale and shape parameters.

    Returns
    -------
    numpy.ndarray
        ``log G(y | a, b, q)``; ``-inf`` for ``y <= 0``.
    """
    logsf = sm_logsf(y, a, b, q)
    with np.errstate(divide="ignore"):
        return np.log(-np.expm1(logsf))


def sm_cdf(y: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Distribution function ``G(y) = 1 - (1 + (y/b)^a)^(-q)``."""
    return -np.expm1(sm_logsf(y, a, b, q))


def sm_ppf(p: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Quantile function of the Singh-Maddala distribution.

    Parameters
    ----------
    p : array_like
        Probabilities in ``[0, 1]``.
    a, b, q : array_like
        Shape, scale and shape parameters.

    Returns
    -------
    numpy.ndarray
        ``b ((1 - p)^(-1/q) - 1)^(1/a)``; ``NaN`` for ``p`` outside ``[0, 1]``.
    """
    p, a, b, q = _bcast(p, a, b, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = np.expm1(-np.log1p(-p) / q)
        out = b * inner ** (1.0 / a)
    return np.where((p >= 0) & (p <= 1), out, np.nan)


def sm_rvs(
    a: ArrayLike,
    b: ArrayLike,
    q: ArrayLike,
    size: int | tuple[int, ...] | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw Singh-Maddala random variates by inversion.

    Parameters
    ----------
    a, b, q : array_like
        Shape, scale and shape parameters.
    size : int or tuple of int, optional
        Output shape. Defaults to the broadcast shape of the parameters.
    rng : numpy.random.Generator
        Random number generator. Required: the package never uses the global
        random state.

    Returns
    -------
    numpy.ndarray
        Random draws.
    """
    if rng is None:
        raise ValueError("an explicit numpy.random.Generator `rng` is required")
    if size is None:
        size = np.broadcast_shapes(np.shape(a), np.shape(b), np.shape(q))
    u = rng.random(size)
    return sm_ppf(u, a, b, q)


def _sm_endpoint_terms(y: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Return ``(u, 1 - u)`` with ``u = t / (1 + t)``, ``t = (y/b)^a``."""
    log_t = _sm_log_t(np.maximum(y, 0.0), a, b)
    return special.expit(log_t), special.expit(-log_t)


def _sm_mass_and_first_moment(lo, hi, a, b, q):
    """Return ``P(lo < Y < hi)`` and ``E[Y 1{lo < Y < hi}]`` (closed form).

    Under ``U = t/(1+t)`` with ``t = (Y/b)^a`` we have ``U ~ Beta(1, q)`` and
    ``Y = b (U/(1-U))^(1/a)``. Hence::

        E[Y 1{u1 < U < u2}] = b q B(1 + 1/a, q - 1/a)
                              * [I_{u2}(1 + 1/a, q - 1/a) - I_{u1}(...)]

    which requires ``q > 1/a``. To avoid cancellation when both endpoints are
    in the upper tail, differences are evaluated with the complementary
    regularized incomplete beta function in terms of ``1 - u``.
    """
    lo, hi, a, b, q = _bcast(lo, hi, a, b, q)
    u_lo, v_lo = _sm_endpoint_terms(lo, a, b)
    u_hi, v_hi = _sm_endpoint_terms(hi, a, b)
    upper_tail = u_lo > 0.5

    # Mass: G(hi) - G(lo) = (1 - u_lo)^q - (1 - u_hi)^q.
    with np.errstate(divide="ignore"):
        log_s_lo = q * np.log(v_lo)
        log_s_hi = q * np.log(v_hi)
    mass_lower = np.expm1(log_s_lo) - np.expm1(log_s_hi)
    mass_upper = np.exp(log_s_lo) - np.exp(log_s_hi)
    mass = np.where(upper_tail, mass_upper, mass_lower)

    p1 = 1.0 + 1.0 / a
    p2 = q - 1.0 / a
    valid = p2 > 0
    p2s = np.where(valid, p2, 1.0)
    with np.errstate(invalid="ignore", over="ignore"):
        scale = b * q * np.exp(special.betaln(p1, p2s))
        inc_lower = special.betainc(p1, p2s, u_hi) - special.betainc(p1, p2s, u_lo)
        inc_upper = special.betainc(p2s, p1, v_lo) - special.betainc(p2s, p1, v_hi)
    inc = np.where(upper_tail, inc_upper, inc_lower)
    moment = np.where(valid, scale * inc, np.nan)
    return mass, moment, valid


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(200)


def _gauss_legendre(func, lo, hi):
    """Vectorized fixed-order Gauss-Legendre integral of ``func`` on ``[lo, hi]``."""
    lo = lo[..., None]
    hi = hi[..., None]
    half = 0.5 * (hi - lo)
    x = 0.5 * (hi + lo) + half * _GL_NODES
    return np.sum(_GL_WEIGHTS * func(x) * half, axis=-1)


def sm_mass_between(
    lo: ArrayLike, hi: ArrayLike, a: ArrayLike, b: ArrayLike, q: ArrayLike
) -> np.ndarray:
    """Probability mass ``G(hi) - G(lo)`` of the Singh-Maddala distribution.

    Uses the survival-function difference in the upper tail for accuracy.
    Returns ``0`` when ``hi <= lo``.
    """
    lo, hi, a, b, q = _bcast(lo, hi, a, b, q)
    mass, _, _ = _sm_mass_and_first_moment(lo, hi, a, b, q)
    return np.where(hi > lo, np.maximum(mass, 0.0), 0.0)


def sm_mean_between(
    a: ArrayLike, b: ArrayLike, q: ArrayLike, lo: ArrayLike, hi: ArrayLike
) -> np.ndarray:
    """Conditional mean of a Singh-Maddala variable on ``[lo, hi]``.

    Computes ``E[Y | lo <= Y <= hi]`` with a closed form based on the
    regularized incomplete beta function (see Notes). Fully vectorized over
    broadcastable parameter arrays, e.g. ``(n_draws, n_groups)``.

    Parameters
    ----------
    a, b, q : array_like
        Shape, scale and shape parameters.
    lo, hi : array_like
        Interval endpoints. ``lo < 0`` is clipped to the support boundary 0;
        ``hi`` may be ``numpy.inf``.

    Returns
    -------
    numpy.ndarray
        Conditional mean. ``NaN`` when the interval has zero probability mass
        (including ``hi <= lo``), or when ``hi`` is infinite and the mean does
        not exist (``a q <= 1``).

    Notes
    -----
    With ``U = t/(1+t)``, ``t = (Y/b)^a``, ``U ~ Beta(1, q)`` and::

        E[Y 1{lo<Y<hi}] = b q B(1+1/a, q-1/a) [I_{u(hi)} - I_{u(lo)}](1+1/a, q-1/a)

    The closed form needs ``q > 1/a``. Otherwise, for a finite interval, the
    first moment is computed with a 200-point Gauss-Legendre rule.
    """
    a, b, q, lo, hi = _bcast(a, b, q, lo, hi)
    lo = np.maximum(lo, 0.0)
    mass, moment, valid = _sm_mass_and_first_moment(lo, hi, a, b, q)

    need_quad = ~valid & np.isfinite(hi) & (hi > lo)
    if np.any(need_quad):
        m = need_quad
        aa, bb, qq = a[m][:, None], b[m][:, None], q[m][:, None]
        moment = np.array(moment, copy=True)
        moment[m] = _gauss_legendre(lambda x: x * sm_pdf(x, aa, bb, qq), lo[m], hi[m])

    ok = (hi > lo) & (mass > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = moment / mass
    return np.where(ok, out, np.nan)


# ---------------------------------------------------------------------------
# Skew-normal
# ---------------------------------------------------------------------------


def skewnorm_cdf(
    y: ArrayLike, beta: ArrayLike, omega: ArrayLike, delta: ArrayLike
) -> np.ndarray:
    """Distribution function of the skew-normal distribution.

    Parameters
    ----------
    y : array_like
        Evaluation points.
    beta, omega, delta : array_like
        Location, scale (positive) and skewness.

    Returns
    -------
    numpy.ndarray
        ``F(y | beta, omega, delta)``.
    """
    return stats.skewnorm.cdf(y, delta, loc=beta, scale=omega)


def skewnorm_mass_between(
    lo: ArrayLike,
    hi: ArrayLike,
    beta: ArrayLike,
    omega: ArrayLike,
    delta: ArrayLike,
) -> np.ndarray:
    """Probability mass ``F(hi) - F(lo)`` of the skew-normal distribution.

    In the upper tail the survival-function difference is used, via the
    reflection ``P(Z > z | delta) = F(-z | -delta)`` for the standardized
    variable. Returns ``0`` when ``hi <= lo``.
    """
    lo, hi, beta, omega, delta = _bcast(lo, hi, beta, omega, delta)
    z_lo = (lo - beta) / omega
    z_hi = (hi - beta) / omega
    # Standardized cdf F(z | delta) = Phi(z) - 2 T(z, delta) and survival
    # 1 - F(z | delta) = Phi(-z) + 2 T(z, delta) via Owen's T function; this is
    # exact and far faster than scipy.stats.skewnorm.cdf, which falls back to
    # numerical integration for parts of the parameter space.
    t_lo = special.owens_t(z_lo, delta)
    t_hi = special.owens_t(z_hi, delta)
    lower = (special.ndtr(z_hi) - 2.0 * t_hi) - (special.ndtr(z_lo) - 2.0 * t_lo)
    upper = (special.ndtr(-z_lo) + 2.0 * t_lo) - (special.ndtr(-z_hi) + 2.0 * t_hi)
    # The mode of the standardized skew-normal is near 0; use the reflected form
    # once the whole interval lies above the location.
    mass = np.where(z_lo > 0, upper, lower)
    return np.where(hi > lo, np.maximum(mass, 0.0), 0.0)


def skewnorm_mean_between(
    beta: ArrayLike,
    omega: ArrayLike,
    delta: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
) -> np.ndarray:
    """Conditional mean of a skew-normal variable on ``[lo, hi]``.

    Parameters
    ----------
    beta, omega, delta : array_like
        Location, scale (positive) and skewness.
    lo, hi : array_like
        Interval endpoints (may be infinite).

    Returns
    -------
    numpy.ndarray
        ``E[Y | lo <= Y <= hi]``; ``NaN`` when the interval has zero mass.

    Notes
    -----
    With ``z = (y - beta)/omega`` and ``s = sqrt(1 + delta^2)``, using
    ``d/dz[-2 phi(z) Phi(delta z)] = 2 z phi(z) Phi(delta z)
    - 2 delta phi(z) phi(delta z)`` gives the closed form::

        int_{z1}^{z2} 2 z phi(z) Phi(delta z) dz
            = -2 [phi(z) Phi(delta z)]_{z1}^{z2}
              + 2 delta / sqrt(2 pi) / s * [Phi(s z)]_{z1}^{z2}

    so that ``E[Y 1{lo<Y<hi}] = beta * mass + omega * (above)``.
    """
    beta, omega, delta, lo, hi = _bcast(beta, omega, delta, lo, hi)
    z_lo = (lo - beta) / omega
    z_hi = (hi - beta) / omega
    s = np.sqrt(1.0 + delta**2)

    def boundary(z):
        with np.errstate(invalid="ignore"):
            val = stats.norm.pdf(z) * stats.norm.cdf(delta * z)
        return np.where(np.isfinite(z), val, 0.0)

    phi_diff_lower = stats.norm.cdf(s * z_hi) - stats.norm.cdf(s * z_lo)
    phi_diff_upper = stats.norm.sf(s * z_lo) - stats.norm.sf(s * z_hi)
    phi_diff = np.where(z_lo > 0, phi_diff_upper, phi_diff_lower)
    first_std = (
        -2.0 * (boundary(z_hi) - boundary(z_lo))
        + (2.0 * delta / (np.sqrt(2.0 * np.pi) * s)) * phi_diff
    )

    mass = skewnorm_mass_between(lo, hi, beta, omega, delta)
    ok = (hi > lo) & (mass > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = beta + omega * first_std / mass
    return np.where(ok, out, np.nan)


def skewnorm_mean(beta: ArrayLike, omega: ArrayLike, delta: ArrayLike) -> np.ndarray:
    """Untruncated mean of the skew-normal distribution.

    Returns
    -------
    numpy.ndarray
        ``beta + omega * delta / sqrt(1 + delta^2) * sqrt(2 / pi)``.
    """
    beta, omega, delta = (np.asarray(v, dtype=float) for v in (beta, omega, delta))
    return beta + omega * delta / np.sqrt(1.0 + delta**2) * np.sqrt(2.0 / np.pi)
