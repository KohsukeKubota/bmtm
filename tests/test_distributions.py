import numpy as np
import pytest
from scipy import integrate, stats

from bmtm.distributions import (
    skewnorm_mass_between,
    skewnorm_mean,
    skewnorm_mean_between,
    sm_cdf,
    sm_logcdf,
    sm_logpdf,
    sm_logsf,
    sm_mass_between,
    sm_mean_between,
    sm_pdf,
    sm_ppf,
    sm_rvs,
)

SM_PARAMS = [
    (3.5, 39.0, 1.5),  # simulation-like values
    (1.2, 10.0, 0.6),  # heavy tail, a * q < 1 (no finite mean)
    (0.8, 5.0, 3.0),  # pdf diverges at 0
    (6.0, 100.0, 0.9),
]

SN_PARAMS = [
    (50.0, 3.0, 4.0),
    (50.0, 3.0, -4.0),
    (0.0, 1.0, 0.0),
    (10.0, 0.5, 15.0),
]


@pytest.mark.parametrize("a,b,q", SM_PARAMS)
def test_sm_pdf_integrates_to_one(a, b, q):
    total, _ = integrate.quad(sm_pdf, 0, np.inf, args=(a, b, q), limit=200)
    assert total == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("a,b,q", SM_PARAMS)
def test_sm_cdf_matches_integrated_pdf(a, b, q):
    for y in [0.3 * b, b, 2.5 * b]:
        val, _ = integrate.quad(sm_pdf, 0, y, args=(a, b, q), limit=200)
        assert sm_cdf(y, a, b, q) == pytest.approx(val, rel=1e-8, abs=1e-12)
        assert np.exp(sm_logcdf(y, a, b, q)) == pytest.approx(val, rel=1e-8)
        assert np.exp(sm_logsf(y, a, b, q)) == pytest.approx(1 - val, rel=1e-7)


def test_sm_support_boundary():
    assert sm_pdf(0.0, 3.0, 10.0, 2.0) == 0.0
    assert sm_pdf(-1.0, 3.0, 10.0, 2.0) == 0.0
    assert sm_cdf(-1.0, 3.0, 10.0, 2.0) == 0.0
    assert sm_logcdf(0.0, 3.0, 10.0, 2.0) == -np.inf
    assert sm_cdf(np.inf, 3.0, 10.0, 2.0) == 1.0


def test_sm_logpdf_matches_formula():
    a, b, q, y = 2.0, 3.0, 1.7, 4.2
    expected = a * q * y ** (a - 1) / (b**a * (1 + (y / b) ** a) ** (q + 1))
    assert np.exp(sm_logpdf(y, a, b, q)) == pytest.approx(expected, rel=1e-12)


def test_sm_logpdf_matches_scipy_burr12():
    # Singh-Maddala is Burr XII with c = a, d = q, scale = b.
    y = np.linspace(0.5, 200.0, 50)
    ref = stats.burr12.logpdf(y, 3.5, 1.5, scale=39.0)
    np.testing.assert_allclose(sm_logpdf(y, 3.5, 39.0, 1.5), ref, rtol=1e-10)


@pytest.mark.parametrize("a,b,q", SM_PARAMS)
def test_sm_ppf_inverts_cdf(a, b, q):
    p = np.array([1e-10, 1e-4, 0.1, 0.5, 0.9, 1 - 1e-6])
    np.testing.assert_allclose(sm_cdf(sm_ppf(p, a, b, q), a, b, q), p, rtol=1e-8)
    assert sm_ppf(0.0, a, b, q) == 0.0
    assert sm_ppf(1.0, a, b, q) == np.inf
    assert np.isnan(sm_ppf(1.5, a, b, q))


def test_sm_rvs_ks():
    rng = np.random.default_rng(20260101)
    a, b, q = 3.5, 39.0, 1.5
    x = sm_rvs(a, b, q, size=5000, rng=rng)
    res = stats.kstest(x, lambda v: sm_cdf(v, a, b, q))
    assert res.pvalue > 0.01


def test_sm_rvs_requires_rng():
    with pytest.raises(ValueError):
        sm_rvs(1.0, 1.0, 1.0, size=3)


def _quad_mean(pdf, lo, hi, args):
    mass, _ = integrate.quad(pdf, lo, hi, args=args, epsabs=0, epsrel=1e-12)
    first, _ = integrate.quad(
        lambda y: y * pdf(y, *args), lo, hi, epsabs=0, epsrel=1e-12
    )
    return first / mass


@pytest.mark.parametrize("a,b,q", SM_PARAMS)
@pytest.mark.parametrize(
    "lo,hi", [(40.0, 60.0), (0.0, 5.0), (2.0, 3.0), (150.0, 400.0), (59.9, 60.1)]
)
def test_sm_mean_between_matches_quad(a, b, q, lo, hi):
    ref = _quad_mean(sm_pdf, lo, hi, (a, b, q))
    got = sm_mean_between(a, b, q, lo, hi)
    assert got == pytest.approx(ref, rel=1e-6)
    assert lo <= got <= hi


def test_sm_mean_between_far_upper_tail():
    # Both endpoints deep in the right tail: complementary form avoids cancellation.
    a, b, q, lo, hi = 3.5, 39.0, 1.5, 1000.0, 1100.0
    ref = _quad_mean(sm_pdf, lo, hi, (a, b, q))
    assert sm_mean_between(a, b, q, lo, hi) == pytest.approx(ref, rel=1e-6)


def test_sm_mean_between_full_support_is_mean():
    a, b, q = 3.5, 39.0, 1.5
    ref = stats.burr12.mean(a, q, scale=b)
    assert sm_mean_between(a, b, q, 0.0, np.inf) == pytest.approx(ref, rel=1e-10)
    # No finite mean when a * q <= 1.
    assert np.isnan(sm_mean_between(1.2, 10.0, 0.6, 0.0, np.inf))


def test_sm_mean_between_vectorized():
    rng = np.random.default_rng(1)
    a = rng.uniform(2, 5, size=(7, 3))
    b = rng.uniform(30, 50, size=(7, 3))
    q = rng.uniform(0.8, 2.0, size=(1, 3))
    got = sm_mean_between(a, b, q, 40.0, 60.0)
    assert got.shape == (7, 3)
    for i in range(7):
        for j in range(3):
            ref = _quad_mean(sm_pdf, 40.0, 60.0, (a[i, j], b[i, j], q[0, j]))
            assert got[i, j] == pytest.approx(ref, rel=1e-6)


def test_sm_mean_between_zero_mass_is_nan():
    assert np.isnan(sm_mean_between(3.0, 10.0, 2.0, 5.0, 5.0))
    assert np.isnan(sm_mean_between(3.0, 10.0, 2.0, 6.0, 5.0))
    assert np.isnan(sm_mean_between(3.0, 10.0, 2.0, -5.0, -1.0))
    assert sm_mass_between(-5.0, -1.0, 3.0, 10.0, 2.0) == 0.0


def test_sm_mass_between_matches_quad():
    val, _ = integrate.quad(sm_pdf, 40, 60, args=(3.5, 39.0, 1.5))
    assert sm_mass_between(40, 60, 3.5, 39.0, 1.5) == pytest.approx(val, rel=1e-10)


def _sn_pdf(y, beta, omega, delta):
    return stats.skewnorm.pdf(y, delta, loc=beta, scale=omega)


@pytest.mark.parametrize("beta,omega,delta", SN_PARAMS)
@pytest.mark.parametrize(
    "lo,hi", [(40.0, 60.0), (49.0, 51.0), (-1.0, 2.0), (52.0, 58.0), (9.0, 12.0)]
)
def test_skewnorm_mean_between_matches_quad(beta, omega, delta, lo, hi):
    mass = skewnorm_mass_between(lo, hi, beta, omega, delta)
    if mass < 1e-200:
        assert np.isnan(skewnorm_mean_between(beta, omega, delta, lo, hi))
        return
    ref = _quad_mean(_sn_pdf, lo, hi, (beta, omega, delta))
    got = skewnorm_mean_between(beta, omega, delta, lo, hi)
    assert got == pytest.approx(ref, rel=1e-6)


def test_skewnorm_paper_density_matches_scipy():
    beta, omega, delta = 50.0, 3.0, 4.0
    y = np.linspace(40, 60, 11)
    z = (y - beta) / omega
    paper = 2 / omega * stats.norm.pdf(z) * stats.norm.cdf(delta * z)
    np.testing.assert_allclose(_sn_pdf(y, beta, omega, delta), paper, rtol=1e-12)


@pytest.mark.parametrize("beta,omega,delta", SN_PARAMS)
def test_skewnorm_mean_untruncated(beta, omega, delta):
    ref = stats.skewnorm.mean(delta, loc=beta, scale=omega)
    assert skewnorm_mean(beta, omega, delta) == pytest.approx(ref, rel=1e-12)
    full = skewnorm_mean_between(beta, omega, delta, -np.inf, np.inf)
    assert full == pytest.approx(ref, rel=1e-12)


def test_skewnorm_mean_between_vectorized_and_nan():
    beta = np.full((5, 4), 50.0)
    omega = np.linspace(1, 5, 4)
    delta = np.linspace(-3, 3, 5)[:, None]
    got = skewnorm_mean_between(beta, omega, delta, 40.0, 60.0)
    assert got.shape == (5, 4)
    ref = _quad_mean(_sn_pdf, 40.0, 60.0, (50.0, omega[2], delta[1, 0]))
    assert got[1, 2] == pytest.approx(ref, rel=1e-6)
    assert np.isnan(skewnorm_mean_between(50.0, 1.0, 0.0, 3.0, 3.0))
