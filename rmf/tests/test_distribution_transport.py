from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from rmf.calibration import CalibratedMixture
from rmf.distribution_transport import CentralTransport


def test_central_transport_is_odd_invertible_and_keeps_both_tails():
    t = CentralTransport(np.array([.5, 1., 1.5]))
    x = np.broadcast_to(np.linspace(-3., 3., 1001), (3, 1001))
    warped = t.forward(x)
    restored, log_j = t.inverse(warped)
    assert (np.diff(warped, axis=1) > 0).all()
    np.testing.assert_array_equal(warped, -t.forward(-x))
    np.testing.assert_allclose(restored, x, rtol=0., atol=2e-15)
    np.testing.assert_array_equal(warped[np.abs(x) >= 2.], x[np.abs(x) >= 2.])
    np.testing.assert_array_equal(log_j[np.abs(x) >= 2.], 0.)
    zero, j0 = t.inverse(np.zeros(3))
    np.testing.assert_array_equal(zero, 0.)
    np.testing.assert_allclose(j0, np.log(t.slope), atol=1e-15, rtol=0.)


def test_transport_crps_delta_matches_adaptive_integration():
    t = CentralTransport(np.array([.58, 1.32, .75, 1.]))
    y = np.array([-.2, .9, 3., -1.])
    law = CalibratedMixture(np.ones((4, 1)), np.zeros((4, 1)), np.ones((4, 1)))
    got = t.crps_delta(law, y)
    expected = []
    for i, v in enumerate(y):
        t1 = t.take(np.array([i]))

        def difference(x):
            orig = ndtr(x)
            new = ndtr(t1.inverse(np.array([x]))[0])[0]
            return (new - orig) * (new + orig - 2. * (v <= x))

        stops = sorted({-2., 0., 2., float(np.clip(v, -2., 2.))})
        expected.append(sum(quad(difference,a,b,epsabs=1e-12)[0] for a,b in zip(stops[:-1],stops[1:],strict=True)))
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0.)


def test_transport_normal_density_and_signed_probability():
    t = CentralTransport(np.array([.63]))
    def pdf(x):
        z,j = t.inverse(np.array([x]))
        return np.exp(-z[0]**2/2. - j[0]) / np.sqrt(2.*np.pi)

    np.testing.assert_allclose(quad(pdf,-2.,2.,epsabs=1e-11)[0], ndtr(2.)-ndtr(-2.),rtol=0.,atol=1e-11)
    law = CalibratedMixture([[1.]], [[.7]], [[1.]])
    assert law.cdf(t.inverse([0.])[0]).item() == law.cdf(np.array([0.])).item()


def test_transported_pool_keeps_direction_and_connects_density_and_quantile():
    from scipy.special import logsumexp
    from rmf.forecast_distribution import PITPool

    a = CalibratedMixture([[1.]], [[-.15]], [[.8]])
    b = CalibratedMixture([[1.]], [[.45]], [[1.2]])
    pool = PITPool([a, b], [.2, .8])
    y = np.array([.3])
    np.testing.assert_allclose(pool.logpdf(y), logsumexp([np.log(.2) + a.logpdf(y), np.log(.8) + b.logpdf(y)], axis=0))
    t = CentralTransport(np.array([.64])).apply(pool)
    np.testing.assert_array_equal(t.prob_above(np.zeros(1)), pool.prob_above(np.zeros(1)))
    q = np.array([.01, .1, .25, .5, .75, .9, .99])
    np.testing.assert_allclose(t.cdf(t.quantile(q)), q[None, :], atol=2e-12)
    np.testing.assert_allclose(t.take([0]).logpdf(y), t.logpdf(y))


def test_native_slope_fit_is_causal_and_corrects_synthetic_overdispersion():
    from scipy.special import ndtri
    from rmf.distribution_transport import fit_central_slope

    day = 86_400_000_000_000
    n_days, per_day = 12, 48
    ts = np.repeat(np.arange(n_days, dtype=np.int64) * day, per_day)
    avail = ts + 1
    y = np.tile(ndtri((np.arange(per_day) + .5) / per_day), n_days)
    y = CentralTransport(np.full(len(y), .7)).forward(y)
    law = CalibratedMixture(np.ones((len(y), 1)), np.zeros((len(y), 1)), np.ones((len(y), 1)))
    kw = dict(check_start=8 * day, fit_end=11 * day)
    got = fit_central_slope(law, y, ts, avail, **kw)
    assert got["slope"] == .7 and got["guard_sCRPS_delta"] < 0. and got["guard_NLL_delta"] < 0.
    unrelated = y.copy()
    unrelated[ts >= 11 * day] = 1e5
    assert fit_central_slope(law, unrelated, ts, avail, **kw) == got
    # Both the live archive and an archived cutoff can include forecasts whose
    # outcomes have not arrived. The known prefix selects the same slope.
    pending = ts >= 11 * day
    unrelated[pending] = np.nan
    assert fit_central_slope(law, unrelated, ts, avail, **kw) == got
    unknown = avail.copy()
    unknown[pending] = np.iinfo(np.int64).min
    assert fit_central_slope(law, unrelated, ts, unknown, **kw) == got


def test_slope_fit_checks_only_mature_labels_at_each_boundary():
    from rmf.distribution_transport import fit_central_slope

    day = 86_400_000_000_000
    asof = np.array([day, 2 * day, 10 * day, 10 * day, 11 * day])
    avail = np.array([8 * day, np.iinfo(np.int64).min, 11 * day, 10 * day + 1, 11 * day])
    y = np.array([np.nan, np.nan, np.nan, .3, np.nan])
    law = CalibratedMixture(np.ones((len(y), 1)), np.zeros((len(y), 1)), np.ones((len(y), 1)))
    bounds = dict(check_start=8 * day, fit_end=11 * day)
    assert fit_central_slope(law, y, asof, avail, **bounds) == dict(slope=1., fit_days=0, guard_rows=1)
    avail[0] = 2 * day
    with pytest.raises(ValueError, match="invalid mature calibration label"):
        fit_central_slope(law, y, asof, avail, **bounds)
    avail[0] = asof[0]
    with pytest.raises(ValueError, match="noncausal calibration label"):
        fit_central_slope(law, y, asof, avail, **bounds)


def test_transport_integrates_across_sharp_pit_knots():
    u = np.array([0., .2, .35, .51, .64, .82, 1.])
    g = np.array([[0., .08, .10, .40, .75, .95, 1.]])
    law = CalibratedMixture([[.95, .05]], [[.1, .38]], [[.85, .017]], u, g)
    y = np.array([.27])
    t = CentralTransport(np.array([.54]))
    # A high-order knot-split calculation provides a separate reference for
    # the compact production quadrature, including the narrow component.
    exact = t.crps_delta(law, y, order=384)
    np.testing.assert_allclose(t.crps_delta(law, y, order=48), exact, atol=2e-8, rtol=0.)
