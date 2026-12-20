from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from rmf.calibration import CalibratedMixture, ks_uniform
from rmf.forecast_distribution import PITPool
from rmf.pit_transport import PITTransport, _coefficient, fit_delayed_pit_transport


DAY = 86_400_000_000_000


def _normal_rows(n):
    return CalibratedMixture(np.ones((n, 1)), np.zeros((n, 1)), np.ones((n, 1)))


def test_transport_keeps_sign_tails_and_consistent_inverse_and_density():
    law = PITPool([_normal_rows(2), CalibratedMixture([[1.], [1.]], [[.5], [-.4]], [[.2], [.8]])])
    transported = PITTransport(law, [-.5, .5])
    x = np.broadcast_to(np.array([-10., 0., 10.]), (law.n, 3))
    np.testing.assert_array_equal(transported.cdf(x), law.cdf(x))
    np.testing.assert_array_equal(transported.prob_above(x), law.prob_above(x))
    levels = np.array([.001, .05, .24, .5, .76, .95, .999])
    values = transported.quantile(levels)
    np.testing.assert_allclose(transported.cdf(values), np.broadcast_to(levels, values.shape), atol=2e-14)
    y = np.array([.1, -.19])
    step = 1e-5
    expected = (transported.cdf(y+step) - transported.cdf(y-step)) / (2.*step)
    np.testing.assert_allclose(np.exp(transported.logpdf(y)), expected, atol=2e-9, rtol=0.)
    np.testing.assert_array_equal(transported.take([1]).nll(y[1:]), transported.nll(y)[1:])


def test_transport_quantile_accepts_open_tail_endpoints():
    law = PITPool([CalibratedMixture(np.ones((3, 1)), [[-7.], [0.], [7.]], np.ones((3, 1)))])
    p = np.array([np.nextafter(0., 1.), 1e-300, 1e-14, 1.-1e-14, np.nextafter(1., 0.)])
    actual = PITTransport(law, [-.5, .5, -.5]).quantile(p)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, law.quantiles_rows(np.broadcast_to(p, actual.shape)))


def test_transport_ks_gate_is_invariant_to_duplicating_a_day():
    def result(n):
        pit = np.r_[.5, np.full(n, .32), .68]
        change = np.r_[0., np.full(n, -.04), .04]
        linear = np.full(len(pit), -1.)
        zeros = np.zeros_like(pit)
        w = np.r_[np.full(n, .5 / n), .5]
        assert ks_uniform(pit[1:], weights=w) == pytest.approx(.32)
        return _coefficient((linear, zeros, zeros, pit, change), np.arange(len(pit)) == 0, np.ones(1), w)

    assert result(1) == result(30) == .5


def test_crps_polynomial_matches_independent_quadrature_on_mapped_pool():
    u = np.array([0., .2, .35, .51, .64, .82, 1.])
    g = np.array([[0., .08, .10, .40, .75, .95, 1.]])
    a = CalibratedMixture([[.95, .05]], [[.1, .68]], [[.85, .017]])
    b = CalibratedMixture([[.7, .3]], [[.4, -.12]], [[.7, .28]], u, g)
    law = PITPool([a, b])
    transport = PITTransport(law, -.45)
    y = np.array([.27])

    def integrand(x):
        before = law.cdf(np.array([x]))[0]
        after = transport.cdf(np.array([x]))[0]
        step = float(x >= y[0])
        return (after - step)**2 - (before - step)**2

    expected = quad(integrand, -10., 10., points=[0., y[0]], epsabs=5e-10, limit=150)[0]
    delta = (transport.crps(y) - law.crps(y))[0]
    assert delta == pytest.approx(expected, abs=2e-8)
    np.testing.assert_array_equal(PITTransport(law, 0.).crps(y), law.crps(y))


@pytest.mark.parametrize('seconds', [60, 300, 900, 3600, 86400])
def test_fit_uses_only_earlier_mature_records_and_supports_all_resolutions(seconds):
    draws = PITTransport(_normal_rows(1), .5).quantile((np.arange(96)+.5)/96)[0]
    dates = np.repeat(np.arange(25, dtype=np.int64)*DAY, len(draws))
    y = np.tile(draws, 25)
    maturity = dates + int(seconds*1e9)
    day = 21*DAY
    # Equal to the issue-day cutoff is still unavailable to the coefficient.
    late = dates == 19*DAY
    maturity[late] = day
    law = _normal_rows(len(y))
    kwargs = dict(asof=day, bar_seconds=seconds, delay=0, horizon=1)
    a = fit_delayed_pit_transport(law, y, dates, maturity, **kwargs)
    assert a > .25
    modified = y.copy()
    modified[maturity >= day] = np.nan
    maturity[dates >= day] = np.iinfo(np.int64).min
    assert fit_delayed_pit_transport(law, modified, dates, maturity, **kwargs) == a
    kwargs['asof'] = 7*DAY
    assert fit_delayed_pit_transport(law, y, dates, maturity, **kwargs) == 0.


def test_fit_rejects_a_nonfinite_mature_label():
    law = _normal_rows(1)
    with pytest.raises(ValueError, match='finite outcome'):
        fit_delayed_pit_transport(law, [np.nan], [0], [1], asof=20*DAY,
                                  bar_seconds=300, delay=0, horizon=1)


def test_legacy_guard_refuses_nan_pit():
    from rmf.pit_transport import _coefficient
    stats=(np.full(3,-1.),np.zeros(3),np.zeros(3),np.array([.5,np.nan,.68]),np.array([0.,0.,.04]))
    assert _coefficient(stats,np.array([True,False,False]),np.ones(1),np.full(2,.5))==0.
