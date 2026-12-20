"""A PIT map can make a Gaussian probability representable after calibration."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr, ndtri_exp

from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


def _wire_pool(u, g):
    member = CalibratedMixture([[1.]], [[0.]], [[1.]], u, [g])
    return PITPool.from_dict(PITPool([member]).as_dict())


def test_left_pit_tail_remains_representable_beyond_the_base_bracket():
    pool = _wire_pool([0., 1e-100, .5, 1.], [0., .25, .6, 1.])
    log_slope = np.log(.25) - np.log(1e-100)
    mass = np.exp(log_ndtr(-38.) + log_slope)
    np.testing.assert_allclose(pool.cdf([-38.]), [mass], rtol=1e-13, atol=0.)

    levels = np.array([[1e-305, 1e-200]])
    expected = ndtri_exp(np.log(levels) - log_slope)
    assert expected[0, 0] < -40.
    quantiles = pool.quantiles_rows(levels)
    np.testing.assert_allclose(quantiles, expected, rtol=0., atol=2e-13)
    np.testing.assert_allclose(pool.cdf(quantiles), levels, rtol=2e-12, atol=0.)


def test_survival_resolves_two_interior_knots_whose_complements_round_to_one():
    pool = _wire_pool([0., 1e-100, 1e-40, .5, 1.], [0., .2, .7, .8, 1.])
    x = ndtri_exp(np.array([np.log(5e-41)]))
    np.testing.assert_allclose(pool.cdf(x), [.45], atol=2e-13)
    np.testing.assert_allclose(pool.prob_above(x), [.55], atol=2e-13)


def test_holdout_and_served_nll_use_the_same_resolved_log_slope():
    from rmf.calibration import _holdout_pit_nll

    tiny = np.finfo(np.float64).smallest_subnormal
    knot = np.nextafter(1., 0.)
    u, g = [0., tiny, .5, knot, 1.], [0., .3, .35, .5, 1.]
    # Left slope overflows if projected to a float. Right CDF rounds to the
    # last knot even though the point lies in the interval to its left.
    for x, j in [(ndtri_exp(np.log(tiny) - 1.), 0), (-ndtri_exp(np.log(1.25 * (1. - knot))), 2)]:
        member = _wire_pool(u, g).members[0]
        plain = CalibratedMixture([[1.]], [[0.]], [[1.]])
        y = np.array([x])
        log_slope = np.log(g[j+1] - g[j]) - np.log(u[j+1] - u[j])
        expected = plain.logpdf(y)[0] + log_slope
        np.testing.assert_allclose(member.logpdf(y), [expected], atol=4e-13, rtol=0.)
        before, after, change = _holdout_pit_nll(plain, member, y)
        np.testing.assert_allclose([before, after, change], [plain.nll(y)[0], -expected, -log_slope],
                                   atol=4e-13, rtol=0.)


def test_common_observation_has_one_mapped_density_per_distribution():
    member = CalibratedMixture([[1.], [1.]], [[0.], [2.]], [[1.], [1.]],
                               [0., .4, 1.], [[0., .1, 1.], [0., .9, 1.]])
    expected = member.logpdf([0., 0.])
    assert expected.shape == (2,)
    for y in (0., [0.]):
        np.testing.assert_array_equal(member.logpdf(y), expected)


def test_member_quantiles_keep_a_subnormal_pit_inverse_unrounded():
    u1 = np.finfo(np.float64).smallest_subnormal
    pool = _wire_pool([0., u1, .5, 1.], [0., .25, .6, 1.])
    levels = np.array([[.1, .2]])
    expected = ndtri_exp(np.log(levels) + np.log(u1) - np.log(.25))
    for quantiles in (pool.quantiles_rows(levels), pool.members[0].quantile(levels[0])):
        np.testing.assert_allclose(quantiles, expected, rtol=0., atol=2e-13)
        np.testing.assert_allclose(pool.cdf(quantiles), levels, rtol=2e-12, atol=0.)


def test_survival_inverts_the_same_steep_left_pit_segment_as_cdf():
    u1 = np.finfo(np.float64).smallest_subnormal
    pool = _wire_pool([0., u1, .5, 1.], [0., .5, .7, 1.])
    level = np.array([[.75, .6, .5]])
    x = ndtri_exp(np.log1p(-level) + np.log(u1) - np.log(.5))
    for law in (pool, pool.members[0]):
        np.testing.assert_allclose(law.cdf(x), 1. - level, rtol=2e-12, atol=0.)
        np.testing.assert_allclose(law.prob_above(x), level, rtol=2e-12, atol=0.)
        np.testing.assert_allclose(law.cdf(x) + law.prob_above(x), 1., rtol=0., atol=2e-13)
    np.testing.assert_allclose(pool._quantiles_rows(level, survival=True), x, rtol=0., atol=2e-13)


def test_right_pit_tail_uses_unrounded_survival_at_the_endpoint():
    knot = np.nextafter(1., 0.)
    pool = _wire_pool([0., .5, knot, 1.], [0., .25, .5, 1.])
    log_slope = np.log(.5) - np.log(1. - knot)
    np.testing.assert_allclose(pool.prob_above([38.]), [np.exp(log_ndtr(-38.) + log_slope)],
                               rtol=3e-13, atol=0.)

    levels = np.array([[.6, .9]])
    expected = -ndtri_exp(np.log1p(-levels) - log_slope)
    for quantiles in (pool.quantiles_rows(levels), pool.members[0].quantile(levels[0])):
        np.testing.assert_allclose(quantiles, expected, rtol=0., atol=2e-13)
        np.testing.assert_allclose(pool.cdf(quantiles), levels, rtol=2e-13, atol=0.)
        np.testing.assert_allclose(pool.prob_above(quantiles), 1. - levels, rtol=2e-13, atol=0.)

    survival = np.array([[1e-315]])
    expected = -ndtri_exp(np.log(survival) - log_slope)
    quantile = pool._quantiles_rows(survival, survival=True)
    np.testing.assert_allclose(quantile, expected, rtol=0., atol=2e-13)
    np.testing.assert_array_equal(pool.prob_above(quantile), survival)


def test_weighted_pit_members_project_subnormal_mass_once():
    minimum = np.finfo(np.float64).smallest_subnormal
    x = ndtri_exp(np.log(minimum))
    width = x / ndtri_exp(np.log(minimum) - np.log(.45 / .25))
    plain = CalibratedMixture([[1.]], [[0.]], [[1.]])
    mapped = CalibratedMixture([[1.]], [[0.]], [[width]], [0., .25, .75, 1.], [[0., .45, .55, 1.]])
    pool = PITPool([plain, mapped])

    # Both member masses round to the smallest positive float. Multiplying
    # each by one half would round twice and make the pooled mass zero.
    for member in pool.members:
        np.testing.assert_array_equal(member.cdf([x]), [minimum])
        np.testing.assert_array_equal(member.prob_above([-x]), [minimum])
    np.testing.assert_array_equal(pool.cdf([x]), [minimum])
    np.testing.assert_array_equal(pool.prob_above([-x]), [minimum])


def test_ordinary_pit_ensemble_agrees_with_an_independent_interpolation():
    u = np.linspace(0., 1., 41)
    g1, g2 = u + .12 * u * (1. - u), u - .08 * u * (1. - u)
    m1 = CalibratedMixture([[.8, .2]], [[-.003, .004]], [[.006, .017]], u, [g1])
    m2 = CalibratedMixture([[1.]], [[.002]], [[.01]], u, [g2])
    pool = PITPool([m1, m2], [.25, .75])

    def reference(x):
        base1 = .8 * ndtr((x + .003) / .006) + .2 * ndtr((x - .004) / .017)
        base2 = ndtr((x - .002) / .01)
        return .25 * np.interp(base1, u, g1) + .75 * np.interp(base2, u, g2)

    x = np.linspace(-.02, .02, 7)[None, :]
    np.testing.assert_allclose(pool.cdf(x), reference(x), rtol=0., atol=2e-16)
    np.testing.assert_allclose(pool.prob_above(x), 1. - reference(x), rtol=0., atol=2e-16)
    levels = np.array([[.05, .25, .5, .75, .95]])
    expected = [[brentq(lambda x: reference(x) - p, -.3, .3, xtol=1e-16) for p in levels[0]]]
    np.testing.assert_allclose(pool.quantiles_rows(levels), expected, rtol=0., atol=2e-16)
