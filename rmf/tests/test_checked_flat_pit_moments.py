"""Internal flat PIT maps keep moments; the forecast wire still requires strict maps."""

import math
from statistics import NormalDist

import numpy as np
import pytest

from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


_KNOTS = [0., .25, .5, .75, 1.]
_HALVES = {-1: [0., .5, 1., 1., 1.], 1: [0., 0., 0., .5, 1.]}
_MU = .125
_WIDTH = .5


def _half_law(sign, weights=(1.,), widths=(_WIDTH,)):
    return CalibratedMixture([weights], [[_MU] * len(weights)], [widths], _KNOTS, [_HALVES[sign]])


def _half_reference(sign, weights, widths):
    normal = NormalDist()
    first_abs = math.sqrt(2. / math.pi) * math.fsum(w * width for w, width in zip(weights, widths, strict=True))
    second = math.fsum(w * width**2 for w, width in zip(weights, widths, strict=True))

    def tilted(order):
        return math.fsum(w * 2. * math.exp(order*_MU + .5*(order*width)**2) * normal.cdf(sign*order*width)
                         for w, width in zip(weights, widths, strict=True))

    exponential_mean = tilted(1)
    return _MU + sign*first_abs, second-first_abs**2, exponential_mean-1., tilted(2)-exponential_mean**2


def _check_half_moments(law, expected):
    log_mean, log_variance = law.log_moments()
    arith_mean, arith_variance = law.arithmetic_moments()
    np.testing.assert_allclose([log_mean[0], log_variance[0], arith_mean[0], arith_variance[0]],
                               expected, rtol=2e-12, atol=0.)
    np.testing.assert_array_equal(law.mean(), log_mean)
    np.testing.assert_array_equal(law.arith_mean(), arith_mean)


@pytest.mark.parametrize("sign", [-1, 1])
def test_internal_flat_map_moments_match_half_normal(sign):
    _check_half_moments(_half_law(sign), _half_reference(sign, (1.,), (_WIDTH,)))


def test_multicomponent_flat_map_with_adjacent_plateaus_has_checked_moments():
    weights = (.25, .75)
    widths = (.25, .625)
    _check_half_moments(_half_law(1, weights, widths), _half_reference(1, weights, widths))


def _mixed_identity_and_halves():
    return CalibratedMixture([[1.]] * 3, [[_MU]] * 3, [[_WIDTH]] * 3, _KNOTS,
                             [_KNOTS, _HALVES[-1], _HALVES[1]])


def test_mixed_identity_and_flat_member_crps_and_mean():
    law = _mixed_identity_and_halves()
    y = np.array([0., -.25, .5])
    expected = [_MU, *(_half_reference(sign, (1.,), (_WIDTH,))[0] for sign in (-1, 1))]
    score = law.crps(y)
    actual, mean = law.crps_and_mean(y)
    np.testing.assert_array_equal(actual, score)
    np.testing.assert_allclose(mean, expected, rtol=2e-12, atol=0.)


def test_mixed_identity_and_flat_pool_metrics():
    law = _mixed_identity_and_halves()
    pool = PITPool([law])
    y = np.array([0., -.25, .5])
    order = [2, 0, 1]
    score = pool.crps(y)
    metrics = pool.take(order).metrics(y[order])
    reference = [_half_reference(sign, (1.,), (_WIDTH,)) for sign in (-1, 1)]
    means = np.array([_MU, *(m[0] for m in reference)])
    variances = np.array([_WIDTH**2, *(m[1] for m in reference)])
    np.testing.assert_array_equal(metrics["crps"], score[order])
    np.testing.assert_allclose(metrics["mean"], means[order], rtol=2e-12, atol=0.)
    np.testing.assert_allclose(metrics["std"], np.sqrt(variances[order]), rtol=2e-12, atol=0.)


def test_decreasing_active_map_is_refused_for_moments():
    law = CalibratedMixture([[1.]], [[_MU]], [[_WIDTH]], _KNOTS, [[0., .5, .25, .75, 1.]])
    assert law.active_recal.tolist() == [True]
    with pytest.raises(ValueError):
        law.log_moments()


def test_near_identity_inactive_map_moments_use_plain_dispatch():
    knots = [0., .5, .5 + 2.**-43, 1.]
    inactive = [[0., .5, .5 - 2.**-44, 1.]]
    law = CalibratedMixture([[1.]], [[_MU]], [[_WIDTH]], knots, inactive)
    plain = CalibratedMixture([[1.]], [[_MU]], [[_WIDTH]])
    assert law.active_recal.tolist() == [False]
    for name in ("mean", "arith_mean", "log_moments", "arithmetic_moments"):
        np.testing.assert_array_equal(getattr(law, name)(), getattr(plain, name)())
    np.testing.assert_array_equal(law.crps_and_mean([.25]), plain.crps_and_mean([.25]))


def test_flat_maps_remain_invalid_on_wire():
    for sign in (-1, 1):
        with pytest.raises(ValueError, match="PIT knots must increase strictly"):
            PITPool.from_dict(PITPool([_half_law(sign)]).as_dict())


def test_flat_map_log_density_matches_its_support():
    neg, pos = _half_law(-1), _half_law(1)
    y_left, y_right = np.array([_MU - .25]), np.array([_MU + .25])
    base = CalibratedMixture([[1.]], [[_MU]], [[_WIDTH]])
    np.testing.assert_allclose(neg.logpdf(y_left), base.logpdf(y_left) + math.log(2.))
    np.testing.assert_allclose(pos.logpdf(y_right), base.logpdf(y_right) + math.log(2.))
    assert np.isposinf(neg.nll(y_right)).all()
    assert np.isposinf(pos.nll(y_left)).all()


def test_quantile_at_flat_map_plateau_is_its_left_edge():
    mix = CalibratedMixture([[1.]], [[0.]], [[1.]], _KNOTS, [[0., .6, .6, .9, 1.]])
    got = mix.quantile([.6])[0, 0]
    assert got == pytest.approx(NormalDist().inv_cdf(.25), rel=1e-14)
    np.testing.assert_allclose(mix.cdf(np.array([got])), [.6], rtol=0., atol=1e-15)


def test_calibrated_brier_retains_both_rare_error_tails():
    mix = CalibratedMixture([[1.], [1.]], [[10.], [-10.]], [[1.], [1.]],
                            [0., .5, 1.], [[0., .25, 1.]] * 2)
    wrong = .5 * math.erfc(10. / math.sqrt(2.))
    reference = np.array([.5 * wrong, 1.5 * wrong]) ** 2
    np.testing.assert_allclose(mix.brier_up(np.array([1., 0.])), reference, rtol=1e-13, atol=0.)
