"""Exceptional Gaussian-pair scales in the NumPy CRPS path."""

import math

import numpy as np
import pytest

from rmf import dist
from rmf.calibration import CalibratedMixture
from rmf.forecast_distribution import PITPool


_CENTER_FACTOR = (math.sqrt(2.) - 1.) / math.sqrt(math.pi)
_WEIGHTS = np.array([.25, .75])
_LOC = np.array([-.5, .25])
_WIDTHS = np.array([.25, 1.25])
_Y = .125


def _dimensionless_crps():
    def absolute_normal(mean, scale):
        z = mean / scale
        return mean * math.erf(z / math.sqrt(2.)) + scale * math.sqrt(2. / math.pi) * math.exp(-.5 * z * z)

    first = math.fsum(w * absolute_normal(_Y - m, s) for w, m, s in zip(_WEIGHTS, _LOC, _WIDTHS, strict=True))
    pairs = math.fsum(
        w * v * absolute_normal(m - n, math.hypot(s, t))
        for w, m, s in zip(_WEIGHTS, _LOC, _WIDTHS, strict=True)
        for v, n, t in zip(_WEIGHTS, _LOC, _WIDTHS, strict=True)
    )
    return first - .5 * pairs


def _legacy_ordinary_crps(logits, loc, sigma, y):
    weights = dist._np_softmax(logits)
    term1 = (weights * dist._A_np(y[..., None] - loc, sigma)).sum(-1)
    dm = loc[..., :, None] - loc[..., None, :]
    pair_scale = np.sqrt(sigma[..., :, None] ** 2 + sigma[..., None, :] ** 2)
    pair_weight = weights[..., :, None] * weights[..., None, :]
    return term1 - .5 * (pair_weight * dist._A_np(dm, pair_scale)).sum((-1, -2))


@pytest.mark.parametrize("sigma", [
    3. * 2.**-539,
    2.**-538,
    1e200,
    .9 * math.sqrt(np.finfo(np.float64).max),
], ids=["rounded-square", "zero-square", "square-overflow", "sum-overflow"])
def test_centered_crps_uses_the_representable_gaussian_pair_width(sigma):
    got = dist.gmm_crps_np([0.], [0.], [sigma], 0.)
    assert np.ndim(got) == 0
    assert got == pytest.approx(sigma * _CENTER_FACTOR, rel=2e-12, abs=0.)


@pytest.mark.parametrize("factor", [2.**-537, 2.**660], ids=["subnormal-squares", "overflowing-squares"])
def test_two_component_noncentral_crps_is_positively_homogeneous(factor):
    score = dist.gmm_crps_np(np.log(_WEIGHTS), factor * _LOC, factor * _WIDTHS, factor * _Y)
    assert score / factor == pytest.approx(_dimensionless_crps(), rel=2e-12, abs=0.)


def test_mixed_broadcast_rows_keep_old_ordinary_bits_and_checked_extreme_values():
    factor = np.array([1., 2.**-537, 2.**660])
    logits = np.log(_WEIGHTS)
    loc, scale, y = factor[:, None] * _LOC, factor[:, None] * _WIDTHS, factor * _Y
    score = dist.gmm_crps_np(logits, loc, scale, y)
    assert score.shape == (3,)
    assert score[0].tobytes() == _legacy_ordinary_crps(logits, loc[0], scale[0], y[0]).tobytes()
    np.testing.assert_allclose(score[1:] / factor[1:], _dimensionless_crps(), rtol=2e-12, atol=0.)


def test_ordinary_and_empty_broadcast_results_keep_their_previous_bits():
    loc, scale = np.array([-.25, .125]), np.array([.0625, .5])
    logits = np.array([[.3, -.2], [-.1, .2]])
    y = np.array([0., .1875])
    want = _legacy_ordinary_crps(logits, loc, scale, y)
    actual = dist.gmm_crps_np(logits, loc, scale, y)
    assert actual.shape == want.shape and actual.tobytes() == want.tobytes()
    empty = dist.gmm_crps_np(np.empty((0, 2)), loc, scale, np.empty(0))
    assert empty.shape == (0,) and empty.dtype == np.float64


def test_unmapped_identity_and_identity_pool_crps_use_safe_pair_widths():
    sigma = 3. * 2.**-539
    weights, loc, widths = np.array([[1.]]), np.array([[0.]]), np.array([[sigma]])
    knots = np.array([0., .5, 1.])
    raw = CalibratedMixture(weights, loc, widths)
    identity = CalibratedMixture(weights, loc, widths, knots, knots[None, :])
    assert not identity.active_recal.any()
    pool = PITPool([identity, raw], weights=[.25, .75])
    for law in (raw, identity, pool):
        np.testing.assert_allclose(law.crps(np.array([0.])), sigma * _CENTER_FACTOR, rtol=2e-12, atol=0.)
