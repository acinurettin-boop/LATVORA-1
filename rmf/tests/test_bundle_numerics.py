"""Bundle distance contracts: finite extreme laws and exact ordinary-path parity."""
import math

import numpy as np
import pytest
from scipy.special import erf

from rmf import bundle as B
from rmf import dist as D


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_centered_gaussian_distance_has_the_closed_form_at_extreme_widths(scale):
    a, b = ([1.], [0.], [scale]), ([1.], [0.], [2. * scale])
    expected = scale * (math.sqrt(10.) - 3.) / math.sqrt(math.pi)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = B.disagreement([a, b])
    assert result["mean"] == pytest.approx(expected, rel=2e-14, abs=0.)
    assert result["pool_gain_crps"] == pytest.approx(expected / 4., rel=2e-14, abs=0.)
    assert B.cramer_distance(a, a) == 0.


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_noncentral_multicomponent_distance_scales_with_the_units(factor):
    a = (np.array([.25, .75]), np.array([-.5, .25]), np.array([.25, 1.25]))
    b = (np.array([.3, .2, .5]), np.array([1., -.5, .125]), np.array([.5, 1., 2.]))
    expected = B.cramer_distance(a, b)
    scaled = [(w, m * factor, s * factor) for w, m, s in (a, b)]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        actual = B.cramer_distance(*scaled)
    assert actual / factor == pytest.approx(expected, rel=5e-14, abs=0.)


def test_structural_zero_components_cannot_change_the_distribution():
    a, b = ([1.], [0.], [1.]), ([1.], [1.], [1.])
    padded = ([0., 1., 0.], [-1e308, 0., 1e308], [1e-200, 1., 1e200])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert B.disagreement([padded, b]) == B.disagreement([a, b])
        assert B.pooled_pit(padded, .25) == B.pooled_pit(a, .25)


@pytest.mark.parametrize("weights", [[1e-300, 1e300], [1e308, 1e308, 1e-300]])
def test_unrepresentable_positive_mass_is_rejected_instead_of_becoming_zero(weights):
    with pytest.raises(B.BundleError, match="representable"):
        B._mix((weights, np.zeros(len(weights)), np.ones(len(weights))))


def _legacy_distance(a, b):
    def mean_abs(left, right):
        wa, la, sa = left
        wb, lb, sb = right
        dm = la[:, None] - lb[None, :]
        s = np.sqrt(sa[:, None] ** 2 + sb[None, :] ** 2)
        kernel = dm * erf(dm / (s * np.sqrt(2.))) + s * np.sqrt(2. / np.pi) * np.exp(-.5 * (dm / s) ** 2)
        return float((wa[:, None] * wb[None, :] * kernel).sum())

    a, b = [(w / w.sum(), m, s) for w, m, s in (a, b)]
    return max(mean_abs(a, b) - .5 * mean_abs(a, a) - .5 * mean_abs(b, b), 0.)


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_ordinary_distance_keeps_legacy_bits(seed):
    rng = np.random.default_rng(seed)
    for _ in range(32):
        a, b = [(rng.uniform(.1, 1., k), rng.normal(0., .1, k), rng.uniform(.01, 2., k)) for k in (4, 8)]
        assert np.float64(B.cramer_distance(a, b)).tobytes() == np.float64(_legacy_distance(a, b)).tobytes()


def test_rectangular_pair_widths_preserve_ordinary_bits_and_repair_extremes():
    a = np.array([[.25, .5], [1e-200, 2e-200], [1e200, 2e200]])
    b = np.array([[.75, 1., 1.25], [3e-200, 4e-200, 5e-200], [3e200, 4e200, 5e200]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        got = D._crps_pair_scale_np(a, b)
    assert got.shape == (3, 2, 3)
    ordinary = np.sqrt(a[0, :, None] ** 2 + b[0, None, :] ** 2)
    assert got[0].tobytes() == ordinary.tobytes()
    np.testing.assert_allclose(got[1:], np.hypot(a[1:, :, None], b[1:, None, :]), rtol=0., atol=0.)
