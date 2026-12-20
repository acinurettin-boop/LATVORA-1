"""Variance references from two-precision independent Gaussian moment calculations."""

import math

import numpy as np
import pytest

from rmf import dist


_SUBNORMAL_WIDTH = float.fromhex("0x1.8p-538")
_MIN_SUBNORMAL = math.ulp(0.)


# These binary64 constants are the projections of the 50/80-digit analytic
# reference in the subnormal width investigation. Keep the log-variance
# reference even when the ordinary variance cannot be represented.
@pytest.mark.parametrize(
    ("location", "width", "variance", "log_variance"),
    [
        (0., _SUBNORMAL_WIDTH, _MIN_SUBNORMAL, -745.015436066284824168985736458069),
        (0., float.fromhex("0x1.6p-538"), 0., -745.189458820264083701321268261817),
        (350., _SUBNORMAL_WIDTH, float.fromhex("0x1.0a374d9cc0510p-65"), -45.015436066284824168985736458069),
        (-350., _SUBNORMAL_WIDTH, 0., -1445.015436066284824168985736458069),
    ],
)
def test_tiny_gaussian_width_is_preserved_before_variance_projection(location, width, variance, log_variance):
    projected = dist.gmm_arith_var_np([0.], [location], [width])
    unprojected_log = dist._gmm_arith_log_var_np([0.], [location], [width])
    assert np.ndim(projected) == np.ndim(unprojected_log) == 0
    if variance <= _MIN_SUBNORMAL:
        assert float(projected).hex() == variance.hex()
    else:
        assert projected == pytest.approx(variance, rel=2e-12, abs=0.)
    assert unprojected_log == pytest.approx(log_variance, rel=0., abs=2e-12)


def test_tiny_within_and_between_variance_is_combined_before_projection():
    logits = np.log([.25, .75])
    locations = [-_SUBNORMAL_WIDTH, _SUBNORMAL_WIDTH]
    widths = [_SUBNORMAL_WIDTH, _SUBNORMAL_WIDTH]
    assert dist.gmm_arith_var_np(logits, locations, widths) == _MIN_SUBNORMAL
    assert dist._gmm_arith_log_var_np(logits, locations, widths) == pytest.approx(
        -744.455820278349401482714847957542, rel=0., abs=2e-12,
    )


def test_widths_around_the_normal_variance_boundary_follow_the_reference():
    widths = np.array([[float.fromhex(value)] for value in (
        "0x1.fffffffffffffp-512", "0x1p-511", "0x1.0000000000001p-511",
    )])
    expected = [float.fromhex(value) for value in (
        "0x0.fffffffffffffp-1022", "0x1.0000000000000p-1022", "0x1.0000000000002p-1022",
    )]
    np.testing.assert_allclose(dist.gmm_arith_var_np([0.], [0.], widths), expected, rtol=2e-12, atol=0.)
    np.testing.assert_allclose(dist._gmm_arith_log_var_np([0.], [0.], widths), -708.3964185322641, rtol=0., atol=2e-12)


def test_broadcast_mixed_rows_only_check_live_subnormal_widths(monkeypatch):
    # First row has one normal active slot and an absent tiny slot.
    # Second row has a normal final variance, but also a live tiny slot.
    # Third row has only the tiny slot and must retain a subnormal result.
    logits = [[0., -np.inf], [0., 0.], [-np.inf, 0.]]
    locations = [[1. / 32., -.25], [.25, 0.], [0., 0.]]
    widths = [1. / 8., _SUBNORMAL_WIDTH]
    expected_ordinary = float(dist.gmm_arith_var_np([0.], [1. / 32.], [widths[0]]))
    original = dist._arith_log_variance
    checked_locations = []

    def record(log_weights, loc, scale):
        checked_locations.extend(loc.tolist())
        return original(log_weights, loc, scale)

    monkeypatch.setattr(dist, "_arith_log_variance", record)
    got = dist.gmm_arith_var_np(logits, locations, widths)
    assert checked_locations == locations[1:]
    assert float(got[0]).hex() == expected_ordinary.hex()
    assert got[1] == pytest.approx(float.fromhex("0x1.1d28858bd5cd3p-5"), rel=2e-12, abs=0.)
    assert float(got[2]).hex() == _MIN_SUBNORMAL.hex()
