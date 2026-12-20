"""Closed-form variance regressions independent of PIT and serving code."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import logsumexp

from rmf import dist


def test_log_variance_keeps_sub_ulp_width_and_centered_components():
    pure = dist.gmm_var_np([0.], [1.], [1e-20])
    assert pure == pytest.approx(1e-40, rel=2e-12, abs=0.)
    a, b = 1., math.nextafter(1., 2.)
    sigma = 1e-20
    value = dist.gmm_var_np([0., 0.], [a, b], [sigma, sigma])
    expected = sigma ** 2 + .25 * (b - a) ** 2
    assert value == pytest.approx(expected, rel=2e-12, abs=0.)
    zero = dist.gmm_var_np([0., -np.inf], [a, 1e250], [sigma, 1e250])
    assert zero == pure


def test_log_variance_retains_positive_subnormal_remote_weight_before_squaring():
    tiny = math.ulp(0.)
    expected = math.exp(math.log(tiny) + 2. * math.log(1e200))
    variance = dist.gmm_var_np([0., math.log(tiny)], [0., 1e200], [1., 1.])
    assert variance == pytest.approx(expected, rel=3e-12, abs=0.)
    assert math.isinf(dist.gmm_var_np([0.], [0.], [1e200]))


@pytest.mark.parametrize("rare_logit", [-745., -750.])
@pytest.mark.parametrize(
    ("loc", "sigma"),
    [([0., 1e150], [1e-20, 1e-20]), ([0., 0.], [1e-20, 1e150])],
)
def test_log_variance_keeps_rare_contribution_with_finite_raw_moments(rare_logit, loc, sigma):
    expected = math.exp(rare_logit + 2. * math.log(1e150))
    assert dist.gmm_var_np([0., rare_logit], loc, sigma) == pytest.approx(expected, rel=3e-12, abs=0.)


@pytest.mark.parametrize("variance", [dist.gmm_var_np, dist.gmm_arith_var_np])
def test_equal_weight_subnormal_variance_rounds_after_accumulation(variance):
    tiny_step = math.ulp(0.)
    widths = [math.sqrt(6. * tiny_step), math.sqrt(tiny_step), math.sqrt(tiny_step)]
    exact = sum(Fraction.from_float(width) ** 2 for width in widths) / len(widths)
    expected = float(exact)
    # Around zero location, arithmetic-variance corrections are quadratic in
    # the already subnormal squared widths and cannot affect this rounding.
    assert expected == 3. * tiny_step
    assert variance([0.] * len(widths), [0.] * len(widths), widths) == expected


_NORMAL_WIDTH = math.sqrt(np.finfo(np.float64).tiny)
_BELOW_NORMAL_WIDTH = math.nextafter(_NORMAL_WIDTH, 0.)
_ABOVE_NORMAL_WIDTH = math.nextafter(_NORMAL_WIDTH, math.inf)


@pytest.mark.parametrize("variance", [dist.gmm_var_np, dist.gmm_arith_var_np])
@pytest.mark.parametrize(
    "widths",
    [(_BELOW_NORMAL_WIDTH,), (_NORMAL_WIDTH,), (_ABOVE_NORMAL_WIDTH,), (_BELOW_NORMAL_WIDTH, _ABOVE_NORMAL_WIDTH)],
)
def test_variance_is_accurate_across_smallest_normal_boundary(variance, widths):
    exact = sum(Fraction.from_float(width) ** 2 for width in widths) / len(widths)
    value = variance([0.] * len(widths), [0.] * len(widths), widths)
    assert value == pytest.approx(float(exact), rel=3e-12, abs=0.)


def test_arithmetic_variance_avoids_infinite_before_weighted_projection():
    assert dist.gmm_arith_var_np([0.], [-1000.], [30.]) == pytest.approx(math.exp(-200.), rel=2e-12, abs=0.)
    assert dist.gmm_arith_var_np([0.], [0.], [1e-20]) == pytest.approx(1e-40, rel=2e-12, abs=0.)
    assert dist._gmm_arith_log_var_np([0.], [0.], [math.sqrt(500.)]) == pytest.approx(1000., rel=2e-12, abs=0.)


@pytest.mark.parametrize(("loc", "expected_steps"), [(-370., 396), (-371., 54), (-374., 0)])
def test_shifted_arithmetic_variance_rounds_after_positive_projection(loc, expected_steps):
    with localcontext() as context:
        context.prec = 100
        location = Decimal.from_float(loc)
        expected = float((2 * location + 1).exp() * (Decimal(1).exp() - 1))
    assert expected == expected_steps * math.ulp(0.)
    assert dist.gmm_arith_var_np([0.], [loc], [1.]) == expected


@pytest.mark.parametrize("rare_logit", [-1000., -709.])
def test_arithmetic_variance_keeps_remote_absolute_location(rare_logit):
    logits, loc, sigma = [0., rare_logit], [-1e100, 400.], [1e-20, 1e-60]
    log_expected = 800. + rare_logit
    assert dist.gmm_arith_var_np(logits, loc, sigma) == pytest.approx(math.exp(log_expected), rel=3e-12, abs=0.)
    assert dist._gmm_arith_log_var_np(logits, loc, sigma) == pytest.approx(log_expected, abs=3e-12)


def test_arithmetic_variance_keeps_rare_upper_component_near_raw_cancellation():
    variance = dist.gmm_arith_var_np([0., -1001.], [-5., 483.], [2e-60, 1e-60])
    assert variance == pytest.approx(math.exp(-35.), rel=3e-12, abs=0.)


@pytest.mark.parametrize(
    ("logits", "loc"),
    [([0., -.3], [[1., 1.], [-100., -100.]]), ([[0., -.3], [-1., 0.]], [1., 1.])],
)
def test_arithmetic_log_variance_broadcasts_leading_axes(logits, loc):
    width = 2e-50
    expected = np.broadcast_to(2. * np.asarray(loc)[..., 0] + 2. * math.log(width), (2,))
    np.testing.assert_allclose(
        dist._gmm_arith_log_var_np(logits, loc, [width, width]), expected, rtol=0., atol=3e-12,
    )


@pytest.mark.parametrize("k", [3, 15, 64])
@pytest.mark.parametrize("loc", [1., -100., 100.])
def test_identical_arithmetic_component_means_add_no_between_variance(k, loc):
    logits = np.sin(np.arange(k) * 1.37) * 7. + np.linspace(-1., 1., k)
    sigma = 1e-20
    v = dist.gmm_arith_var_np(logits, np.full(k, loc), np.full(k, sigma))
    assert v == pytest.approx(math.exp(2 * loc) * sigma ** 2, rel=5e-12, abs=0.)


def test_arithmetic_between_variance_keeps_one_ulp_component_separation():
    a, b = 1., math.nextafter(1., 2.)
    h = 1e-20
    weights = np.array([.3, .7])
    expected_between = weights.prod() * (math.exp(a) * math.expm1(b - a)) ** 2
    expected_within = (weights[0] * math.exp(2 * a) + weights[1] * math.exp(2 * b)) * h ** 2
    assert dist.gmm_arith_var_np(np.log(weights), [a, b], [h, h]) == pytest.approx(expected_between + expected_within, rel=5e-12, abs=0.)


def test_ordinary_broadcasted_variances_keep_exact_original_arithmetic():
    logits = np.array([[0., -.2], [-1., 0.]])
    mu, scale = np.array([-.01, .02]), np.array([.03, .02])
    w = dist._np_softmax(logits)
    legacy_log = (w * (scale**2 + mu**2)).sum(-1) - (w * mu).sum(-1)**2
    lw = dist._np_log_softmax(logits)
    l1 = logsumexp(lw + mu + .5 * scale**2, axis=-1)
    l2 = logsumexp(lw + 2. * mu + 2. * scale**2, axis=-1)
    legacy_arithmetic = np.exp(2. * l1) * np.expm1(l2 - 2. * l1)
    np.testing.assert_array_equal(dist.gmm_var_np(logits, mu, scale), legacy_log)
    np.testing.assert_array_equal(dist.gmm_arith_var_np(logits, mu, scale), legacy_arithmetic)
