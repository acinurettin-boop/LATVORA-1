"""Independent probability-law contracts for scoring and seed ensembles."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from scipy.special import log_ndtr, logsumexp, ndtri

from rmf import dist as D


def test_direction_probabilities_stay_in_unit_interval_after_saturated_weight_sums():
    from rmf import api, decision
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    lw = np.tile([-5., -5., 2.], (2, 1))
    loc = np.broadcast_to(np.array([[.3], [-.3]]), lw.shape)
    scale = np.full_like(lw, .005)
    query = api.Query(0, 1, threshold_bps=0.)
    p_up, p_down = [1., 0.], [0., 1.]
    batch = api.numbers_rows(lw, loc, scale, query.confidence, threshold_bps=0.)
    np.testing.assert_array_equal(batch["p_up"], p_up)
    np.testing.assert_array_equal(batch["p_down"], p_down)
    np.testing.assert_array_equal(decision.surface_from_mixture(lw, loc, scale, 0.)["p_long"], p_up)
    member = CalibratedMixture(D._np_softmax(lw), loc, scale)
    opposite_outcomes = np.array([-1., 1.])
    np.testing.assert_array_equal(D.gmm_brier_up_np(lw, loc, scale, opposite_outcomes), [1., 1.])
    np.testing.assert_array_equal(member.brier_up(opposite_outcomes), [1., 1.])
    for i in range(2):
        scalar = api._numbers(lw[i], loc[i], scale[i], query)
        wire = PITPool([member.take([i])]).as_dict()
        weight = float(np.nextafter(1., 2.))
        wire["members"][0]["weight"] = weight
        pool = PITPool.from_dict(wire)
        assert pool.as_dict() == wire
        mapped = api._pit_pool_numbers(pool, [query])[0]
        for numbers in (scalar, mapped):
            assert numbers["p_up"] == numbers["p_above_threshold"] == p_up[i]
            assert numbers["p_down"] == p_down[i]


def test_direction_outputs_keep_representable_subnormal_tails_on_both_sides():
    from rmf import api
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    lw = np.zeros((2, 1))
    loc = np.array([[.38], [-.38]])
    scale = np.full_like(lw, .01)
    query = api.Query(0, 1, threshold_bps=0.)
    tiny = np.exp(log_ndtr(-38.))
    assert tiny > 0.
    expected_up, expected_down = [1., tiny], [tiny, 1.]
    batch = api.numbers_rows(lw, loc, scale, query.confidence, threshold_bps=0.)
    np.testing.assert_array_equal(batch["p_up"], expected_up)
    np.testing.assert_array_equal(batch["p_down"], expected_down)
    np.testing.assert_array_equal(batch["p_above"], expected_up)
    pool = PITPool([CalibratedMixture(np.ones_like(lw), loc, scale)])
    mapped = api._pit_pool_numbers(pool, [query, query])
    for i in range(2):
        for numbers in (api._numbers(lw[i], loc[i], scale[i], query), mapped[i]):
            assert numbers["p_up"] == numbers["p_above_threshold"] == expected_up[i]
            assert numbers["p_down"] == expected_down[i]


def test_minimal_mixture_weight_is_projected_after_the_tail_sum():
    tiny = np.finfo(np.float64).smallest_subnormal
    lw, scale = [0., np.log(tiny)], [.01, .01]
    with np.errstate(under="raise"):
        assert D.gmm_prob_above_np(lw, [-.4, .4], scale, 0.) == tiny
        assert D.gmm_cdf_np(lw, [.4, -.4], scale, 0.) == tiny


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA or ROCm"))])
def test_balanced_gaussian_medians_invert_across_the_gap_without_spurious_direction(device):
    from fractions import Fraction
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    mu = np.array([[-50., 50.], [-50., 50.], [1e-20, 1e-20], [-1e308, 1e308], [0., 1e308]])
    sd = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 1.], [1e-300, 1e308]])
    oracle = np.array([float((Fraction(x)*Fraction(b)+Fraction(y)*Fraction(a))/(Fraction(a)+Fraction(b)))
                       for (x,y),(a,b) in zip(mu,sd,strict=True)])
    # A zero-weight component must not determine the geometry.
    lg = np.tile([0., 0., -np.inf], (len(mu), 1))
    loc = np.column_stack([mu, np.full(len(mu), 99.)])
    widths = np.column_stack([sd, np.ones(len(mu))])
    got = D.gmm_quantile(*(torch.as_tensor(x, device=device) for x in (lg, loc, widths)), .5)
    np.testing.assert_allclose(got.cpu().numpy(), oracle, rtol=2e-15, atol=0.)
    np.testing.assert_allclose(D.gmm_quantile_np(lg, loc, widths, .5), oracle, rtol=2e-15, atol=0.)
    m = CalibratedMixture(np.exp(lg), loc, widths)
    members = [CalibratedMixture(np.ones((len(mu),1)), mu[:,i:i+1], sd[:,i:i+1]) for i in range(2)]
    for pool in (PITPool([m]), PITPool(members), PITPool([m,m,m])):
        q = pool.quantiles_rows(np.full((len(mu),1), .5))
        np.testing.assert_allclose(q[:,0], oracle, rtol=2e-15, atol=0.)


@pytest.mark.parametrize("invalid", [-.1, np.nan])
def test_exact_pool_median_does_not_skip_invalid_component_masses(invalid):
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    m = CalibratedMixture([[1.,invalid]], [[0.,0.]], [[1.,1.]])
    with pytest.raises(ValueError, match="mixture weights"):
        PITPool([m]).quantiles_rows([[.5]])


def test_unequal_masses_do_not_get_a_balanced_gap_median():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    m = CalibratedMixture([[.50001,.49999]], [[-50.,50.]], [[1.,1.]])
    expected = -50.+ndtri(.5/.50001)
    assert m.quantile([.5])[0,0] == pytest.approx(expected)
    assert PITPool([m]).quantiles_rows([[.5]])[0,0] == pytest.approx(expected)
    members = [CalibratedMixture([[1.]], [[loc]], [[1.]]) for loc in (-50.,50.)]
    assert PITPool(members, [.50001,.49999]).quantiles_rows([[.5]])[0,0] == pytest.approx(expected)


@pytest.mark.parametrize("u,g", [
    ([0., .25, .5, .75, 1.], [0., .1, .5, .8, 1.]),
    ([0., .25, .5, .75, 1.], [0., .1, .5, .5, 1.]),
    ([0., .2, .4, .6, 1.], [0., .15, .4, .6, 1.]),
    ([0., .25, .625, 1.], [0., .125, .6875, 1.]),
])
def test_median_preserving_pit_maps_keep_the_member_median_in_a_pool(u, g):
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    # Two different shapes sharing the same median can be pooled at any weight.
    first = CalibratedMixture([[.5, .5]], [[-50.,50.]], [[1.,2.]], u, [g])
    second = CalibratedMixture([[.5, .5]], [[-150.,50.]], [[2.,1.]], u, [g])
    center = -50./3.
    for law in (first,second):
        np.testing.assert_allclose(law.quantile([.5]), [[center]], atol=1e-13, rtol=0)
    for pool in (PITPool([first]), PITPool([first,second], [.3,.7])):
        for levels in ([[.5]], [[.25,.5,.9]]):
            out = pool.quantiles_rows(levels)[0]
            assert out[levels[0].index(.5)] == pytest.approx(center, abs=1e-13)


@pytest.mark.parametrize("towards", [0., 1.])
def test_nearby_interior_crossing_retains_the_direction_on_either_side(towards):
    from fractions import Fraction
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    height = float(np.nextafter(.6875, towards))
    m = CalibratedMixture([[.5,.5]], [[-50.,50.]], [[1.,1.]], [0.,.25,.625,1.], [[0.,.125,height,1.]])
    half = Fraction(1,2)
    offset = Fraction(1,4) + (half-Fraction(1,8))*Fraction(3,8)/(Fraction(height)-Fraction(1,8)) - half
    # At this root the opposite-mode tail is below 1e-1000.
    oracle = 50. + ndtri(float(2*offset)) if offset > 0 else -50. - ndtri(float(-2*offset))
    for result in (m.quantile([.5]), PITPool([m]).quantiles_rows([[.5]])):
        assert result[0,0] == pytest.approx(oracle, rel=0., abs=2e-13)


@pytest.mark.parametrize("towards", [0., 1.])
def test_sub_ulp_probability_shift_has_a_signed_common_center_quantile(towards):
    from fractions import Fraction
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    height = float(np.nextafter(.6875, towards))
    m = CalibratedMixture([[.5,.5]], [[0.,0.]], [[1.,2.]], [0.,.25,.625,1.], [[0.,.125,height,1.]])
    delta = Fraction(1,4) + Fraction(3,8)**2/(Fraction(height)-Fraction(1,8)) - Fraction(1,2)
    # The first omitted term of this zero-centered inverse is cubic in delta.
    expected = float(delta)*math.sqrt(2*math.pi)/.75
    for result in (m.quantile([.5]), PITPool([m]).quantiles_rows([[.5]])):
        assert result[0,0] == pytest.approx(expected, rel=3e-14, abs=0.)


def test_calibration_plateau_uses_its_first_median_and_two_mapped_members_are_not_gaussians():
    from scipy.optimize import brentq
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    u = [0.,.25,.5,.75,1.]
    left_plateau = CalibratedMixture([[.5,.5]], [[-50.,50.]], [[1.,2.]], u, [[0.,.5,.5,.8,1.]])
    assert PITPool([left_plateau]).quantiles_rows([[.5]])[0,0] == pytest.approx(-50.)
    maps = [[0.,.05,.5,.6,1.], [0.,.13,.5,.95,1.]]
    members = [CalibratedMixture([[1.]], [[x]], [[1.]], u, [g]) for x,g in zip([-1.,2.],maps,strict=True)]
    pool = PITPool(members)
    expected = brentq(lambda x: pool.cdf(np.array([x]))[0]-.5, -1., 2.)
    assert abs(expected-.5) > .01
    assert pool.quantiles_rows([[.5]])[0,0] == pytest.approx(expected)


def test_serialized_calibrated_pool_recovers_the_shared_gap_median():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    member = CalibratedMixture([[.5, .5]], [[-50., 50.]], [[1., 2.]],
                               [0., .25, .5, .75, 1.], [[0., .1, .5, .8, 1.]])
    restored = PITPool.from_dict(json.loads(json.dumps(PITPool([member]).as_dict())))
    median = restored.quantiles_rows([[.5]])[0, 0]
    assert median == pytest.approx(-50. / 3., rel=0., abs=1e-13)


def test_nonidentity_pit_map_can_move_median_away_from_the_common_center():
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool

    m = CalibratedMixture([[.5,.5]], [[0.,0.]], [[1.,1.]], [0.,.5,1.], [[0.,.25,1.]])
    q = PITPool([m]).quantiles_rows([[.5]])
    assert q[0,0] == pytest.approx(ndtri(2./3.))


@pytest.mark.parametrize("offset", [2.**40, -(2.**40), 2.**56, -(2.**56)])
def test_numpy_scores_of_identical_gaussians_ignore_common_logit_offset(offset):
    logits = np.full((3, 4), offset)
    mu = np.zeros_like(logits)
    sigma = np.ones_like(logits)
    y = np.zeros(3)
    # Four copies of N(0,1) must still be exactly that probability law.
    np.testing.assert_allclose(D._np_softmax(logits).sum(-1), 1., rtol=0, atol=1e-15)
    np.testing.assert_allclose(D.gmm_cdf_np(logits, mu, sigma, y), .5, rtol=0, atol=1e-15)
    np.testing.assert_allclose(D.gmm_prob_above_np(logits, mu, sigma, y), .5, rtol=0, atol=1e-15)
    np.testing.assert_allclose(D.gmm_nll_np(logits, mu, sigma, y), .5*math.log(2*math.pi), atol=1e-14)
    np.testing.assert_allclose(D.gmm_crps_np(logits, mu, sigma, y), (math.sqrt(2)-1)/math.sqrt(math.pi), atol=1e-14)
    np.testing.assert_allclose(D.gmm_var_np(logits, mu, sigma), 1., atol=1e-14)
    q = [.05, .5, .95]
    np.testing.assert_allclose(D.gmm_quantile_np(logits, mu, sigma, q), np.tile(ndtri(q), (3, 1)), atol=1e-13)
    # Sampling must receive normalized component probabilities as well.
    assert np.isfinite(D.gmm_sample_np(np.random.default_rng(11), logits, mu, sigma, 16)).all()


def test_numpy_logweights_keep_unequal_and_structural_zero_components():
    base = np.array([[0., -2., -4., -np.inf], [-8., 0., -2., -4.]])
    # Powers of two keep these differences exactly representable after translation.
    for offset in [2.**40, -(2.**40)]:
        actual = D._np_log_softmax(base + offset)
        expected = torch.log_softmax(torch.tensor(base), -1).numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
        assert np.isneginf(actual[0, -1])


def test_normalized_rows_keep_historic_bits_when_another_row_needs_repair():
    ordinary = np.array([.1, -.3, -.7, -1.])
    logits = np.vstack((ordinary, np.full(4, 2.**56)))
    expected = ordinary - logsumexp(ordinary)
    actual = D._np_log_softmax(logits)
    np.testing.assert_array_equal(actual[0], expected)
    np.testing.assert_allclose(np.exp(actual[1]), .25, rtol=0, atol=1e-16)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("levels", [np.nan, [0.1, np.nan, .9], np.inf, -np.inf, 0., 1.])
def test_quantiles_reject_non_probability_levels(backend, levels):
    logits, mu, sigma = np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2))
    if backend == "torch":
        args = tuple(torch.tensor(x) for x in (logits, mu, sigma))
        fn = D.gmm_quantile
    else:
        args, fn = (logits, mu, sigma), D.gmm_quantile_np
    with pytest.raises(ValueError, match="quantile levels"):
        fn(*args, levels)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("weights", [[1.], [1., 2., 3.], [], 1., [[1., 2.]],
                                     [np.nan, 1.], [np.inf, 1.], [0., 0.], [0., 1.], [-1., 2.]])
def test_union_rejects_invalid_member_weights(backend, weights):
    a = (np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2)))
    if backend == "torch":
        a = tuple(torch.tensor(x) for x in a)
    with pytest.raises(ValueError, match="weights"):
        D.union([a, a], weights)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_union_preserves_large_finite_relative_weights(backend):
    a = (np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2)))
    b = (np.zeros((2, 3)), np.ones((2, 3)), np.ones((2, 3)))
    if backend == "torch":
        a, b = [tuple(torch.tensor(x) for x in m) for m in (a, b)]
    before = D.union([a, b], [2., 3.])
    after = D.union([a, b], [1e308, 1.5e308])
    to_np = lambda x: x.numpy() if torch.is_tensor(x) else x
    for x, y in zip(before, after, strict=True):
        np.testing.assert_allclose(to_np(x), to_np(y), atol=2e-15, rtol=0)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_union_retains_finite_logweight_when_normalized_probability_underflows(backend):
    a = (np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1)))
    if backend == "torch":
        a = tuple(torch.tensor(x) for x in a)
    logits, _, _ = D.union([a, a], [1e-300, 1e300])
    logits = logits.numpy() if torch.is_tensor(logits) else logits
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits[0, 0], -600*math.log(10), atol=2e-12, rtol=0)
    assert logits[0, 1] == 0.


def test_mean_excludes_zero_mass_and_keeps_representable_tail_contributions():
    logits = np.array([[0., -np.inf], [0., -750.], [0., -750.]])
    mu = np.array([[0.3, np.nan], [0., 1.e308], [0., -1.e308]])
    sigma = np.ones(2)
    contribution = np.exp(-750. + np.log(1.e308))
    expected = [0.3, contribution, -contribution]
    np.testing.assert_allclose(D.gmm_mean_np(logits, mu, sigma), expected, rtol=1e-13, atol=0.)
    lt = torch.from_numpy(logits).requires_grad_()
    mt = torch.from_numpy(mu).requires_grad_()
    result = D.gmm_mean(lt, mt, torch.from_numpy(sigma))
    np.testing.assert_allclose(result.detach().numpy(), expected, rtol=1e-13, atol=0.)
    result.sum().backward()
    assert torch.isfinite(lt.grad).all() and torch.isfinite(mt.grad).all()
    assert mt.grad[0, 1] == 0.
    assert lt.grad[1, 1] > 0. and lt.grad[2, 1] < 0.


def test_sampling_skips_zero_mass_at_exact_uniform_boundaries():
    class BoundaryDraws:
        def random(self, shape):
            return np.broadcast_to([0., .5, np.nextafter(1., 0.)], shape)

        def standard_normal(self, shape):
            return np.zeros(shape)

    logits = np.array([[-np.inf, 0., -np.inf, 0., -np.inf]])
    locations = np.array([np.nan, 1., np.nan, 2., np.nan])
    result = D.gmm_sample_np(BoundaryDraws(), logits, locations, np.ones(5), 3)
    np.testing.assert_array_equal(result, [[1., 2., 2.]])


def test_numpy_crps_recovers_wide_rows_without_changing_ordinary_scores():
    logits = np.zeros((3, 2))
    mu = np.array([[0., 0.], [-1.5e308, 1.5e308], [-.4, .4]])
    sigma = np.array([[1.e308, 1.e308], [1.e306, 1.e306], [.7, .7]])
    y = np.zeros(3)
    expected_normal = (math.sqrt(2.) - 1.) / math.sqrt(math.pi) * 1.e308
    expected_symmetric = D.gmm_crps_np(logits[1], mu[1] / 1.e308, sigma[1] / 1.e308, 0.) * 1.e308
    expected_ordinary = D.gmm_crps_np(logits[2], mu[2], sigma[2], 0.)
    got = D.gmm_crps_np(logits, mu, sigma, y)
    np.testing.assert_allclose(got[:2], [expected_normal, expected_symmetric], rtol=2e-15, atol=0.)
    assert got[2] == expected_ordinary
    assert np.isposinf(D.gmm_crps_np([0.], [1.3e308], [1.e308], -1.3e308))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize(("dtype", "magnitude"), [(torch.float32, 2.e38), (torch.float64, 1.e308)])
def test_torch_crps_matches_scaled_formula_and_gradients(device, dtype, magnitude):
    def score(scale):
        logits = torch.tensor([[0., -torch.inf], [0., -.25]], dtype=dtype, device=device, requires_grad=True)
        loc = torch.tensor([[0., 0.], [-.95, .95]], dtype=dtype, device=device, requires_grad=True)
        widths = torch.tensor([[1., 1.], [.5, .75]], dtype=dtype, device=device, requires_grad=True)
        y = torch.tensor([0., .2], dtype=dtype, device=device, requires_grad=True)
        absolute = [t.detach().clone().mul_(scale).requires_grad_() for t in (loc, widths, y)]
        out = D.gmm_crps(logits, *absolute)
        out.sum().backward()
        return out / scale, [logits.grad / scale, *(t.grad for t in absolute)]

    ordinary, expect_grads = score(1.)
    huge, grads = score(magnitude)
    torch.testing.assert_close(huge, ordinary)
    for actual, expected in zip(grads, expect_grads, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator CRPS")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
def test_cuda_crps_units_match_tensor_constants_exactly(dtype, default_dtype):
    info = torch.finfo(dtype)
    wide = torch.tensor([[True], [False]], device="cuda")
    mu = torch.zeros((2, 2), dtype=dtype, device="cuda")
    sigma = torch.tensor([[info.tiny * info.eps, info.max], [.25, 1.]], dtype=dtype, device="cuda")
    unit = torch.where(wide, mu.new_tensor(1. / 16.), mu.new_tensor(1.))
    width = sigma * unit
    vanished = wide & (sigma > 0.) & (width == 0.)
    expected = unit, torch.where(vanished, info.tiny, width), vanished

    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        actual = D._crps_units(wide, mu, sigma)
    finally:
        torch.set_default_dtype(saved)

    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0., atol=0.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator CRPS")
@pytest.mark.parametrize("seed", [11, 23, 47])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_crps_matches_general_values_and_first_derivatives(seed, dtype):
    g = torch.Generator().manual_seed(seed)
    shape = (4, 7, 8)
    logits, mu, sigma, y = [torch.randn(s, generator=g, dtype=dtype).cuda()
                            for s in (shape, shape, shape, shape[:-1])]
    sigma.exp_()
    logits[0, 0, 1] = -torch.inf
    mu[0, 0, 1] = torch.nan
    sigma[0, 0, 1] = 0.
    inputs = [a.requires_grad_() for a in (logits, mu, sigma, y)]
    weights = torch.softmax(logits, -1)
    fast = D.gmm_crps(*inputs, _w=weights)
    reference = D._crps_autograd(*inputs, weights)
    torch.testing.assert_close(fast, reference, rtol=0., atol=0.)
    output_grad = torch.linspace(.2, .8, y.numel(), device=y.device, dtype=dtype).reshape_as(y)
    expected = torch.autograd.grad(reference, inputs, output_grad, retain_graph=True)
    actual = torch.autograd.grad(fast, inputs, output_grad)
    for g_fast, g_ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(g_fast, g_ref, rtol=3e-6, atol=2e-7 if dtype == torch.float32 else 2e-14)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator CRPS")
def test_cuda_crps_higher_derivatives_and_forward_transform():
    g = torch.Generator().manual_seed(23)
    x = torch.randn((3, 4), generator=g, dtype=torch.float64).cuda().requires_grad_()
    y = x[:, 0].detach() * .1
    sg = torch.ones_like(x)
    def score(a):
        return D.gmm_crps(a, a, sg, y)
    def reference(a):
        return D._crps_autograd(a, a, sg, y, torch.softmax(a, -1))
    def first_second(fn):
        first = torch.autograd.grad(fn(x).sum(), x, create_graph=True)[0]
        second = torch.autograd.grad(first.square().sum(), x)[0]
        return first, second
    for actual, expected in zip(first_second(score), first_second(reference), strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-14)
    actual = torch.func.jvp(score, (x,), (sg,))[1]
    expected = torch.func.jvp(reference, (x,), (sg,))[1]
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
