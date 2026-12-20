"""Numerical boundaries and invariants of the opt-in loss and serving paths."""
import numpy as np
import pytest
import torch

from rmf import dist, fast_crps, forecast_extras as fx, regime, stat_tests, tailrisk
from rmf.models.regime_head import gmm_quantiles


@pytest.mark.parametrize("fn", [tailrisk.gmm_cdf_pdf, tailrisk.gmm_var_es, tailrisk.gmm_fz0,
                                gmm_quantiles, fast_crps.gmm_crps_triu])
def test_zero_mass_is_a_deleted_component_even_in_backward(fn):
    def run(k):
        params = [torch.tensor([row[:k]], dtype=torch.float64, requires_grad=True)
                  for row in ([.2, -.2, -torch.inf], [-.4, .5, np.nan], [.7, 1.1, 0.])]
        v = torch.tensor([.05, .5, .95] if fn is gmm_quantiles else [.25], dtype=torch.float64)
        result = fn(*params) if fn is tailrisk.gmm_var_es else fn(*params, v)
        out = torch.cat(result) if isinstance(result, tuple) else result
        return out, torch.autograd.grad(out.sum(), params)
    a, ga = run(2)
    b, gb = run(3)
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    for u, v in zip(ga, gb):
        torch.testing.assert_close(u, v[:, :2], atol=1e-12, rtol=1e-12)
        assert v[0, 2] == 0


def test_invalid_empty_mixture():
    x = torch.full((2, 3), -torch.inf)
    with pytest.raises(ValueError):
        tailrisk.gmm_var_es(x, x, x)
    with pytest.raises(ValueError):
        gmm_quantiles(x, x, x, torch.tensor([.5]))


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
@pytest.mark.parametrize("k", [4, 8, 24])
def test_triangle_parity(dtype, tol, k):
    r = torch.Generator().manual_seed(31)
    x, m, s = torch.randn(3, 16, k, generator=r, dtype=dtype)
    s = s.exp()
    x[0, 0], m[0, 0], s[0, 0] = -torch.inf, np.nan, 0.
    y = torch.randn(16, generator=r, dtype=dtype)
    args = [v.requires_grad_() for v in (x, m, s, y)]
    a, b = (fn(*args) for fn in (dist.gmm_crps, fast_crps.gmm_crps_triu))
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    for p, q in zip(torch.autograd.grad(a.sum(), args), torch.autograd.grad(b.sum(), args)):
        torch.testing.assert_close(p, q, atol=tol, rtol=tol)


def test_mixture_pit_and_arithmetic_tail_units():
    assert fx.mixture_pit([1., 0.], [0., np.nan], [.1, 0.], 0.) == .5
    with pytest.raises(ValueError):
        fx.mixture_pit([1.], [0.], [0.], 0.)
    from scipy.special import ndtr, ndtri
    mu, s = -.003, .12
    g = np.exp(mu + s*s/2.)
    ex = fx.enrich([1.], [mu], [s], cost=.001)
    assert ex["simple_var"] == pytest.approx(g*g*np.expm1(s*s))
    assert ex["location_excess_simple"] == pytest.approx(np.exp(.5*s*s)*np.expm1(mu))
    assert ex["es_lo_simple"] == pytest.approx(g*ndtr(ndtri(.05)-s)/.05-1)
    assert ex["es_hi_simple"] == pytest.approx(g*ndtr(ndtri(.05)+s)/.05-1)
    r = fx.decide(ex, .2, .25, cost=.001, p0_short=.6, p1_short=.7)
    assert r["fraction"] == pytest.approx(.25*(ex["location_excess_simple"]+.001) /
                                          (ex["simple_var"]+ex["es_hi_simple"]**2))
    zero = fx.enrich([1.], [0.], [.15])
    assert zero["location_excess_simple"] == 0.
    assert fx.decide(zero, .7, .8, cost=0.)["fraction"] == 0.


def test_fallback_laws_are_observed_without_inventing_missing_probabilities():
    live = fx.LiveServing([], bar_seconds=60.)
    for fc in [dict(mean=0., std=1.), dict(quantiles=[-1., 0., 1.], quantile_levels=[.1, .5, .9]),
               dict(sqf_quantiles=dict(tau=[.1, .5, .9], log_return=[-1., 0., 1.], xi_lower=.1, xi_upper=.2))]:
        live.observe(0, 1, fc, 0., 1)
    assert len(live.sidecar.queue) == 3
    with pytest.raises(ValueError):
        live.observe(0, 1, {"mean": 1.}, 0., 1)
    assert len(live.sidecar.queue) == 3


def test_missing_dm_discrete_psi_and_first_regime_window():
    for blocks in (None, [0]):
        result = stat_tests.diebold_mariano([np.nan], [0.], blocks=blocks)
        assert result["n"] == 0 and result["p_value"] == 1.
    assert stat_tests.diebold_mariano([1.], [0.])["p_value"] == 1.
    x = np.arange(100) < 5
    assert stat_tests.psi(x, ~x) > 2
    x = np.arange(1., 21.)
    assert regime.jump_ratio(np.ones(20), 20)[19] == 0.
    assert np.isnan(regime.jump_ratio(np.r_[x, np.nan], 20)[20])
    assert regime.absorption_ratio(np.c_[x, -x], 20)[19] == pytest.approx(1.)
    for u, p in [([], np.zeros((0, 3))), ([.1], [[1., 0., 0.]])]:
        with np.errstate(all="raise"):
            maps = regime.fit_regime_pit_maps(u, p, n0=0.)
        assert np.all(np.diff(maps["y"]) > 0)
        if not u:
            np.testing.assert_array_equal(maps["y"], np.tile(maps["x"], (3, 1)))


@pytest.mark.parametrize("xi", [0., 1.e-8, .1, .35])
def test_spline_tail_inverse(xi):
    t, q = [.1, .5, .9], [-1., .1, 2.]
    u = np.linspace(.001, .999, 999)
    sq = dict(tau=t, log_return=q, xi_lower=xi, xi_upper=.2)
    x = fx.sqf_quantiles(sq, u)
    np.testing.assert_allclose(fast_crps.sqf_cdf(t, q, x, xi_lo=xi, xi_hi=.2), u, atol=1e-8)
    assert fx.sqf_quantiles(sq, .5) == pytest.approx(.1)


def test_no_history_and_zero_beta_prior_remain_finite():
    from rmf.rank_loss import beta_neutral_target
    y = torch.arange(4.).reshape(-1, 1)
    valid = torch.ones_like(y, dtype=torch.bool)
    gid = torch.zeros_like(y, dtype=torch.long)
    hist = torch.full((4, 8), torch.nan)
    obs = torch.zeros_like(hist, dtype=torch.bool)
    result = beta_neutral_target(y, valid, gid, hist, obs, prior_bars=0.)
    torch.testing.assert_close(result, y - y.mean())
    with pytest.raises(ValueError):
        beta_neutral_target(y, valid, gid, hist, obs, prior_bars=-1.)


def test_regime_local_counts_set_smoothing_and_unsupported_rows_use_pooled():
    u = np.r_[.01, np.full(99, .99)]
    p = np.zeros((100, 3))
    p[0, 0], p[1:, 1] = 1., 1.
    maps = regime.fit_regime_pit_maps(u, p, bins=2, n0=0.)
    np.testing.assert_allclose(maps["y"][:, 1], [2/3, 1/101, 2/102])
    with pytest.raises(ValueError):
        regime.fit_regime_pit_maps([np.inf], [[1.]])
    r = np.r_[np.ones(19), 100.]
    assert regime.jump_ratio(r, 20)[-1] == pytest.approx(1 - np.pi/2*20/19*118/10019)


def test_issued_pit_prefers_issued_law_and_refuses_ambiguous_gaussian_vectors():
    assert fx._issued_pit(dict(sqf_quantiles=[-1., 0., 1.], sqf_levels=[.1, .3, .9]), 0.) == .3
    assert fx._issued_pit(dict(quantiles=[-1., 0., 1.], quantile_levels=[.1, .3, .9], mean=0., std=1.), 0.) == .3
    assert fx._issued_pit(dict(mean=np.array([0.]), std=[1.]), 0.) == .5
    with pytest.raises(ValueError):
        fx._issued_pit(dict(mean=[0., 2.], std=1.), 0.)
    assert fast_crps.sqf_cdf([.1, .3, .9], [0., 1., 1.], 1.) == 1.


def test_cost_boundary_and_member_variance_use_the_same_arithmetic_units():
    members = [([1.], [.000999], [s]) for s in (.1, .14)]
    ex = fx.enrich([.5, .5], [.000999, .000999], [.1, .14], cost=.001, members=members)
    assert ex["mean"] < .001 < ex["location_excess_simple"]
    assert ex["simple_epistemic_var"] == pytest.approx(np.var(np.exp(.000999 + .5*np.square([.1, .14]))))
    assert fx.decide(ex, .7, .75, cost=.001)["fraction"] > 0.


@pytest.mark.parametrize("loss_name", ["lambda", "grpo"])
def test_no_eligible_pairs_ignore_nonfinite_padding(loss_name):
    from rmf.rank_loss import cohort_lambdarank_ic_loss, grpo_simpo_direction_loss
    scores = torch.tensor([[.1], [torch.nan]], requires_grad=True)
    targets = torch.tensor([[.2], [torch.nan]])
    valid = torch.tensor([[True], [False]])
    groups = torch.tensor([[0], [-1]])
    if loss_name == "lambda":
        out, active = cohort_lambdarank_ic_loss(scores, targets, valid, groups)
    else:
        out, active = grpo_simpo_direction_loss(scores, targets, groups, valid, 0., return_active=True)
    assert out.item() == 0. and not active
    assert torch.equal(torch.autograd.grad(out, scores)[0], torch.zeros_like(scores))


@pytest.mark.parametrize("n", [41, 64, 128])
def test_large_half_precision_cohort(n):
    from rmf.rank_loss import cohort_lambdarank_ic_loss
    x = torch.zeros(n, 1, dtype=torch.float16, requires_grad=True)
    y = torch.arange(n, dtype=x.dtype).unsqueeze(1)
    valid, g = torch.ones_like(x, dtype=torch.bool), torch.zeros_like(x, dtype=torch.long)
    loss, pairs = cohort_lambdarank_ic_loss(x, y, valid, g)
    assert pairs == n * (n-1) // 2
    assert loss.item() == pytest.approx(np.log(2.), abs=1e-6)
    grad = torch.autograd.grad(loss, x)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_rounded_upper_pit_cannot_reject_a_valid_observation():
    fc = dict(weights=[.06, .57, .37], loc=[0.] * 3, scale=[.01] * 3)
    live = fx.LiveServing([], bar_seconds=60.)
    live.observe(0, 1, fc, .2, 1)
    assert live.sidecar.queue[0][2] == 1.


def test_arithmetic_es_resolves_tiny_returns():
    from scipy.special import ndtri
    ex = fx.enrich([1.], [0.], [1.e-20])
    loss = 1.e-20 * np.exp(-.5 * ndtri(.05)**2) / (np.sqrt(2*np.pi)*.05)
    np.testing.assert_allclose([ex["es_lo_simple"], ex["es_hi_simple"]], [-loss, loss], rtol=1.e-12, atol=0.)


def test_separated_mirror_modes_have_the_same_center_in_every_inversion():
    from rmf import api
    from rmf.calibration import CalibratedMixture
    from rmf.forecast_distribution import PITPool
    m = np.array([[-.01, -.0095, .01, .0095], [.05, .04, -.05, -.04]])
    s = np.full_like(m, .0001)
    x = np.zeros_like(m)
    q = np.full((len(x), 1), .5)
    np.testing.assert_array_equal(dist.gmm_quantile_np(x, m, s, .5), 0.)
    np.testing.assert_array_equal(api.quantile_rows(x, m, s, q), 0.)
    for split in (1, 2, 4):
        parts = [CalibratedMixture(np.full_like(a, 1/a.shape[1]), a, np.full_like(a, .0001))
                 for a in np.split(m, split, axis=1)]
        np.testing.assert_array_equal(PITPool(parts).quantiles_rows(q), 0.)
    for dtype in (torch.float32, torch.float64):
        args = [torch.tensor(a, dtype=dtype, requires_grad=True) for a in (x, m, s)]
        assert (dist.gmm_quantile(*args, .5) == 0.).all()
        vals = gmm_quantiles(*args, torch.tensor([.25, .5, .75], dtype=dtype))
        assert (vals[:, 1] == 0.).all() and (vals.diff() > 0).all()
        assert all(g.isfinite().all() for g in torch.autograd.grad(vals.sum(), args))


def test_symmetry_requires_matching_widths_and_mass_and_ignores_padding():
    x = np.array([[0., 0., 0., 0., -np.inf]]*3)
    m = np.array([[1., 3., 2., 2., np.nan]]*3)
    s = np.array([[.1, .1, .3, .4, 0.]]*3)
    x[1, 1] = np.nextafter(0., 1.)
    s[2, 1] = .2
    centers = dist._analytic_normal_median(x, m, s, x != -np.inf)
    assert centers[0] == 2. and np.isnan(centers[1:]).all()


def test_cross_row_rare_payoffs_are_independent_in_backward():
    args = [torch.tensor(a, dtype=torch.double, requires_grad=True) for a in (
        [[0., -705.], [0., -710.]], [[0., 710.], [0., -.5]], [[.001, .001], [.001, 1.]])]
    means = dist.gmm_arith_mean(*args)
    assert means.isfinite().all()
    grad = torch.autograd.grad(means.sum(), args)
    assert all(t.isfinite().all() for t in grad)
    np.testing.assert_allclose(float(grad[1][1, 1]), np.exp(-710.), rtol=1.e-10, atol=0.)


def test_term_structure_masks_padding_and_invalid_cells_before_arithmetic():
    from rmf.termstruct_consistency import termstruct_penalty
    args = [torch.tensor([v], requires_grad=True) for v in (
        [[0., -torch.inf], [0., -torch.inf], [np.nan, np.nan]],
        [[2., np.nan], [1., np.nan], [np.nan, np.nan]],
        [[3., 0.], [1., 0.], [np.nan, 0.]])]
    loss = termstruct_penalty(*args, torch.tensor([[1., 5., 21.]]), torch.tensor([[True, True, False]]))
    assert loss.item() == pytest.approx((.9*9.-1.)**2)
    assert all(t.isfinite().all() for t in torch.autograd.grad(loss, args))


def test_median_translation_gradient_does_not_vanish_between_narrow_modes():
    m = torch.tensor([[-1., -1., 1., 1.]], requires_grad=True)
    median = gmm_quantiles(torch.zeros_like(m), m, torch.full_like(m, .05), torch.tensor([.5]))
    dm, = torch.autograd.grad(median.sum(), m)
    torch.testing.assert_close(dm, torch.full_like(dm, .25))


def test_overlapping_instruments_and_empty_statistics():
    from rmf import signal_significance as sig
    rng = np.random.default_rng(871)
    d = np.convolve(rng.normal(size=1003), np.ones(4)/2, "valid")
    a = sig.giacomini_white(d, 4)
    assert a["n_days"] == len(d)-4
    assert a["p"] == pytest.approx(stat_tests.giacomini_white(d, np.zeros_like(d), h=4)["p_value"])
    assert sig.diebold_mariano([1., 1.5, 2.], 48)["p"] == 1.
    assert stat_tests.diebold_mariano([1., 2.], [0., 0.], h=48)["p_value"] == 1.
    with pytest.raises(ValueError):
        stat_tests.model_confidence_set([[np.nan, np.nan]])
    for a, b in (([], [1.]), ([1., 2.], [])):
        with pytest.raises(ValueError):
            stat_tests.psi(a, b)


def test_weighted_union_rejects_silent_truncation_and_mass_underflow():
    from rmf.uncertainty import weighted_union
    a = np.array([[.5, .5]])
    member = (a, np.zeros_like(a), np.ones_like(a))
    for p in ([1., 0., 1.], [-1., 2.], [np.nextafter(0., 1.), 1.], [0., 0.]):
        with pytest.raises(ValueError):
            weighted_union([member, member], p)
    w, _, _ = weighted_union([member, member], [1.e308, 1.e308])
    np.testing.assert_array_equal(w, .25)


def test_inconsistent_probability_bounds_are_refused():
    extra = fx.enrich([1.], [.01], [.02])
    for p, q in ((.95, .01), (1.1, 1.1), (np.nan, .6)):
        with pytest.raises(ValueError):
            fx.decide(extra, p, q, cost=0.)
