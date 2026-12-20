"""Numerical and time-order witnesses on synthetic model inputs."""
import math

import numpy as np
import pytest
import torch

from rmf import loc_readout as LR
from rmf import dist
from rmf.horizon_loss import horizon_loss_mean
from rmf.models.regime_experts import RegimeExperts
from rmf.quantile_calibration import CalibrationError, fit_offsets_guarded, mean_pinball_loss
from rmf.models.fourier import termstruct_basis
from rmf.models.scale_branch import masked_order_stat
from rmf.models.net import NetConfig
from rmf.models.loc_signals import OwnSignals


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    return request.param


@pytest.mark.parametrize("invalid_scale", [0., -1., np.inf, np.nan])
def test_readout_rejects_invalid_mature_scale_and_skips_unobserved_labels(invalid_scale):
    class Net(torch.nn.Module):
        def forward(self, batch):
            return {"logits": torch.zeros(1, 1, 1), "mu": torch.zeros(1, 1, 1),
                    "scale_mult": torch.full((1, 1), invalid_scale)}

    net = Net()
    batch = {"y": np.ones((1, 1)), "y_valid": np.ones((1, 1), dtype=bool)}
    inputs = [(batch, {}, np.ones((1, 1)))]
    with pytest.raises(LR.LocationReadoutError) as err:
        LR.collect(net, inputs)
    assert err.value.code == "LATVORA_READOUT_SCALE_INVALID"
    assert net.training
    batch["y_valid"][:] = False
    assert LR.collect(net, inputs)["r"].size == 0


@pytest.mark.parametrize("field", ["r", "X"])
def test_nonfinite_location_input_has_a_code_before_clipping_or_column_selection(field):
    a = np.ones(10)
    x = a[:, None].copy()
    (a if field == "r" else x)[0] = np.inf
    with pytest.raises(LR.LocationReadoutError) as err:
        LR.fit({"r": a, "X": {"own": x}, "asof": np.arange(10), "q": np.zeros(10),
                "targets": [("own", None, "weight", False)]})
    assert err.value.code == "LATVORA_READOUT_NONFINITE"


@pytest.mark.parametrize("fault", ["asof_nat", "availability_nat", "unavailable", "early", "misaligned", "float_clock"])
def test_location_forward_folds_require_valid_maturity_clocks(fault):
    issue = np.arange(12, dtype=np.int64) * LR.DAY_NS
    available = issue + 1
    if fault == "asof_nat":
        issue[0] = np.iinfo(np.int64).min
    elif fault == "availability_nat":
        available[0] = np.iinfo(np.int64).min
    elif fault == "unavailable":
        available[0] = np.iinfo(np.int64).max
    elif fault == "early":
        available[0] = issue[0] - 1
    elif fault == "misaligned":
        available = available[:1]
    else:
        issue = issue.astype(float)
    x = np.linspace(-1., 1., 12)
    with pytest.raises(LR.LocationReadoutError) as err:
        LR.fit({"asof": issue, "label_avail": available, "r": x, "q": np.zeros(12, np.int64),
                "X": {"own": x[:, None]}, "targets": [("own", None, "weight", False)]})
    assert err.value.code == "LATVORA_READOUT_CLOCK_INVALID"


def test_singular_unregularized_location_design_has_a_code():
    x = np.arange(12.)
    with pytest.raises(LR.LocationReadoutError) as err:
        list(LR._ridge_candidates(np.stack([x,x], axis=1), x, (0.,)))
    assert err.value.code == "LATVORA_READOUT_SINGULAR"


def test_unmatured_ridge_labels_cannot_win_forward_selection():
    dates = np.arange(60, dtype=np.int64) * LR.DAY_NS
    x = np.sin(np.arange(60))[:, None]
    rows = {"asof": dates, "q": np.zeros(60, np.int64), "label_avail": np.full(60, dates[-1]),
            "r": x[:, 0], "X": {"own": x}, "targets": [("own", None, "weight", False)]}
    fit = LR.fit(rows)["own"]
    assert not fit["cv_gain"] and not fit["delta"].any()


@pytest.mark.parametrize("mode", ["ridge", "recursive"])
def test_readout_final_fit_must_estimate_the_validated_target(mode):
    day = np.repeat(np.arange(80), 2)[:-1]
    x = (2. + np.tile([-1., 1.], 80))[:-1]
    r = (x - 2.) * (1. + .1 * np.sin(day)) - 2.
    ts = day * LR.DAY_NS
    rows = dict(asof=ts, q=day*0, label_avail=ts+1, r=r,
                X={"own": x[:, None]}, targets=[("own", None, "weight", False)])
    est = LR.fit(rows,mode)["own"]
    assert est["cv_gain"]
    assert est["relative"] and .9 < est["delta"][0] < 1.1


def test_overlap_energy_matches_pairwise_kernel_even_across_the_int64_boundary():
    lo,hi = np.iinfo(np.int64).min+1,np.iinfo(np.int64).max-1
    t = [lo,lo+1,lo+4,0,hi-8]
    u = [lo+2,lo+3,hi,hi,hi-1]
    e = np.array([1.,-.6,.5,.8,-1.7])
    dense = sum(e[i]*e[j]*max(0,min(u[i],u[j])-max(t[i],t[j])) /
                ((u[i]-t[i])*(u[j]-t[j]))**.5 for i in range(5) for j in range(5))
    assert LR._overlap_energy(e,np.array(t),np.array(u)) == pytest.approx(dense)


def test_cross_midnight_overlap_must_not_turn_two_minutes_into_independent_days():
    minute = 60 * 10**9
    ts = np.repeat((np.arange(16) * 3 + 1) * LR.DAY_NS, 4) + np.tile([-minute, -minute, minute, minute],16)
    x = np.tile([-1., 1.],32)
    r = np.repeat([1]*4 + [1,1,0]*4, 4) * x
    for shift in (0, 2*minute):
        rows = dict(asof=ts+shift, q=ts*0, label_avail=ts+shift+120*minute, r=r,
                    X={"own":x[:,None]}, targets=[("own", None, "weight", False)])
        est = LR.fit(rows)["own"]
        assert est["cv_z"] < LR.Z_CRIT and not est["cv_gain"]


def test_relative_readout_cannot_learn_between_market_offsets():
    rng = np.random.default_rng(23)
    days = np.repeat(np.arange(120), 8)
    market = np.tile(np.repeat([0, 1], 4), 120)
    # A predictor of the market intercept carries no information within either market.
    x = market * 2. - 1.
    rows = {"asof": days * LR.DAY_NS, "q": days * 0, "r": x + rng.normal(0., .15, len(x)),
            "cohort": market[:, None], "X": {"rel": x[:, None]}, "targets": [("rel", None, "weight", True)]}
    fit = LR.fit(rows)["rel"]
    assert fit["relative"] and not fit["cv_gain"] and not fit["delta"].any()


def test_discounted_fit_matches_direct_weights_and_is_invariant_to_row_order():
    rng = np.random.default_rng(47)
    times = np.repeat(np.arange(101), np.arange(1, 102))
    x = rng.normal(size=(len(times), 4))
    x[:, 3] = 0.
    r = x[:, 0] + rng.normal(size=len(times))
    position_weight = LR.RLS_FORGET ** np.arange(len(times)-1, -1, -1)
    weights = np.bincount(times, weights=position_weight)[times] / np.bincount(times)[times]
    cols = x[:, :3]
    order = rng.permutation(len(times))
    for lam, fitted in LR._recursive_candidates(x[order], r[order], times[order], LR.LAMBDAS):
        ridge = len(r) * lam * LR.RLS_FORGET**len(r)
        penalty = np.diag(cols.std(axis=0)**2) * ridge
        expected = np.linalg.solve(cols.T @ (weights[:,None]*cols) + penalty, cols.T @ (weights*r))
        np.testing.assert_allclose(fitted, np.r_[expected,0.], rtol=1e-11, atol=1e-13)


def test_discounted_fit_is_stable_for_late_and_repeated_features():
    n = 131072
    times = np.arange(n)
    x = np.zeros((n,1))
    x[-2:,0] = [1.,-1.]
    y = np.zeros(n)
    y[-2:] = 1.
    f = LR.RLS_FORGET
    expected = (f-1.) / (1.+f+2.*f**n)
    np.testing.assert_allclose(LR._recursive_fit(x,y,times,1.), [expected], atol=1e-13)
    assert abs(LR._recursive_fit(x,y,times*0,1.)[0]) < 1e-13
    a = np.sin(times)
    b = a + .1*np.cos(times)
    weights = f**times[::-1]
    value = np.dot(weights*a, b) / (2*np.dot(weights*a,a)+n*1e-3*f**n*a.var())
    got = LR._recursive_fit(np.column_stack([a,a]), b, times, 1e-3)
    np.testing.assert_allclose(got, [value,value], atol=2e-12,rtol=0.)


def test_recursive_validation_does_not_admit_a_different_estimator():
    days = np.repeat(np.arange(320),74)
    x = np.tile([1.,-1.],len(days)//2)
    r = x * np.where((days % 80)<60,1.,-1.)
    rows = dict(r=r, asof=days*LR.DAY_NS, label_avail=days*LR.DAY_NS+3600*10**9,
                q=days*0, X={"own":x[:,None]}, targets=[("own",None,"weight",False)])
    assert LR.fit(rows,"ridge")["own"]["cv_gain"]
    result = LR.fit(rows,"recursive")["own"]
    assert min(result["cv_mse"].values()) > result["base_mse"]
    assert result["cv_z"] < 0 and not result["cv_gain"] and not result["delta"].any()


def test_readout_z_accounts_for_shared_horizon_and_gaps():
    days = np.arange(42)
    gains = np.repeat([1.4, -.6], 21)
    assert LR._cluster_z(gains, days) > LR.Z_CRIT
    z = LR._cluster_z(gains, days, 21)
    assert 0 < z < LR.Z_CRIT
    # Direct Bartlett covariance oracle with a long gap and repeated dates.
    days = np.array([0, 0, 5, 8, 100000, 100009])
    gains = np.array([2., 0., 1., 3., -1., 4.])
    residual = gains - gains.mean()
    proximity = np.abs(days[:,None]-days)
    day_var = residual @ (proximity == 0) @ residual
    hac = residual @ np.maximum(0.,1. - proximity/21.) @ residual
    groups = np.unique(days // 21).size
    expected = gains.sum() / np.sqrt(max(day_var,hac)*groups/(groups-1))
    assert LR._cluster_z(gains,days,21) == pytest.approx(expected)


def test_ridge_report_uses_weight_device_and_collect_preserves_modes(device):
    net = torch.nn.Module()
    net.loc_own = OwnSignals(NetConfig(cat_vocab_sizes=(2,) * 5)).to(device)
    net.loc_own.eval()
    LR.collect(net, [])
    assert net.training and not net.loc_own.training
    with torch.no_grad():
        net.loc_own.own_weight[:, -1] = 2.
    result = LR.beta_table(net, [(0, 1)])
    assert result["loc_own"]["0,1"] == [2.] * len(net.loc_own.own_weight)


def test_single_scored_day_cannot_establish_a_day_clustered_ridge_gain():
    times = np.arange(60)
    x = np.sin(times)
    rows = {"asof": times, "q": times * 0, "r": x, "X": {"own": x[:, None]},
            "targets": [("own", None, "weight", False)]}
    fit = LR.fit(rows)["own"]
    assert fit["forward_rows"] > 0 and min(fit["cv_mse"].values()) < fit["base_mse"]
    assert fit["cv_z"] == 0 and not fit["cv_gain"]


def test_guarded_holdout_cannot_split_simultaneous_issues():
    dates = np.repeat([0, 1, 2], [4, 8, 4])
    forecasts = np.zeros((len(dates), 1))
    outcomes = np.ones(len(dates))
    _, report = fit_offsets_guarded([.5], forecasts, outcomes, dates, minimum_rows=4, holdout=.5)
    k = report["fit_rows"]
    assert dates[k-1] < dates[k]
    with pytest.raises(CalibrationError, match="distinct"):
        fit_offsets_guarded([.5], forecasts, outcomes, dates*0, minimum_rows=4)


def test_admitted_offsets_are_the_offsets_whose_holdout_score_passed():
    dates = np.arange(12)
    forecasts = np.zeros((12, 1))
    y = np.r_[np.full(8, 10.), np.full(4, 2.6)]
    cal, report = fit_offsets_guarded([.5], forecasts, y, dates, block_ns=1, minimum_rows=4)
    assert report["admitted"]
    actual = mean_pinball_loss([.5], cal.apply([.5], forecasts[8:]), y[8:])
    assert actual == report["check_pinball_offsets_bps"] < report["check_pinball_none_bps"]


def test_guarded_offsets_purge_labels_published_at_or_after_holdout_start():
    dates = np.arange(12, dtype=np.int64)
    available = np.maximum(dates + 1, 8)
    available[:3] = 7
    order = np.arange(11, -1, -1)
    cal, report = fit_offsets_guarded([.5], np.zeros((12, 1)), np.ones(12), dates[order],
                                      label_available=available[order], minimum_rows=4, block_ns=1)
    assert (report["fit_rows"], report["purged_rows"], report["check_rows"]) == (3, 5, 4)
    assert report["checked_from_asof"] == 8
    with pytest.raises(CalibrationError, match="no mature"):
        fit_offsets_guarded([.5], np.zeros((12, 1)), np.ones(12), dates,
                            label_available=np.maximum(dates, 8), minimum_rows=4)


@pytest.mark.parametrize("power", [0., 2.])
def test_half_precision_horizon_mean_and_gradients(power, device):
    loss = torch.full((2, 2), 40000., dtype=torch.float16, device=device, requires_grad=True)
    valid = torch.tensor([[True, True], [False, True]], device=device)
    q = torch.tensor([[[0, 512], [0, 1024]]] * 2, device=device)
    result = horizon_loss_mean(loss, valid, q, power)
    result.backward()
    weights = q[..., 1].double().pow(-power) * valid
    assert result.item() == pytest.approx(40000.)
    torch.testing.assert_close(loss.grad, (weights / weights.sum()).half())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm RNG required")
def test_optional_experts_leave_gpu_random_stream_untouched():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        before = torch.cuda.get_rng_state().clone()
        RegimeExperts(seed=987)
        assert torch.equal(before, torch.cuda.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_termstructure_finite_half_lives_have_finite_limiting_basis(dtype, device):
    q = torch.tensor([[0., 1.], [0., 21.], [1., 21.]], dtype=dtype, device=device)
    basis = termstruct_basis(q, (5e-324, 1e300))
    torch.testing.assert_close(basis[:, 1], q.new_tensor([1., 1./21, 0.]))
    torch.testing.assert_close(basis[:, 2], q.new_ones(3))


def test_finite_representable_pinball_at_opposite_ends_of_float64():
    maximum = np.finfo(np.float64).max
    forecasts = np.array([[-maximum], [maximum]])
    assert mean_pinball_loss([.5], forecasts, [maximum, -maximum]) == maximum


def test_409_peer_percentile_selects_same_peer_and_gradient_in_half_precision(device):
    peers = torch.arange(409, dtype=torch.float16, device=device).reshape(1, -1).requires_grad_()
    result = masked_order_stat(peers, torch.ones_like(peers, dtype=torch.bool), "p90")
    assert result.item() == 368  # ceil(.9 * 409) = 369, indexed from one
    result.backward()
    assert peers.grad.nonzero().tolist() == [[0, 368]]


@pytest.mark.parametrize("field,value", [("mu_bound", np.inf), ("sigma_term_clip", np.inf),
                                         ("gate_bias_init", np.nan), ("pair_shrinkage", np.inf)])
def test_invalid_core_coefficients_rejected_before_network_construction(field, value):
    cfg = NetConfig(cat_vocab_sizes=(2,) * 5)
    with pytest.raises(ValueError, match=field):
        cfg.replace(**{field: value}).validate()


@pytest.mark.parametrize("dtype,width", [(torch.float16, 1e-5), (torch.float16, 1e-6),
                                          (torch.bfloat16, 1e-36), (torch.float64, 1e-309)])
def test_crps_one_standard_deviation_gradient_keeps_its_units(device, dtype, width):
    # At y=mu+sigma the location and scale derivatives do not depend on sigma.
    mu = torch.zeros(1, 1, dtype=dtype, device=device, requires_grad=True)
    sigma = torch.full_like(mu, width, requires_grad=True)
    y = sigma.detach()[:, 0].clone().requires_grad_()
    score = dist.gmm_crps(torch.zeros_like(mu), mu, sigma, y)
    dmu, dsigma, dy = torch.autograd.grad(score.sum(), (mu, sigma, y))
    direction = math.erf(1 / math.sqrt(2))
    dispersion = math.sqrt(2 / math.pi) * math.exp(-.5) - 1 / math.sqrt(math.pi)
    assert dmu.item() == pytest.approx(torch.full_like(mu, -direction).item(), rel=1e-12)
    assert dsigma.item() == pytest.approx(torch.full_like(sigma, dispersion).item(), rel=1e-10)
    assert dy.item() == -dmu.item()
    assert score.item() == pytest.approx(torch.full_like(y, y.item() * (direction + dispersion)).item(),
                                         rel=1e-10, abs=0.)


def test_guard_compares_offsets_to_the_served_zero_offset_forecast():
    levels = [.2, .8]
    forecasts = np.repeat([[-3., 4.], [0., -3.]], [16, 8], axis=0)
    realised = np.repeat([-2., 1.], [16, 8])
    cal, report = fit_offsets_guarded(levels, forecasts, realised, np.arange(24),
                                      block_ns=1, minimum_rows=8)
    baseline = mean_pinball_loss(levels, np.sort(forecasts[16:], axis=1), realised[16:])
    assert report["check_pinball_none_bps"] == baseline
    assert report["check_pinball_offsets_bps"] > baseline and not report["admitted"]
    np.testing.assert_array_equal(cal.apply(levels, forecasts[16:]), np.sort(forecasts[16:], axis=1))


def test_half_crps_with_cached_weights_matches_wide_mixture_and_masks_gradients(device):
    logits = torch.tensor([[.2, -1., -torch.inf]], dtype=torch.float16, device=device, requires_grad=True)
    mu = logits.new_tensor([[2e-5, -3e-5, torch.nan]]).requires_grad_()
    sigma = logits.new_tensor([[1e-5, 7e-6, torch.nan]]).requires_grad_()
    y = logits.new_tensor([2.7e-5]).requires_grad_()
    inputs = (logits, mu, sigma, y)
    w = logits.softmax(-1)
    score = dist.gmm_crps(*inputs, _w=w)
    reference = dist.gmm_crps(*(t.double() for t in inputs), _w=w.double())
    torch.testing.assert_close(score, reference.half(), rtol=0., atol=0.)
    actual = torch.autograd.grad(score.sum(), inputs, retain_graph=True)
    expected = torch.autograd.grad(reference.sum(), inputs)
    for g, ref in zip(actual, expected):
        torch.testing.assert_close(g, ref, rtol=1e-3, atol=0.)
    for g in actual[:3]:
        assert g[0, -1] == 0
