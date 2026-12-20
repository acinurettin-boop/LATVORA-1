"""Independent references for distribution, causal replay and training regressions."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import ndtri

from rmf import calibration as C, dist as D
from rmf.external_signals import align, derive
from rmf.models.xs import XsTerm
from rmf.online_calibration import MultiQTCalibrator
from rmf.rank_loss import grpo_simpo_direction_loss
from rmf.trainer import online_coverage_report


@pytest.mark.parametrize("weight,limit", [("w_grpo_dir",10000),("w_cost_brier",5000)])
def test_negative_log_threshold_has_strict_cost_limit(weight, limit):
    from rmf.config import load_config, ConfigError
    load_config(overrides=[f"train.cost_bps={limit}"])
    with pytest.raises(ConfigError, match="cost_bps"):
        load_config(overrides=[f"train.cost_bps={limit}",f"train.{weight}=0.1"])


def test_direct_training_rejects_overlapping_splits():
    from rmf.config import ConfigError, load_defaults
    from rmf.trainer import _open_config
    cfg = load_defaults()
    cfg["device"]["name"] = "cpu"
    cfg["split"] = dict(train_start="2022-01-01T00:00:00Z", train_end="2022-04-01T00:00:00Z",
                        validation_start="2022-03-01T00:00:00Z", validation_end="2022-05-01T00:00:00Z")
    with pytest.raises(ConfigError, match="train_end"):
        _open_config(cfg, "cpu")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_zero_cost_flat_group_does_not_poison_other_groups(dtype):
    score = torch.zeros(6, dtype=dtype, requires_grad=True)
    y = torch.tensor([0., 0., 0., -.25, 0., .25], dtype=dtype)
    gid = torch.arange(6) // 3
    valid = torch.ones_like(gid, dtype=torch.bool)

    def evaluate(index):
        return grpo_simpo_direction_loss(score[index], y[index], gid[index], valid[index], 0., return_active=True)

    empty, active = evaluate(slice(3))
    assert not active and empty == 0.
    full, active = evaluate(slice(None))
    isolated, _ = evaluate(slice(3, None))
    assert active and full == isolated
    full.backward()
    assert torch.isfinite(score.grad).all() and not score.grad[:3].any() and score.grad[3:].abs().sum() > 0


@pytest.mark.parametrize("dtype,x,sd", [(torch.float32, 9e-10, 1e-10), (torch.float64, 1.1e-19, 1e-20)])
def test_narrow_secondary_gaussian_uses_its_own_residual(dtype, x, sd):
    loc = torch.tensor([[-1., x]], dtype=dtype, requires_grad=True)
    sig = torch.tensor([[3., sd]], dtype=dtype, requires_grad=True)
    logits = torch.zeros_like(loc)
    truth = torch.zeros(1, dtype=dtype)
    nll = D.gmm_nll(logits, loc, sig, truth)
    ref = -torch.logsumexp(torch.distributions.Normal(loc, sig).log_prob(truth[:, None])
                           + logits.log_softmax(-1), -1)
    torch.testing.assert_close(nll, ref)
    for a, b in zip(torch.autograd.grad(nll.sum(), (loc, sig)), torch.autograd.grad(ref.sum(), (loc, sig))):
        torch.testing.assert_close(a, b, rtol=1e-4 if dtype == torch.float32 else 1e-10, atol=1e-8)


def test_nll_unequal_mixture_scales_do_not_cancel_small_residual():
    loc = torch.tensor([[2.5388515, .00125086098]])
    sigma = torch.tensor([[.60090792, .00021508735]])
    logits = torch.zeros_like(loc)
    y = torch.zeros(1)
    expected = D.gmm_nll_np(logits.numpy(), loc.numpy(), sigma.numpy(), y.numpy())
    np.testing.assert_allclose(D.gmm_nll(logits, loc, sigma, y).numpy(), expected, rtol=2e-6)


def test_external_confirmation_cannot_wrap_into_past():
    t = np.iinfo(np.int64).max
    df = pd.DataFrame({"available_ts": [t-60*10**9, 0], "ssr": [7., 2.]})
    def at(x, delay):
        return align([x], df, ["ssr"], max_staleness_s=86400, confirm_delay_s=delay)
    result = at(1700000000000000000, 600.)
    assert not result["mask"].any() and not result["value"].any() and np.isfinite(result["log_staleness"]).all()
    last = align([1700000000000000000], df.iloc[:1], ["ssr"], max_staleness_s=86400, confirm_delay_s=600)
    assert not last["mask"].any() and np.isfinite(last["log_staleness"]).all()
    assert at(600*10**9, 600.)["value"][0,0] == 2.
    with pytest.raises(ValueError):
        at(0, -1.)
    df = pd.DataFrame({"available_ts": [np.iinfo(np.int64).min+1], "ssr":[1.]})
    assert not at(t, 0.)["mask"].any()


def test_absent_book_history_produces_empty_signal():
    assert derive(pd.DataFrame(columns=["available_ts", "bid_size_1", "ask_size_1"]), "book")["ofi"].empty


def test_cpu_xs_init_does_not_reset_other_devices(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: calls.append("read") or [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda value: calls.append("write"))
    before = torch.get_rng_state()
    XsTerm(3, 2, hidden=8)
    assert not calls and torch.equal(torch.get_rng_state(), before)


def test_inner_scale_retains_forward_brier_policy():
    t = np.arange(900)
    z = .6 + 2 * np.tile(ndtri((np.arange(100)+.5)/100), 9)
    w = np.ones((900, 1))
    args = (w, .2*w, w, z, t*0, t*0+1)
    base = C.fit_sigma_scale(*args, [(0, 1)], bounds=[.5, 3.], asof=t, label_avail=t+1,
                             min_rows=20, fit_span=[0, 901], forward_gate=True, forward_gate_brier_tol=0.)
    fit = C.fit_conformal_quantile(*args, t, [(0, 1)], base_cal=base, n_blocks=3, n_knots=41,
                                    min_rows=20, fit_span=[0, 901], label_avail=t+1, fit_fraction=2/3)
    assert base["knots"][0]["scale"] == 1.
    assert fit["knots"][0]["check_scale"] == 1.
    assert base["fit"]["forward_gate_brier_tol"] == 0.


@pytest.mark.parametrize("method", ["multiqt", "multiqt_phase"])
def test_multiqt_replay_uses_live_grid_and_reports_requested_levels(method):
    t = np.arange(87) * 2
    w = np.ones((len(t), 1))
    rows = dict(w=w, mu=w*0, sigma=w, z=np.full(len(t), ndtri(.8571)),
                d=t*0, h=t*0+1, asof=t, label_avail=t+1)
    stats = online_coverage_report(rows, [(0,1)], method, [.8])["cells"]["0,1"]
    tracker = MultiQTCalibrator()
    hits = []
    for _ in t:
        hits.append(abs(2*.8571-1) <= tracker.level(.8))
        tracker.update_weighted(.8571)
    assert stats["online"] == {.8: np.mean(hits)}
    rows.update(w=np.c_[w, w*0], mu=np.c_[w*0, w*np.nan], sigma=np.c_[w,w*np.nan])
    assert online_coverage_report(rows, [(0,1)], method, [.8])["cells"]["0,1"] == stats


def test_multiqt_exact_target_precedes_fuzzy_match():
    assert MultiQTCalibrator((.5,.8,.8000001,.95)).level(.8000001) == .8000001
