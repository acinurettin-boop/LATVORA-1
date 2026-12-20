"""Directional head limits and training/inference parity for the fitted priors."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_dir_core import _batch, _net, rel_world, SU  # noqa: F401
from test_direction_prior_contract import _tiny
from rmf.models.dir_extras import fit_lag_prior, lag_features, fit_xs_reversal, ReturnDrift


@pytest.mark.parametrize("shift", [-1e6, 1e6, -.05, .05, 0.])
def test_direct_direction_shift_keeps_unit_law(rel_world, shift):
    net = _net(rel_world, mode="self", head_shape="pooled", dir_core="dual_stream",
               dir_core_loc_bound=0., **SU).eval()
    batch = _batch(rel_world, net, n=4)
    with torch.no_grad():
        before = net(batch)
        hook = net.dir_core.register_forward_hook(lambda m, inp, out: (torch.full_like(out[0], shift), None))
        after = net(batch)
        hook.remove()
    mu, sigma = after["mu"], after["sigma"]
    w = after["logits"].softmax(-1)
    mean = (w * mu).sum(-1, keepdim=True)
    assert (mean.abs() <= net.cfg.mu_bound + 2e-6).all()
    torch.testing.assert_close((w * (sigma.square() + (mu - mean).square())).sum(-1), torch.ones_like(mean[..., 0]))
    for k in ("logits", "sigma", "scale_mult"):
        assert torch.equal(after[k], before[k])
    if abs(shift) < net.cfg.mu_bound:
        assert torch.equal(mu, before["mu"] + shift)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_lag_bad_bar_is_neutral_not_a_poisoned_prefix(value):
    prep = _tiny(170)
    ps = prep.streams["s"]
    ps.X[:, 0] = np.sin(np.arange(170))
    ps.X[30, 0] = 0.
    clean = fit_lag_prior(prep, ["s"], 0, 170*10**9)
    x = torch.tensor(ps.X[21:45, 0])[None, :]
    mask = torch.ones_like(x, dtype=torch.bool)
    expected = lag_features(x, mask)
    x[0, 9] = value
    ps.X[30, 0] = value
    assert np.any(clean)
    np.testing.assert_array_equal(fit_lag_prior(prep, ["s"], 0, 170*10**9), clean)
    torch.testing.assert_close(lag_features(x, mask), expected, rtol=0, atol=0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_xs_ridge_matches_inference_with_nonfinite_inputs(value, monkeypatch):
    from rmf import sampler
    from dataclasses import make_dataclass
    cfg = make_dataclass("Cfg", ["xs_stat_names"])(("ret",))
    prep = _tiny(130)
    panel = SimpleNamespace(target_streams=["s"])
    own = prep.streams["s"].X
    market = np.sin(np.arange(len(own)))[:, None]
    monkeypatch.setattr(sampler, "xs_rows", lambda p, a, c, items: (market[[j for _, j, _ in items]], None, None))
    args = prep, panel, cfg, None, 0, 130*10**9
    own[10, 0] = market[25, 0] = 0.
    ref = fit_xs_reversal(*args)
    own[10, 0] = market[25, 0] = value
    assert np.any(ref)
    np.testing.assert_array_equal(fit_xs_reversal(*args), ref)


def test_return_drift_skips_missing_horizons_in_reference_and_backward():
    mod = ReturnDrift()
    h = torch.tensor([[float("nan"), float("inf"), 4., 9.]])
    scale = torch.tensor([[.02, .04, .08, .15]])
    out = mod(scale, torch.ones_like(scale), h)
    assert mod.ref.item() == pytest.approx(.04)
    out.sum().backward()
    assert torch.isfinite(out).all() and all(torch.isfinite(p.grad).all() for p in mod.parameters())


@pytest.mark.parametrize("name", ["flat_local", "flat_delayed", "preserve_zero_prob"])
def test_incompatible_flat_maps_fail_before_training(name):
    from rmf.config import ConfigError, load_config
    opts = ["calibration.method=conformal_quantile", "calibration.issued_flat_pit=true",
            "calibration.flat_residual=true", f"calibration.{name}=true"]
    with pytest.raises(ConfigError, match="flat_residual"):
        load_config(overrides=opts)
    load_config(overrides=opts[:-1])


def test_crash_tail_replay_is_independent_of_class_defaults(monkeypatch):
    from rmf.models.net import NetConfig
    from rmf.models.tailguard import CrashTail
    from test_size_keys import ncfg_of, build
    from rmf import trainer
    from rmf.ids import CATEGORY_FIELDS
    initial = ncfg_of("net.crash_tail=true", "net.crash_tail_gate_gain=32")
    meta = SimpleNamespace(vocab={k: [] for k in CATEGORY_FIELDS})
    cfg = trainer.net_config_from(initial.to_dict(), meta, initial.n_features, initial.n_q)
    model = build(cfg)
    x = torch.tensor([[[.4, .6]]])
    args = (x.log(), x, x, torch.ones(1, 6), torch.tensor([-.5]), torch.tensor([[[0., 5.]]]))
    before = model.crash_mod(*args)
    old = cfg.to_dict()
    old.pop("crash_tail_spec", None)
    monkeypatch.setattr(CrashTail, "GAIN", 16.)
    monkeypatch.setattr(CrashTail, "PI_MAX", .6)
    for hdr in (old, cfg.to_dict()):
        restored = build(NetConfig.from_dict(hdr))
        restored.load_state_dict(model.state_dict())
        for expected, actual in zip(before, restored.crash_mod(*args)):
            assert torch.equal(expected, actual)
    assert "crash_tail_spec" in cfg.to_dict()
    assert "crash_tail_spec" not in NetConfig.from_dict(old).to_dict()
    with pytest.raises(ValueError, match="crash_tail"):
        NetConfig.from_dict(dict(old, crash_tail_gate_gain=float("inf")))
    with pytest.raises(ValueError, match="crash_tail"):
        NetConfig.from_dict(dict(old, crash_tail_spec=[99.]))


def test_downside_scores_separate_flat_events_and_thresholds():
    from rmf.signal_significance import downside_diagnostics
    y = np.array([-1., -2., 0., 1., 2.])
    got = downside_diagnostics(y, [.9, .55, .98, .1, .2])
    assert got["auc_nonflat"] == 1.
    assert got["auc"] == pytest.approx(2 / 3)
    assert got["recall"] == 1. and got["recall_55"] == .5
    assert got["precision_55"] == .5 and got["flat_rate"] == .2
    assert downside_diagnostics([0., 0.], [.1, .2])["auc_nonflat"] is None


def test_time_support_limited_to_daily_rel_full_hybrid():
    from rmf import profiles
    for preset in ("full-hybrid", "dir_boost", "full-hybrid-multiscale", "core"):
        for variant in ("SELF", "REL"):
            for bar in (60, 300, 900, 3600, 14400, 86400):
                opts = profiles.preset_overrides(preset, variant, bar)
                enabled = (preset, variant, bar) == ("full-hybrid", "REL", 86400)
                assert opts.get("calibration.pit_support_horizons", []) == ([21] if enabled else [])
                if enabled:
                    assert opts["calibration.support_shrink"] == 8.
