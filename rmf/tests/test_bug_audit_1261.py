"""1.26.1: regression tests of the verified bug-audit findings (each failed before its fix). Short tests."""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="module")
def store():
    from test_latvora_v2 import DAY, make_async_bars
    from rmf.bars import validate_bars
    from rmf.ids import MetaTable
    from rmf.store import Store
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name="audit1261")


def _stop_at(step):
    from rmf import controls as CTL

    def hook(s):
        if s == step:
            raise CTL.TrainingStopped("stop", resumable=True)
    return hook


# BUG-01: a probe on a step-checkpoint step is in that checkpoint; stop + resume is bit-equal and finalize does not fail
def test_probe_before_step_checkpoint_and_resume(store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import controls as CTL, trainer
    kw = dict(train__eval_every_fraction=0.34, train__ckpt_every_steps=1)
    res = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "a", device="cpu", weights=WEIGHTS,
                        store=store)
    st = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["state"]
    for entry in res["history"]:
        probes = [p["selection_score"] for p in st["sub_evals"] if p["epoch"] == entry["epoch"]]
        assert entry["best_probe_score"] == min(probes)
    spe = st["step"] // 2
    for k, probe in enumerate(st["sub_evals"][:1] + [s for s in st["sub_evals"] if s["epoch"] == 2][:1]):
        stop = (probe["epoch"] - 1) * spe + probe["step_in_epoch"]
        out = tmp_path / f"b{k}"
        with pytest.raises(CTL.TrainingStopped):
            trainer.train(_train_cfg(mode="self", epochs=2, **kw), out, device="cpu", weights=WEIGHTS, store=store,
                          hooks={"step_end": _stop_at(stop)})
        assert torch.load(out / "last.pt", weights_only=False)["state"]["sub_evals"][-1] == probe
        rb = trainer.train(_train_cfg(mode="self", epochs=2, **kw), out, device="cpu", weights=WEIGHTS, store=store,
                           resume=True)
        assert rb["model_id"] == res["model_id"]


# BUG-06: with train.accum_steps a step checkpoint is written only at a completed update
def test_accum_step_checkpoints_at_update_boundaries(store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    seen = []
    out = tmp_path / "acc"

    def hook(step):
        p = out / "last.pt"
        if p.exists():
            mid = torch.load(p, weights_only=False)["state"].get("mid")
            if mid is not None:
                seen.append(int(mid["step_in_epoch"]))
    trainer.train(_train_cfg(mode="self", epochs=1, train__accum_steps=2, train__ckpt_every_steps=1), out,
                  device="cpu", weights=WEIGHTS, store=store, hooks={"step_end": hook})
    assert seen and all(s % 2 == 0 for s in seen)


# BUG-02 / BUG-08: zero-output opt-in heads keep the parent's mixture; skew_mod loads as a new block
def test_zero_init_heads_keep_parent_mean_and_skew_loads_from_parent():
    from test_size_keys import build, ncfg_of, randomise
    from rmf.models.net import load_parent_tensors
    from rmf.synthetic import random_batch
    base = randomise(build(ncfg_of()), 3, 0.3).eval()
    tb = random_batch(base.cfg, 64, 16, 3, seed=2)
    with torch.no_grad():
        o0 = base(tb)
    for flag in ("net.conditional_skew=true", "net.regime_head=true"):
        ch = build(ncfg_of(flag)).eval()
        load_parent_tensors(ch, base.state_dict())
        with torch.no_grad():
            o1 = ch(tb)
        for k in ("mu", "sigma", "scale_mult"):
            assert torch.allclose(o0[k], o1[k], atol=2e-6), (flag, k)


def test_sizing_refuses_blocks_without_closed_form():
    from rmf import sizing
    for key in ("conditional_skew", "path_signature_scale", "variance_persistence"):
        with pytest.raises(sizing.SizingError):
            sizing.net_parts({"family": "D", "head_shape": "pooled", key: True}, {"n_features": 4, "n_q": 2})


# BUG-03: DoRA on a zero-initialised Linear trains (plain LoRA rows), non-zero rows keep the DoRA factor
def test_dora_zero_rows_have_gradients():
    from rmf.adapt_layers import LoRAHooks
    net = torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.Linear(3, 2))
    torch.nn.init.zeros_(net[1].weight)
    lo = LoRAHooks(net, rank=2, dora=True)
    for _, _, _, B in lo.mods:
        torch.nn.init.normal_(B, std=0.1)
    net(torch.randn(8, 5)).pow(2).sum().backward()
    _, _, A1, B1 = lo.mods[1]
    assert float(A1.grad.abs().sum()) > 0 and float(B1.grad.abs().sum()) > 0
    assert bool(lo.plain["1"].all()) and not bool(lo.plain["0"].any())


# BUG-04: no complement short at cost > 0; log thresholds; loss-side tail penalty
def test_sizing_short_gate_and_enrich_log_thresholds():
    from rmf.decision_sizing import size
    from rmf.forecast_extras import decide, enrich
    r = size(np.array([-0.01]), np.array([1e-4]), 0.003, np.array([0.24]), np.array([0.26]))
    assert float(r["fraction"][0]) == 0.0                              # formerly a full short (p0s = 0.74)
    r = size(np.array([-0.01]), np.array([1e-4]), 0.003, np.array([0.24]), np.array([0.26]),
             p0_short=np.array([0.6]), p1_short=np.array([0.7]))
    assert float(r["fraction"][0]) < 0.0
    r0 = size(np.array([-0.01]), np.array([1e-4]), 0.0, np.array([0.24]), np.array([0.26]))
    assert float(r0["fraction"][0]) < 0.0                              # cost 0: the complement is exact
    ex = enrich([1.0], [0.0], [0.02], cost=0.01)
    assert ex["p_up_after_cost"] == pytest.approx(1 - 0.5 * math.erfc(-math.log1p(0.01) / 0.02 / math.sqrt(2)), abs=1e-6)
    assert ex["expected_simple_return"] == pytest.approx(math.exp(0.0002) - 1, rel=1e-6)
    assert ex["es_lo"] < 0 < ex["es_hi"]
    d = decide(ex, 0.6, 0.7, cost=0.0, p0_short=0.1, p1_short=0.2)
    assert d["fraction"] >= 0.0


# BUG-05: multi-family layout the branch reads; time windows; the feed exists before the epoch-0 selection cache
def test_external_layout_and_time_windows():
    import pandas as pd
    from rmf.external_signals import FAMILIES, align, derive, stack
    from rmf.models.regime_head import ExternalBranch
    n = 4
    perp = align(np.arange(n), None, FAMILIES["perp"], max_staleness_s=1.0)           # no perp data: zeros, mask 0
    book = {"value": -np.ones((n, 4)), "mask": np.ones((n, 4)), "log_staleness": np.zeros((n, 4))}
    ext = torch.as_tensor(stack({"perp": perp, "book": book}), dtype=torch.float32)
    c = ext.shape[1] // 3
    assert torch.equal(ext[:, 7:11], torch.full((n, 4), -1.0)) and torch.equal(ext[:, c + 7:c + 11], torch.ones(n, 4))
    br = ExternalBranch(ext.shape[1])
    torch.nn.init.normal_(br.out.weight)
    mu, sg = torch.zeros(n, 1, 3), torch.ones(n, 1, 3)
    m2, _ = br(ext, mu, sg)
    assert float((m2 - mu).abs().sum()) > 0                                          # the book signal is not masked
    ts = (np.arange(30) * 8 * 3600 * 10**9).astype(np.int64)                         # 8-hourly funding
    raw = pd.DataFrame({"available_ts": ts, "funding": np.sin(np.arange(30.0)), "open_interest": np.exp(np.arange(30.0) / 10)})
    raw.loc[20:, "available_ts"] += 10 * 24 * 3600 * 10**9                           # a 10-day gap
    d = derive(raw, "perp")
    z24 = derive(raw.assign(funding=np.arange(30.0)), "perp")["funding_z24h"].to_numpy()
    assert np.isfinite(z24[3]) and np.isnan(d["oi_dlog"].to_numpy()[20])            # 3 rows per 24h; gap is not one step


def test_ext_feed_built_before_first_selection():
    import inspect
    from rmf import trainer
    src = inspect.getsource(trainer._open_fit)
    assert src.index("_ensure_ext_feed(r)") < src.index("_selection_score(")


# BUG-07: the SELF parent of every full-hybrid REL profile is the SELF profile (the 4h one used to be invalid)
@pytest.mark.parametrize("bar", (60, 900, 3600, 14400, 86400))
def test_self_base_config_matches_self_profile(bar):
    from test_profiles import SPLIT
    from rmf import profiles as P
    panel = [{"name": "N", "path": "store", "bar_seconds": bar}]
    rel = P.profile_config("REL", bar, panels=panel, split=SPLIT, extra=P.preset_overrides(P.FULL_HYBRID_PRESET, "REL", bar))
    own = P.profile_config("SELF", bar, panels=panel, split=SPLIT, extra=P.preset_overrides(P.FULL_HYBRID_PRESET, "SELF", bar))
    base = P.self_base_config(rel)
    # a REL config with a direction core keeps its core settings in the parent (self_base_config)
    core = rel["net"].get("dir_core", "none") != "none"
    skip = lambda sec, k: core and sec == "net" and k.startswith(("dir_core", "dir_temporal", "dir_horizon",  # noqa: E731
                                                                   "dir_isolated", "dir_impulse"))
    for sec in set(base) | set(own):
        if isinstance(own.get(sec), dict):
            assert ({k: v for k, v in base[sec].items() if not skip(sec, k)}
                    == {k: v for k, v in own[sec].items() if not skip(sec, k)}), sec


# BUG-09: corrupt NorMuon slots are refused at resume validation
def test_normuon_state_is_validated():
    from rmf import trainer
    from rmf.optim_muon import MuonHybrid, split_muon_groups
    net = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.Linear(32, 1))
    opt = MuonHybrid(split_muon_groups(net.parameters(), net), lr=1e-3, variant="normuon")
    net(torch.randn(4, 32)).sum().backward()
    opt.step()
    sd = opt.state_dict()
    trainer._validate_optimizer_state(net, opt, sd)
    sid = next(i for i, s in sd["state"].items() if "row_v" in s)
    sd["state"][sid]["row_v"] = -sd["state"][sid]["row_v"] - 1.0
    with pytest.raises(ValueError):
        trainer._validate_optimizer_state(net, opt, sd)


# BUG-11: opt-in outputs survive Prediction.to_dict
def test_prediction_to_dict_keeps_serving_and_sqf():
    from rmf import api
    src = Path(api.__file__).read_text(encoding="utf-8")
    assert 'for k in ("serving", "sqf_quantiles")' in src


# BUG-12: trapezoid weights
def test_corp_crps_trapezoid():
    from rmf.isotonic import corp_crps
    out = corp_crps(np.array([[0.5, 0.5]]), np.array([2.0]), [0.0, 1.0])
    assert out["score"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        corp_crps(np.array([[0.5, 0.5]]), np.array([2.0]), [1.0, 0.0])


# BUG-13: NaN PITs refused; a red cell re-arms after the callback
def test_sidecar_nan_and_red_rearm():
    from rmf.online_calibration import OnlinePITTransport
    from rmf.online_sidecar import OnlineCalibrationSidecar, PITEProcess
    with pytest.raises(ValueError):
        PITEProcess().update(float("nan"))
    with pytest.raises(ValueError):
        OnlinePITTransport().update(float("nan"))
    calls = []
    sc = OnlineCalibrationSidecar(on_red_callback=lambda k, kind: calls.append(k))
    with pytest.raises(ValueError):
        sc.record(1, 1, float("nan"), 0)
    for t in range(400):
        sc.record(1, 1, 0.999, t)
    sc.advance(400)
    for t in range(400, 420):
        sc.record(1, 1, 0.5, t)
    sc.advance(420)
    for t in range(420, 820):
        sc.record(1, 1, 0.001, t)
    sc.advance(820)
    assert len(calls) >= 2


# BUG-14: leave-one-peer-out masks ctx_valid (the mask the network reads) and works on reduced batches
def test_leave_one_peer_out_masks():
    from rmf.attribution import leave_one_peer_out
    seen = []

    def fwd(b):
        seen.append(b["ctx_valid"].clone())
        v = b["ctx_valid"].float().sum(1, keepdim=True)
        return {"logits": torch.zeros(2, 1, 1), "mu": v.unsqueeze(-1), "sigma": torch.ones(2, 1, 1),
                "scale_mult": torch.ones(2, 1)}
    rows = leave_one_peer_out(None, {"ctx_valid": torch.ones(2, 3, dtype=torch.bool)}, [1], forward=fwd)
    assert not bool(seen[-1][:, 1].any()) and rows[0]["d_mean"] != 0.0


# BUG-15: point-mass / empty components and RevIN padding
def test_uncertainty_and_revin_edges():
    from rmf.adapt_layers import CausalRevIN
    from rmf.uncertainty import decompose
    mem = [(np.array([[1.0, 0.0]]), np.array([[0.0, 5.0]]), np.array([[1.0, 0.0]]))] * 2
    assert all(np.isfinite(np.asarray(v)).all() for v in decompose(mem).values())
    rv = CausalRevIN(1)
    x = torch.tensor([[[0.0], [0.0], [1.0], [3.0]]])
    mask = torch.tensor([[False, False, True, True]])
    z = rv(x, mask=mask)
    assert float(rv._m) == pytest.approx(2.0) and float(z[0, 0, 0]) == 0.0
    assert torch.allclose(rv.inverse(rv(x)), x, atol=1e-5)


# BUG-16: single cluster, short GW input, tied PBO
def test_stat_tests_edges():
    from rmf.stat_tests import diebold_mariano, giacomini_white, pbo
    r = diebold_mariano(np.ones(10), np.zeros(10), blocks=np.zeros(10))
    assert r["p_value"] == 1.0
    with pytest.raises(ValueError):
        giacomini_white(np.ones(2), np.zeros(2), h=2)
    assert pbo(np.ones((16, 3)), n_splits=4)["pbo"] == pytest.approx(0.5)


# extra: a ladder level that returns None does not crash the serving gate
def test_serve_ladder_survives_non_mapping():
    from rmf.health import serve
    r = serve([("bad", lambda: None), ("ok", lambda: {"sigma": [1.0]})])
    assert r["status"] == "OK" and r["level"] == "ok" and r["attempts"][0]["failed"][0].startswith("not_a_mapping")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("missing_tail", [False, True])
def test_short_accumulation_group_keeps_the_single_mature_gradient(store, tmp_path, monkeypatch, missing_tail, device):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    # One or two microbatches, only the first has a mature target. Compare the
    # gradient before clipping/Adam; Adam's normalization could conceal a wrong divisor.
    cfg = _train_cfg(mode="self", epochs=1, data__batch=16, device__name=device,
                     train__anchor_max_rows=32 if missing_tail else 16)
    end = trainer.iso_to_ns(cfg["split"]["train_end"])
    build, clip = trainer.build_batch, trainer.clip_grad_norm_stable_
    calls, grads = [], []
    def batch(*args, **kw):
        b = build(*args, **kw)
        if kw.get("exit_before_ns") == end:
            if calls and missing_tail:
                b["y_valid"] = np.zeros_like(b["y_valid"])
            calls.append(1)
        return b
    def observe(ps, norm, **kw):
        ps = list(ps)
        grads.append(torch.cat([p.grad.detach().flatten() for p in ps if p.grad is not None]).clone())
        return clip(ps, norm, **kw)
    monkeypatch.setattr(trainer, "build_batch", batch)
    monkeypatch.setattr(trainer, "clip_grad_norm_stable_", observe)
    for accum in (1, 4):
        cfg["train"]["accum_steps"] = accum
        calls.clear()
        trainer.train(cfg, tmp_path / str(accum), device=device, weights=WEIGHTS, store=store)
    assert len(grads) == 2
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm training path")
def test_accum_rejects_an_invalid_mature_prediction_before_stepping(store, tmp_path, monkeypatch):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    original = trainer.loss_inputs
    def invalid(*args, **kwargs):
        *terms, ok = original(*args, **kwargs)
        return (*terms, torch.zeros_like(ok))
    monkeypatch.setattr(trainer, "loss_inputs", invalid)
    cfg = _train_cfg(mode="self", epochs=1, device__name="cuda", train__accum_steps=4, train__anchor_max_rows=48)
    with pytest.raises(trainer.TrainingPredictionError, match="mature label"):
        trainer.train(cfg, tmp_path, device="cuda", weights=WEIGHTS, store=store)
