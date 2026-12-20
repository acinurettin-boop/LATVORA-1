"""1.26.2: regression tests of the second bug scan (each failed before its fix). Short tests."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no GPU"))])
def test_direction_bce_retains_the_extreme_wrong_sign_gradient(device):
    from rmf.trainer import _direction_bce
    from scipy.special import log_ndtr
    m = torch.tensor([[-.6, 0.], [.6, 0.], [.6, 0.]], device=device, requires_grad=True)
    logits = torch.tensor([[0., -torch.inf]] * 3, device=device, requires_grad=True)
    scale = torch.full_like(m, .1, requires_grad=True)
    loss = _direction_bce(logits, m, scale, torch.tensor([1., -1., 0.], device=device))
    loss.sum().backward()
    np.testing.assert_allclose(loss.detach().cpu().numpy(), -log_ndtr(-6), rtol=2e-6)
    hazard = math.exp(-18 - log_ndtr(-6)) / math.sqrt(2*math.pi)
    np.testing.assert_allclose(m.grad.cpu().numpy()[:, 0], np.array([-1,1,1]) * hazard * 10, rtol=5e-6)
    assert scale.grad is None and not m.grad[:, 1].any() and torch.isfinite(logits.grad).all()
    logit = torch.tensor([[0., -1., -torch.inf]], device=device, requires_grad=True)
    loc = torch.tensor([[-1., -1., 0.]], device=device, requires_grad=True)
    floor = torch.full_like(loc, 2.**-16)
    rare = _direction_bce(logit, loc, floor, loc.new_ones(1))
    rare.backward()
    assert rare.item() == pytest.approx(-log_ndtr(-65536.), rel=1e-6)
    assert loc.grad.sum().item() == pytest.approx(-2.**32, rel=1e-6)
    assert logit.grad.abs().max().item() < 1e-6


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no GPU"))])
def test_direction_bce_resolves_neighbouring_tail_components(device):
    from rmf.trainer import _direction_bce
    from scipy.special import log_ndtr, softmax
    loc = torch.tensor([[-10000., -10000. - 2.**-10, 1.], [-2e19, -2e19, 1.]],
                       device=device, requires_grad=True)
    logits = torch.tensor([[0., 9.765625, -torch.inf]] * 2, device=device, requires_grad=True)
    loss = _direction_bce(logits, loc, torch.ones_like(loc), loc.new_ones(2))
    loss.sum().backward()
    t = loc.detach().double().cpu().numpy()
    weights = logits.detach().double().cpu().numpy()[0]
    posterior = softmax(weights + log_ndtr(t[0]))
    np.testing.assert_allclose(logits.grad[0].cpu().numpy(), softmax(weights)-posterior, atol=2e-6)
    np.testing.assert_allclose(loc.grad[0].cpu().numpy(), t[0]*posterior, atol=0., rtol=3e-6)
    assert torch.isfinite(loc.grad).all() and torch.isfinite(logits.grad).all()
    assert loss[1].item() == pytest.approx(-log_ndtr(t[1, 0]), rel=2e-6)
    assert loc.grad[1].sum().item() == pytest.approx(t[1, 0], rel=3e-6)
    assert logits.grad[1].abs().max().item() < 2e-6


def test_sam_restores_exact_parameters_even_when_second_pass_raises():
    from rmf.trainer import _sam_perturb
    p = torch.nn.Parameter(torch.tensor([1e-9, -2e-10]))
    before = p.detach().clone()
    p.grad = torch.ones_like(p)
    with pytest.raises(RuntimeError, match="second pass"):
        with _sam_perturb([p], .05):
            assert not torch.equal(p, before)
            raise RuntimeError("second pass")
    assert torch.equal(p, before)
    with _sam_perturb([p], .05):
        p.grad = None
        p.sum().backward()
    assert torch.equal(p, before) and torch.equal(p.grad, torch.ones_like(p))
    from rmf.adapt_layers import SAM
    sam = SAM([p], torch.optim.SGD([p], lr=0.))
    sam.first_step()
    sam.second_step()
    assert torch.equal(p, before)


def test_expected_drawdown_matches_brownian_closed_forms():
    from rmf.tailrisk import expected_drawdown
    one = np.array([1.0])
    assert float(expected_drawdown(one, np.array([0.0]), one)) == pytest.approx(math.sqrt(2 / math.pi), rel=2e-4)
    # strong downward drift: E[D] -> |m| + s^2 / (2 |m|) (formerly cut off at 8 sigma)
    assert float(expected_drawdown(one, np.array([-12.0]), one)) == pytest.approx(12.0 + 1 / 24, rel=1e-4)
    ref = float(expected_drawdown(one, np.array([0.5]), one, n=20000))
    assert float(expected_drawdown(one, np.array([0.5]), one)) == pytest.approx(ref, rel=2e-4)


@pytest.mark.parametrize("sam_rho", [0.0, 0.05])
def test_accumulation_group_stop_resumes_bit_equal(tmp_path, sam_rho):
    from test_latvora_v2 import DAY, WEIGHTS, _train_cfg, make_async_bars
    from rmf import controls as CTL, trainer
    from rmf.bars import validate_bars
    from rmf.ids import MetaTable
    from rmf.store import Store
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="scan1262")
    kw = dict(train__accum_steps=2, train__ckpt_every_steps=2, train__sam_rho=sam_rho)
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)

    def stop(s):
        if s == 5:                                   # inside the third accumulation group of epoch 1
            raise CTL.TrainingStopped("stop", resumable=True)
    with pytest.raises(CTL.TrainingStopped):
        trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "b", device="cpu", weights=WEIGHTS,
                      store=store, hooks={"step_end": stop})
    last = tmp_path / "b" / "last.pt"
    checkpoint = trainer.read_checkpoint(last)
    assert "acc_grads" in checkpoint["state"]["mid"]
    assert trainer.checkpoint_problem(checkpoint) is None
    rng = {k: v for k, v in checkpoint["rng"].items() if k != "cuda"}
    assert trainer.checkpoint_problem({**checkpoint, "rng": rng})
    broken = {**checkpoint, "state": dict(checkpoint["state"])}
    mid = checkpoint["state"]["mid"]
    broken["state"]["mid"] = {**mid, "acc_grads": [None] * len(mid["acc_grads"])}
    torch.save(broken, last)
    with pytest.raises(trainer.CheckpointError, match="acc_grads"):
        trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "b", device="cpu", weights=WEIGHTS,
                      store=store, resume=True)
    torch.save(checkpoint, last)
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "b", device="cpu", weights=WEIGHTS,
                  store=store, resume=True)
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_scale_drift_bets_are_fair_and_positive():
    from scipy import integrate, stats
    from rmf.online_sidecar import LevelScaleDrift as L
    cap, mean, div = L.Z2_CAP, L.Z2_CAP_MEAN, L.SCALE_DIV
    em = integrate.quad(lambda x: x * stats.chi2.pdf(x, 1), 0, cap)[0] + cap * stats.chi2.sf(cap, 1)
    assert mean == pytest.approx(em, abs=1e-12)
    for lam in L.LAM:                                  # E[bet] = 1 exactly and every bet > 0 on [0, cap]
        assert 1 + lam * (min(0.0, cap) - mean) / div > 0 and 1 + lam * (cap - mean) / div > 0


def test_sidecar_refuses_lookahead_per_cell_and_keeps_legacy_time_unknown():
    import json
    from types import SimpleNamespace
    from rmf.forecast_extras import apply_serving
    from rmf.online_sidecar import OnlineCalibrationSidecar
    side = OnlineCalibrationSidecar(method="conformal_pid")
    side.level(0, 3)
    assert "NaN" not in side.to_json()
    side = OnlineCalibrationSidecar.from_json(side.to_json())
    side.record(0, 1, .93, 200)
    side.advance(200)
    side.advance(999)
    restored = OnlineCalibrationSidecar.from_json(side.to_json())
    def output(obj, h, t):
        f = SimpleNamespace(weights=[1.], loc=[0.], scale=[.01], d=0, h=h, asof=t, last_target_event_time=t)
        p = SimpleNamespace(forecast=f, numbers={"interval": {"lower_bps": -20., "upper_bps": 20.},
                                                "median_return_bps": 0.})
        apply_serving([p], sidecar=obj, apply_online=True, enrich_risk=False)
        return p.numbers["serving"]
    for obj in (side, restored):
        past = output(obj, 1, 100)
        assert past["online_unavailable"] == "future_labels"
        assert not {"online_level", "online_quantiles", "drift_status"}.intersection(past)
        assert "online_quantiles" in output(obj, 1, 200)
        assert "online_quantiles" in output(obj, 3, 100)
    old = json.loads(side.to_json())
    del old["last_label_at"]
    legacy = OnlineCalibrationSidecar.from_json(json.dumps(old))
    assert output(legacy, 1, 1000)["online_unavailable"] == "unknown_label_time"


def test_sidecar_extreme_drift_does_not_overflow_before_recording_the_clock():
    from rmf.online_sidecar import OnlineCalibrationSidecar
    side = OnlineCalibrationSidecar()
    for i in range(1300):
        side.record(0, 1, 1., i)
    assert side.advance(1300)["0,1"] == "red"
    assert side.last_label_at["0,1"] == 1299
    cell = side.cells["0,1"]
    assert cell.agaci.n == cell.eproc.n == 1300 and math.isfinite(cell.eproc.e_value())
    assert max(cell.eproc.log_m) > 800.


def test_sidecar_callback_failure_does_not_drop_the_rest_of_the_queue():
    from rmf.online_sidecar import OnlineCalibrationSidecar
    def fail(*args):
        raise RuntimeError("alarm failed")
    side = OnlineCalibrationSidecar(on_red_callback=fail)
    for i in range(30):
        side.record(1, 1, .999, i)
    with pytest.raises(RuntimeError, match="alarm failed"):
        side.advance(30)
    assert 0 < len(side.queue) < 30
    assert len(side.queue) + side.cells["1,1"].agaci.n == 30
    restored = OnlineCalibrationSidecar.from_json(side.to_json())
    restored.advance(30)
    assert not restored.queue and restored.cells["1,1"].agaci.n == 30


def test_sidecar_round_trip_keeps_drift_state():
    from rmf.online_sidecar import OnlineCalibrationSidecar
    rng = np.random.default_rng(0)
    a = OnlineCalibrationSidecar()
    for t, u in enumerate(rng.beta(2, 2, 300)):          # a too-wide law: the scale e-process builds up
        a.record(1, 1, float(u), t)
    a.advance(300)
    b = OnlineCalibrationSidecar.from_json(a.to_json())
    ca, cb = a.cells["1,1"], b.cells["1,1"]
    assert np.array_equal(ca.drift.log_scl, cb.drift.log_scl) and ca.drift.n == cb.drift.n
    for t, u in enumerate(rng.beta(2, 2, 200), start=300):
        a.record(1, 1, float(u), t)
        b.record(1, 1, float(u), t)
    assert a.advance(500) == b.advance(500) and ca.drift_kind == cb.drift_kind
    assert np.array_equal(ca.drift.log_scl, cb.drift.log_scl)
