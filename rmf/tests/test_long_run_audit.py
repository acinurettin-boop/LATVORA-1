"""Reproducers for the long-run audit. The tail reference is independent quadrature."""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from rmf import online_calibration as oc, trainer
from rmf.fast_crps import _gpd_tail_crps
from rmf.optim_muon import MuonHybrid


def integral(k, shape):
    # t=t0 exp(-r); split the indicator at the exact crossing. The final
    # exponentially small tail is below roundoff for these shapes.
    cross = math.log1p(k * shape) / shape if shape else k
    def term(r):
        t = .02 * math.exp(-r)
        q = -(math.expm1(shape * r) / shape if shape else r)
        return 2 * t * (float(-k < q) - t) * (q + k)
    return quad(term, 0., 100., points=[min(cross, 100.)], epsabs=1.e-14, epsrel=3.e-14)[0]


@pytest.mark.parametrize("k", [.01, 1., 20000., 40000., 100000.])
def test_gpd_tail_value_and_derivatives(k):
    xi = 5.e-5
    q, y, s, x = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (0., -k, 1., xi)]
    loss = _gpd_tail_crps(.02, q, y, s, x)
    assert float(loss.detach()) >= 0.
    assert loss.item() == pytest.approx(integral(k, xi), rel=1.e-9, abs=1.e-13)
    dq, dy, ds, dx = torch.autograd.grad(loss, [q, y, s, x])
    assert all(torch.isfinite(v) for v in (dq, dy, ds, dx))
    eps = 1.e-5
    # Differentiate the quadrature against the shape before summing the
    # large constant distance; otherwise subtracting two scores loses bits.
    def slope(z):
        return integral(z, xi)
    step = eps * max(k, 1.)
    dk = (slope(k + step) - slope(k - step)) / (2. * step)
    assert dq.item() == pytest.approx(dk, rel=1.e-6, abs=1.e-10)
    assert dy.item() == -dq.item()
    # Integrate the scale derivative directly. Subtracting k*dL/dk from
    # a ~4000 loss to estimate a ~.04 derivative amplifies roundoff.
    cross = math.log1p(k * xi) / xi
    def scale_derivative(r):
        t = .02 * math.exp(-r)
        return -2 * t * (float(r < cross) - t) * math.expm1(xi * r) / xi
    ds_ref = quad(scale_derivative, 0., 100., points=[min(cross, 100.)], epsabs=1.e-14)[0]
    assert ds.item() == pytest.approx(ds_ref, rel=1.e-6, abs=1.e-10)
    def grad(r):
        t = .02 * math.exp(-r)
        def phi(x):
            return math.expm1(x * r) / x
        return -2 * t * (float(r < cross) - t) * (phi(xi + eps) - phi(xi - eps)) / (2.*eps)
    dx_ref = quad(grad, 0., 100., points=[min(cross, 100.)], epsabs=1.e-14)[0]
    assert dx.item() == pytest.approx(dx_ref, rel=1.e-6, abs=1.e-12)


def test_joint_direction_version_is_pinned_on_resume(tmp_path):
    from test_trainer_options import WEIGHTS, release_cfg, daily_store
    cfg = release_cfg(epochs=3, train__dir_uw_joint=True, train__w_cosdir=.05, train__cosdir_mode="horizon")
    args = dict(device="cpu", weights=WEIGHTS, store=daily_store())
    trainer.train(cfg, tmp_path, hooks={"stop_after_epoch": 1}, **args)
    path = tmp_path / "last.pt"
    ck = torch.load(path, weights_only=True)
    assert ck.pop("joint_uw_version") == 1
    torch.save(ck, path)
    run = trainer.prepare_run(cfg, tmp_path, resume=True, **args)
    trainer.prepare_fit(run)
    assert run.joint_uw_version == 0
    ck["joint_uw_version"] = 42
    torch.save(ck, path)
    with pytest.raises(trainer.CheckpointError, match="joint_uw_version"):
        trainer.prepare_fit(trainer.prepare_run(cfg, tmp_path, resume=True, **args))


def test_joint_direction_user_weight_survives_at_equilibrium():
    grad = []
    for weight in (.05, .5):
        raw = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        s = torch.tensor(math.log(2.), dtype=torch.float64, requires_grad=True)
        value = trainer._joint_direction_loss(weight, raw, 2., s)
        dr, ds = torch.autograd.grad(value, [raw, s])
        assert ds.item() == pytest.approx(0., abs=1.e-14)
        grad.append(dr.item())
    assert grad[1] == pytest.approx(10 * grad[0])


def test_phase_uses_delay_and_cannot_share_an_unrelated_bank():
    a = np.arange(80)
    u = np.random.default_rng(11).uniform(size=a.size)
    h = np.ones_like(a)
    def run(**kw):
        return oc.replay_online_coverage(u, a, a + 2, h, method="multiqt_phase", **kw)
    assert run() == run(d=0) == run(d=np.zeros_like(a))
    delayed = run(d=h)
    same_delay = oc.replay_online_coverage(u, a, a + 2, h * 2, method="multiqt_phase")
    assert delayed == same_delay
    assert delayed["delay_memory"]["0"]["ratio"] == 2 * run()["delay_memory"]["0"]["ratio"]
    paired = run(d=a % 2)
    assert len(paired["delay_memory"]) == 2
    for bad in (-1, 1.1, np.nan, True, np.iinfo(np.int64).max, [1, 2]):
        with pytest.raises(ValueError):
            run(d=bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_muon_adamw_counter_stays_on_cpu_after_device_remap():
    p = torch.nn.Parameter(torch.ones(3, device="cuda"))
    opt = MuonHybrid([p], lr=.01)
    p.grad = torch.ones_like(p)
    opt.step()
    state = opt.state_dict()
    state["state"][0]["step"] = state["state"][0]["step"].to(p.device)
    opt.load_state_dict(state)
    assert opt.state[p]["step"].device.type == "cpu"
    opt.step()
    assert opt.state[p]["step"].item() == 2
    assert opt.state[p]["exp_avg"].device == p.device


@pytest.mark.parametrize("variant", ["SELF", "REL"])
@pytest.mark.parametrize("seconds", [60, 300, 900, 3600, 14400, 86400])
def test_zero_readouts_do_not_enter_muon(variant, seconds):
    from types import SimpleNamespace
    from rmf import profiles
    from rmf.ids import CATEGORY_FIELDS
    from rmf.models.net import Net, F_ALL
    from rmf.optim_muon import split_muon_groups
    from test_trainer_options import SPLIT

    cfg = profiles.profile_config(variant, seconds, panels=[dict(
        name="X", path="x", bar_seconds=seconds, target_streams=["A"], context_streams=["B"])],
        split=SPLIT, seed=11, extra=profiles.preset_overrides("full-hybrid", variant, seconds))
    meta = SimpleNamespace(vocab={key: [] for key in CATEGORY_FIELDS})
    net = Net(trainer.net_config_from(cfg["net"], meta, n_features=F_ALL), seed=11)
    groups = split_muon_groups(net.parameters(), net)
    muon = {id(p) for g in groups if g["muon"] for p in g["params"]}
    assert muon
    assert not [n for n, p in net.named_parameters() if id(p) in muon and not torch.count_nonzero(p)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("split", [False, True])
def test_device_rejects_inf_before_first_optimizer_update(tmp_path, split):
    from test_trainer_options import WEIGHTS, release_cfg, daily_store
    from rmf.gradient_clip import TrainingPredictionError

    cfg = release_cfg(epochs=1, train__w_rank=0., train__split_grad_clip=split,
                      device__name="cuda", train__deterministic=False)
    stepped = []
    def inject(r):
        original = r.net.forward
        r.opt.register_step_pre_hook(lambda *_: stepped.append(1))
        def faulty(batch, *args, **kwargs):
            out = original(batch, *args, **kwargs)
            if r.net.training:
                scale = out["scale_mult"]
                out["scale_mult"] = torch.where(batch["y_valid"], torch.full_like(scale, torch.inf), scale)
            return out
        r.net.forward = faulty
    with pytest.raises(TrainingPredictionError):
        trainer.train(cfg, tmp_path / "invalid", device="cuda", weights=WEIGHTS,
                      store=daily_store(), hooks={"fit_start": inject})
    assert not stepped
    assert not (tmp_path / "invalid" / "model.rmf").exists()


def test_online_phase_report_uses_both_query_coordinates():
    n = 50
    from rmf.config import load_config
    cfg = load_config(overrides=["calibration.online_method=multiqt_phase"])
    z = np.random.default_rng(11).normal(size=n)
    rows = dict(z=z, w=np.ones((n, 1)), mu=np.zeros((n, 1)), sigma=np.ones((n, 1)),
                d=np.ones(n, int), h=np.ones(n, int), asof=np.arange(n), label_avail=np.arange(n) + 2)
    result = trainer.online_coverage_report(rows, [(1, 1)], cfg["calibration"]["online_method"], [.8, .95])
    from scipy.special import ndtr
    check = oc.replay_online_coverage(ndtr(z), rows["asof"], rows["label_avail"],
                                     np.full(n, 2), method="multiqt_phase", targets=(.5, .8, .95))
    assert result["cells"]["1,1"]["online"] == {t: check["coverage_online"][t] for t in (.8, .95)}


def test_exposure_cosine_preserves_first_pass_and_warmup():
    for n, warmup in [(728, 100), (104, 100), (50, 100)]:
        old = trainer._lr_lambda(warmup, n * 16)
        new = trainer._lr_lambda(warmup, n * 16, "exposure_cosine", epoch_steps=n)
        for step in range(16 * n + 1):
            assert new(step) == old(step) / (1. + 3. * max(0., step - max(n, warmup)) / n)
        assert new(max(n, warmup) + n) == old(max(n, warmup) + n) / 4.


def test_exposure_resume_keeps_update_clock(tmp_path):
    from test_trainer_options import WEIGHTS, release_cfg, daily_store
    args = dict(device="cpu", weights=WEIGHTS, store=daily_store())
    cfg = release_cfg(epochs=4, train__lr_schedule="exposure_cosine", train__plateau_lr_patience=1,
                      train__accum_steps=2, train__warmup_steps=2)
    full = trainer.train(cfg, tmp_path / "full", **args)
    trainer.train(cfg, tmp_path / "part", hooks={"stop_after_epoch": 2}, **args)
    after = trainer.train(cfg, tmp_path / "part", resume=True, **args)
    assert full["model_id"] == after["model_id"]
    for key in ("train_loss", "selection_score", "lr", "next_lr"):
        assert [x[key] for x in full["history"]] == [x[key] for x in after["history"]]
