"""1.26.0: fixes of the 1.25.x opt-in code (empty-cohort direction loss, UW over GRPO, smooth skew half-sign, Muon
routing of zero-init / N-d tensors, empirical-Bayes linear_zero, regime balance offset). Short tests."""
from __future__ import annotations

import numpy as np
import torch


def test_skew_smooth_halfsign_and_legacy_load():
    from rmf.models.tailguard import ConditionalSkew, apply_conditional_skew
    lg = torch.zeros(1, 1, 2)
    m = torch.zeros(1, 1, 2, requires_grad=True)            # pure scale mixture: both components at the mean
    s = torch.tensor([[[0.5, 2.0]]])
    gam = torch.full((1, 1), 0.3, requires_grad=True)
    mu2, s2 = apply_conditional_skew(lg, m, s, gam)
    assert torch.isfinite(mu2).all() and torch.isfinite(s2).all()
    (mu2.sum() + s2.sum()).backward()
    assert torch.isfinite(m.grad).all() and torch.isfinite(gam.grad).all()
    sk = ConditionalSkew(6)
    old = {k: v for k, v in sk.state_dict().items() if k != "delay_w"}             # a 1.25.x state dict
    sk2 = ConditionalSkew(6)
    sk2.load_state_dict(old)
    assert float(sk2.delay_w) == 0.0
    r, q = torch.randn(3, 6), torch.full((3, 2), 6.0)
    assert torch.equal(sk2(r, q, torch.ones(3, 2)), torch.zeros(3, 2))


def test_muon_skips_declared_zero_init_and_nd_non_conv():
    from rmf.optim_muon import split_muon_groups

    class Blk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(32, 32)
            self.z = torch.nn.Linear(32, 32)
            self.heads = torch.nn.Parameter(torch.randn(4, 16, 32))
            self.conv = torch.nn.Conv1d(32, 32, 3)

        def zero_init_params(self):
            return [self.z.weight]
    net = torch.nn.Module()
    net.blk = Blk()
    mu = {id(p) for g in split_muon_groups(net.parameters(), net) if g["muon"] for p in g["params"]}
    assert mu == {id(net.blk.a.weight), id(net.blk.conv.weight)}


def test_linear_zero_eb_shrinkage_and_bounds():
    from rmf.decision import ExpectedReturnCalibration as E
    rng = np.random.default_rng(1)
    e = rng.normal(size=300)
    u = rng.normal(size=300) * 50
    u -= e * (e @ u) / (e @ e) - 0.3 * e                                              # OLS b = 0.3, t ~ 0.1
    assert E._fit("linear_zero", e, u)["b"] == 0.0                                    # |t| < 1.645: shrunk to 0
    b = E._fit("linear_zero", e, 0.8 * e + 0.05 * rng.normal(size=300))["b"]
    assert 0.75 < b <= 0.8                                                             # strong signal: kept
    assert E._fit("linear_zero", e, 9.0 * e)["b"] == 1.5                               # bounded
    assert E._fit("linear_zero", e * 1e-300, e * 1e300)["b"] == 1.5                    # no overflow
    assert E._fit("linear_zero", np.zeros(5), np.ones(5))["b"] == 0.0


def test_empty_cohort_direction_terms_send_nothing():
    from rmf.rank_loss import grpo_simpo_direction_loss
    sc = torch.randn(4, 1, requires_grad=True)
    gid = torch.arange(4).reshape(4, 1)                   # every row in its own cohort: no pair
    loss, on = grpo_simpo_direction_loss(sc, torch.randn(4, 1), gid, torch.ones(4, 1, dtype=torch.bool), 0.0027,
                                         return_active=True)
    assert not bool(on) and float(loss) == 0.0


def test_wsd_schedule_shape():
    from rmf.trainer import _lr_lambda
    f = _lr_lambda(10, 110, "wsd", 0.3)
    assert f(0) == 0.1 and f(9) == 1.0 and f(40) == 1.0 and 0.0 < f(60) < 1.0 and f(110) == 0.0
    c = _lr_lambda(10, 110)
    assert c(60) == 0.5 * (1 + np.cos(np.pi * 0.5))                     # cosine unchanged


def test_sub_epoch_probes_shock_weighting_and_resume(tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg, make_async_bars, DAY
    from rmf import trainer
    from rmf.bars import validate_bars
    from rmf.ids import MetaTable
    from rmf.store import Store
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(bars, MetaTable.from_dict(inst), name="v3")
    kw = dict(train__eval_every_fraction=0.34, train__loss_shock_huber_z=2.0, train__lr_schedule="wsd",
              train__ckpt_every_steps=2)
    res = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "a", device="cpu", weights=WEIGHTS,
                        store=store)
    ck = torch.load(tmp_path / "a" / "last.pt", weights_only=False)
    subs = ck["state"]["sub_evals"]
    assert {s["epoch"] for s in subs} == {1, 2} and all(0.0 < s["fraction"] < 1.0 for s in subs)
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "b", device="cpu", weights=WEIGHTS,
                  store=store, hooks={"stop_after_epoch": 1})
    rb = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "b", device="cpu", weights=WEIGHTS,
                       store=store, resume=True)
    assert rb["model_id"] == res["model_id"]
    assert torch.load(tmp_path / "b" / "last.pt", weights_only=False)["state"]["sub_evals"] == subs
    base = trainer.train(_train_cfg(mode="self", epochs=1), tmp_path / "c", device="cpu", weights=WEIGHTS, store=store)
    shock = trainer.train(_train_cfg(mode="self", epochs=1, train__loss_shock_huber_z=0.5), tmp_path / "d",
                          device="cpu", weights=WEIGHTS, store=store)
    assert base["model_id"] != shock["model_id"]
