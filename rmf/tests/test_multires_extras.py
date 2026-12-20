"""multi-resolution extensions (models/dir_extras.py): zero start, exact sign anti-symmetry, hash neutrality,
odd / even statistics, the learned realised measure at its uniform start, and short training runs of the new losses."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401  (fixture)

from rmf.models import dir_core as DC
from rmf.models import dir_extras as DX
from rmf.models.net import NetConfig
from rmf.trainer import batch_to_torch

DC_ON = dict(dir_core="dual_stream", dir_temporal_tcd=True, dir_odd_equivariant=True, dir_horizon_band=True,
             dir_core_experts=2, dir_core_srs=True)
NEW_DIR = dict(session_gap_decomp=True, long_dir_state=True, physical_time_basis=True, spectral_regime_feats=True,
               dir_core_vsn=True, dir_core_seq="slstm")
NEW_XS = dict(dir_xs_stats=True, dir_xs_registers=2, dir_xs_active_session=True)


def _perturb(module, seed=5, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)


def _toy(b=6, lp=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, lp, generator=g)
    obs = torch.rand(b, lp, generator=g) > 0.1
    x = torch.zeros(b, lp, 9)
    x[..., 0] = z
    x[..., 3] = 0.3 * torch.randn(b, lp, generator=g)
    x[..., 7] = (torch.rand(b, lp, generator=g) > 0.8).float()          # session breaks (even)
    q = torch.tensor([[0.0, 1.0], [0.0, 5.0], [1.0, 21.0]]).expand(b, 3, 2).contiguous()
    tq = torch.zeros(b, 5)
    tq[:, 2] = np.log(3600.0) / 16.0
    return dict(tgt_pair_z=z, tgt_pair_obs=obs, tgt_x=x, tgt_mask=obs, tgt_q=tq, queries=q)


def _flip(batch):
    out = dict(batch)
    out["tgt_pair_z"] = -batch["tgt_pair_z"]
    x = batch["tgt_x"].clone()
    x[..., 0], x[..., 3] = -x[..., 0], -x[..., 3]
    out["tgt_x"] = x
    return out


@pytest.mark.parametrize("seq", ["slstm", "gru"])
def test_self_core_is_exactly_odd_with_every_new_block(seq):
    torch.manual_seed(0)
    cfg = NetConfig(**{**SU, "mode": "self", **DC_ON, **NEW_DIR, "dir_core_seq": seq})
    core = DC.DirectionCore(cfg, "self")
    _perturb(core)
    tb = _toy()
    b = tb["queries"].shape[0]
    lg, mu, sg = torch.zeros(b, 3, 4), torch.tensor([-1.0, -0.3, 0.3, 1.0]).expand(b, 3, 4), torch.ones(b, 3, 4) * 0.5
    d1, _ = core(tb, None, lg, mu, sg)
    d2, _ = core(_flip(tb), None, lg, mu, sg)
    assert d1.abs().max() > 1e-4
    assert torch.allclose(d2, -d1, atol=1e-5)


def test_feature_parity():
    tb = _toy()
    go, ge = DX.session_gap_features(tb["tgt_x"], tb["tgt_mask"], tb["tgt_q"])
    f = _flip(tb)
    go2, ge2 = DX.session_gap_features(f["tgt_x"], f["tgt_mask"], f["tgt_q"])
    assert torch.allclose(go2, -go, atol=1e-6) and torch.allclose(ge2, ge, atol=1e-6)
    z, o = tb["tgt_pair_z"], tb["tgt_pair_obs"]
    assert torch.allclose(DX.long_state_features(-z, o), -DX.long_state_features(z, o), atol=1e-6)
    assert torch.allclose(DX.spectral_features(-z, o), DX.spectral_features(z, o), atol=1e-6)
    pz, po = torch.randn(6, 5, 80), torch.rand(6, 5, 80) > 0.1
    peer = torch.tensor([[1, 1, 1, 0, 1]] * 6, dtype=torch.bool)
    so, se = DX.xs_direction_stats(z, o, pz, po, peer)
    so2, se2 = DX.xs_direction_stats(-z, o, -pz, po, peer)
    assert torch.allclose(so2, -so, atol=1e-5) and torch.allclose(se2, se, atol=1e-6)
    # a pure-noise spectrum is flat: entropy near 1, a single sine is concentrated
    t = torch.arange(64.0)
    sine = torch.sin(2 * np.pi * 4 * t / 64).expand(2, 64)
    sp = DX.spectral_features(sine, torch.ones(2, 64, dtype=torch.bool))
    assert sp[0, 1] < -0.8                                       # 2 * entropy - 1 close to -1
    # the physical horizon: 21 hourly bars < 1 day, 21 daily bars > 1 day
    lt = DX.physical_log_days(tb["queries"], tb["tgt_q"])
    assert lt[0, 2] < 0 and abs(float(lt[0, 0]) - np.log(1 / 24)) < 1e-5


def test_nrm_starts_uniform():
    ext = DX.ScaleExtras(True, False)
    ext.kl_on = True
    x = torch.randn(4, 64)
    m = torch.rand(4, 64) > 0.2
    lrv = ext.nrm_log_rv(x, m)
    plain = torch.log((torch.where(m, x, 0.0) ** 2).sum(-1) / m.sum(-1) + 1e-4)
    assert torch.allclose(lrv, plain, atol=1e-5) and abs(float(ext.last_kl.detach())) < 1e-6
    term = ext(torch.stack([x] * 9, -1), m, torch.tensor([[1.0, 5.0]] * 4))
    assert term.shape == (4, 2) and torch.count_nonzero(term) == 0


def test_zero_start_relational(rel_world):
    w = rel_world
    kw = dict(mode="relational", head_shape="pooled", loc_own=True, dir_core_xs="market_gated", **SU)
    base = _net(w, **kw, **DC_ON)
    on = _net(w, **kw, **DC_ON, **NEW_DIR, **NEW_XS)
    on.load_state_dict({**on.state_dict(), **{k: v for k, v in base.state_dict().items()
                                              if on.state_dict()[k].shape == v.shape}})
    for p in on.dir_core.zero_init_params():
        assert torch.count_nonzero(p) == 0
    tb = batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    with torch.no_grad():
        a, b = base(tb), on(tb)
    for k in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(a[k], b[k]), k
    _perturb(on.dir_core)
    with torch.no_grad():
        assert torch.isfinite(on(tb)["mu"]).all()


def test_new_keys_are_hash_neutral_and_validated():
    from rmf.config import HASH_NEUTRAL_DEFAULTS
    for k in ("net.session_gap_decomp", "net.dir_core_seq", "net.dir_xs_registers", "net.scale_nrm_agg",
              "train.w_rev_stability", "train.w_diff_sharpe", "train.activity_sample_power", "train.w_nrm_kl"):
        assert k in HASH_NEUTRAL_DEFAULTS
    d = NetConfig(**SU).to_dict()
    assert "dir_core_seq" not in d and "scale_nrm_agg" not in d
    with pytest.raises(Exception):
        NetConfig(**{**SU, "long_dir_state": True}).validate()  # needs the dual-stream core
    with pytest.raises(Exception):
        NetConfig(**{**SU, **DC_ON, "dir_xs_stats": True}).validate()  # needs the market-gated cross-section


def test_new_losses_train(v2_store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__dir_core="dual_stream", net__dir_temporal_tcd=True,
                     net__dir_odd_equivariant=True, net__dir_horizon_band=True, net__session_gap_decomp=True,
                     net__long_dir_state=True, net__physical_time_basis=True, net__dir_core_vsn=True,
                     net__dir_core_seq="gru", train__w_diff_sharpe=0.05, train__w_rev_stability=0.1,
                     train__activity_sample_power=0.5)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])


def test_phase_interleaved_multiqt_and_delay_memory():
    from rmf.online_calibration import delay_memory_ratio, replay_online_coverage
    rng = np.random.default_rng(0)
    n = 1500
    pit = rng.uniform(size=n) ** 1.3                      # miscalibrated: too many low PITs
    asof = np.arange(n, dtype=np.int64)
    h = np.full(n, 5)
    a = replay_online_coverage(pit, asof, asof + 5, h, method="multiqt", targets=(0.5, 0.8, 0.95))
    b = replay_online_coverage(pit, asof, asof + 5, h, method="multiqt_phase", targets=(0.5, 0.8, 0.95))
    assert abs(b["coverage_online"][0.8] - 0.8) < abs(b["coverage_static"][0.8] - 0.8)
    assert set(b["delay_memory"]["0"]) == {"n", "memory", "ratio"} and "delay_memory" not in a
    iid = delay_memory_ratio(rng.uniform(size=2000) > 0.8, 5)
    assert iid["memory"] == 1 and iid["ratio"] == 5.0
    sticky = np.repeat(rng.uniform(size=100) > 0.8, 20).astype(float)
    assert delay_memory_ratio(sticky, 5)["memory"] > 5


def test_tail_splice_identity_and_correction():
    from rmf.tail_splice import apply_tail_splice, fit_tail_splice
    rng = np.random.default_rng(1)
    u = rng.uniform(size=200_000)
    fit = fit_tail_splice(u)
    assert abs(fit["lower"]["xi"]) < 0.05 and abs(fit["lower"]["beta"] - 1) < 0.05
    assert np.max(np.abs(apply_tail_splice(u, fit) - u)) < 0.01
    # heavier lower tail than forecast: the splice restores a uniform PIT on new rows
    v = np.where(rng.uniform(size=u.size) < 0.1, rng.uniform(size=u.size) * 0.05, rng.uniform(size=u.size))
    fit = fit_tail_splice(v[:100_000])
    w = apply_tail_splice(v[100_000:], fit)
    assert abs(np.mean(w < 0.05) - 0.05) < 0.005 and abs(np.mean(v[100_000:] < 0.05) - 0.05) > 0.05
    assert np.all(np.diff(apply_tail_splice(np.linspace(0, 1, 1001), fit)) >= -1e-12)




def test_scale_extras_train_and_copy(v2_store, tmp_path):
    # the KL graph tensor must not outlive the step: EMA / best-state copies deep-copy the network
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=2, net__scale_nrm_agg=True, net__spectral_regime_feats=True,
                     train__w_nrm_kl=0.01, train__ema_decay=0.99)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])


def test_revision_teacher_is_the_deployed_untranslated_forecast(v2_store, tmp_path, monkeypatch):
    # the one-bar-earlier teacher ran with dropout on and, with net.dir_isolated_shift, compared
    # the translated earlier mean with the untranslated current one
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.models.net import Net
    seen = []
    orig = Net.forward

    def fwd(self, batch, **kw):
        out = orig(self, batch, **kw)
        if not torch.is_grad_enabled():
            seen.append(self.training)
            if kw.get("_untranslated"):
                teachers.append(out)
                assert not batch["y"].any() and not batch["y_valid"].any()
                assert "dir_core_loc_abs_mean" not in out["diag"]
        return out
    teachers = []
    monkeypatch.setattr(Net, "forward", fwd)
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__dir_core="dual_stream", net__loc_mode="structured",
                     net__head_scale="unit", net__dir_isolated_shift=0.08, train__w_rev_stability=0.1)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    assert seen and not any(seen) and teachers


def test_revision_teacher_requires_valid_span_and_observed_scale():
    from rmf.trainer import _revision_gap
    current = torch.tensor([[.2, .2, .2, .2]], requires_grad=True)
    valid = torch.ones_like(current, dtype=torch.bool)
    loss = _revision_gap(current, torch.ones_like(current), valid,
                         torch.tensor([[0., .9, float("nan"), .1]]),
                         torch.tensor([[0., 1., 1., 1.]]),
                         torch.tensor([[True, False, True, True]]))
    torch.testing.assert_close(loss, torch.tensor(.01))
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0., 0., 0., .2]]))
    assert _revision_gap(current, torch.ones_like(current), valid, current.detach(),
                         torch.zeros_like(current), valid).item() == 0.


def test_isolated_direction_core_is_trained(v2_store, tmp_path, monkeypatch):
    # with net.dir_isolated_shift the main losses read dir_base_mu; the direction core must
    # still learn through the residual sign loss on dir_score
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.models.net import Net
    snap = {}
    orig = Net.forward

    def fwd(self, batch, **kw):
        if self.training and not snap and getattr(self, "dir_core", None) is not None:
            snap["net"] = self
            snap["p0"] = {n: p.detach().clone() for n, p in self.dir_core.named_parameters()}
        return orig(self, batch, **kw)
    monkeypatch.setattr(Net, "forward", fwd)
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__dir_core="dual_stream", net__loc_mode="structured",
                     net__head_scale="unit", net__dir_isolated_shift=0.08, net__dir_core_init="tiny_lin")
    trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    moved = sum(float((p.detach() - snap["p0"][n]).abs().sum()) for n, p in snap["net"].dir_core.named_parameters())
    assert moved > 0.0


def test_return_drift_term_structure():
    from rmf.models.dir_extras import ReturnDrift
    m = ReturnDrift().train()
    scale = torch.tensor([[0.01, 0.02, 0.0]]) * torch.tensor([1.0, 2.0, 1.0]).sqrt()
    h = torch.tensor([[1.0, 4.0, 1.0]])
    with torch.no_grad():
        m.a.fill_(0.1)
        m.b.fill_(0.5)
        d = m(scale, torch.ones_like(scale), h)
    assert float(m.ref) > 0 and d[0, 2] == 0.0                       # unobserved target: no term
    eff = scale[0, :2]
    vol = (eff / h[0, :2].sqrt()).clamp(float(m.ref) / 4, float(m.ref) * 4)
    raw = 0.1 * h[0, :2].sqrt() * float(m.ref) / vol - 0.5 * h[0, :2].sqrt() * vol
    assert torch.allclose(d[0, :2], 0.5 * torch.tanh(raw / 0.5))
    # a data jump or a near-zero-volatility series stays bounded
    big = m(torch.tensor([[90.0, 1e-6]]), torch.ones(1, 2), torch.tensor([[21.0, 21.0]]))
    assert big.abs().max() <= 0.5
    # a quieter asset gets the larger z drift at equal horizon
    d2 = m(torch.tensor([[0.01, 0.03]]), torch.ones(1, 2), torch.ones(1, 2))
    assert d2[0, 0] > d2[0, 1]


def test_return_drift_term_trains(v2_store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer, config
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__return_drift_term=True)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    off = _train_cfg(mode="self", epochs=1)
    on = copy.deepcopy(off)
    on["net"]["return_drift_term"] = False
    assert config.config_hash(on) == config.config_hash(off)


def test_lag_prior_features_and_interpolation():
    from rmf.models.dir_extras import LAG_H, LagPrior, lag_features
    x = torch.zeros(1, 30)
    x[0, -1], x[0, -3], x[0, -10] = 1.0, 2.0, 3.0
    m = torch.ones(1, 30, dtype=torch.bool)
    f = lag_features(x, m)
    assert torch.allclose(f, torch.tanh(torch.tensor([[1.0, 2.0 / 5 ** .5, 3.0 / 18 ** .5]])))
    m[0, -1] = False                                   # an unobserved bar is no move
    assert lag_features(x, m)[0, 0] == 0.0
    p = LagPrior()
    with torch.no_grad():
        p.coef[0, 0] = torch.tensor([-0.1, 0.0, 0.0])
        p.coef[0, 1] = torch.tensor([-0.3, 0.0, 0.0])
    q = torch.tensor([[[0.0, 1.0], [0.0, 2 ** 0.5], [1.0, 1.0]]])
    out = p(x.unsqueeze(-1), torch.ones(1, 30, dtype=torch.bool), q)
    assert torch.allclose(out[0], math.tanh(1.0) * torch.tensor([-0.1, -0.2, 0.0]))   # log2-linear in h; d = 1 unfitted
    assert len(LAG_H) == p.coef.shape[1]


def test_lag_prior_is_fitted_and_trains(v2_store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__dir_lag_prior=True)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    import json
    rep = json.loads((tmp_path / "a" / "training.json").read_text(encoding="utf-8"))
    coef = np.asarray(rep["anchors"]["dir_lag_prior_coef"])
    assert coef.shape == (2, 9, 3) and np.abs(coef).sum() > 0 and np.abs(coef).max() <= 0.3


def test_xs_reversal_term():
    from rmf.models.dir_extras import XsReversal
    m = XsReversal(col=1)
    with torch.no_grad():
        m.coef[0, 0] = torch.tensor([0.0, -0.1])        # (d=0, h=1): market reversal
    x = torch.zeros(2, 8, 1)
    x[:, -1, 0] = torch.tensor([1.0, -1.0])
    xs = torch.tensor([[0.3, 2.0], [0.3, -9.0]])        # market return through tanh
    q = torch.tensor([[[0.0, 1.0], [1.0, 1.0]]]).expand(2, 2, 2)
    out = m(x, torch.ones(2, 8, dtype=torch.bool), xs, q)
    want = torch.tensor([[-0.1 * math.tanh(2.0), 0.0], [-0.1 * math.tanh(-9.0), 0.0]])
    assert torch.allclose(out, want)


def test_xs_reversal_rel_training(v2_store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.xs import XS_STATS
    store, _ = v2_store
    cfg = _train_cfg(mode="relational", epochs=1, net__rel_stats=list(XS_STATS) + ["ret"], net__dir_xs_reversal=True)
    res = trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    import json
    rep = json.loads((tmp_path / "a" / "training.json").read_text(encoding="utf-8"))
    coef = np.asarray(rep["anchors"]["dir_xs_reversal_coef"])
    assert coef.shape == (2, 9, 2) and np.abs(coef).sum() > 0


def test_lag_prior_immediate_scope(v2_store, tmp_path):
    from test_latvora_v2 import WEIGHTS, _train_cfg
    from rmf import trainer
    import json
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__dir_lag_prior=True, net__dir_lag_prior_scope="immediate")
    trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=store)
    coef = np.asarray(json.loads((tmp_path / "a" / "training.json").read_text(encoding="utf-8"))
                      ["anchors"]["dir_lag_prior_coef"])
    assert np.abs(coef[0, 0]).sum() > 0 and np.abs(coef).sum() == np.abs(coef[0, 0]).sum()


def test_lag_prior_eval_only_skips_training():
    from rmf.models.net import Net, NetConfig
    cfg = NetConfig(dir_lag_prior=True, dir_lag_prior_eval_only=True)
    net = Net.__new__(Net)
    torch.nn.Module.__init__(net)
    net.cfg, net.mode, net.ret_drift, net.xs_reversal = cfg, "self", None, None
    from rmf.models.dir_extras import LagPrior
    net.lag_prior = LagPrior()
    with torch.no_grad():
        net.lag_prior.coef[0, 0, 0] = -0.1
    B, Q = 2, 1
    out = {"mu": torch.zeros(B, Q, 2), "logits": torch.zeros(B, Q, 2)}
    batch = {"tgt_x": torch.ones(B, 4, 3), "tgt_mask": torch.ones(B, 4, dtype=torch.bool),
             "queries": torch.tensor([[[0.0, 1.0]]]).expand(B, Q, 2)}
    net.train()
    assert torch.equal(net._finish({k: v.clone() for k, v in out.items()}, batch, None)["mu"], out["mu"])
    net.eval()
    mu = net._finish({k: v.clone() for k, v in out.items()}, batch, None)["mu"]
    assert torch.allclose(mu, torch.full_like(mu, -0.1 * math.tanh(1.0)))


def test_full_hybrid_lag_prior_resolutions():
    from rmf import profiles
    for b in (60.0, 300.0, 900.0, 3600.0, 14400.0, 86400.0):
        o = profiles.preset_overrides("full-hybrid", "SELF", b)
        on = b in (60.0, 300.0, 900.0, 3600.0)
        assert o.get("net.dir_lag_prior", False) is on
        if on:
            assert o["net.dir_lag_prior_scope"] == "immediate" and o["net.dir_lag_prior_eval_only"] is True
        rel = profiles.preset_overrides("full-hybrid", "REL", b)
        # 75d381e uses the full causal prefix only in the hourly REL profile.
        assert rel.get("net.dir_lag_prior", False) is (b == 3600.)
        assert rel.get("net.dir_lag_prior_history", "train") == ("all" if b == 3600. else "train")
        assert rel.get("net.dir_lag_prior_scope", "all") == "all"
        assert rel.get("net.dir_lag_prior_eval_only", False) is (b == 3600.)
        assert o.get("net.dir_lag_prior_history", "train") == "train"
