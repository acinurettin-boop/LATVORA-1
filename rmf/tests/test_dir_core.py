"""net.dir_core: direction core -- zero start, exact sign anti-symmetry, causality, peer masking, gradient
isolation from the scale path, the relaxed head constraints (tailguard on an asymmetric head, conditional-head shape
term, hybrid head MLP, encoder location scale, SQF base gradient, regime directional mix)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401  (fixture)

from rmf.trainer import batch_to_torch
from rmf.models import dir_core as DC
from rmf.models.net import Net, batch_need, NetConfig, XS_NEED

DC_ON = dict(dir_core="dual_stream", dir_temporal_tcd=True, dir_odd_equivariant=True, dir_horizon_band=True,
             dir_core_skew=True, dir_core_experts=3)


def _batch(w, net, n=24, mode="relational"):
    return batch_to_torch(_nb(w, _its(w, n=n)), "cpu")


def _perturb_heads(net, scale=0.3, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.dir_core.zero_init_params():
            p.copy_(torch.randn(p.shape, generator=g) * scale)


def test_zero_start_and_state_dict_contract(rel_world):
    w = rel_world
    base = _net(w, mode="relational", head_shape="pooled", loc_own=True, **SU)
    on = _net(w, mode="relational", head_shape="pooled", loc_own=True, dir_core_xs="market_gated", **DC_ON, **SU)
    assert not any(k.startswith("dir_core.") for k in base.state_dict())
    extra = sorted(set(on.state_dict()) - set(base.state_dict()))
    assert extra and all(k.startswith("dir_core.") for k in extra)
    on.load_state_dict({**on.state_dict(), **base.state_dict()})
    tb = _batch(w, base)
    with torch.no_grad():
        a, b = base(tb), on(tb)
    for k in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(a[k], b[k]), k


def test_odd_equivariance_and_scale_isolation():
    torch.manual_seed(0)
    b, lp = 6, 80
    z = torch.randn(b, lp)
    obs = torch.rand(b, lp) > 0.1
    xo, xe = DC.tcd_features(z, obs)
    xo2, xe2 = DC.tcd_features(-z, obs)
    assert torch.allclose(xo2, -xo, atol=1e-5) and torch.allclose(xe2, xe, atol=1e-5)
    cfg = NetConfig(**{**SU, "mode": "self", **DC_ON})
    core = DC.DirectionCore(cfg, "self")
    _perturb_heads(type("N", (), {"dir_core": core})())
    q = torch.tensor([[0.0, 1.0], [0.0, 5.0], [1.0, 21.0]]).expand(b, 3, 2).contiguous()
    lg, mu, sg = torch.zeros(b, 3, 4), torch.tensor([-1.0, -0.3, 0.3, 1.0]).expand(b, 3, 4), torch.ones(b, 3, 4) * 0.5
    d1, _ = core({"tgt_pair_z": z, "tgt_pair_obs": obs, "queries": q}, None, lg, mu, sg)
    d2, _ = core({"tgt_pair_z": -z, "tgt_pair_obs": obs, "queries": q}, None, lg, mu, sg)
    assert d1.abs().max() > 1e-4 and torch.allclose(d2, -d1, atol=1e-5)
    # causality: the core reads only the series it is given; a change of the last bar moves the output
    z3 = z.clone(); z3[:, -1] += 1.0
    d3, _ = core({"tgt_pair_z": z3, "tgt_pair_obs": obs, "queries": q}, None, lg, mu, sg)
    assert not torch.allclose(d3, d1)


def test_no_scale_gradient_from_the_core(rel_world):
    w = rel_world
    net = _net(w, mode="self", head_shape="pooled", loc_own=True, **DC_ON, **SU).train()
    _perturb_heads(net)
    tb = _batch(w, net, mode="self")
    out = net(tb)
    mbar = (torch.softmax(out["logits"], -1) * out["mu"]).sum(-1)
    # a pure-direction loss (the mean) differentiated w.r.t. the scale path is exactly 0
    sp = [p for n, p in net.named_parameters() if n.startswith("scale_branch.")]
    g = torch.autograd.grad(mbar.sum(), sp, allow_unused=True)
    assert all(x is None or float(x.abs().max()) == 0.0 for x in g)
    gd = torch.autograd.grad(mbar.sum(), [p for n, p in net.named_parameters() if n.startswith("dir_core.")],
                             allow_unused=True)
    assert any(x is not None and float(x.abs().max()) > 0 for x in gd)


def test_direction_only_context_honours_training_dropout(rel_world):
    net = _net(rel_world, mode="relational", head_shape="pooled", context_pool="none", rel="none",
               loc_signals="none", cross_channel=False, dir_core_xs="market_gated", context_dropout=.5,
               **DC_ON, **SU)
    tb = _batch(rel_world, net)
    masks = []
    hook = net.dir_core.xs.register_forward_pre_hook(lambda mod, args: masks.append(args[1].clone()))
    try:
        net.eval()(tb)
        net.train()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(11)
            net(tb)
    finally:
        hook.remove()
    visible, trained = masks
    assert visible.any() and not (trained & ~visible).any()
    assert (visible & ~trained).any()


def test_batch_need_and_peer_permutation(rel_world):
    w = rel_world
    kw = dict(mode="relational", head_shape="pooled", context_pool="none", rel="none", **SU)
    assert batch_need(NetConfig(**{**kw, **{k: v for k, v in DC_ON.items()}})) == frozenset()
    need = batch_need(NetConfig(**{**kw, **DC_ON, "dir_core_xs": "market_gated"}))
    assert {"pair_z", "pair_obs", "ctx_cat", "ctx_valid", "ctx_any"} <= set(need)
    net = _net(w, mode="relational", head_shape="pooled", dir_core_xs="market_gated", **DC_ON, **SU)
    _perturb_heads(net)
    tb = _batch(w, net)
    with torch.no_grad():
        a = net(tb)["mu"]
        perm = torch.randperm(tb["pair_z"].shape[1], generator=torch.Generator().manual_seed(1))
        tb2 = dict(tb)
        for k in ("pair_z", "pair_obs", "ctx_cat", "ctx_valid", "ctx_x", "ctx_mask", "ctx_q", "ctx_dt", "ctx_bar",
                  "econ_excl", "ctx_any"):
            if k in tb2 and torch.is_tensor(tb2[k]) and tb2[k].dim() >= 2 and tb2[k].shape[1] == len(perm):
                tb2[k] = tb2[k][:, perm]
        b = net(tb2)["mu"]
        # peers in another calendar contribute nothing: move every peer to calendar 0 -> exactly the no-peer output
        tb3 = dict(tb)
        tb3["ctx_cat"] = tb["ctx_cat"].clone()
        tb3["ctx_cat"][..., 2] = 0
        c = net(tb3)["mu"]
        net.dir_core.xs = None
    assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(a, c)


def test_relaxed_constraints_build_and_run(rel_world):
    w = rel_world
    hy = dict(mode="self", head_shape="hybrid", family="D", **SU)
    n1 = _net(w, tailguard=True, tailguard_mode="learned_t", tail_regimes=2, head_symmetric=False, **hy)
    assert n1.learned_tail.reg_logit.shape[-1] == n1.cfg.mixture_k
    n2 = _net(w, hybrid_head_mlp=True, **hy)
    n3 = _net(w, regime_head=True, regime_directional_mix=0.35, **hy)
    tb = _batch(w, n1, mode="self")
    base = _net(w, **hy)
    with torch.no_grad():
        ref = base(tb)
        for n in (n2, n3):
            n.load_state_dict({**n.state_dict(), **base.state_dict()})
            o = n(tb)
            assert torch.allclose(o["mu"], ref["mu"], atol=1e-6) and torch.allclose(o["sigma"], ref["sigma"], atol=1e-6)
        assert torch.isfinite(n1(tb)["mu"]).all()
    with pytest.raises(ValueError, match="regime_directional_mix needs regime_head"):
        _net(w, regime_directional_mix=0.3, **hy)
    with pytest.raises(ValueError, match="need dir_core='dual_stream'"):
        _net(w, dir_core_skew=True, **hy)
    from rmf.models.regime_head import SplineQuantileLayer
    lg = torch.zeros(2, 3, 4, requires_grad=True)
    mu = torch.tensor([-1.0, -0.3, 0.3, 1.0]).expand(2, 3, 4).clone().requires_grad_(True)
    sg = (torch.ones(2, 3, 4) * 0.5).requires_grad_(True)
    r = torch.randn(2, 12)
    for det, want in ((True, False), (False, True)):
        layer = SplineQuantileLayer(9, detach_base=det)
        layer.norm = torch.nn.LayerNorm(r.shape[-1])
        layer.lin = torch.nn.Linear(r.shape[-1], 11)
        q, _ = layer(r, lg, mu, sg)
        g = torch.autograd.grad(q.sum(), [mu], allow_unused=True)[0]
        assert (g is not None and float(g.abs().sum()) > 0) == want


# ================================================================================ training-side options (trainer.py)
NEW_NET = {"dir_core": "none", "dir_core_hidden": 16, "dir_core_loc_bound": 0.3, "dir_core_skew": False,
           "dir_core_xs": "none", "dir_core_experts": 1, "dir_temporal_tcd": False, "dir_odd_equivariant": False,
           "dir_horizon_band": False, "scale_encoder_loc_scale": 0.25, "scale_encoder_loc_gate": "mult",
           "sqf_detach_base": True, "hybrid_head_mlp": False, "regime_directional_mix": 0.0}
NEW_TRAIN = {"faithful_loc_scale_split": False, "split_grad_clip": False, "w_lambdarank_ic": 0.0,
             "lambdarank_temperature": 1.0, "w_bce_dir": 0.0, "w_rnad_dir": 0.0, "rnad_noise_z": 0.25,
             "null_label_shuffle": "off", "rank_require_cohorts": False, "dir_stage_epochs": 0,
             "ema_dir_mode": "shared"}


def test_new_keys_are_hash_neutral():
    import copy
    from rmf import config as C
    from rmf.trainer import OPTIONAL_TRAIN_ARTIFACT_DEFAULTS
    d = C.load_config()
    stripped = copy.deepcopy(d)
    for sec, keys in (("net", NEW_NET), ("train", NEW_TRAIN)):
        for k, v in keys.items():
            assert d[sec][k] == v and C.HASH_NEUTRAL_DEFAULTS[f"{sec}.{k}"] == v, k
            if sec == "train":
                assert OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[k] == v, k
            stripped[sec].pop(k)
    assert C.config_hash(d) == C.config_hash(stripped)
    assert NetConfig().dir_core == "none" and NetConfig().sqf_detach_base


def test_faithful_split_values_and_gradients():
    from rmf.trainer import _faithful_mu
    torch.manual_seed(0)
    lg = torch.randn(3, 2, 4, requires_grad=True)
    mu = torch.randn(3, 2, 4, requires_grad=True)
    ms, ml = _faithful_mu(lg, mu)
    assert torch.equal(ms, mu) or torch.allclose(ms, mu, atol=1e-7)
    assert torch.allclose(ml, mu, atol=1e-7)
    m = lambda x: (torch.softmax(lg, -1) * x).sum(-1)       # noqa: E731
    g_s = torch.autograd.grad(m(ms).sum(), [mu], retain_graph=True)[0]
    assert float(g_s.abs().max()) < 1e-6                     # the scale stream cannot move the mean
    c = ml - m(ml).unsqueeze(-1)
    g_l = torch.autograd.grad((c * c).sum(), [mu], allow_unused=True)[0]
    assert g_l is None or float(g_l.abs().max()) < 1e-6      # the location stream cannot move the shape (rounding)


def test_lambdarank_ic_loss_properties():
    from rmf.rank_loss import cohort_lambdarank_ic_loss
    torch.manual_seed(1)
    b = 12
    y = torch.randn(b, 1)
    gid = torch.tensor([0] * 6 + [1] * 6).unsqueeze(-1)
    valid = torch.ones(b, 1, dtype=torch.bool)
    s = torch.zeros(b, 1, requires_grad=True)
    lo, n = cohort_lambdarank_ic_loss(s, y, valid, gid)
    lo2, _ = cohort_lambdarank_ic_loss(s, y + 3.0 * (gid == 1), valid, gid)       # cohort-common shift
    assert n > 0 and torch.allclose(lo, lo2)
    g = torch.autograd.grad(lo, [s])[0]
    assert float(np.corrcoef(-g.reshape(-1).numpy(), y.reshape(-1).numpy())[0, 1]) > 0.6   # pushes scores to the target
    lo3, n3 = cohort_lambdarank_ic_loss(s, y, valid, torch.arange(b).unsqueeze(-1))         # no cohort of >= 4
    assert n3 == 0 and float(lo3) == 0.0


def test_null_shuffle_index_and_cohort_activity():
    from rmf.trainer import cohort_activity, within_day_shuffle_index
    sid = [f"s{i}" for i in range(7)]
    asof = np.array([1, 1, 1, 2, 2, 3, 1]) * 86_400_000_000_000
    cal = np.array([5, 5, 5, 5, 5, 5, 6])
    ix = within_day_shuffle_index(sid, asof, cal)
    assert ix[5] == 5 and ix[6] == 6                         # singleton groups keep their label
    assert sorted(ix[:3].tolist()) == [0, 1, 2] and all(ix[i] != i for i in range(3))
    assert sorted(ix[3:5].tolist()) == [3, 4] and ix[3] == 4
    assert np.array_equal(ix, within_day_shuffle_index(sid, asof, cal))
    assert cohort_activity(asof, cal) == (True, pytest.approx((3 * 3 + 2 * 2 + 1 + 1) / 7))
    assert cohort_activity(asof[[5, 6]], cal[[5, 6]])[0] is False


def test_pesaran_timmermann():
    from rmf.stat_tests import pesaran_timmermann
    rng = np.random.default_rng(0)
    y = rng.normal(size=4000)
    skill = pesaran_timmermann(y + rng.normal(scale=2.0, size=4000), y)
    noise = pesaran_timmermann(rng.normal(size=4000), y)
    assert skill["p"] < 1e-6 and skill["pt"] > 5 and noise["p"] > 0.01
    up = pesaran_timmermann(np.ones(100), y[:100])           # always "up": hit rate exists, no test
    assert up["hit_rate"] is not None and up["pt"] is None and up["p"] is None


DIR_TRAIN = dict(net__dir_core="dual_stream", net__dir_temporal_tcd=True, net__dir_odd_equivariant=True,
                 net__dir_horizon_band=True, net__dir_core_experts=2, net__dir_core_skew=True,
                 train__faithful_loc_scale_split=True, train__split_grad_clip=True, train__w_bce_dir=0.1,
                 train__w_rnad_dir=0.1, train__w_lambdarank_ic=0.1, train__temporal_batches=True,
                 train__rank_require_cohorts=True, train__ema_decay=0.99, train__ema_dir_mode="raw_loc",
                 train__dir_stage_epochs=1)


@pytest.mark.parametrize("kw", [DIR_TRAIN, dict(train__null_label_shuffle="within_day", train__temporal_batches=True)])
def test_direction_training_runs_and_resumes(v2_store, tmp_path, kw):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    res = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "a", device="cpu", weights=V2_WEIGHTS,
                        store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    if "train__rank_require_cohorts" in kw:
        h = res["history"]
        assert "rank_active_batch_frac" in h[0] and h[-1].get("dir_stage") and not h[0].get("dir_stage")
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                  store=store, hooks={"stop_after_epoch": 1})
    rr = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                       store=store, resume=True)
    assert rr["model_id"] == res["model_id"]


def test_require_cohorts_fails_fast(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    from rmf.trainer import TrainingError
    store, _ = v2_store
    with pytest.raises(TrainingError, match="rank_require_cohorts"):
        trainer.train(_train_cfg(mode="self", epochs=1, train__w_lambdarank_ic=0.1, train__rank_require_cohorts=True),
                      tmp_path / "x", device="cpu", weights=V2_WEIGHTS, store=store)


@pytest.mark.parametrize("rank", [0, 2])
def test_dir_stage_freezes_the_scale_path(v2_store, tmp_path, rank):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    snaps = {}

    def grab(epoch, entry):
        path = "best.pt" if epoch == 1 else "last.pt"
        ck = torch.load(tmp_path / "d" / path, map_location="cpu", weights_only=True)
        sd = ck["model"] if "model" in ck else ck["net"]
        snaps[epoch] = {k: v.clone() for k, v in sd.items() if torch.is_tensor(v)}

    parent = None
    if rank:
        from rmf.artifact import load_artifact
        trainer.train(_train_cfg(mode="self", epochs=1, net__dir_core="dual_stream"),
                      tmp_path / "parent", device="cpu", weights=V2_WEIGHTS, store=store)
        parent = load_artifact(tmp_path / "parent" / "model.rmf").tensors
    trainer.train(_train_cfg(mode="self", epochs=2, net__dir_core="dual_stream", train__dir_stage_epochs=1,
                             train__lora_rank=rank),
                  tmp_path / "d", device="cpu", weights=V2_WEIGHTS, store=store, hooks={"epoch_end": grab},
                  init_tensors=parent)
    a, b = snaps[1], snaps[2]
    moved = [k for k in a if not torch.equal(a[k], b[k])]
    assert moved and all(k.startswith("dir_core.") or "loc" in k for k in moved), moved


def test_synthetic_two_regime_direction_is_learned():
    """h = 1: next return reverses the last one; h = 21: the 21-bar forward sum follows the 63-bar trend.  The core
    (odd-equivariant, horizon band) learns both signs at once: AUC > 0.65 at each horizon on held-out rows."""
    from sklearn.metrics import roc_auc_score
    from rmf.models.net import NetConfig as NC
    g = torch.Generator().manual_seed(0)
    n, lp = 4000, 96
    drift = torch.randn(n, 1, generator=g) * 0.25
    z = torch.randn(n, lp, generator=g) + drift
    obs = torch.ones(n, lp, dtype=torch.bool)
    y1 = -0.6 * z[:, -1] + torch.randn(n, generator=g) * 0.8
    y21 = 21 * drift[:, 0] + torch.randn(n, generator=g) * 4.0
    cfg = NC(**{**SU, "mode": "self", "dir_core": "dual_stream", "dir_temporal_tcd": True, "dir_odd_equivariant": True,
                "dir_horizon_band": True, "dir_core_loc_bound": 0.0})
    core = DC.DirectionCore(cfg, "self")
    q = torch.tensor([[0.0, 1.0], [0.0, 21.0]]).expand(n, 2, 2).contiguous()
    lg, mu, sg = torch.zeros(n, 2, 1), torch.zeros(n, 2, 1), torch.ones(n, 2, 1)
    y = torch.stack([y1, y21], -1)
    tr, te = slice(0, 3000), slice(3000, n)
    opt = torch.optim.Adam(core.parameters(), lr=3e-2)
    batch = {"tgt_pair_z": z, "tgt_pair_obs": obs, "queries": q}
    for _ in range(150):
        d, _ = core({k: v[tr] for k, v in batch.items()}, None, lg[tr], mu[tr], sg[tr])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(4.0 * d, (y[tr] > 0).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        d, _ = core({k: v[te] for k, v in batch.items()}, None, lg[te], mu[te], sg[te])
    for j in range(2):
        assert roc_auc_score((y[te, j] > 0).numpy(), d[:, j].numpy()) > 0.65, j
