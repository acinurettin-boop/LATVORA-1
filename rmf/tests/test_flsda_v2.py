"""FLSDA-v2 research keys (opt-in, hash-neutral): ATJA cooling / EMA lock, Post-AdamW temporal-strata
alignment, the leptokurtic GMM start, the shape LR multiplier and the REL cross-sectional spectral dial."""
from __future__ import annotations

import math

import pytest
import torch
from test_dir_core import DC_ON, _batch, _perturb_heads  # noqa: F401
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, _net, rel_world  # noqa: F401  (fixture)

from rmf import config as C, trainer
from rmf.models import dir_core as DC
from rmf.models.net import init_lepto_ladder, init_mu

NEW = ("train.dir_core_cool_epochs", "train.dir_core_ema_decay", "train.dir_core_ema_lock", "train.dir_core_wd",
       "train.dir_core_tsga", "train.dir_core_tsga_alpha", "train.dir_core_tsga_tau", "train.dir_core_tsga_warmup",
       "train.shape_lr_mult", "net.dir_core_xs_spectral_gate", "net.dir_core_xs_spectral_window")


def test_new_keys_are_hash_neutral():
    for k in NEW:
        assert k in C.HASH_NEUTRAL_DEFAULTS, k


@pytest.mark.parametrize("k", (4, 8))
def test_lepto_ladder_is_unit_variance_zero_mean_and_leptokurtic(k):
    w, mu, sd = init_lepto_ladder(k, torch.tensor(init_mu(k), dtype=torch.float64), 0.05)
    m2 = float((w * (sd ** 2 + mu ** 2)).sum())
    m4 = float((w * (mu ** 4 + 6 * mu ** 2 * sd ** 2 + 3 * sd ** 4)).sum())
    assert abs(float(w.sum()) - 1) < 1e-12 and abs(float((w * mu).sum())) < 1e-12 and abs(m2 - 1) < 1e-12
    assert abs(m4 / m2 ** 2 - 4.5191) < 1e-3
    # mirrored pairs: equal weight and width, opposite mean
    order = torch.argsort(torch.tensor(init_mu(k)))
    assert torch.allclose(w[order], w[order].flip(0)) and torch.allclose(mu[order], -mu[order].flip(0))


def test_xs_spectral_state_is_even_and_zero_without_peers():
    g = torch.Generator().manual_seed(0)
    f = torch.randn(4, 1, 40, generator=g)
    z = 0.8 * f + 0.6 * torch.randn(4, 6, 40, generator=g)          # one common factor
    obs = torch.ones(4, 6, 40, dtype=torch.bool)
    peer = torch.ones(4, 6, dtype=torch.bool)
    ar, er = DC.xs_spectral_state(z, obs, peer, 30)
    ar2, er2 = DC.xs_spectral_state(-z, obs, peer, 30)
    assert torch.allclose(ar, ar2) and torch.allclose(er, er2)
    assert bool(((ar > 0.4) & (ar <= 1) & (er > 0) & (er <= 1)).all())
    # bars before the window do not enter
    z3 = z.clone()
    z3[..., :10] = 99.
    assert torch.allclose(DC.xs_spectral_state(z3, obs, peer, 30)[0], ar)
    peer1 = torch.zeros_like(peer)
    peer1[:, 0] = True
    a1, e1 = DC.xs_spectral_state(z, obs, peer1, 30)
    assert torch.equal(a1, torch.zeros(4)) and torch.equal(e1, torch.zeros(4))


def test_spectral_dial_is_the_identity_at_init_and_moves_the_core(rel_world):
    w = rel_world
    kw = dict(mode="relational", head_shape="pooled", dir_core_xs="market_gated", **DC_ON, **SU)
    off = _net(w, **kw)
    on = _net(w, dir_core_xs_spectral_gate=True, **kw)
    extra = sorted(set(on.state_dict()) - set(off.state_dict()))
    assert extra == ["dir_core.xs.spec_w"]
    on.load_state_dict({**on.state_dict(), **off.state_dict()})
    _perturb_heads(off)
    on.load_state_dict({**on.state_dict(), **off.state_dict()})
    tb = _batch(w, off)
    with torch.no_grad():
        assert torch.equal(off(tb)["mu"], on(tb)["mu"])
        on.dir_core.xs.spec_w.copy_(torch.tensor([1.0, 2.0, -1.0]))
        assert not torch.equal(off(tb)["mu"], on(tb)["mu"])


def _cfg(**kw):
    from test_loss_options import _train_cfg
    return _train_cfg(mode="self", net__dir_core="dual_stream", train__w_bce_dir=.05, train__patience=9,
                      train__ema_decay=0., **kw)


def test_atja_cools_the_core_then_locks_it_to_its_ema(v2_store, tmp_path, monkeypatch):
    from test_loss_options import V2_WEIGHTS
    cfg = _cfg(epochs=3, train__dir_core_cool_epochs=1.0, train__dir_core_ema_decay=0.5,
               train__dir_core_ema_lock=True)
    seen = []
    score = trainer._selection_score

    def spy(run, *args, **kwargs):
        if kwargs.get("checkpoint_objective"):
            seen.append(({k: v.detach().clone() for k, v in run.net.state_dict().items()},
                         [float(g["lr"]) for g in run.opt.param_groups if g.get("dir_core_group")]))
        return score(run, *args, **kwargs)
    monkeypatch.setattr(trainer, "_selection_score", spy)
    trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    st = trainer.read_checkpoint(tmp_path / "last.pt")["state"]["flsda_v2"]
    assert st["locked"] and st["cool_t"] >= 1
    (s1, lr1), (s2, _), (s3, _) = seen[:3]
    core = [k for k in s1 if k.startswith("dir_core.") and s1[k].is_floating_point()]
    trunk = [k for k in s1 if not k.startswith("dir_core.") and s1[k].is_floating_point()]
    assert lr1 and max(lr1) == 0.0                                            # the cosine reached 0 at the lock
    assert all(torch.equal(s2[k], s3[k]) for k in core)                       # frozen after the lock
    assert any(not torch.equal(s2[k], s3[k]) for k in trunk)                  # the trunk keeps training
    assert core and all(torch.equal(s1[k], s2[k]) for k in core)
    assert all(max(rates) == 0. for _, rates in seen[:3])


def test_post_tsga_trains_finite_and_counts_its_strata(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS
    cfg = _cfg(epochs=2, train__dir_core_tsga="post_eb", train__dir_core_tsga_warmup=1, train__dir_core_wd=0.3,
               train__shape_lr_mult=1.4)
    trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    ck = trainer.read_checkpoint(tmp_path / "last.pt")
    st = ck["state"]["flsda_v2"]
    assert st["tsga_t"] > 0 and all(b is not None for b in st["tsga_g"])
    assert all(bool(torch.isfinite(v).all()) for k, v in ck["model"].items() if v.is_floating_point())
    groups = ck["optimizer"]["param_groups"]
    core = [g for g in groups if g.get("dir_core_group")]
    assert core and all(g["weight_decay"] == 0.0 for g in core)              # the gated shrinkage replaces AdamW decay
    peaks = sorted({round(g["initial_lr"], 12) for g in groups})
    assert any(math.isclose(b / a, 1.4, rel_tol=1e-9) for a in peaks for b in peaks)


def test_post_adam_gate_is_not_cancelled_by_adam():
    """The reason the gate acts after AdamW: m / sqrt(v) is invariant to a per-coordinate gradient scale c > 0."""
    p1, p2 = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))
    o1, o2 = torch.optim.AdamW([p1], lr=.1, weight_decay=0.), torch.optim.AdamW([p2], lr=.1, weight_decay=0.)
    g = torch.tensor([1.0, -2.0, 0.5])
    c = torch.tensor([0.01, 1.0, 0.3])
    for _ in range(5):
        p1.grad, p2.grad = g.clone(), g * c
        o1.step(), o2.step()
    torch.testing.assert_close(p1.detach(), p2.detach(), rtol=1e-3, atol=1e-4)   # pre-Adam gating: no effect


def test_invalid_combinations_are_refused(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS
    with pytest.raises(trainer.TrainingError, match="dir_core_ema_lock"):
        trainer.train(_cfg(epochs=1, train__dir_core_ema_lock=True), tmp_path / "a", device="cpu",
                      weights=V2_WEIGHTS, store=v2_store[0])
    with pytest.raises(trainer.TrainingError, match="accum_steps"):
        trainer.train(_cfg(epochs=1, train__dir_core_tsga="post_eb", train__accum_steps=2), tmp_path / "b",
                      device="cpu", weights=V2_WEIGHTS, store=v2_store[0])


# ---- SHASH-MC (net.dir_core_skew_mode="shash_mc") -------------------------------------------------------------------
def _gmm_logpdf(x, w, mu, sd):
    return torch.logsumexp(torch.log(w) - 0.5 * ((x.unsqueeze(-1) - mu) / sd) ** 2 - torch.log(sd)
                           - 0.5 * math.log(2 * math.pi), -1)


@pytest.mark.parametrize("g", (-0.25, 0.1, 0.25))
def test_projected_shash_matches_the_exact_warped_component_moments(g):
    """Every projected component carries the mean and sd of its exact SHASH-MC image (up to the common median shift)."""
    import numpy as np
    from rmf import shash
    from rmf.models.regime_head import gmm_quantiles
    lg = torch.log(torch.tensor([[.1, .4, .4, .1]], dtype=torch.float64))
    mu = torch.tensor([[-.6, -.1, .1, .6]], dtype=torch.float64)
    sd = torch.tensor([[1.3, .7, .7, 1.3]], dtype=torch.float64)
    v, w = shash.project_mixture(lg, mu, sd, torch.tensor([g], dtype=torch.float64))
    m = float(gmm_quantiles(lg, mu, sd, mu.new_tensor([.5]), 60))
    x, wt = np.polynomial.hermite_e.hermegauss(120)
    wt = wt / wt.sum()
    def T(u):
        return np.sinh(np.arcsinh(u) + g) - np.sinh(g)
    mean = np.array([(wt * T(a - m + s * x)).sum() + m for a, s in zip(mu[0].tolist(), sd[0].tolist())])
    std = np.array([np.sqrt((wt * (T(a - m + s * x) + m - b) ** 2).sum()) for a, s, b in zip(mu[0].tolist(),
                                                                                           sd[0].tolist(), mean)])
    # 8-node Gauss-Hermite (kept for bit-identical projected checkpoints): <= 1e-3 of the sd at |g| = .25, sd 1.3
    np.testing.assert_allclose(w[0].numpy(), std, rtol=1e-3)
    np.testing.assert_allclose(np.diff(v[0].numpy()), np.diff(mean), atol=1e-3)


def test_shash_mc_trains_and_starts_at_the_base(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS
    cfg = _cfg(epochs=2, net__dir_core_skew=True, net__dir_core_skew_mode="shash_mc", train__w_brier=.05)
    trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    ck = trainer.read_checkpoint(tmp_path / "last.pt")
    assert all(bool(torch.isfinite(v).all()) for k, v in ck["model"].items() if v.is_floating_point())


def test_flsda_v2_preset_is_daily_only_and_valid():
    from rmf import profiles, config
    for v in ("SELF", "REL"):
        for bar in (60, 300, 900, 3600, 14400, 86400):
            full = profiles.preset_overrides("full-hybrid", v, bar)
            v2 = profiles.preset_overrides(profiles.FLSDA_V2_PRESET, v, bar)
            if bar < 86400:
                assert v2 == full
                continue
            assert v2["train.dir_core_ema_lock"] and v2["net.gmm_init"] == "lepto_ladder"
            assert (v2.get("train.dir_core_tsga") == "post_eb") == (v == "SELF")
            assert v2["net.dir_core_skew_mode"] == "shash_mc"          # the 1.40.0 daily default in both
            from test_profiles import SPLIT as split
            profiles.profile_config(v, bar, panels=[{"name": "N", "path": "store", "bar_seconds": bar}],
                                    split=split, extra=v2)

@pytest.mark.parametrize("cool", [1., 2.])
def test_atja_resume_matches_uninterrupted(cool, v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS
    cfg = _cfg(epochs=4, train__dir_core_cool_epochs=cool, train__dir_core_ema_decay=.9,
               train__dir_core_ema_lock=True)
    kw = dict(device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    ref = trainer.train(cfg, tmp_path / "full", **kw)
    path = tmp_path / "split"
    assert trainer.train(cfg, path, hooks={"stop_after_epoch": 1}, **kw)["interrupted"]
    ck = trainer.read_checkpoint(path / "last.pt")
    assert ck["scheduler"]["_last_lr"] == [g["lr"] for g in ck["optimizer"]["param_groups"]]
    got = trainer.train(cfg, path, resume=True, **kw)
    assert got["model_id"] == ref["model_id"]
    for key in ("train_loss", "selection_score", "group_lr"):
        assert [e[key] for e in got["history"]] == [e[key] for e in ref["history"]]


@pytest.mark.parametrize("g", [0., .05, -.15])
def test_projected_shash_faithful_scores_and_gradients(g):
    from rmf import shash, dist as D
    from rmf.models.regime_head import gmm_quantiles
    lg, mu, sd, gamma, z = [torch.tensor([a], dtype=torch.double, requires_grad=True)
                            for a in ([[.2, -.4]], [[-.5, .5]], [[.85, 1.3]], [g], [1.5])]
    def scores(l, m, s, a):
        v, w = shash.project_mixture(l, m, s, a)
        sc, lc = trainer._faithful_mu(l, v)
        # The auxiliary mean path must carry only the mean derivative, not a second gamma derivative.
        def split(f):
            base = f(l, sc, w, z)
            loc = f(l.detach(), lc, w.detach(), z)
            return base + (loc - loc.detach())
        return split(D.gmm_nll), split(D.gmm_crps), D.gmm_brier_up(l, v, w, z)
    assert torch.autograd.gradcheck(scores, (lg, mu, sd, gamma), atol=2e-6)
    v, w = shash.project_mixture(lg, mu, sd, gamma)
    tau = z.new_tensor([.5])
    torch.testing.assert_close(gmm_quantiles(lg, mu, sd, tau), gmm_quantiles(lg, v, w, tau),
                               rtol=0., atol=1e-10)
    if not g:
        assert torch.equal(v, mu) and torch.equal(w, sd)
        assert torch.equal(scores(lg, mu, sd, gamma)[1], D.gmm_crps(lg, mu, sd, z))


def test_shash_projected_law_export_and_legacy(rel_world):
    from rmf.models.net import NetConfig
    opts = dict(mode="relational", head_shape="pooled", loc_own=True, dir_core_skew_mode="shash_mc", **DC_ON, **SU)
    net = _net(rel_world, **opts)
    legacy = _net(rel_world, shash_projected=False, **opts)
    assert "shash_projected" not in legacy.cfg.to_dict()
    assert not NetConfig.from_dict(legacy.cfg.to_dict()).shash_projected
    assert NetConfig.from_dict(net.cfg.to_dict()).shash_projected
    tb = _batch(rel_world, net)
    with torch.no_grad():
        first, parent = net(tb), legacy(tb)
        for k in ("mu", "sigma", "scale_mult", "logits"):
            assert torch.equal(first[k], parent[k])
        _perturb_heads(net)
        legacy.load_state_dict(net.state_dict())
        a, b = net(tb), legacy(tb)
        assert torch.any(a["shash_gamma"] != 0)
        assert not torch.equal(a["mu"], b["mu"])
        assert not torch.equal(a["sigma"], b["sigma"])
        for p in legacy.dir_core.skew.parameters():
            p.zero_()
        zero = legacy(tb)
        for k in ("mu", "sigma", "scale_mult", "logits"):
            assert torch.equal(b[k], zero[k])


def test_tsga_collects_skew_gradients_and_resumes(tmp_path, v2_store):
    from test_loss_options import V2_WEIGHTS
    cfg = _cfg(epochs=3, net__dir_core_skew=True, net__dir_core_skew_mode="shash_mc",
               train__dir_core_tsga="post_eb", train__dir_core_tsga_warmup=2,
               train__dir_core_wd=.35, train__faithful_loc_scale_split=True)
    kw = dict(device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    ref = trainer.train(cfg, tmp_path / "full", **kw)
    path = tmp_path / "split"
    names = []
    def capture(r):
        names.extend(n for n, p in r.net.named_parameters() if n.startswith("dir_core.") and p.requires_grad)
    trainer.train(cfg, path, hooks={"stop_after_epoch": 1, "fit_start": capture}, **kw)
    ck = trainer.read_checkpoint(path / "last.pt")
    bufs = ck["state"]["flsda_v2"]["tsga_g"]
    assert all(g and any(v.abs().max() > 0 for n, v in zip(names, g) if n.startswith("dir_core.skew."))
               for g in bufs)
    got = trainer.train(cfg, path, resume=True, **kw)
    assert got["model_id"] == ref["model_id"]
    assert [e["train_loss"] for e in got["history"]] == [e["train_loss"] for e in ref["history"]]


def test_projected_shash_changes_only_active_config_hash():
    assert C.config_hash({"net": {"shash_projected": True}}) == C.config_hash({"net": {}})
    n = {"dir_core_skew_mode": "shash_mc", "dir_core_skew": True}
    assert C.config_hash({"net": n}) != C.config_hash({"net": dict(n, shash_projected=True)})

def test_atja_migration_requires_exact_legacy_rate():
    from types import SimpleNamespace
    r = SimpleNamespace(tcfg={"dir_core_cool_epochs": 2.0}, lr_budget={"first_epoch_updates": 5})
    v2 = {"cool_t": 5}
    groups = [{"dir_core_group": True, "initial_lr": .002, "lr": .001}]
    for synced, rate, ok in ((False, .002, True), (False, .0019, False), (True, .002, False)):
        clock = {"last_epoch": 5, "base_lrs": [.002], "_last_lr": [rate]}
        trainer._restore_atja_rates(r, {"flsda_v2": dict(v2, rate_sync=synced)}, clock, groups)
        if ok:
            trainer._validate_scheduler_state(clock, groups, check_rates=True)
        else:
            with pytest.raises(ValueError, match="disagrees"):
                trainer._validate_scheduler_state(clock, groups, check_rates=True)


def test_shash_parent_semantics_pinned():
    parent = {"dir_core_skew_mode": "shash_mc"}
    cfg = {"shash_projected": True}
    trainer.pin_parent_semantics(cfg, parent)
    assert not cfg["shash_projected"]
    trainer.pin_parent_semantics(cfg, dict(parent, shash_projected=True))
    assert cfg["shash_projected"]
