"""FLSDA: zero-init bit identity of the gain-8 skew and the even-regime FiLM, odd symmetry and
scale isolation with FiLM on, asymmetric PCGrad non-interference, day-cluster weights, the Pareto checkpoint guard,
hash neutrality of the new keys and the opt-in preset."""
from __future__ import annotations

import json
import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, _its, _nb, _net, rel_world  # noqa: F401  (fixture)

from rmf import config, profiles, trainer
from rmf.models import dir_core as DC
from rmf.models.net import NetConfig
from rmf.trainer import batch_to_torch

DC_ON = dict(dir_core="dual_stream", dir_temporal_tcd=True, dir_odd_equivariant=True, dir_horizon_band=True,
             dir_core_skew=True)
FL = dict(dir_core_skew_gain=8.0, dir_core_film=True)


def _perturb(core, scale=0.3, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in list(core.zero_init_params()) + ([core.film_w] if core.film_w is not None else []):
            p.copy_(torch.randn(p.shape, generator=g) * scale)


def test_zero_init_bit_identity(rel_world):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    base = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, **SU)
    on = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, **FL, **SU)
    extra = set(on.state_dict()) - set(base.state_dict())
    assert extra == {"dir_core.film_w"}
    on.load_state_dict({**on.state_dict(), **base.state_dict()})
    with torch.no_grad():
        a, b = base(tb), on(tb)
    for k in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(a[k], b[k]), k
    # an old artifact (no film_w) loads strictly into the default config
    base.load_state_dict({k: v for k, v in on.state_dict().items() if k != "dir_core.film_w"})


def test_film_keeps_odd_symmetry_and_causality():
    torch.manual_seed(0)
    b, lp = 6, 80
    z, obs = torch.randn(b, lp), torch.rand(b, lp) > 0.1
    core = DC.DirectionCore(NetConfig(**{**SU, "mode": "self", **DC_ON, **FL}), "self")
    _perturb(core)
    q = torch.tensor([[0.0, 1.0], [0.0, 5.0], [1.0, 21.0]]).expand(b, 3, 2).contiguous()
    lg, mu, sg = torch.zeros(b, 3, 4), torch.tensor([-1.0, -0.3, 0.3, 1.0]).expand(b, 3, 4), torch.ones(b, 3, 4) * .5
    run = lambda zz: core({"tgt_pair_z": zz, "tgt_pair_obs": obs, "queries": q}, None, lg, mu, sg)[0]
    d1, d2 = run(z), run(-z)
    assert d1.abs().max() > 1e-4 and torch.allclose(d2, -d1, atol=1e-5)
    # no-leak: a change of a FUTURE-unobserved padding bar (masked) does not move the output; the last bar does
    z_pad = z.clone(); m = ~obs; z_pad[m] += 5.0
    assert torch.allclose(run(z_pad), d1, atol=1e-5)
    z3 = z.clone(); z3[:, -1] += 1.0
    assert not torch.allclose(run(z3), d1)


def test_film_core_sends_no_gradient_to_the_scale_path(rel_world):
    w = rel_world
    net = _net(w, mode="self", head_shape="pooled", loc_own=True, **DC_ON, **FL, **SU).train()
    _perturb(net.dir_core)
    out = net(batch_to_torch(_nb(w, _its(w, n=24)), "cpu"))
    mbar = (torch.softmax(out["logits"], -1) * out["mu"]).sum(-1)
    sp = [p for n, p in net.named_parameters() if n.startswith("scale_branch.")]
    assert all(x is None or float(x.abs().max()) == 0.0
               for x in torch.autograd.grad(mbar.sum(), sp, allow_unused=True, retain_graph=True))
    g = torch.autograd.grad(mbar.sum(), [net.dir_core.film_w])[0]
    assert float(g.abs().max()) > 0


def test_skew_gain_validation():
    with pytest.raises(Exception):
        NetConfig(**{**SU, "mode": "self", **DC_ON, "dir_core_skew": False, "dir_core_skew_gain": 8.0}).validate()
    with pytest.raises(Exception):
        NetConfig(**{**SU, "mode": "self", "dir_core_film": True}).validate()


def test_asymmetric_pcgrad_non_interference():
    g = torch.Generator().manual_seed(3)
    for _ in range(50):
        gp = [torch.randn(4, 3, generator=g), torch.randn(5, generator=g)]
        gd = [torch.randn(4, 3, generator=g), torch.randn(5, generator=g)]
        out = trainer.pcgrad_project(gp, gd)
        dot = lambda a, b: sum(float((x * y).sum()) for x, y in zip(a, b))
        total = [a + b for a, b in zip(gp, out)]
        assert dot(total, gp) >= dot(gp, gp) - 1e-5           # the direction step never slows the prob descent
        if dot(gp, gd) >= 0:
            assert all(torch.equal(a, b) for a, b in zip(out, gd))
        else:
            assert abs(dot(out, gp)) < 1e-4                    # projected onto the normal plane of g_p
    zero = [torch.zeros(3)]
    assert torch.equal(trainer.pcgrad_project(zero, [torch.ones(3)])[0], torch.ones(3))


def test_day_cluster_weights():
    day = 86_400_000_000_000
    asof = np.array([0, 1, 2, 3, day, day + 1, 2 * day, 2 * day], dtype=np.int64)
    from rmf.trainer import CATEGORY_FIELDS
    col = CATEGORY_FIELDS.index("calendar_id")
    cat2 = np.zeros((8, len(CATEGORY_FIELDS)), dtype=np.int64); cat2[7, col] = 1
    valid = torch.ones(8, 2, dtype=torch.bool); valid[3] = False
    wt = trainer._day_cluster_weights({"asof": asof, "tgt_cat": cat2}, valid, col)
    w0 = wt[:, 0].numpy()
    assert w0[3] == 0 and np.isclose(w0[valid[:, 0].numpy()].mean(), 1.0)
    # day 0 has 3 valid rows, day 1 two, the two day-2 rows are one-row clusters
    r = w0 / w0[6]
    assert np.allclose(r[[0, 1, 2]], 1 / np.sqrt(3)) and np.allclose(r[[4, 5]], 1 / np.sqrt(2)) and np.isclose(r[7], 1)


def test_pareto_guard():
    h = [{"epoch": 1, "selection_scrps": .500, "pareto_j": .30},
         {"epoch": 2, "selection_scrps": .4990, "pareto_j": .26},
         {"epoch": 3, "selection_scrps": .4985, "pareto_j": .28},
         {"epoch": 4, "selection_scrps": .4994, "pareto_j": .20}]
    assert trainer.pareto_select(h, 1e-9) == 3                 # tol -> 0 is the sCRPS rule
    assert trainer.pareto_select(h, .0006) == 2                # epoch 4 is outside the guard band
    assert trainer.pareto_select(h, .001) == 4
    assert trainer.pareto_select([{"epoch": 1}], .1) is None


def test_keys_hash_neutral_and_preset():
    cfg = config.load_config()
    old = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    for key in ("net.dir_core_skew_gain", "net.dir_core_film", "train.dir_pcgrad", "train.selection_pareto_tol",
                "train.day_cluster_weight"):
        s, n = key.split(".")
        old[s].pop(n, None)
        assert key in config.HASH_NEUTRAL_DEFAULTS
    assert config.config_hash(old) == config.config_hash(cfg)
    for v in ("SELF", "REL"):
        for bar in (60, 300, 900, 3600, 14400, 86400):
            full = profiles.preset_overrides("full-hybrid", v, bar)
            fl = profiles.preset_overrides(profiles.FLSDA_PRESET, v, bar)
            assert not full.get("train.dir_pcgrad") and not full.get("net.dir_core_film")
            assert fl["train.dir_pcgrad"] and fl["net.dir_core_skew_gain"] == 8.0 and fl["net.dir_core_film"]
            assert ("train.w_lambdarank_ic" in fl) == (v == "REL")
            assert fl.get("net.spectral_regime_feats", False) == (bar >= 86400)
            assert fl["net.dir_isolated_shift"] == 0.0         # exclusive with the skewed core
            NetConfig(**{**SU, "mode": "self", **{k[4:]: x for k, x in fl.items()
                                                    if k.startswith("net.dir_core") or k == "net.dir_core"}})


def test_flsda_training_path_runs(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=2, net__dir_core="dual_stream", net__dir_core_skew=True,
                     net__dir_core_skew_gain=8.0, net__dir_core_film=True, train__w_bce_dir=.05,
                     train__dir_pcgrad=True, train__day_cluster_weight=True, train__selection_pareto_tol=.001)
    out = trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    assert np.isfinite(out["selection"]["raw_score"])
    assert not list(tmp_path.glob("pareto_e*.pt"))


def test_flsda_decision_methods_are_valid():
    from rmf import decision
    assert set(profiles.FLSDA_EXPECTED_METHODS) <= set(decision.OPT_IN_EXPECTED_METHODS) | set(decision.EXPECTED_METHODS)


def _epoch_file(path, entry, config="run"):
    torch.save(dict(config_hash=config, data_version="snapshot", model={"x": torch.ones(1)},
                    state=dict(epoch=entry["epoch"], best_epoch=entry["epoch"],
                               best=entry["selection_score"], best_weights=entry.get("selection_weights", "raw"))), path)
    return path.read_bytes()


def test_r9_pareto_guard_uses_every_scored_epoch_and_swaps_atomically(tmp_path):
    from types import SimpleNamespace
    h = [{"epoch": 1, "selection_scrps": .4980, "selection_score": .4980},                 # best sCRPS, no J
         {"epoch": 2, "selection_scrps": .4990, "pareto_j": .2, "selection_score": .4990},
         {"epoch": 3, "selection_scrps": .4984, "pareto_j": .3, "selection_score": .4984}]
    assert trainer.pareto_select(h, .0005) == 3                # S* = .4980 (epoch 1), epoch 2 is outside the band
    assert trainer.pareto_select(h, 1e-9) is None              # the sCRPS optimum has no J: explicit None
    best, cand = tmp_path / "best.pt", tmp_path / "pareto_e3.pt"
    best.write_bytes(b"e1")
    r = SimpleNamespace(tcfg={"selection_pareto_tol": .0005}, out=tmp_path, best_path=best,
                        state={"history": h, "best_epoch": 1, "best": .4980}, chash="run", data_version="snapshot")
    _epoch_file(cand, h[2], config="foreign")
    with pytest.raises(trainer.CheckpointError, match="another configuration"):
        trainer._apply_pareto_selection(r)
    assert best.read_bytes() == b"e1" and not (tmp_path / "best.pareto.tmp").exists()
    expected = _epoch_file(cand, h[2])
    trainer._apply_pareto_selection(r)
    assert best.read_bytes() == expected and r.state["best_epoch"] == 3 and r.state["best"] == .4984
    assert cand.exists()  # recoverable until training.json is committed
    trainer._cleanup_pareto(r)
    assert r.state["pareto_selection"]["status"] == "REPLACED" and not list(tmp_path.glob("pareto_e*.pt"))
    r.state.update(best_epoch=1, best=.4980)                   # candidate file missing: explicit, best.pt untouched
    trainer._apply_pareto_selection(r)
    assert r.state["pareto_selection"]["status"] == "UNRESOLVED_MISSING_FILE" and best.read_bytes() == expected


def test_r9_brier_cells_zero_is_kept_and_pcgrad_exact():
    rows = {"z": np.zeros(2), "d": np.array([0, 0]), "h": np.array([1, 1])}
    b = trainer._brier_cells_with_rows(rows, {(0, 1): 0.0, (0, 5): 0.0})
    assert b[(0, 1)] == 0.0 and np.isnan(b[(0, 5)])
    gp, gd = [torch.tensor([1e-8], dtype=torch.float64)], [torch.tensor([-1e-4], dtype=torch.float64)]
    out = trainer.pcgrad_project(gp, gd)
    assert float(((gp[0] + out[0]) * gp[0]).sum()) >= float((gp[0] * gp[0]).sum()) * (1 - 1e-9)


def test_r10_direction_stage_keeps_group_lr_ratios():
    from types import SimpleNamespace
    a, b = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))
    for policy, want in (("uniform", [2.5e-5, 2.5e-5]), ("proportional", [2.5e-5, 3e-6])):
        opt = torch.optim.AdamW([{"params": [a], "lr": 1e-4}, {"params": [b], "lr": 1.2e-5}], lr=1e-4)
        r = SimpleNamespace(tcfg={"dir_stage_lr": 0.0, "lr": 1e-4, "dir_stage_lr_policy": policy}, opt=opt,
                            joint_group_peaks=[1e-4, 1.2e-5])
        s = trainer._direction_scheduler(r, 3, 10)
        assert np.allclose(s.base_lrs, want)        # proportional: location keeps its 0.12 ratio
    r.joint_group_peaks = [1e-4]
    with pytest.raises(trainer.TrainingError):
        trainer._direction_scheduler(r, 3, 10)


def test_r10_stage_plan_probe_and_group_lr_are_recorded(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=3, net__dir_core="dual_stream", train__w_bce_dir=.05,
                     train__dir_stage_epochs=1, train__dir_stage_lr_policy="proportional", train__fixed_probe_rows=64)
    trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    st = json.loads((tmp_path / "training.json").read_text())
    ds = st["direction_stage_run"]
    assert ds["status"] in ("RAN", "RAN_SHORT_JOINT", "NOT_RUN") and ds["joint_epochs"] == 2
    h = st["history"]
    assert all("group_lr" in e and "optimizer_updates" in e for e in h)
    assert all(np.isfinite(e["train_fixed_probe"]["raw"]) for e in h)


def test_r10_skew_horizon_zero_init_identity_and_needs_skew(rel_world):
    with pytest.raises(Exception):
        NetConfig(**{**SU, "mode": "self", **DC_ON, "dir_core_skew": False, "dir_core_skew_horizon": True}).validate()
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    base = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, **SU)
    on = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, dir_core_skew_horizon=True, **SU)
    assert set(on.state_dict()) - set(base.state_dict()) == {"dir_core.skew_h"}
    on.load_state_dict({**on.state_dict(), **base.state_dict()})
    with torch.no_grad():
        a, b = base(tb), on(tb)
        for k in ("logits", "mu", "sigma"):
            assert torch.equal(a[k], b[k]), k
        for p_ in on.dir_core.skew.parameters():       # a live skew: the horizon scale now changes the weights only
            p_.add_(0.3 * torch.randn_like(p_))
        c0 = on(tb)
        on.dir_core.skew_h.fill_(5.0)
        c = on(tb)
    assert not torch.equal(c0["logits"], c["logits"])


def test_r10_direction_stage_runs_after_an_early_stop(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=12, net__dir_core="dual_stream", train__w_bce_dir=.05,
                     train__dir_stage_epochs=1, train__patience=1, train__dir_stage_on_stop=True)
    trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    t = json.loads((tmp_path / "training.json").read_text())
    ds = t["direction_stage_run"]
    assert ds.get("moved_on_stop") and ds["status"] in ("RAN", "RAN_SHORT_JOINT")
    assert len(t["history"]) == ds["joint_epochs"] + 1 < 12
    assert t["history"][-1]["direction_stage"] and not t["history"][-2]["direction_stage"]


def test_stage_patience_expires_at_scheduled_boundary(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=4, net__dir_core="dual_stream", train__w_bce_dir=.05,
                     train__dir_stage_epochs=1, train__patience=1, train__dir_stage_on_stop=True)
    r = trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    assert r["direction_stage_run"]["entered_epoch"] == 4
    assert r["history"][-1]["direction_stage"]


@pytest.mark.parametrize("spread,weight", [("forward", 0.), ("forward", .15), ("cv", .15), ("raw", .15)])
def test_pareto_keeps_brier_support(v2_store, tmp_path, spread, weight):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=2, net__dir_core="dual_stream", train__selection_pareto_tol=.0005,
                     train__selection_brier_weight=weight, train__selection_spread=spread,
                     train__selection_direction_metrics=False)
    r = trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    assert all(np.isfinite(e["pareto_j"]) for e in r["history"])
    assert r["pareto_selection"]["epoch"] == r["best_epoch"]


def test_pcgrad_finite_for_tiny_probability_gradient():
    gp, gd = torch.tensor([1e-40, 0.]), torch.tensor([-1., 1.])
    got, = trainer.pcgrad_project([gp], [gd])
    torch.testing.assert_close(got, torch.tensor([0., 1.]))


def test_moved_direction_stage_resume(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=12, net__dir_core="dual_stream", train__w_bce_dir=.05,
                     train__dir_stage_epochs=2, train__patience=1, train__dir_stage_on_stop=True,
                     train__dir_stage_lr_policy="proportional", train__loc_lr_mult=.12)
    kw = dict(device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    ref = trainer.train(cfg, tmp_path / "full", **kw)
    start = ref["direction_stage_run"]["entered_epoch"]
    assert start < 11
    for stop in (start - 1, start):
        path = tmp_path / str(stop)
        assert trainer.train(cfg, path, hooks={"stop_after_epoch": stop}, **kw)["interrupted"]
        resumed = trainer.train(cfg, path, resume=True, **kw)
        assert resumed["model_id"] == ref["model_id"]
        assert resumed["direction_stage_run"] == ref["direction_stage_run"]
        assert [e["train_loss"] for e in resumed["history"]] == [e["train_loss"] for e in ref["history"]]


def test_daily_rel_stage_scope():
    daily = profiles.preset_overrides("full-hybrid", "REL", 86400)
    assert daily["train.dir_stage_on_stop"] and daily["train.dir_stage_lr_policy"] == "proportional"
    assert daily["train.dir_stage_epochs"] == 2
    assert not profiles.preset_overrides("full-hybrid", "REL", 604800).get("train.dir_stage_on_stop")


def test_r10_h_shrink_scales_the_core_shift_by_inverse_sqrt_h(rel_world):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    a = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, **SU)
    b = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, dir_core_h_shrink=True, **SU)
    b.load_state_dict(a.state_dict())                       # no new tensors: old artifacts load
    with torch.no_grad():
        for p_ in a.dir_core.parameters():
            p_.add_(0.2 * torch.randn_like(p_))
        b.load_state_dict(a.state_dict())
        ma, mb = a(tb)["mu"], b(tb)["mu"]
    h = tb["queries"][..., 1].clamp_min(1.0)
    one = (h == 1)
    assert torch.allclose(ma[one], mb[one], atol=1e-6) and not torch.allclose(ma[~one], mb[~one])

def test_pareto_non_record_survives_restart_and_finalize(tmp_path, monkeypatch):
    from test_trainer_options import WEIGHTS, daily_store, release_cfg
    cfg = release_cfg(epochs=3, train__plateau_lr_patience=1,
                      train__plateau_restart_best=True, train__patience=3,
                      train__ema_decay=0., train__selection_pareto_tol=10.)
    score = trainer._selection_score
    snapshots = []
    def stalled(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        if kwargs.get("checkpoint_objective"):
            snapshots.append({k: v.detach().clone() for k, v in run.net.state_dict().items()})
            sel["pareto_j"] = 0. if len(snapshots) == 2 else 1.
            value = float(len(snapshots))
        return sel, value
    monkeypatch.setattr(trainer, "_selection_score", stalled)
    report = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=daily_store())
    assert report["best_epoch"] == 2 and report["history"][1]["restarted_from_epoch"] == 1
    best = trainer.read_checkpoint(tmp_path / "best.pt")
    assert best["state"]["best_epoch"] == 2 and best["state"]["best"] == 2.
    assert any(not torch.equal(v, snapshots[0][k]) for k, v in snapshots[1].items())
    for k, v in snapshots[1].items():
        torch.testing.assert_close(best["model"][k], v, rtol=0, atol=0, equal_nan=True)


def test_pareto_epoch_end_supersedes_same_epoch_probe(tmp_path):
    from types import SimpleNamespace
    best = tmp_path / "best.pt"
    best.write_bytes(b"probe")
    h = [dict(epoch=1, selection_scrps=.5, pareto_j=.1, selection_score=.5, selection_weights="ema")]
    r = SimpleNamespace(tcfg={"selection_pareto_tol": .001}, out=tmp_path, best_path=best,
                        state=dict(history=h, best_epoch=1, best=.45, best_step=3, best_weights="raw"),
                        chash="run", data_version="snapshot")
    expected = _epoch_file(tmp_path / "pareto_e1.pt", h[0])
    trainer._apply_pareto_selection(r)
    assert best.read_bytes() == expected
    assert r.state["best"] == .5 and "best_step" not in r.state and r.state["best_weights"] == "ema"


def test_pareto_resume_before_report(tmp_path, monkeypatch):
    from test_trainer_options import WEIGHTS, daily_store, release_cfg
    cfg = release_cfg(epochs=2, train__selection_pareto_tol=10., train__ema_decay=0.)
    score = trainer._selection_score
    def ranked(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        if kwargs.get("checkpoint_objective"):
            value = float(run.state["epoch"] + 1)
            sel["pareto_j"] = 1. / value
        return sel, value
    monkeypatch.setattr(trainer, "_selection_score", ranked)
    kwargs = dict(device="cpu", weights=WEIGHTS, store=daily_store())
    ref = trainer.train(cfg, tmp_path / "full", **kwargs)
    assert ref["best_epoch"] == 2 and ref["pareto_selection"]["status"] == "REPLACED"
    path = tmp_path / "interrupted"
    def fail(*args, **kwargs):
        raise RuntimeError("before report")
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "finalize", fail)
        with pytest.raises(RuntimeError, match="before report"):
            trainer.train(cfg, path, **kwargs)
    resumed = trainer.train(cfg, path, resume=True, **kwargs)
    assert resumed["model_id"] == ref["model_id"]
    assert resumed["pareto_selection"] == ref["pareto_selection"]
    assert not list(path.glob("pareto_e*.pt"))


def test_pareto_staged_keeps_only_eligible_stage_a_winner(tmp_path, monkeypatch):
    from test_trainer_options import WEIGHTS, daily_store, release_cfg
    cfg = release_cfg(epochs=2, train__selection_pareto_tol=10., train__ema_decay=0.,
                      train__stage_a_epochs=2, net__loc_own=True)
    score = trainer._selection_score
    def ranked(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        if kwargs.get("checkpoint_objective"):
            value = float(run.state["epoch"] + 1)
            sel["pareto_j"] = (.4, .1, .2, .3)[run.state["epoch"]]
        return sel, value
    monkeypatch.setattr(trainer, "_selection_score", ranked)
    report = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=daily_store())
    assert report["best_epoch"] == 3


def test_pareto_reports_scrps_separately_from_composite(tmp_path):
    from types import SimpleNamespace
    h = [dict(epoch=1, selection_scrps=.50, selection_score=.56, pareto_j=.4),
         dict(epoch=2, selection_scrps=.51, selection_score=.54, pareto_j=.2)]
    r = SimpleNamespace(tcfg={"selection_pareto_tol": .02}, out=tmp_path, best_path=tmp_path / "best.pt",
                        state=dict(history=h, best_epoch=2, best=.54))
    trainer._apply_pareto_selection(r)
    rec = r.state["pareto_selection"]
    assert rec["scrps_best_epoch"] == 1 and rec["scrps_best"] == .50
    assert rec["epoch"] == rec["selection_best_epoch"] == 2


def test_shape_core_detach_records_the_realised_core_translation(rel_world):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w, n=24)), "cpu")
    a = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, dir_core_h_shrink=True, **SU)
    b = _net(w, mode="relational", head_shape="pooled", loc_own=True, **DC_ON, dir_core_h_shrink=True, **SU)
    with torch.no_grad():
        for p_ in a.dir_core.parameters():
            p_.add_(0.2 * torch.randn_like(p_))
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        for n_, p_ in b.dir_core.named_parameters():
            if n_.startswith("heads.") and n_.rsplit(".", 1)[-1] in ("w_lin", "w_out"):
                p_.zero_()
    a.dir_core.record_shift = True
    a.eval()
    assert "_dir_shift" not in a(tb)                          # evaluation never carries it
    a.train(); b.train()
    torch.manual_seed(3); oa = a(tb)
    torch.manual_seed(3); ob = b(tb)
    assert "_dir_shift" in oa and "_dir_shift" not in ob and not oa["_dir_shift"].requires_grad
    mean = lambda o: (o["logits"].softmax(-1) * o["mu"]).sum(-1)               # noqa: E731
    d = (mean(oa) - mean(ob)).detach()
    s = oa["_dir_shift"]
    assert s.abs().max() > 0
    torch.testing.assert_close(s, d, atol=2e-3, rtol=5e-2)


def test_dir_core_deferred_freezes_the_core_until_the_direction_stage(v2_store, tmp_path):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    def core_after_joint_epoch(path, **extra):
        cfg = _train_cfg(mode="self", epochs=12, net__dir_core="dual_stream", train__w_bce_dir=.05,
                         train__dir_stage_epochs=1, train__patience=1, train__dir_stage_on_stop=True, **extra)
        assert trainer.train(cfg, path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0],
                             hooks={"stop_after_epoch": 1})["interrupted"]
        m = trainer.read_checkpoint(path / "last.pt")["model"]
        return [v for k, v in m.items() if k.startswith("dir_core.heads.") and k.endswith(("w_lin", "w_out"))]
    assert any(v.abs().max() > 0 for v in core_after_joint_epoch(tmp_path / "a"))
    assert all(v.abs().max() == 0 for v in core_after_joint_epoch(tmp_path / "b", train__dir_core_deferred=True))
    cfg = _train_cfg(mode="self", epochs=12, net__dir_core="dual_stream", train__w_bce_dir=.05,
                     train__dir_stage_epochs=1, train__patience=1, train__dir_stage_on_stop=True,
                     train__dir_core_deferred=True)
    t = trainer.train(cfg, tmp_path / "c", device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    assert t["direction_stage_run"]["status"] in ("RAN", "RAN_SHORT_JOINT")
    m = trainer.read_checkpoint(tmp_path / "c" / "last.pt")["model"]
    assert any(v.abs().max() > 0 for k, v in m.items() if k.startswith("dir_core.heads.") and k.endswith("w_out"))


def test_regime_features_are_even_causal_and_signed_by_autocorrelation():
    from rmf.models.dir_core import regime_features
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, 64, generator=g, dtype=torch.float64)
    obs = torch.ones_like(z, dtype=torch.bool)
    obs[1, :20] = False
    f = regime_features(z, obs)
    torch.testing.assert_close(f, regime_features(-z, obs))                 # even: sign flip leaves it unchanged
    z2 = z.clone(); z2[:, :20] = 99.                                         # bars outside both windows / unobserved
    torch.testing.assert_close(f, regime_features(z2, obs))
    alt = torch.tensor([[(-1.) ** i for i in range(64)]], dtype=torch.float64)
    trend = torch.ones(1, 64, dtype=torch.float64)
    o1 = torch.ones(1, 64, dtype=torch.bool)
    assert regime_features(alt, o1)[0, 0] < -.8 and regime_features(trend, o1)[0, 0] > .8
    assert regime_features(trend, o1)[0, 2] == 1. and regime_features(alt, o1)[0, 2] == 0.


def test_plateau_restart_warmup_ramps_after_restart(tmp_path, monkeypatch):
    from test_trainer_options import WEIGHTS, daily_store, release_cfg
    cfg = release_cfg(epochs=3, train__plateau_lr_patience=1, train__plateau_restart_best=True, train__patience=3,
                      train__ema_decay=0., train__plateau_restart_warmup_steps=10 ** 6, train__loss_diagnostics=True)
    score = trainer._selection_score
    calls = []
    def worse(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        calls.append(1)
        return sel, float(len(calls))                                        # every epoch worse: a restart at epoch 2
    monkeypatch.setattr(trainer, "_selection_score", worse)
    from rmf.controls import TrainControls
    events, applied = [], []
    step = torch.optim.AdamW.step
    def record(opt, *args, **kwargs):
        applied.append([float(group["lr"]) for group in opt.param_groups])
        return step(opt, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", record)
    report = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=daily_store(),
                           controls=TrainControls(on_progress=events.append, progress_every_steps=1))
    trace = [e["loss_diagnostics"]["step"] for e in events if e["phase"] == "train_step"]
    assert applied and [e["applied_lrs"] for e in trace if e["applied_lrs"]] == applied
    assert max(e["restart_warmup_left"] for e in trace) == 10 ** 6
    assert any(h.get("restarted_from_epoch") for h in report["history"])
    left = trainer.read_checkpoint(tmp_path / "last.pt")["state"]["restart_warmup_left"]
    assert 0 < left < 10 ** 6                                                # the ramp is running and resumable


def test_stream_select_merges_the_direction_core_of_its_own_best_epoch(v2_store, tmp_path, monkeypatch):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    n = 3
    cfg = _train_cfg(mode="self", epochs=n, net__dir_core="dual_stream", train__w_bce_dir=.05, train__patience=9,
                     train__ema_decay=0., train__stream_select=True)
    score = trainer._selection_score
    seen = {}
    def forced(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        if kwargs.get("checkpoint_objective"):
            k = len(run.state["history"])
            if k >= n:                                     # the merged re-score after the run
                seen["merged_core"] = {a: b.detach().clone() for a, b in run.net.state_dict().items()}
                sel["pareto_j"], value = -99., 1.
            else:                                          # epoch k + 1: sCRPS-best epoch 1, direction-best epoch n
                sel["pareto_j"], value = -float(k + 1), float(k + 1)
        return sel, value
    monkeypatch.setattr(trainer, "_selection_score", forced)
    rep = trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    ss = rep["stream_selection"]
    assert ss["status"] == "MERGED" and ss["trunk_epoch"] == 1 and ss["direction_epoch"] == n
    best = trainer.read_checkpoint(tmp_path / "best.pt")["model"]
    for k, v in best.items():
        torch.testing.assert_close(v, seen["merged_core"][k].to(v.device), rtol=0, atol=0, equal_nan=True)
    assert any(k.startswith("dir_core.") for k in best)


@pytest.mark.parametrize("stream", [False, True])
def test_warm_parent_kept_on_tie_after_selection(stream, tmp_path):
    from test_trainer_options import WEIGHTS, _net_of, daily_store, release_cfg
    store = daily_store()
    extra = (dict(net__dir_core="dual_stream", train__stream_select=True) if stream
             else dict(train__selection_pareto_tol=0.001))
    cfg = release_cfg(epochs=1, train__ema_decay=0., train__lr=1.e-40, **extra)
    init = _net_of(cfg, store).net.state_dict()
    report = trainer.train(cfg, tmp_path, device="cpu", store=store, weights=WEIGHTS, init_tensors=init)
    assert report["initial_kept"] and report["best_epoch"] == 0
    assert not (tmp_path / "model.rmf").exists()
    assert trainer.read_checkpoint(tmp_path / "best.pt")["state"]["best_epoch"] == 0
    assert not list(tmp_path.glob("pareto_e*.pt"))


def test_pareto_warm_parent_must_be_beaten_even_if_direction_improves(tmp_path):
    from types import SimpleNamespace
    history = [dict(epoch=1, selection_scrps=.50, selection_score=.55, pareto_j=.4),
               dict(epoch=2, selection_scrps=.51, selection_score=.57, pareto_j=.2)]
    r = SimpleNamespace(tcfg={"selection_pareto_tol": .02}, out=tmp_path, best_path=tmp_path / "best.pt",
                        state=dict(history=history, best_epoch=1, best=.55, epoch0={"selection_score": .56}))
    r.best_path.write_bytes(b"winner")
    (tmp_path / "pareto_e2.pt").write_bytes(b"loser")
    trainer._apply_pareto_selection(r)
    assert r.state["best_epoch"] == 1 and r.best_path.read_bytes() == b"winner"


@pytest.mark.parametrize("merge_score,expected", [(.50001, "KEPT_NOT_BETTER"), (.49995, "MERGED")])
def test_stream_parent_bound_is_strict_inside_tolerance(merge_score, expected, tmp_path, monkeypatch):
    from test_trainer_options import WEIGHTS, _net_of, daily_store, release_cfg
    store = daily_store()
    cfg = release_cfg(epochs=2, train__ema_decay=0., net__dir_core="dual_stream",
                      train__stream_select=True, train__stream_select_tol=.001)
    init = _net_of(cfg, store).net.state_dict()
    score = trainer._selection_score
    # Parent, winning trunk, direction candidate, merged validation score.
    values = iter([(.5, .4), (.4999, .3), (.501, .2), (merge_score, .1)])

    def ranked(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        if kwargs.get("checkpoint_objective"):
            value, sel["pareto_j"] = next(values)
        return sel, value

    monkeypatch.setattr(trainer, "_selection_score", ranked)
    report = trainer.train(cfg, tmp_path, device="cpu", weights=WEIGHTS, store=store, init_tensors=init)
    assert report["stream_selection"]["status"] == expected
    assert trainer.read_checkpoint(tmp_path / "best.pt")["state"]["best"] < .5


@pytest.mark.parametrize("wrong_epoch", [False, True])
def test_stream_selection_replay_after_merge_and_wrong_epoch(v2_store, tmp_path, monkeypatch, wrong_epoch):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    cfg = _train_cfg(mode="self", epochs=2, net__dir_core="dual_stream", train__w_bce_dir=.05,
                     train__ema_decay=0., train__stream_select=True)
    opts = dict(device="cpu", weights=V2_WEIGHTS, store=v2_store[0])
    score = trainer._selection_score

    def forced(run, *args, **kwargs):
        sel, value = score(run, *args, **kwargs)
        if kwargs.get("checkpoint_objective"):
            k = len(run.state["history"])
            sel["pareto_j"], value = (.4, .3, .2)[k], (1., 2., .9)[k]
        return sel, value

    def stop(*args, **kwargs):
        raise RuntimeError("before report")

    monkeypatch.setattr(trainer, "_selection_score", forced)
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "finalize", stop)
        with pytest.raises(RuntimeError, match="before report"):
            trainer.train(cfg, tmp_path, **opts)
    best = tmp_path / "best.pt"
    merged = trainer.read_checkpoint(best)
    assert merged["state"]["best"] == .9
    if wrong_epoch:
        (tmp_path / "pareto_e2.pt").write_bytes((tmp_path / "pareto_e1.pt").read_bytes())
        before = best.read_bytes()
        with pytest.raises(trainer.CheckpointError, match="epoch"):
            trainer.train(cfg, tmp_path, resume=True, **opts)
        assert best.read_bytes() == before
    else:
        report = trainer.train(cfg, tmp_path, resume=True, **opts)
        assert report["stream_selection"]["status"] == "MERGED"
        assert report["stream_selection"]["trunk_score"] == 1.
        for name, tensor in trainer.read_checkpoint(best)["model"].items():
            torch.testing.assert_close(tensor, merged["model"][name], rtol=0, atol=0, equal_nan=True)
