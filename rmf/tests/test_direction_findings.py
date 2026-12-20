"""direction findings: the z-unit direction mean (no scale gradient), opt-in direction-loss options
(brier_detach_scale, dir_loss_strict_detach, cosdir_eps, gmadl_demean, nll_beta), the composite sCRPS + Brier epoch
selection, the joint / bounded location read-out, the smooth through-origin expected-return slope and the
overlap-aware significance helpers. Every new key is hash-neutral at its default."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from test_latvora_v2 import v2_store  # noqa: F401  (fixture)
from test_loc_signals import SU, rel_world, _net  # noqa: F401  (fixture)

from rmf import config as C
from rmf import dist as D
from rmf import loc_readout as LR
from rmf import signal_significance as SS
from rmf.decision import ExpectedReturnCalibration as E
from rmf.trainer import OPTIONAL_TRAIN_ARTIFACT_DEFAULTS, beta_nll_weight, selection_brier_per_dh

NEW = {"brier_detach_scale": False, "dir_loss_strict_detach": False, "cosdir_eps": 1e-2, "gmadl_demean": False,
       "nll_beta": 0.0, "selection_brier_weight": 0.0, "loc_readout_include_own": False, "loc_readout_bounded": False,
       "rank_detach_scale": False}


def test_new_keys_are_hash_neutral_defaults():
    d = C.load_config()
    stripped = copy.deepcopy(d)
    for k, v in NEW.items():
        assert d["train"][k] == v and C.HASH_NEUTRAL_DEFAULTS[f"train.{k}"] == v and OPTIONAL_TRAIN_ARTIFACT_DEFAULTS[k] == v
        stripped["train"].pop(k)
    assert C.config_hash(d) == C.config_hash(stripped)
    with pytest.raises(C.ConfigError):
        C.load_config(overrides=["train.nll_beta=1.5"])


def test_beta_nll_weight_is_mean_one_detached_and_grows_with_variance():
    torch.manual_seed(0)
    lg = torch.randn(6, 3, 2, requires_grad=True)
    mu = torch.randn(6, 3, 2, requires_grad=True)
    sg = (torch.rand(6, 3, 2) + 0.5).requires_grad_()
    eff = torch.rand(6, 3) + 0.1
    valid = torch.ones(6, 3, dtype=torch.bool)
    valid[0, 0] = False
    w = beta_nll_weight(lg, mu, sg, eff, valid, 0.5)
    assert not w.requires_grad and torch.allclose(w[valid].mean(), torch.tensor(1.0, dtype=w.dtype))
    assert w[0, 0] == 1.0
    w2 = beta_nll_weight(lg, mu, sg, eff * torch.tensor([1.0, 1.0, 3.0]), valid, 0.5)
    assert (w2[1:, 2] / w2[1:, 0] > w[1:, 2] / w[1:, 0]).all()                  # larger scale -> larger weight
    assert torch.allclose(beta_nll_weight(lg, mu, sg, eff, valid, 1e-12)[valid], torch.ones(17, dtype=w.dtype))


def test_selection_brier_per_dh_matches_the_row_mean():
    rng = np.random.default_rng(1)
    n = 40
    rows = {"w": rng.dirichlet([1, 1, 1], n), "mu": rng.normal(0, .3, (n, 3)), "sigma": rng.uniform(.5, 2, (n, 3)),
            "z": rng.normal(size=n), "d": np.repeat([0, 0], n // 2), "h": np.repeat([1, 5], n // 2)}
    b = D.gmm_brier_up_np(np.log(rows["w"]), rows["mu"], rows["sigma"], rows["z"])
    got = selection_brier_per_dh(rows, {(0, 1): 0.6, (0, 5): 0.6, (0, 21): float("nan")})
    assert got[(0, 1)] == pytest.approx(b[:20].mean()) and got[(0, 5)] == pytest.approx(b[20:].mean())
    assert got[(0, 21)] == 0.0 and selection_brier_per_dh(None, {(0, 1): 1.0}) == {(0, 1): 0.0}


def test_readout_targets_joint_and_bounded(rel_world):
    w = rel_world
    kw = dict(mode="relational", head_shape="pooled", loc_signals="relative_v2", loc_own=True, **SU)
    net = _net(w, **kw)
    assert [t[0] for t in LR.readout_targets(net)] == ["loc_signals"]
    assert [t[0] for t in LR.readout_targets(net, include_own=True)] == ["loc_signals", "loc_own"]
    bnet = _net(w, loc_signals_bound=0.01, **kw)
    assert LR.readout_targets(bnet) == [] and [t[0] for t in LR.readout_targets(bnet, bounded=True)] == ["loc_signals"]
    s = _net(w, mode="self", head_shape="pooled", loc_own=True, loc_own_bound=0.02, **SU)
    assert LR.readout_targets(s) == [] and [t[0] for t in LR.readout_targets(s, bounded=True)] == ["loc_own"]


def test_joint_fit_splits_one_ridge_increment():
    rng = np.random.default_rng(3)
    n_t, per = 400, 6
    asof = np.repeat(np.arange(n_t, dtype=np.int64) * 86_400_000_000_000, per)
    xa, xb = rng.normal(size=(n_t * per, 4)), rng.normal(size=(n_t * per, 2))
    r = 0.4 * xa[:, 0] - 0.3 * xb[:, 1] + rng.normal(size=n_t * per)
    rows = {"X": {"a": xa, "b": xb}, "r": r, "asof": asof, "q": np.zeros(len(r), np.int64),
            "cohort": np.repeat(np.arange(per)[None] % 2, n_t, 0).reshape(-1, 1),
            "targets": [("a", None, "weight", True), ("b", None, "own_weight", True)]}
    fit = LR.fit(rows)
    assert fit["a"]["delta"].shape == (4,) and fit["b"]["delta"].shape == (2,)
    assert fit["a"]["joint"] == fit["b"]["joint"] == "a+b" and fit["a"]["cv_gain"] and fit["b"]["param"] == "own_weight"
    assert fit["a"]["delta"][0] > 0.2 and fit["b"]["delta"][1] < -0.15


def test_linear_zero_soft_never_switches_off_a_positive_slope():
    rng = np.random.default_rng(0)
    e = rng.normal(size=300)
    weak = 0.03 * e + rng.normal(size=300)
    bs = E._fit("linear_zero_soft", e, weak)["b"]
    if E._fit("linear_zero", e, weak)["b"] == 0.0:
        assert bs >= 0.0
    strong = 0.8 * e + 0.05 * rng.normal(size=300)
    assert E._fit("linear_zero_soft", e, strong)["b"] == pytest.approx(0.8, abs=0.02)
    assert E._fit("linear_zero_soft", e, 9.0 * e)["b"] == 1.5
    assert E._fit("linear_zero_soft", np.zeros(5), np.ones(5))["b"] == 0.0
    # monotone: the soft factor t^2 / (t^2 + c^2) is at least the positive-part James-Stein factor
    for k in range(20):
        y = 0.1 * e + rng.normal(size=300)
        assert E._fit("linear_zero_soft", e, y)["b"] >= E._fit("linear_zero", e, y)["b"] - 1e-15
    cal = E.fit(rng.normal(size=600), rng.normal(size=600), np.arange(600) * 86_400_000_000_000, cost_bps=10.0,
                methods=("linear_zero_soft",))
    assert cal.method == "linear_zero_soft" and E.from_json(cal.to_json()).params == cal.params


def test_significance_helpers():
    assert SS.block_length(1) == 7 and SS.block_length(21) == 32
    rng = np.random.default_rng(0)
    null = rng.normal(size=400)
    shifted = null + 0.3
    assert SS.diebold_mariano(null, 1)["p"] > 0.01 and SS.diebold_mariano(shifted, 1)["p"] < 1e-4
    ma = np.convolve(rng.normal(size=420), np.ones(21) / 21, mode="valid")     # MA(20): overlapping 21-day outcomes
    naive = SS.diebold_mariano(ma, 1)["dm"]
    hac = SS.diebold_mariano(ma, 21)["dm"]
    assert abs(hac) < abs(naive)
    bs = SS.stationary_block_bootstrap(shifted, SS.block_length(5), n_draws=300)
    assert bs["ci95"][0] < 0.3 < bs["ci95"][1] and bs["p"] < 0.01
    assert SS.daily_means(np.array([1., 3., 5.]), np.array([2, 2, 1])).tolist() == [5.0, 2.0]


@pytest.mark.parametrize("kw", [
    dict(train__w_cosdir=0.3, train__w_gmadl=0.3, train__w_grpo_dir=0.3, train__dir_loss_strict_detach=True,
         train__cosdir_eps=1e-6, train__gmadl_demean=True, train__w_ic=0.2, train__w_listnet=0.2,
         train__w_rank=0.1, train__rank_detach_scale=True),
    dict(train__w_brier=0.25, train__brier_detach_scale=True, train__nll_beta=0.5,
         train__selection_brier_weight=0.2),
])
def test_options_train_and_resume(v2_store, tmp_path, kw):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import trainer
    store, _ = v2_store
    res = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "a", device="cpu", weights=V2_WEIGHTS,
                        store=store)
    assert np.isfinite(res["selection"]["raw_score"])
    trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                  store=store, hooks={"stop_after_epoch": 1})
    rr = trainer.train(_train_cfg(mode="self", epochs=2, **kw), tmp_path / "r", device="cpu", weights=V2_WEIGHTS,
                       store=store, resume=True)
    assert rr["model_id"] == res["model_id"]


def test_decay_loc_false_puts_every_location_weight_in_the_no_decay_group(rel_world):
    from rmf.trainer import EXPLICIT_DECAYED, optimizer_param_groups
    net = _net(rel_world, mode="relational", head_shape="pooled", loc_signals="relative_v2", loc_own=True, **SU)
    groups = optimizer_param_groups(net, "structured", 0.1, lr=1e-3, loc_lr_mult=3.0, decay_loc=False)
    wd_of = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    names = [n for n, _ in net.named_parameters() if n in EXPLICIT_DECAYED or "loc_signals" in n or "loc_own" in n]
    assert names and all(wd_of[id(dict(net.named_parameters())[n])] == 0.0 for n in names)
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert all(lr_of[id(dict(net.named_parameters())[n])] == pytest.approx(3e-3) for n in names)


def test_brier_checkpoint_objective_does_not_change_reported_scrps(v2_store, tmp_path, monkeypatch):
    from test_loss_options import V2_WEIGHTS, _train_cfg
    from rmf import dist, trainer
    store, _ = v2_store
    direct = {}
    score = trainer._selection_score
    def collect(r, *args, **kw):
        selection, value = score(r, *args, **{**kw, "collect": True})
        rows = selection["rows"]
        crps = dist.gmm_crps_np(dist._np_log_weights(rows["w"]), rows["mu"], rows["sigma"], rows["z"])
        cells = {(d, h): float(crps[(rows["d"] == d) & (rows["h"] == h)].mean()) for d, h in selection["per_dh"]}
        name = "forward" if kw.get("items") is not None and kw["items"] is r.sel_fwd_items else "selection"
        direct[name] = trainer.balanced_score(r.wts, r.panel.name, cells)
        return selection, value
    monkeypatch.setattr(trainer, "_selection_score", collect)
    cfg = _train_cfg(mode="self", epochs=1, train__selection_brier_weight=0.2, train__selection_forward_blocks=2,
                     calibration__fit_rows="anchors", calibration__method="none")
    rep = trainer.train(cfg, tmp_path, device="cpu", weights=V2_WEIGHTS, store=store)
    assert rep["history"][0]["selection_score"] > direct["selection"] + 0.02
    assert rep["selection"]["raw_score"] == pytest.approx(direct["selection"], abs=1e-7)
    assert rep["selection"]["forward_score"] == pytest.approx(direct["forward"], abs=1e-7)
