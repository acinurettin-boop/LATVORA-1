"""L25 ``net.loc_own``: the target's own-return location shift (default off).

What is pinned here: the signal is the reference sum of the target's own standardised returns (same windows / observation
rule as L22, no peer mean); the zero-initialised element starts exactly at the network without it in every mode, the
``self`` mode included; the sign of the mixture mean follows the sign of the own return; the matrix receives gradient; the
key is hash-neutral at its default and refused without the structured location; a network with it trains and saves.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import trainer
from rmf.config import ConfigError, load_config
from rmf.models.loc_signals import REL_CLIP, REL_WINDOWS, OwnSignals, own_signals, rel_min_obs
from rmf.models.net import Net
from rmf.trainer import batch_to_torch
from test_latvora_v2 import WEIGHTS, _net_cfg, _train_cfg, async_world, v2_store  # noqa: F401  (fixtures)
from test_loc_signals import OUT_KEYS, _its, _nb, rel_world  # noqa: F401  (fixture)

SU = dict(loc_mode="structured", head_scale="unit")


def _net(w, seed=0, **kw) -> Net:
    torch.manual_seed(seed)
    return Net(_net_cfg(w, **kw), lookback=w.dcfg.lookback).eval()


def test_own_signals_equal_the_reference_sums_of_the_targets_visible_returns(rel_world):
    b = _nb(rel_world, _its(rel_world))
    tb = batch_to_torch(b, torch.device("cpu"))
    own, ok = own_signals(tb)
    z, o = b["tgt_pair_z"].astype(np.float64), b["tgt_pair_obs"]
    lp = z.shape[1]
    for j, w in enumerate(REL_WINDOWS):
        if w > lp:
            assert not ok[:, j].any() and (own[:, j] == 0).all()
            continue
        n = o[:, lp - w:].sum(1)
        ref = np.where(o[:, lp - w:], z[:, lp - w:], 0.0).sum(1) / np.sqrt(np.maximum(n, 1))
        want_ok = n >= rel_min_obs(w)
        np.testing.assert_array_equal(ok[:, j].numpy(), want_ok)
        np.testing.assert_allclose(own[:, j].numpy(), np.where(want_ok, np.clip(ref, -REL_CLIP, REL_CLIP), 0.0), atol=1e-5)
    assert ok.any() and (own.abs() > 0).any()


@pytest.mark.parametrize("mode,shape", [("self", "conditional"), ("relational", "conditional"), ("self", "pooled"),
                                        ("relational", "pooled"), ("pooled", "pooled")])
def test_zero_initialised_element_is_exactly_the_network_without_it(rel_world, mode, shape):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    kw = dict(mode=mode, head_shape=shape, **SU)
    a, b_ = _net(w, **kw), _net(w, loc_own=True, **kw)
    missing = b_.load_state_dict(a.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"loc_own.own_weight"} and not missing.unexpected_keys
    assert b_.n_params() == a.n_params() + len(REL_WINDOWS) * b_.loc_own.own_weight.shape[1]
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
    for key in OUT_KEYS:
        assert torch.equal(oa[key], ob[key]), key


@pytest.mark.parametrize("shape", ["conditional", "pooled"])
def test_sign_of_the_mean_follows_the_own_return_and_the_matrix_gets_gradient(rel_world, shape):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    kw = dict(mode="self", head_shape=shape, drift_mode="zero", **SU)
    base, net = _net(w, **kw), _net(w, loc_own=True, **kw)
    net.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        net.loc_own.own_weight.zero_()
        net.loc_own.own_weight[2, -1] = 0.05          # 21-bar window, constant column of the Fourier basis (+ const)
        m0 = (torch.softmax(base(tb)["logits"], -1) * base(tb)["mu"]).sum(-1)
        out = net(tb)
        m1 = (torch.softmax(out["logits"], -1) * out["mu"]).sum(-1)
    own, ok = own_signals(tb)
    d = (m1 - m0)[:, 0]
    sel = ok[:, 2] & (own[:, 2].abs() > 0.2)
    assert sel.sum() >= 5
    assert (torch.sign(d[sel]) == torch.sign(own[sel, 2])).all()
    assert (d[~ok[:, 2]].abs() < 1e-6).all()          # no observed window -> exactly no shift
    net.train()
    out = net(tb)
    (out["mu"].sum() + out["logits"].sum()).backward()
    assert net.loc_own.own_weight.grad is not None and net.loc_own.own_weight.grad.abs().sum() > 0


def test_key_is_hash_neutral_refused_without_structured_location_and_trains(v2_store, tmp_path):
    base = load_config(overrides=["label.span_slack_seconds=0"])
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "net.loc_own")
    assert C.config_hash(base) == C.config_hash(stripped)
    on = load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.loc_mode=structured", "net.loc_own=true"])
    off = load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.loc_mode=structured"])
    assert C.config_hash(on) != C.config_hash(off)
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.loc_own=true"])
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.loc_mode=structured", "net.loc_own=true",
                               "data.pair_window=8"])
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__loc_own=True, net__cross_channel=False, net__scale_pool_stats=["mean"])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["loc_own"] is True and "loc_own.own_weight" in a.tensors
    assert np.isfinite(rep["selection"]["raw_score"])
    assert isinstance(OwnSignals, type)


# ----------------------------------------------------------------------------------------------- relative_v2 (D2 fix)
def test_relative_v2_peers_must_share_the_calendar_too(rel_world):
    """A same-class context on ANOTHER calendar is not a peer under "relative_v2": its signals equal those of "relative"
    with that context moved to another class; with one calendar per class both rules coincide."""
    from rmf.models.loc_signals import CALENDAR_COL, CLASS_COL, LOC_SIGNALS, relative_signals
    from test_loc_signals import _valid

    assert "relative_v2" in LOC_SIGNALS
    b = _nb(rel_world, _its(rel_world))
    tb = batch_to_torch(b, torch.device("cpu"))
    valid = torch.as_tensor(_valid(b))
    r1, ok1, _ = relative_signals(tb, valid)
    r2, ok2, _ = relative_signals(tb, valid, by_calendar=True)
    same_cal = (tb["ctx_cat"][..., CALENDAR_COL] == tb["tgt_cat"][:, CALENDAR_COL].unsqueeze(1)) | ~valid
    same_cls = tb["ctx_cat"][..., CLASS_COL] == tb["tgt_cat"][:, CLASS_COL].unsqueeze(1)
    if bool((same_cal | ~same_cls).all()):            # every same-class peer shares the calendar here
        assert torch.equal(r1, r2) and torch.equal(ok1, ok2)
    moved = dict(tb)
    cat = tb["ctx_cat"].clone()
    flip = torch.zeros_like(valid)
    flip[:, ::2] = True                                # half of the context slots get another calendar
    cat[..., CALENDAR_COL] = torch.where(flip, torch.full_like(cat[..., CALENDAR_COL], 99), cat[..., CALENDAR_COL])
    moved["ctx_cat"] = cat
    ref = dict(tb)
    cat_r = tb["ctx_cat"].clone()
    cat_r[..., CLASS_COL] = torch.where(flip, torch.full_like(cat_r[..., CLASS_COL], 98), cat_r[..., CLASS_COL])
    ref["ctx_cat"] = cat_r
    rv, okv, _ = relative_signals(moved, valid, by_calendar=True)
    rr, okr, _ = relative_signals(ref, valid, by_calendar=True)
    assert torch.equal(rv, rr) and torch.equal(okv, okr)
    assert not torch.equal(rv, r2) or not torch.equal(okv, ok2)      # the rule really changed something
    # the network: "relative_v2" builds the same parameter as "relative" and starts at the network without signals
    kw = dict(mode="relational", head_shape="pooled", loc_signals="relative_v2", **SU)
    n2, n0 = _net(rel_world, **kw), _net(rel_world, mode="relational", head_shape="pooled", **SU)
    n2.load_state_dict(n0.state_dict(), strict=False)
    assert n2.loc_signals is not None and n2.loc_signals.by_calendar
    with torch.no_grad():
        o2, o0 = n2(tb), n0(tb)
    for key in OUT_KEYS:
        assert torch.equal(o2[key], o0[key]), key


# ----------------------------------------------------------------------------------------- L27 symmetric head (D-B)
def _p_up(out):
    w = torch.softmax(out["logits"].double(), -1)
    return (w * torch.special.ndtr(out["mu"].double() / out["sigma"].double())).sum(-1)


@pytest.mark.parametrize("shape", ["conditional", "pooled"])
def test_symmetric_head_gives_p_up_one_half_and_starts_at_the_same_distribution(rel_world, shape):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    kw = dict(mode="self", head_shape=shape, drift_mode="zero", mixture_k=4, **SU)
    a, b_ = _net(w, **kw), _net(w, head_symmetric=True, **kw)
    b_.load_state_dict(a.state_dict())                       # no new parameter
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
        x = torch.linspace(-3, 3, 13, dtype=torch.float64)
        def cdf(o):
            ww = torch.softmax(o["logits"].double(), -1)[..., None]
            return (ww * torch.special.ndtr((x - o["mu"].double()[..., None]) / o["sigma"].double()[..., None])).sum(-2)
        torch.testing.assert_close(cdf(oa), cdf(ob), atol=1e-6, rtol=0)          # same start (symmetric initial means)
        torch.manual_seed(3)
        for p in b_.head.parameters():                                         # any weights: still symmetric
            p.add_(torch.randn_like(p) * 0.5)
        ob = b_(tb)
        pu = _p_up(ob)
        torch.testing.assert_close(pu, torch.full_like(pu, 0.5), atol=1e-6, rtol=0)   # float32 outputs
        ww = torch.softmax(ob["logits"].double(), -1)
        m = (ww * ob["mu"].double()).sum(-1)
        v = (ww * (ob["sigma"].double() ** 2 + ob["mu"].double() ** 2)).sum(-1)
        torch.testing.assert_close(m, torch.zeros_like(m), atol=1e-6, rtol=0)   # float32 outputs
        torch.testing.assert_close(v, torch.ones_like(v), atol=1e-5, rtol=0)     # unit head scale is kept
        pa = _p_up(a(tb))
        for p in a.head.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        assert (_p_up(a(tb)) - 0.5).abs().max() > 1e-3                          # the free shape is not symmetric
    # a signed shift moves P(up) off 1/2 in its own direction
    net = _net(w, head_symmetric=True, loc_own=True, **kw)
    with torch.no_grad():
        net.loc_own.own_weight[2, -1] = 0.05
        own, ok = own_signals(tb)
        pu = _p_up(net(tb))[:, 0]
    sel = ok[:, 2] & (own[:, 2].abs() > 0.2)
    assert (torch.sign(pu[sel] - 0.5) == torch.sign(own[sel, 2])).all()
    assert pa.shape == pu.shape[:1] + pa.shape[1:]


def test_symmetric_head_config_rules_and_training(v2_store, tmp_path):
    with pytest.raises(ConfigError):
        load_config(overrides=["net.family=D", "net.head_symmetric=true"])
    with pytest.raises(ConfigError):
        load_config(overrides=["net.family=D", "net.loc_mode=structured", "net.head_symmetric=true", "net.mixture_k=3"])
    base = load_config(overrides=["label.span_slack_seconds=0"])
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "net.head_symmetric")
    assert C.config_hash(base) == C.config_hash(stripped)
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__head_symmetric=True, net__mixture_k=4, net__cross_channel=False,
                     net__scale_pool_stats=["mean"])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["head_symmetric"] is True and np.isfinite(rep["selection"]["raw_score"])


# ------------------------------------------------------------------------------ L28 linear scale backbone over tgt_q
@pytest.mark.parametrize("mlp", [True, False])
def test_termstruct_q_skip_starts_at_the_network_without_it_and_is_log_linear_in_the_query_scalars(rel_world, mlp):
    from rmf.models.fourier import termstruct_basis
    from rmf.models.scale_branch import last_bar_features, skip_feature_names

    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    kw = dict(mode="self", head_shape="pooled", drift_mode="zero", **SU)
    a = _net(w, scale_skip="termstruct", scale_mlp=mlp, **kw)
    b_ = _net(w, scale_skip="termstruct_q", scale_mlp=mlp, **kw)
    nq = tb["tgt_q"].shape[-1]
    J0 = len(skip_feature_names(b_.cfg.n_features))
    assert b_.scale_branch.skip_names[J0:] == tuple(f"q{i}" for i in range(nq))
    sd = a.state_dict()
    sd["scale_branch.skip_w"] = torch.cat([sd["scale_branch.skip_w"],
                                           torch.zeros(nq, sd["scale_branch.skip_w"].shape[1])], dim=0)
    b_.load_state_dict(sd)
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
        for key in OUT_KEYS:
            assert torch.equal(oa[key], ob[key]), key
        g = torch.Generator().manual_seed(5)
        dw = torch.randn(nq, b_.scale_branch.skip_w.shape[1], generator=g) * 0.02
        b_.scale_branch.skip_w[J0:] += dw
        ob2 = b_(tb)
        want = torch.einsum("bj,jm,bqm->bq", tb["tgt_q"].double(), dw.double(), termstruct_basis(tb["queries"]).double())
        got = torch.log(ob2["scale_mult"].double()) - torch.log(ob["scale_mult"].double())
        inside = (torch.log(ob2["scale_mult"]).abs() < b_.cfg.sigma_term_clip - 1e-3)
        torch.testing.assert_close(got[inside], want[inside], atol=1e-5, rtol=0)
        assert inside.float().mean() > 0.9
    assert last_bar_features is not None


def test_termstruct_q_config_and_training(v2_store, tmp_path):
    load_config(overrides=["net.family=D", "net.scale_skip=termstruct_q"])
    load_config(overrides=["net.family=D", "net.loc_mode=structured", "net.head_scale=unit", "net.head_shape=pooled", "net.mode=self",
                           "net.scale_skip=termstruct_q", "net.scale_mlp=false"])
    with pytest.raises(ConfigError):
        load_config(overrides=["net.scale_skip=termstruct_q"])                 # family B has no scale branch
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__scale_skip="termstruct_q", net__cross_channel=False,
                     net__scale_pool_stats=["mean"], feature__calendar_har=True)
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["scale_skip"] == "termstruct_q" and np.isfinite(rep["selection"]["raw_score"])


# ----------------------------------------------------------------------------------- L30 per-class scale offset
@pytest.mark.parametrize("mlp", [True, False])
def test_scale_class_offset_starts_neutral_moves_only_its_class_and_gets_gradient(rel_world, mlp):
    from rmf.models.fourier import termstruct_basis

    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    kw = dict(mode="self", head_shape="pooled", drift_mode="zero", scale_skip="termstruct", scale_mlp=mlp, **SU)
    a, b_ = _net(w, **kw), _net(w, scale_class=True, **kw)
    missing = b_.load_state_dict(a.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"scale_branch.class_w"}
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
        for key in OUT_KEYS:
            assert torch.equal(oa[key], ob[key]), key
        cls = tb["tgt_cat"][:, 0]
        c0 = int(cls[0])
        assert (cls != c0).any(), "the fixture needs two classes"
        b_.scale_branch.class_w[c0] = torch.tensor([0.05, -0.02, 0.03, 0.01, 0.0])[: b_.scale_branch.class_w.shape[1]]
        ob2 = b_(tb)
        got = torch.log(ob2["scale_mult"].double()) - torch.log(ob["scale_mult"].double())
        want = torch.einsum("bqm,m->bq", termstruct_basis(tb["queries"]).double(), b_.scale_branch.class_w[c0].double())
        sel = cls == c0
        inside = torch.log(ob2["scale_mult"]).abs() < b_.cfg.sigma_term_clip - 1e-3
        torch.testing.assert_close(got[sel & inside.all(-1)], want[sel & inside.all(-1)], atol=1e-5, rtol=0)
        assert torch.equal(ob2["scale_mult"][~sel], ob["scale_mult"][~sel])       # other classes untouched
    b_.train()
    out = b_(tb)
    out["scale_mult"].sum().backward()
    g = b_.scale_branch.class_w.grad
    assert g is not None and g[c0].abs().sum() > 0
    present = set(int(x) for x in cls.unique())
    for c in range(g.shape[0]):
        if c not in present:
            assert g[c].abs().sum() == 0


# ------------------------------------------------------------------------- L32 state-conditioned pooled shape
@pytest.mark.parametrize("mode", ["self", "relational"])
def test_shape_state_starts_at_the_pooled_head_keeps_unit_variance_and_learns(rel_world, mode):
    w = rel_world
    tb = batch_to_torch(_nb(w, _its(w)), torch.device("cpu"))
    kw = dict(mode=mode, head_shape="pooled", drift_mode="zero", **SU)
    a, b_ = _net(w, **kw), _net(w, shape_state=True, **kw)
    missing = b_.load_state_dict(a.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"head.shape_state_w", "head.shape_state_b"}
    with torch.no_grad():
        oa, ob = a(tb), b_(tb)
        for key in OUT_KEYS:
            assert torch.equal(oa[key], ob[key]), key
        torch.manual_seed(1)
        b_.head.shape_state_w.add_(torch.randn_like(b_.head.shape_state_w) * 0.3)
        ob2 = b_(tb)
        ww = torch.softmax(ob2["logits"].double(), -1)
        m = (ww * ob2["mu"].double()).sum(-1)
        v = (ww * (ob2["sigma"].double() ** 2 + ob2["mu"].double() ** 2)).sum(-1) - m ** 2
        torch.testing.assert_close(m, torch.zeros_like(m), atol=1e-5, rtol=0)          # still zero mean (drift zero)
        torch.testing.assert_close(v, torch.ones_like(v), atol=1e-4, rtol=0)           # still unit variance (L16)
        # the shape now differs across rows of the same (d, h) cell: it depends on the state
        assert (ob2["logits"][:, 0] - ob2["logits"][:1, 0]).abs().max() > 1e-4
        torch.testing.assert_close(ob2["scale_mult"], ob["scale_mult"])                 # the scale path is untouched
    b_.train()
    out = b_(tb)
    (out["logits"].sum() + out["sigma"].sum()).backward()
    assert b_.head.shape_state_w.grad is not None and b_.head.shape_state_w.grad.abs().sum() > 0


def test_shape_state_config_rules_and_training(v2_store, tmp_path):
    with pytest.raises(ConfigError):
        load_config(overrides=["net.family=D", "net.shape_state=true"])                 # conditional head
    base = load_config(overrides=["label.span_slack_seconds=0"])
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "net.shape_state")
    assert C.config_hash(base) == C.config_hash(stripped)
    store, _ = v2_store
    cfg = _train_cfg(mode="self", epochs=1, net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                     net__drift_mode="zero", net__shape_state=True, net__cross_channel=False,
                     net__scale_pool_stats=["mean"])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["shape_state"] is True and "head.shape_state_w" in a.tensors
    assert np.isfinite(rep["selection"]["raw_score"])


def test_heads_build_exactly_their_own_layers_with_and_without_shape_state(rel_world):
    """Regression: the L32 edit once attached the conditional head's layers to the pooled head."""
    w = rel_world
    for shape in ("pooled", "conditional"):
        for st in ((False, True) if shape == "pooled" else (False,)):
            net = _net(w, mode="self", head_shape=shape, drift_mode="zero", shape_state=st, **SU)
            keys = {k for k in net.state_dict() if k.startswith("head.")}
            if shape == "pooled":
                want = {"head.shape_lin.weight", "head.shape_lin.bias"} | (
                    {"head.shape_state_w", "head.shape_state_b"} if st else set())
                assert keys == want, keys
                assert (net.head.shape_lin.weight == 0).all() and net.head.shape_lin.bias.abs().sum() > 0
            else:
                assert {"head.fc1.weight", "head.fc2.weight"} <= keys and not any("shape_" in k for k in keys)
                assert (net.head.fc2.weight == 0).all()
