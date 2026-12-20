"""Network options (L2 HAR skip, L3b pool statistics, L4 context dropout, L5 EMA, L11 cross channel,
L12 event-time anchors).  Synthetic panels only; CPU; tiny nets.

Contract under test: every v2 element is off by default and then the model/sampler/trainer are the pilot contract
(key sets, config hashes, serialised configs, checkpoints); switched on, each element is causal, permutation invariant,
never read in ``self`` mode and starts exactly at the model without it (zero initialisation).
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

import release_shape as RS
from conftest import build_world, small_overrides
from rmf import artifact as art
from rmf import config as C
from rmf import trainer
from rmf.calibration import ProtocolWeights
from rmf.config import ConfigError, iso_to_ns, load_config
from rmf.models.cross_channel import (N_SCALE_FEATS, CrossChannel, cross_tokens, lead_pairs, n_summary_features,
                                      n_token_features)
from rmf.models.net import Net, NetConfig
from rmf.models.scale_branch import ScaleBranch, masked_order_stat
from rmf.sampler import BATCH_KEYS, FRESH_KEYS, DataConfig, anchors, anchors_for, build_batch
from rmf.synthetic import async_oracle, make_async_bars, make_synthetic_bars
from rmf.trainer import WeightEMA, batch_to_torch

DAY = 86400.0
DAY_NS = int(DAY * 1e9)
V2_DATA = ["data.fresh_pairs=true", "data.anchor_mode=event", "data.event_anchor_max=1"]


# ----------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def async_world():
    cfg = load_config(overrides=small_overrides() + V2_DATA + ["feature.vol_estimator=yang_zhang",
                                                               "feature.extra_scale_features=true"])
    bars, inst = make_async_bars(6, 500, DAY, 3)
    return build_world(bars, inst, cfg, bar_seconds=DAY)


def _net_cfg(world, **kw) -> NetConfig:
    base = dict(family="D", d_model=16, heads=2, layers=2, r_latent=4, mixture_k=3,
                cat_vocab_sizes=tuple(len(world.meta.vocab[f]) + 1 for f in ("asset_class", "quote_currency", "calendar_id",
                                                                             "volume_kind", "price_adjustment")),
                n_features=world.prepared.n_features, n_q=5, dropout=0.0)
    base.update(kw)
    return NetConfig(**base).validate()


def _batch(world, items, *, dcfg=None, augment=False, rng=None, placebo=False, split_start=None):
    d = np.array([0, 0, 1], dtype=np.int64)
    h = np.array([1, 3, 1], dtype=np.int64)
    return build_batch(world.prepared, items, world.panel, d, h, dcfg or world.dcfg, exit_before_ns=None, rng=rng,
                       augment=augment, placebo=placebo, with_labels=True, label_cfg=world.lcfg, split_start_ns=split_start)


def _items(world, mode="event", n=24):
    lo = world.truth["t0_ns"] + 200 * DAY_NS
    return anchors(world.prepared, world.panel, lo, lo + 40 * DAY_NS, mode=mode, event_max=1)[:n]


def _perturb_zero_init(net: Net, seed=0):
    g = torch.Generator().manual_seed(seed)
    layers = list(net.fusion.zero_init_layers())
    if net.scale_branch is not None:
        layers += net.scale_branch.zero_init_layers()
        if net.scale_branch.har is not None:
            layers.append(net.scale_branch.har)
    if net.cross is not None:
        layers += net.cross.zero_init_layers()
    with torch.no_grad():
        for lin in layers:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.3)


# ----------------------------------------------------------------------------------------------------- config
def test_v2_keys_default_to_the_pilot_contract_and_leave_hashes_and_serialised_configs_unchanged():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    assert cfg["data"]["fresh_pairs"] is False and cfg["data"]["anchor_mode"] == "target_close"
    assert cfg["net"]["cross_channel"] is False and cfg["net"]["scale_pool_stats"] == ["mean"]
    assert cfg["train"]["ema_decay"] == 0.0 and cfg["train"]["gate_l1"] == 0.0 and cfg["net"]["context_dropout"] == 0.0
    assert cfg["train"]["row_stride"] == 0 and cfg["train"]["loc_l2"] == 0.0 and cfg["net"]["loc_mode"] == "free"
    assert cfg["net"]["scale_skip"] == "none" and cfg["net"]["query_basis"] == "fourier"          # L17 / L18
    assert cfg["data"]["horizon_sampling"] == "loguniform"
    assert cfg["net"]["head_shape"] == "conditional" and cfg["net"]["scale_mlp"] is True          # L19 / L20
    assert cfg["net"]["drift_mode"] == "free" and cfg["net"]["loc_signals"] == "none"             # L21 / L22
    assert cfg["train"]["dedupe_bars"] is False and cfg["train"]["anchor_phase"] == "fixed"       # L23
    stripped = copy.deepcopy(cfg)
    for path in ("data.fresh_pairs", "data.anchor_mode", "data.event_anchor_max", "net.scale_hidden", "net.scale_layers",
                 "net.scale_har_skip", "net.scale_pool_stats", "net.context_dropout", "net.pair_min_obs",
                 "net.cross_channel", "net.cross_dim", "train.ema_decay", "train.gate_l1", "train.row_stride", "train.loc_l2", "net.loc_mode", "net.head_scale",
                 "net.scale_skip", "net.query_basis", "data.horizon_sampling", "net.head_shape", "net.scale_mlp",
                 "net.drift_mode", "net.loc_signals", "train.dedupe_bars", "train.anchor_phase"):
        C._del_path(stripped, path)
    assert C.config_hash(cfg) == C.config_hash(stripped)                    # hash-neutral at the defaults
    # L23 keys at their default are not serialised into an artifact (model id of the code before them)
    assert not ({"dedupe_bars", "anchor_phase"} & set(trainer.artifact_train_config(cfg["train"])))
    no_l23 = {k: v for k, v in cfg["train"].items() if k not in ("dedupe_bars", "anchor_phase")}
    assert trainer.artifact_train_config(cfg["train"]) == trainer.artifact_train_config(no_l23) == no_l23
    for on in ("train.dedupe_bars=true", "train.anchor_phase=rotate"):
        assert C.config_hash(load_config(overrides=["label.span_slack_seconds=0", "data.row_stride=3", on])) != C.config_hash(
            load_config(overrides=["label.span_slack_seconds=0", "data.row_stride=3"]))
    on = load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.cross_channel=true"])
    assert C.config_hash(on) != C.config_hash(cfg)
    ncfg = NetConfig(cat_vocab_sizes=(2, 2, 2, 2, 2))
    assert not (set(NetConfig._V2_DEFAULTS) & set(ncfg.to_dict()))          # defaults are not serialised
    assert {"scale_skip", "query_basis", "head_shape", "scale_mlp"} <= set(NetConfig._V2_DEFAULTS)
    assert ncfg.head_shape == "conditional" and ncfg.scale_mlp is True
    assert DataConfig.from_config(cfg).horizon_sampling == "loguniform"
    for on in ("net.scale_skip=termstruct", "net.query_basis=termstruct", "data.horizon_sampling=grid_mix"):
        assert C.config_hash(load_config(overrides=["label.span_slack_seconds=0", "net.family=D", on])) != C.config_hash(
            load_config(overrides=["label.span_slack_seconds=0", "net.family=D"]))
    # L19 / L20 (each needs the keys it builds on; switched on, the hash and the serialised config change)
    v3 = ["label.span_slack_seconds=0", "net.family=D", "net.loc_mode=structured", "net.head_scale=unit",
          "net.scale_skip=termstruct"]
    for on in ("net.head_shape=pooled", "net.scale_mlp=false"):
        assert C.config_hash(load_config(overrides=v3 + [on])) != C.config_hash(load_config(overrides=v3))
    d3 = ncfg.replace(family="D", loc_mode="structured", head_scale="unit", scale_skip="termstruct", head_shape="pooled",
                      scale_mlp=False, mode="self").validate().to_dict()
    assert d3["head_shape"] == "pooled" and d3["scale_mlp"] is False and NetConfig.from_dict(d3).to_dict() == d3
    # L21 / L22 (both need the structured location; switched on, the hash and the serialised config change)
    assert {"drift_mode", "loc_signals"} <= set(NetConfig._V2_DEFAULTS)
    assert ncfg.drift_mode == "free" and ncfg.loc_signals == "none" and not ({"drift_mode", "loc_signals"} & set(d3))
    for on in ("net.drift_mode=zero", "net.loc_signals=relative"):
        assert C.config_hash(load_config(overrides=v3 + [on])) != C.config_hash(load_config(overrides=v3))
        with pytest.raises(ConfigError):
            load_config(overrides=["label.span_slack_seconds=0", "net.family=D", on])              # free location
    d4 = ncfg.replace(family="D", loc_mode="structured", drift_mode="zero", loc_signals="relative").validate().to_dict()
    assert d4["drift_mode"] == "zero" and d4["loc_signals"] == "relative" and NetConfig.from_dict(d4).to_dict() == d4
    d2 = ncfg.replace(family="D", cross_channel=True, scale_pool_stats=("mean", "max")).to_dict()
    assert d2["cross_channel"] is True and d2["scale_pool_stats"] == ["mean", "max"]
    assert NetConfig.from_dict(d2).cross_channel is True


@pytest.mark.parametrize("bad", ["data.anchor_mode=intraday", "data.event_anchor_max=0", "net.scale_pool_stats=[\"p90\"]",
                                 "net.scale_pool_stats=[\"mean\",\"mode\"]", "net.context_dropout=1.0",
                                 "train.ema_decay=1.0", "train.gate_l1=-1", "net.pair_min_obs=1", "net.cross_dim=0"])
def test_schema_rejects_bad_v2_values(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", bad])


def test_cross_channel_is_refused_for_family_c():
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.family=C", "net.cross_channel=true"])
    with pytest.raises(ValueError):
        NetConfig(family="C", cross_channel=True, cat_vocab_sizes=(2,) * 5).validate()


# ----------------------------------------------------------------------------------------------------- anchors (L12)
def test_event_anchors_equal_close_anchors_on_a_synchronous_panel(make_world):
    w = make_world("leadlag", n_streams=4, n_bars=300)
    lo, hi = w.truth["t0_ns"] + 50 * DAY_NS, w.truth["t0_ns"] + 250 * DAY_NS
    assert anchors(w.prepared, w.panel, lo, hi, mode="event", event_max=3) == anchors(w.prepared, w.panel, lo, hi)


def test_event_anchors_add_strictly_intra_bar_asofs_with_the_same_last_bar(async_world):
    w = async_world
    lo, hi = w.truth["t0_ns"] + 100 * DAY_NS, w.truth["t0_ns"] + 160 * DAY_NS
    close = anchors(w.prepared, w.panel, lo, hi)
    ev = anchors(w.prepared, w.panel, lo, hi, mode="event", event_max=2)
    assert set(close) <= set(ev) and len(ev) > len(close)
    assert ev == anchors(w.prepared, w.panel, lo, hi, mode="event", event_max=2)          # deterministic
    extra = sorted(set(ev) - set(close))
    per_bar: dict = {}
    for sid, k, asof in extra:
        ps = w.prepared.streams[sid]
        assert ps.available[k] < asof < hi
        if k + 1 < ps.available.shape[0]:
            assert asof < ps.available[k + 1]
        assert int(np.searchsorted(ps.available, asof, side="right") - 1) == k           # k is still the last visible bar
        others = np.concatenate([w.prepared.streams[c].available for c in w.panel.context_streams if c != sid])
        assert asof in others                                                             # an actual information event
        per_bar[(sid, k)] = per_bar.get((sid, k), 0) + 1
    assert max(per_bar.values()) <= 2
    # two venues half a bar apart: exactly one event time per target bar, whatever the cap
    assert len(extra) == len(anchors(w.prepared, w.panel, lo, hi, mode="event", event_max=1)) - len(close)
    assert anchors_for(w.prepared, w.panel, lo, hi, w.dcfg) == anchors(w.prepared, w.panel, lo, hi, mode="event", event_max=1)
    with pytest.raises(ValueError):
        anchors(w.prepared, w.panel, lo, hi, mode="bogus")


# ----------------------------------------------------------------------------------------------------- fresh keys (L11)
def test_fresh_keys_exist_only_when_configured(async_world, make_world):
    b = _batch(async_world, _items(async_world))
    assert set(b) == set(BATCH_KEYS) | set(FRESH_KEYS)
    w0 = make_world("leadlag", n_streams=3, n_bars=200)
    items = anchors(w0.prepared, w0.panel, w0.truth["t0_ns"] + 100 * DAY_NS, w0.truth["t0_ns"] + 120 * DAY_NS)
    b0 = build_batch(w0.prepared, items, w0.panel, [1], [1], w0.dcfg, exit_before_ns=None, label_cfg=w0.lcfg)
    assert set(b0) == set(BATCH_KEYS)


def test_fresh_values_are_the_context_bars_that_closed_after_the_targets_last_bar(async_world):
    w = async_world
    items = _items(w, n=60)
    b = _batch(w, items)
    ctx = sorted(w.panel.context_streams)
    group = dict(zip(w.truth["sids"], w.truth["group"]))
    n_event = 0
    for i, (sid, k, asof) in enumerate(items):
        ps = w.prepared.streams[sid]
        tclose = ps.close_time[k]
        for j, c in enumerate(ctx):
            pc = w.prepared.streams[c]
            sel = (pc.close_time > tclose) & (pc.available <= asof) & pc.obs
            if c == sid or not b["ctx_valid"][i, j]:
                assert b["fresh_n"][i, j] == 0 and b["fresh_z"][i, j] == 0 and b["fresh_sq"][i, j] == 0
                continue
            x0 = pc.X[sel, 0].astype(np.float64)
            assert b["fresh_n"][i, j] == sel.sum()
            assert b["fresh_z"][i, j] == pytest.approx(x0.sum(), abs=1e-5)
            assert b["fresh_sq"][i, j] == pytest.approx((x0 * x0).sum(), abs=1e-4)
            if asof == ps.available[k]:                    # own-close anchor: nothing can be fresher than the target
                assert sel.sum() == 0
            elif group[c] != group[sid]:                   # event anchor: the other venue's bar closed in between
                assert sel.sum() == 1
                n_event += 1
    assert n_event > 0


def test_fresh_values_do_not_depend_on_data_after_the_asof(async_world):
    w = async_world
    items = _items(w, n=30)
    full = _batch(w, items)
    cut = trainer.truncate_prepared(w.prepared, max(i[2] for i in items) + 1)
    cut_b = build_batch(cut, items, w.panel, [0, 0, 1], [1, 3, 1], w.dcfg, exit_before_ns=None, with_labels=False)
    for key in FRESH_KEYS + ("pair_z", "ctx_x", "tgt_x"):
        np.testing.assert_array_equal(full[key], cut_b[key])


def test_fresh_keys_are_blanked_with_their_context_and_follow_the_donor_under_placebo(async_world):
    w = async_world
    items = _items(w, n=40)
    b = _batch(w, items, augment=True, rng=np.random.default_rng(0))
    inv = ~b["ctx_valid"]
    assert inv.any()
    for key in FRESH_KEYS:
        assert (b[key][inv] == 0).all()
    late = anchors(w.prepared, w.panel, w.truth["t0_ns"] + 400 * DAY_NS, w.truth["t0_ns"] + 430 * DAY_NS, mode="event",
                   event_max=1)[:30]
    pb = _batch(w, late, placebo=True, rng=np.random.default_rng(1), split_start=w.truth["t0_ns"] + 50 * DAY_NS)
    real = _batch(w, [it for it, keep in zip(late, np.isin(np.arange(len(late)), pb["meta"]["placebo_dropped"], invert=True)) if keep])
    assert pb["fresh_z"].shape == real["fresh_z"].shape and (pb["placebo_asof"] > 0).all()
    assert not np.array_equal(pb["fresh_z"], real["fresh_z"])              # built at the donor time, not at the real asof
    np.testing.assert_array_equal(pb["tgt_x"], real["tgt_x"])              # target side stays at the real asof


# ----------------------------------------------------------------------------------------------------- cross channel
def test_cross_tokens_shapes_and_hand_computed_fresh_signal(async_world):
    w = async_world
    b = _batch(w, _items(w, n=32))
    tb = batch_to_torch(b, torch.device("cpu"))
    valid = tb["ctx_valid"] & ~tb["econ_excl"]
    lags = (1, 2, 3)
    tok, summ = cross_tokens(tb, valid, lags, shrinkage=10.0, min_obs=8)
    assert tok.shape == (len(b["asof"]), valid.shape[1], n_token_features(lags)) and summ.shape[1] == n_summary_features(lags)
    assert lead_pairs(lags) == [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
    assert torch.isfinite(tok).all() and torch.isfinite(summ).all() and (tok[~valid] == 0).all()
    # numpy reference of signal 0: sum_j rho0_j fz_j / sum_j |rho0_j| over contexts with a fresh bar
    lp = b["pair_z"].shape[-1]
    for i in range(len(b["asof"])):
        num = den = 0.0
        for j in range(valid.shape[1]):
            if not bool(valid[i, j]) or b["fresh_n"][i, j] == 0:
                continue
            m = b["pair_obs"][i, j] & b["tgt_pair_obs"][i]
            n = int(m.sum())
            if n < 8:
                continue
            a_, t_ = b["pair_z"][i, j][m].astype(np.float64), b["tgt_pair_z"][i][m].astype(np.float64)
            rho = float(np.corrcoef(a_, t_)[0, 1]) * n / (n + 10.0)
            fz = float(np.clip(b["fresh_z"][i, j] / np.sqrt(b["fresh_n"][i, j]), -10, 10))
            num += rho * fz
            den += abs(rho)
        want = num / den if den > 1e-6 else 0.0
        assert float(summ[i, 0]) == pytest.approx(want, abs=2e-4)
    assert lp == w.dcfg.pair_window
    # too few joint observations: every correlation is masked, so every lead signal is exactly 0
    _, summ_m = cross_tokens(tb, valid, lags, shrinkage=10.0, min_obs=lp + 1)
    n_lead = 1 + len(lags) + len(lead_pairs(lags))
    assert (summ_m[:, :n_lead] == 0).all()
    # the batch without fresh keys = a batch whose contexts have no fresh bars
    tb2 = {k: v for k, v in tb.items() if k not in FRESH_KEYS}
    tok2, summ2 = cross_tokens(tb2, valid, lags, shrinkage=10.0, min_obs=8)
    assert (summ2[:, 0] == 0).all() and tok2.shape == tok.shape


def test_cross_channel_starts_exactly_at_the_model_without_it(async_world):
    w = async_world
    tb = batch_to_torch(_batch(w, _items(w)), torch.device("cpu"))
    torch.manual_seed(0)
    base = Net(_net_cfg(w), lookback=w.dcfg.lookback).eval()
    v2 = Net(_net_cfg(w, cross_channel=True, scale_pool_stats=("mean", "p90", "max"), scale_har_skip=True),
             lookback=w.dcfg.lookback).eval()
    sd = v2.state_dict()
    for k, v in base.state_dict().items():
        if k.startswith("scale_branch.mlp.0."):
            continue                                        # first scale layer has more input columns in v2
        sd[k] = v.clone()
    v2.load_state_dict(sd)
    with torch.no_grad():
        o1, o2 = base(tb), v2(tb)
    for key in ("logits", "mu", "sigma"):
        assert torch.equal(o1[key], o2[key])                # zero-initialised residual and location skip
    assert torch.equal(o2["scale_mult"], torch.ones_like(o2["scale_mult"]))
    assert v2.cross is not None and v2.scale_branch.n_cross == N_SCALE_FEATS and len(v2.scale_branch.extra_stats) == 2


def test_parameter_count_is_equal_across_modes_with_every_v2_element(async_world):
    w = async_world
    kw = dict(cross_channel=True, scale_pool_stats=("mean", "median", "p90", "max"), scale_har_skip=True, scale_hidden=24,
              scale_layers=3)
    counts = {m: Net(_net_cfg(w, mode=m, **kw), lookback=w.dcfg.lookback).n_params() for m in ("relational", "pooled", "self", "placebo")}
    assert len(set(counts.values())) == 1
    assert counts["self"] > Net(_net_cfg(w, mode="self"), lookback=w.dcfg.lookback).n_params()


def test_self_mode_never_reads_context_pair_or_fresh_tensors(async_world):
    w = async_world
    b = _batch(w, _items(w))
    net = Net(_net_cfg(w, mode="self", cross_channel=True, scale_pool_stats=("mean", "p90", "max"), scale_har_skip=True),
              lookback=w.dcfg.lookback).eval()
    _perturb_zero_init(net)
    tb = batch_to_torch(b, torch.device("cpu"))
    g = torch.Generator().manual_seed(5)
    tb2 = dict(tb)
    for key in ("ctx_x", "ctx_q", "ctx_dt", "ctx_bar", "pair_z", "ctx_scale_state") + FRESH_KEYS:
        tb2[key] = torch.randn(tb[key].shape, generator=g) * 3
    for key in ("ctx_mask", "ctx_valid", "pair_obs", "econ_excl"):
        tb2[key] = ~tb[key]
    with torch.no_grad():
        o1, o2 = net(tb), net(tb2)
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(o1[key], o2[key])


def test_relational_output_reacts_to_fresh_bars_and_is_permutation_invariant(async_world):
    w = async_world
    b = _batch(w, _items(w))
    assert (b["fresh_n"] > 0).any()
    net = Net(_net_cfg(w, cross_channel=True, scale_pool_stats=("mean", "median", "p90", "max"), pair_min_obs=8),
              lookback=w.dcfg.lookback).eval()
    _perturb_zero_init(net)
    tb = batch_to_torch(b, torch.device("cpu"))
    with torch.no_grad():
        o = net(tb)
        tb_f = dict(tb)
        tb_f["fresh_z"] = -tb["fresh_z"]
        o_f = net(tb_f)
        perm = torch.randperm(tb["ctx_valid"].shape[1], generator=torch.Generator().manual_seed(1))
        tb_p = dict(tb)
        for key in ("ctx_x", "ctx_mask", "ctx_valid", "ctx_q", "ctx_cat", "ctx_dt", "ctx_bar", "pair_z", "pair_obs",
                    "econ_excl", "ctx_scale_state") + FRESH_KEYS:
            tb_p[key] = tb[key][:, perm]
        o_p = net(tb_p)
    assert (o["mu"] - o_f["mu"]).abs().max() > 1e-4                         # the fresh return moves the location
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.allclose(o[key], o_p[key], atol=2e-5, rtol=1e-5), key
        assert torch.isfinite(o[key]).all()


def test_rows_without_valid_context_get_no_cross_contribution(async_world):
    w = async_world
    b = _batch(w, _items(w))
    net = Net(_net_cfg(w, cross_channel=True, scale_pool_stats=("mean", "max")), lookback=w.dcfg.lookback).eval()
    _perturb_zero_init(net)
    tb = batch_to_torch(b, torch.device("cpu"))
    tb["ctx_valid"] = torch.zeros_like(tb["ctx_valid"])
    tb2 = dict(tb)
    g = torch.Generator().manual_seed(2)
    for key in ("pair_z", "ctx_scale_state") + FRESH_KEYS:
        tb2[key] = torch.randn(tb[key].shape, generator=g) * 5
    with torch.no_grad():
        d1, l1, s1, _ = net.cross(torch.randn(len(b["asof"]), 16, generator=g), tb, tb["ctx_valid"], tb["tgt_q"])
        o1, o2 = net(tb), net(tb2)
    assert (d1 == 0).all() and (l1 == 0).all() and (s1 == 0).all()
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(o1[key], o2[key]) and torch.isfinite(o1[key]).all()


def test_context_dropout_is_one_mask_for_every_path_and_off_in_eval(async_world):
    w = async_world
    b = _batch(w, _items(w))
    tb = batch_to_torch(b, torch.device("cpu"))
    kw = dict(cross_channel=True, scale_pool_stats=("mean", "max"))
    net = Net(_net_cfg(w, context_dropout=0.999999, **kw), lookback=w.dcfg.lookback)
    _perturb_zero_init(net)
    ref = Net(_net_cfg(w, **kw), lookback=w.dcfg.lookback)
    ref.load_state_dict(net.state_dict())
    none = dict(tb)
    none["ctx_valid"] = torch.zeros_like(tb["ctx_valid"])
    with torch.no_grad():
        torch.manual_seed(0)
        dropped = net.train()(tb)                           # every context dropped by the single mask
        want = ref.train()(none)
        ev, ev_ref = net.eval()(tb), ref.eval()(tb)
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(dropped[key], want[key]), key    # no path saw a dropped context
        assert torch.equal(ev[key], ev_ref[key]), key       # inference: dropout is off
    assert int(dropped["diag"]["n_pooled"].sum()) == 0


# ----------------------------------------------------------------------------------------------------- scale branch
def test_masked_order_statistics_match_numpy_and_ignore_invalid_slots():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(7, 9, generator=g)
    valid = torch.rand(7, 9, generator=g) > 0.4
    valid[3] = False
    for stat, q in (("median", 0.5), ("p90", 0.9), ("max", 1.0)):
        got = masked_order_stat(x, valid, stat)
        for i in range(7):
            v = np.sort(x[i][valid[i]].numpy())
            want = 0.0 if v.size == 0 else float(v[-1] if stat == "max" else v[max(int(np.ceil(q * v.size)) - 1, 0)])
            assert float(got[i]) == pytest.approx(want)
        garbage = torch.where(valid, x, torch.full_like(x, 1e9))
        assert torch.equal(masked_order_stat(garbage, valid, stat), got)
    assert masked_order_stat(torch.zeros(2, 0), torch.zeros(2, 0, dtype=torch.bool), "max").tolist() == [0.0, 0.0]


def test_scale_branch_options_keep_the_sqrt_h_law_at_initialisation(async_world):
    w = async_world
    cfg = _net_cfg(w, scale_har_skip=True, scale_pool_stats=("mean", "p90"), scale_hidden=8, scale_layers=1, cross_channel=True)
    sb = ScaleBranch(cfg)
    assert sb.har is not None and sb.extra_stats == ("p90",) and sb.mlp[0].in_features == 3 + 5 + 18 + 2 + 1 + N_SCALE_FEATS
    q = torch.tensor([[[0.0, 1.0], [1.0, 5.0]]]).expand(4, 2, 2)
    f, mult = sb(q, torch.randn(4, 3), torch.randn(4, 5), torch.randn(4), torch.randn(4), torch.randn(4, 1 + N_SCALE_FEATS))
    assert torch.equal(mult, torch.ones(4, 2)) and torch.equal(f, torch.zeros(4, 2))
    with torch.no_grad():
        sb.har.weight.fill_(0.5)
    ratios = torch.tensor([[1.0, 0.0, 0.0]] * 4)
    f2, _ = sb(q, ratios, torch.zeros(4, 5), torch.zeros(4), torch.zeros(4), torch.zeros(4, 1 + N_SCALE_FEATS))
    assert torch.allclose(f2, torch.full((4, 2), 0.5))


# ----------------------------------------------------------------------------------------------------- EMA (L5)
def test_weight_ema_recursion_and_swap():
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 2)
    ema = WeightEMA(lin, 0.9)
    w0 = lin.weight.detach().clone()
    with torch.no_grad():
        lin.weight.add_(1.0)
    ema.update(lin)                                         # n = 0: decay = min(0.9, 1/10)
    assert torch.allclose(ema.shadow["weight"], 0.1 * w0 + 0.9 * (w0 + 1.0))
    for _ in range(200):
        ema.update(lin)
    assert torch.allclose(ema.shadow["weight"], w0 + 1.0, atol=1e-6)
    with torch.no_grad():
        lin.weight.add_(5.0)
    raw = ema.swap_in(lin)
    assert torch.allclose(lin.weight, w0 + 1.0, atol=1e-6)
    WeightEMA.restore(lin, raw)
    assert torch.allclose(lin.weight, w0 + 6.0)
    e2 = WeightEMA(torch.nn.Linear(3, 2), 0.5)
    e2.load_state_dict(ema.state_dict())
    assert e2.n == ema.n and e2.decay == 0.9 and torch.equal(e2.shadow["weight"], ema.shadow["weight"])


PANEL = "P-V2"
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-09-01T00:00:00+00:00",
         "validation_start": "2015-09-01T00:00:00+00:00", "validation_end": "2015-11-15T00:00:00+00:00"}
WEIGHTS = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 3): 1.0, (PANEL, 1, 1): 1.0})


# The network of this file's first fixture (pilot: family D, conditional head, cross channel L11, L3b pool
# statistics, L2 HAR skip, fresh pairs).  Every element of it goes in a later purge phase (network / sampler); a test that
# still needs it asks for it explicitly: ``_train_cfg(shape=PILOT_V2)``.  The default is the release shape
# (``release_shape.py``) at this fixture's small sizes.
PILOT_V2 = "pilot_v2"
PILOT_V2_NET = {"family": "D", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4, "mixture_k": 3, "cross_channel": True,
                "scale_pool_stats": ["mean", "p90", "max"], "scale_har_skip": True, "pair_min_obs": 8, "dropout": 0.0}
PILOT_V2_DATA = {"fresh_pairs": True, "placebo": {"shift_min_bars": 5, "shift_max_bars": 40}}


def _train_cfg(*, mode=None, epochs=2, shape="release", **extra):
    """``shape="release"`` (default): the release network (``mode`` "self" (default) or "relational"); ``shape=PILOT_V2``:
    the pilot network of this file (``mode`` "relational" (default) / "self" / "pooled" / "placebo")."""
    if shape == PILOT_V2:
        net = {**PILOT_V2_NET, "mode": mode or "relational"}
        data_extra, feat_extra = dict(PILOT_V2_DATA), {}
    elif shape == "release":
        v = mode or "self"
        net = {**RS.net_section(v), "mixture_k": 3}
        data_extra, feat_extra = RS.data_section(v), RS.feature_section(v)
    else:
        raise ValueError(f"_train_cfg: unknown shape {shape!r}")
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 3,
                 "eval_dh": [[0, 1], [0, 3], [1, 1]], "batch": 32, "horizons_per_step": 2, "delays": [0, 1],
                 "anchor_mode": "event", "event_anchor_max": 1, **data_extra},
        "feature": {"vol_estimator": "yang_zhang", "extra_scale_features": True, **feat_extra},
        "net": net,
        "train": {"max_epochs": epochs, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": "<memory>", "bar_seconds": DAY}],
        "split": SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return load_config(exp, command="train")


@pytest.fixture(scope="module")
def v2_store():
    from rmf.bars import validate_bars
    from rmf.ids import MetaTable
    from rmf.store import Store

    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name="v2"), inst["truth"]


@pytest.mark.parametrize("shape", ["release", PILOT_V2])
def test_v2_trains_end_to_end_with_event_anchors_and_ema_and_resumes_bit_equal(v2_store, tmp_path, shape):
    store, _ = v2_store
    pilot = shape == PILOT_V2           # the pilot network also carries the L4 gate penalty and context dropout (removed later)
    cfg = _train_cfg(shape=shape, train__ema_decay=0.9,
                     **(dict(train__gate_l1=1e-4, net__context_dropout=0.1) if pilot else {}))
    seen = {}
    full = trainer.train(cfg, tmp_path / "full", device="cpu", weights=WEIGHTS, store=store,
                         hooks={"anchors": lambda kind, items: seen.__setitem__(kind, items)})
    assert full["epochs_run"] == 2 and full["selection_weights"] in ("raw", "ema")
    assert all({"selection_score_raw", "selection_score_ema", "selection_weights"} <= set(h) for h in full["history"])
    assert all(h["selection_score"] == min(h["selection_score_raw"], h["selection_score_ema"]) for h in full["history"])
    for kind, end in (("train", "train_end"), ("selection", "validation_end")):
        items = seen[kind]
        assert max(i[2] for i in items) < iso_to_ns(SPLIT[end])
        prep_av = {s: store.data(s).available for s in store.streams}
        assert any(asof > prep_av[sid][k] for sid, k, asof in items)        # event-time anchors are really in the set
    ck = torch.load(tmp_path / "full" / "last.pt", weights_only=True)
    assert "ema" in ck and ck["ema"]["n"] == ck["state"]["step"]
    a_full = art.load_artifact(tmp_path / "full" / "model.rmf")
    if pilot:
        assert a_full.configs["net"]["cross_channel"] is True and a_full.configs["data"]["fresh_pairs"] is True
    # interrupted after epoch 1, then resumed: same weights, same model id (CPU, deterministic)
    part = trainer.train(cfg, tmp_path / "res", device="cpu", weights=WEIGHTS, store=store, hooks={"stop_after_epoch": 1})
    assert part["interrupted"] is True
    res = trainer.train(cfg, tmp_path / "res", device="cpu", weights=WEIGHTS, store=store, resume=True)
    a_res = art.load_artifact(tmp_path / "res" / "model.rmf")
    assert set(a_res.tensors) == set(a_full.tensors)
    for k in a_full.tensors:
        np.testing.assert_array_equal(np.asarray(a_full.tensors[k]), np.asarray(a_res.tensors[k]), err_msg=k)
    assert res["model_id"] == full["model_id"]
    assert [h["selection_score"] for h in res["history"]] == [h["selection_score"] for h in full["history"]]


def test_train_row_stride_thins_only_the_training_anchors(v2_store, tmp_path):
    store, _ = v2_store
    seen = {}

    def run(name, **kw):
        got = {}
        trainer.train(_train_cfg(epochs=1, **kw), tmp_path / name, device="cpu", weights=WEIGHTS, store=store,
                      hooks={"anchors": lambda kind, items: got.__setitem__(kind, list(items))})
        seen[name] = got

    run("base", data__row_stride=4)                              # earlier contract: one stride for everything
    run("same", data__row_stride=4, train__row_stride=4)         # explicit equal value = the same anchors
    run("dense", data__row_stride=4, train__row_stride=1)        # denser training only
    assert seen["same"]["train"] == seen["base"]["train"]
    assert seen["dense"]["selection"] == seen["base"]["selection"] == seen["same"]["selection"]
    assert len(seen["dense"]["train"]) > 2 * len(seen["base"]["train"])
    assert set(seen["base"]["train"]) <= set(seen["dense"]["train"])


def test_loc_l2_shrinks_the_predictive_mean_and_zero_is_the_earlier_training(v2_store, tmp_path):
    store, _ = v2_store

    def mean_abs_loc(name, **kw):
        rep = trainer.train(_train_cfg(epochs=2, mode="self", shape=PILOT_V2, **kw), tmp_path / name, device="cpu",
                            weights=WEIGHTS, store=store)
        a = art.load_artifact(tmp_path / name / "model.rmf")
        return rep, a

    rep0, a0 = mean_abs_loc("off")
    rep0b, a0b = mean_abs_loc("off_explicit", train__loc_l2=0.0)
    assert rep0["model_id"] == rep0b["model_id"]                       # 0.0 is exactly the earlier training
    for k in a0.tensors:
        np.testing.assert_array_equal(np.asarray(a0.tensors[k]), np.asarray(a0b.tensors[k]), err_msg=k)
    rep1, a1 = mean_abs_loc("on", train__loc_l2=50.0)
    assert rep1["model_id"] != rep0["model_id"]
    # the head's location rows moved less from their initial values under the penalty
    key = [k for k in a0.tensors if k.endswith("head.fc2.weight")]
    assert key, sorted(a0.tensors)[:20]
    kk = int(a0.configs["net"]["mixture_k"])
    w0, w1 = np.asarray(a0.tensors[key[-1]]), np.asarray(a1.tensors[key[-1]])
    assert np.abs(w1[kk:2 * kk]).mean() < np.abs(w0[kk:2 * kk]).mean()


def test_structured_location_is_the_free_model_at_start_and_then_only_drift_and_shape(async_world):
    w = async_world
    tb = batch_to_torch(_batch(w, _items(w)), torch.device("cpu"))
    assert "loc_mode" not in _net_cfg(w).to_dict()                               # default is not serialised
    cfg_s = _net_cfg(w, mode="self", loc_mode="structured")
    assert NetConfig.from_dict(cfg_s.to_dict()).loc_mode == "structured"
    with pytest.raises(ValueError):
        _net_cfg(w, loc_mode="anchored")
    torch.manual_seed(0)
    free = Net(_net_cfg(w, mode="self"), lookback=w.dcfg.lookback).eval()
    torch.manual_seed(0)
    st = Net(cfg_s, lookback=w.dcfg.lookback).eval()
    assert st.n_params() == free.n_params() + 1                                  # the drift scalar is the only addition
    with torch.no_grad():
        a, b = free(tb), st(tb)
    for key in ("logits", "sigma", "scale_mult"):
        assert torch.equal(a[key], b[key]), key
    assert torch.allclose(a["mu"], b["mu"], atol=1e-6)                           # symmetric initial means: same mixture
    # move every head weight: the mixture mean must stay drift * sqrt(h), whatever the state says
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in st.head.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
        st.head.drift.fill_(0.07)
        o = st(tb)
    mean = (torch.softmax(o["logits"], -1) * o["mu"]).sum(-1)
    h = tb["queries"][..., 1]
    mb = cfg_s.mu_bound                                                          # the location passes a soft bound
    assert torch.allclose(mean, mb * torch.tanh(0.07 * torch.sqrt(h) / mb), atol=1e-5)
    assert torch.allclose(mean, 0.07 * torch.sqrt(h), atol=1e-3)
    assert float(o["mu"].std()) > 0.05                                           # the components still carry shape
    with torch.no_grad():
        f = free
        for p in f.head.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
        mf = (torch.softmax(f(tb)["logits"], -1) * f(tb)["mu"]).sum(-1)
    assert float(mf.std()) > 1e-3                                                # the free head does move its mean with the state


def test_structured_location_trains_reloads_and_keeps_the_cross_shift(v2_store, tmp_path):
    store, _ = v2_store
    rep = trainer.train(_train_cfg(epochs=1, shape=PILOT_V2, net__loc_mode="structured"), tmp_path / "s", device="cpu",
                        weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "s" / "model.rmf")
    assert a.configs["net"]["loc_mode"] == "structured" and rep["epochs_run"] == 1
    assert any(k.endswith("head.drift") for k in a.tensors)
    plain = trainer.train(_train_cfg(epochs=1, shape=PILOT_V2), tmp_path / "p", device="cpu", weights=WEIGHTS, store=store)
    assert plain["model_id"] != rep["model_id"]
    assert "loc_mode" not in art.load_artifact(tmp_path / "p" / "model.rmf").configs["net"]


def test_unit_head_has_unit_variance_whatever_the_state_and_is_the_structured_head_at_start(async_world):
    w = async_world
    tb = batch_to_torch(_batch(w, _items(w)), torch.device("cpu"))
    assert "head_scale" not in _net_cfg(w).to_dict()                              # default is not serialised
    with pytest.raises(ValueError):
        _net_cfg(w, head_scale="unit")                                            # needs the structured location
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.head_scale=unit"])
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.loc_mode=structured", "train.loc_l2=1.0"])
    cfg_u = _net_cfg(w, mode="self", loc_mode="structured", head_scale="unit")
    assert NetConfig.from_dict(cfg_u.to_dict()).head_scale == "unit"
    torch.manual_seed(0)
    st = Net(_net_cfg(w, mode="self", loc_mode="structured"), lookback=w.dcfg.lookback).eval()
    torch.manual_seed(0)
    un = Net(cfg_u, lookback=w.dcfg.lookback).eval()
    assert un.n_params() == st.n_params()                                         # no parameter is added
    with torch.no_grad():
        a, b = st(tb), un(tb)
    for key in ("logits", "scale_mult"):
        assert torch.equal(a[key], b[key]), key
    assert torch.allclose(a["mu"], b["mu"], atol=1e-5) and torch.allclose(a["sigma"], b["sigma"], atol=1e-5)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in un.head.parameters():
            p.add_(0.5 * torch.randn(p.shape, generator=g))
        un.head.drift.fill_(-0.04)
        o = un(tb)
    wgt = torch.softmax(o["logits"], -1)
    mean = (wgt * o["mu"]).sum(-1)
    var = (wgt * (o["sigma"] ** 2 + (o["mu"] - mean.unsqueeze(-1)) ** 2)).sum(-1)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-5)                   # shape only: unit variance everywhere
    mb = cfg_u.mu_bound
    assert torch.allclose(mean, mb * torch.tanh(-0.04 * torch.sqrt(tb["queries"][..., 1]) / mb), atol=1e-5)
    assert float(o["sigma"].min()) > 0.5 * cfg_u.sigma_floor and bool(torch.isfinite(o["sigma"]).all())
    assert float((o["mu"] - mean.unsqueeze(-1)).abs().max()) > 0.05              # the components still differ (shape)
    with torch.no_grad():                                                         # the structured head does change its variance
        for p in st.head.parameters():
            p.add_(0.5 * torch.randn(p.shape, generator=g))
        o2 = st(tb)
    w2 = torch.softmax(o2["logits"], -1)
    m2 = (w2 * o2["mu"]).sum(-1)
    v2 = (w2 * (o2["sigma"] ** 2 + (o2["mu"] - m2.unsqueeze(-1)) ** 2)).sum(-1)
    assert float((v2 - 1.0).abs().max()) > 1e-2


def test_unit_head_trains_and_reloads(v2_store, tmp_path):
    store, _ = v2_store
    rep = trainer.train(_train_cfg(epochs=1, net__loc_mode="structured", net__head_scale="unit"), tmp_path / "u",
                        device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "u" / "model.rmf")
    assert a.configs["net"]["head_scale"] == "unit" and a.configs["net"]["loc_mode"] == "structured"
    assert rep["epochs_run"] == 1 and all(np.isfinite(h["train_loss"]) for h in rep["history"])


def test_ema_off_keeps_the_earlier_checkpoint_layout(v2_store, tmp_path):
    store, _ = v2_store
    rep = trainer.train(_train_cfg(epochs=1), tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    ck = torch.load(tmp_path / "r" / "best.pt", weights_only=True)
    assert "ema" not in ck and "selection_weights" not in rep and "selection_score_ema" not in rep["history"][0]


def test_evaluate_writes_records_for_a_v2_artifact_on_event_anchors(v2_store, tmp_path):
    import pyarrow.parquet as pq
    from rmf.evaluate import write_records
    from rmf.features import FeatureConfig, prepare

    store, _ = v2_store
    cfg = _train_cfg(epochs=1)
    trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    prep = prepare(store, FeatureConfig.from_config(cfg))
    out = tmp_path / "rec.parquet"
    info = write_records([tmp_path / "r" / "model.rmf"], None, None, start="2015-11-15T00:00:00+00:00",
                         end="2015-12-05T00:00:00+00:00", dh=None, out_parquet=out, system="D2-rel", variant="v2", seed=11,
                         fold="T", panel=PANEL, device="cpu", prepared=prep)
    tab = pq.read_table(out).to_pandas()
    assert len(tab) > 0 and info is not None
    ok = tab[tab["status"] == "OK"]
    assert len(ok) > 0 and ok["n_context_pooled"].min() >= 0
    per_target = ok.groupby(["target_stream", "d", "h"])["asof"].nunique()
    n_days = 20
    assert per_target.max() > n_days                         # close anchors AND event anchors were scored


# ----------------------------------------------------------------------------------------------------- oracle panel
def test_async_oracle_is_calibrated_and_has_no_cross_gain_at_the_targets_own_close():
    _, inst = make_async_bars(6, 1500, DAY, 9)
    tr = inst["truth"]
    t0, half = tr["t0_ns"], tr["half_ns"]
    tgt = 0
    resid_e, resid_c = [], []
    for k in range(60, 1400):
        y = tr["sigma"][tgt] * tr["z"][tgt, k + 1]
        m_c, s_c = async_oracle(tr, tgt, k, t0 + (k + 1) * DAY_NS, 0, 1)
        m_e, s_e = async_oracle(tr, tgt, k, t0 + (k + 1) * DAY_NS + half, 0, 1)
        assert m_c == pytest.approx(0.0, abs=1e-12) and s_c == pytest.approx(tr["sigma"][tgt], rel=1e-9)
        assert s_e < 0.99 * tr["sigma"][tgt]
        resid_e.append((y - m_e) / s_e)
        resid_c.append(y / s_c)
    assert np.std(resid_e) == pytest.approx(1.0, abs=0.06) and abs(np.mean(resid_e)) < 0.08
    # d = 1 starts after the half that the fresh bar overlaps: nothing to predict; h adds independent variance
    m1, s1 = async_oracle(tr, tgt, 500, t0 + 501 * DAY_NS + half, 1, 1)
    assert m1 == pytest.approx(0.0, abs=1e-12) and s1 == pytest.approx(tr["sigma"][tgt], rel=1e-9)
    _, s3 = async_oracle(tr, tgt, 500, t0 + 501 * DAY_NS + half, 0, 3)
    _, s1e = async_oracle(tr, tgt, 500, t0 + 501 * DAY_NS + half, 0, 1)
    assert s3 ** 2 == pytest.approx(s1e ** 2 + 2 * tr["sigma"][tgt] ** 2, rel=1e-6)
    # self-only oracle = the unconditional law; the null panel has no gain anywhere
    m0, s0 = async_oracle(tr, tgt, 500, t0 + 501 * DAY_NS + half, 0, 1, contexts=[])
    assert m0 == pytest.approx(0.0, abs=1e-9) and s0 == pytest.approx(tr["sigma"][tgt], rel=1e-6)
    _, inst0 = make_async_bars(6, 600, DAY, 9, link=False)
    mn, sn = async_oracle(inst0["truth"], 0, 300, t0 + 301 * DAY_NS + half, 0, 1)
    assert mn == 0.0 and sn == pytest.approx(inst0["truth"]["sigma"][0], rel=1e-12)
    with pytest.raises(ValueError):
        async_oracle(make_async_bars(4, 100, DAY, 1, factor_vol=True)[1]["truth"], 0, 50, t0 + 51 * DAY_NS, 0, 1)


# ----------------------------------------------------------------------------------------------------- grid driver
def test_grid_runs_v2_systems_on_event_anchors_and_the_scorer_builds_the_d2_decision_row(tmp_path):
    import json

    from rmf.bars import validate_bars
    from rmf.ids import MetaTable
    from rmf.store import Store
    from test_score import _tiny_overrides, load_script

    score, grid = load_script("score"), load_script("grid")
    assert grid.SYSTEMS["D2-rel"] == ("D", "relational") and grid.SYSTEM_OVERRIDES["D2-self"]["net.cross_channel"] is True
    assert "data.anchor_mode" not in grid.SYSTEM_OVERRIDES["D2-rel"]        # the anchor policy is never system specific
    bars, inst = make_async_bars(4, 360, DAY, 3)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store_dir = tmp_path / "store"
    Store.build(bars, MetaTable.from_dict(inst), name="g2").save(store_dir)
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"panel": "P-TEST", "folds": {
        "F0": {"train_start": "2015-01-01T00:00:00+00:00", "selection_start": "2015-06-15T00:00:00+00:00",
               "selection_end": "2015-08-10T00:00:00+00:00", "evaluation_start": "2015-08-10T00:00:00+00:00",
               "evaluation_end": "2015-10-01T00:00:00+00:00"},
        "F1": {"train_start": "2015-01-01T00:00:00+00:00", "selection_start": "2015-08-01T00:00:00+00:00",
               "selection_end": "2015-10-01T00:00:00+00:00", "evaluation_start": "2015-10-01T00:00:00+00:00",
               "evaluation_end": "2015-12-10T00:00:00+00:00"}}}))
    weights = tmp_path / "protocol_weights.json"
    weights.write_text(json.dumps({"version": "protocol_weights_v1", "cells": {"P-TEST": {"1,1": 1.0, "1,3": 1.0}}}))
    summary = grid.run_grid(store_dir=store_dir, panel_name="P-TEST", bar_seconds=DAY, universe=None,
                            folds=score.load_folds(folds), fold_names=["F0", "F1"], seeds=(11,),
                            systems=("D2-self", "D2-rel", "D2-placebo"), out_dir=tmp_path / "runs",
                            results_dir=tmp_path / "results", device="cpu", overrides=_tiny_overrides(),
                            extra_sets=["data.anchor_mode=event", "data.event_anchor_max=1", "train.ema_decay=0.9",
                                        "net.pair_min_obs=8"],
                            skip_existing=False, trials_path=tmp_path / "trials.jsonl", weights=str(weights),
                            seal="2015-12-10T00:00:00+00:00", panel_tag="tiny", baselines=False)
    assert summary["failures"] == [], summary["failures"]
    cj = json.loads((tmp_path / "runs" / "tiny" / "F1" / "D2-rel" / "s11" / "config.json").read_text())
    assert cj["net"]["cross_channel"] is True and cj["data"]["fresh_pairs"] is True and cj["data"]["anchor_mode"] == "event"
    cells = {c["system"]: c for c in summary["cells"] if c["fold"] == "F1"}
    assert cells["D2-self"]["n_params"] == cells["D2-rel"]["n_params"] == cells["D2-placebo"]["n_params"]
    out = tmp_path / "score_out"
    score.main(["score", "--store", str(store_dir), "--records", str(tmp_path / "results" / "records"), "--folds", str(folds),
                "--weights", str(weights), "--out", str(out), "--label-slack", "0", "--resamples", "100",
                "--block-seconds", str(10 * 86400)])
    import pandas as pd

    dec = pd.read_csv(out / "decision.csv")
    row = dec[dec["family"] == "D2"].iloc[0]
    for c in ("L_self", "L_rel", "L_placebo", "delta_self", "delta_placebo", "S"):
        assert np.isfinite(row[c]), c
    # both development folds enter the comparison (one record file per fold and system)
    assert int(row["n_folds"]) == 2
    pr = pd.read_csv(out / "paired.csv")
    sr = pr[(pr["pair"] == "D2:self-rel") & (pr["variant"] == "s11")]
    assert set(sr[sr["level"] == "fold"]["fold"]) == {"F0", "F1"} and int(sr[sr["level"] == "dev_mean"]["n_folds"].iloc[0]) == 2
    assert int(sr[sr["level"] == "dev_mean"]["n_records"].iloc[0]) == int(sr[sr["level"] == "fold"]["n_records"].sum())
    # anchor slices: close + event partition the scored records of every system
    n = {}
    for sl in ("close", "event"):
        o = tmp_path / f"score_{sl}"
        score.main(["score", "--store", str(store_dir), "--records", str(tmp_path / "results" / "records"), "--folds",
                    str(folds), "--weights", str(weights), "--out", str(o), "--label-slack", "0", "--resamples", "50",
                    "--block-seconds", str(10 * 86400), "--anchor-slice", sl])
        ml = pd.read_csv(o / "metrics_long.csv")
        n[sl] = int(ml[(ml["system"] == "D2-rel") & (ml["variant"] == "s11")]["n"].sum())
        assert np.isfinite(pd.read_csv(o / "decision.csv").query("family == 'D2'").iloc[0]["delta_self"])
    ml_all = pd.read_csv(out / "metrics_long.csv")
    n_all = int(ml_all[(ml_all["system"] == "D2-rel") & (ml_all["variant"] == "s11")]["n"].sum())
    assert n["close"] > 0 and n["event"] > 0 and n["close"] + n["event"] == n_all


def test_pooled_mode_switches_the_cross_channel_off_but_keeps_the_pool_statistics(async_world):
    w = async_world
    tb = batch_to_torch(_batch(w, _items(w)), torch.device("cpu"))
    kw = dict(cross_channel=True, scale_pool_stats=("mean", "max"))
    net = Net(_net_cfg(w, mode="pooled", **kw), lookback=w.dcfg.lookback).eval()
    _perturb_zero_init(net)
    tb2 = dict(tb)
    g = torch.Generator().manual_seed(4)
    for key in ("pair_z",) + FRESH_KEYS:
        tb2[key] = torch.randn(tb[key].shape, generator=g) * 4
    tb3 = dict(tb)
    tb3["ctx_scale_state"] = tb["ctx_scale_state"] + 1.0
    with torch.no_grad():
        o1, o2, o3 = net(tb), net(tb2), net(tb3)
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(o1[key], o2[key])               # no pair / fresh statistic reaches a pooled model
    assert not torch.equal(o1["scale_mult"], o3["scale_mult"])      # the masked scale statistics still do


# ----------------------------------------------------------------------------------------------------- seasonality (L1)
def test_season_scalars_values_and_hash_neutrality():
    from rmf.features import S_QUERY, S_SEASON, FeatureConfig, season_scalars

    t = iso_to_ns("2015-01-01T06:00:00+00:00")                 # a Thursday, 06:00 UTC
    s = season_scalars(np.array([t, t + 18 * 3600 * 10 ** 9]))  # ... and Friday 00:00 UTC
    np.testing.assert_allclose(s[0], [1.0, 0.0, np.sin(2 * np.pi * 3 / 7), np.cos(2 * np.pi * 3 / 7)], atol=1e-6)
    np.testing.assert_allclose(s[1], [0.0, 1.0, np.sin(2 * np.pi * 4 / 7), np.cos(2 * np.pi * 4 / 7)], atol=1e-6)
    assert s.dtype == np.float32 and S_SEASON == 4
    base = load_config(overrides=["label.span_slack_seconds=0"])
    on = load_config(overrides=["label.span_slack_seconds=0", "feature.seasonality=true"])
    f0, f1 = FeatureConfig.from_config(base), FeatureConfig.from_config(on)
    assert f0.n_q == S_QUERY and f1.n_q == S_QUERY + S_SEASON and f0.hash() != f1.hash()
    legacy = {k: v for k, v in base["feature"].items() if k != "seasonality"}
    assert FeatureConfig(**legacy).hash() == f0.hash()         # the key is neutral at its default
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "feature.seasonality")
    assert C.config_hash(base) == C.config_hash(stripped) != C.config_hash(on)


@pytest.mark.parametrize("shape", ["release", PILOT_V2])
def test_seasonality_appends_asof_scalars_to_target_and_context_queries_and_trains(v2_store, tmp_path, shape):
    from rmf.features import FeatureConfig, prepare, season_scalars

    store, truth = v2_store
    cfg = _train_cfg(epochs=1, shape=shape, feature__seasonality=True)
    cfg0 = _train_cfg(epochs=1, shape=shape)
    prep, prep0 = prepare(store, FeatureConfig.from_config(cfg)), prepare(store, FeatureConfig.from_config(cfg0))
    assert prep.seasonality and prep.n_q == 9 and prep0.n_q == 5
    assert trainer.truncate_prepared(prep, iso_to_ns(SPLIT["validation_end"])).seasonality is True
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dcfg = DataConfig.from_config(cfg)
    lo = truth["t0_ns"] + 150 * DAY_NS
    items = anchors_for(prep, panel, lo, lo + 20 * DAY_NS, dcfg)
    b = build_batch(prep, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    b0 = build_batch(prep0, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    assert b["tgt_q"].shape[1] == 9 and b["ctx_q"].shape[2] == 9
    np.testing.assert_array_equal(b["tgt_q"][:, :5], b0["tgt_q"])                     # the base scalars are untouched
    np.testing.assert_array_equal(b["ctx_q"][:, :, :5], b0["ctx_q"])
    np.testing.assert_array_equal(b["tgt_q"][:, 5:], season_scalars(b["asof"]))
    v = b["ctx_valid"]
    np.testing.assert_array_equal(b["ctx_q"][:, :, 5:][v], np.broadcast_to(season_scalars(b["asof"])[:, None, :], v.shape + (4,))[v])
    assert (b["ctx_q"][~v] == 0).all()
    assert set(np.unique(b["tgt_q"][:, 6].round(4)).tolist()) == {-1.0, 1.0}           # venues close at 00:00 / 12:00 UTC
    assert ("fresh_z" in b0) is (shape == PILOT_V2)                                     # fresh pairs: the pilot only
    for key in ("tgt_x", "ctx_x", "pair_z", "tgt_pair_z") + (("fresh_z",) if shape == PILOT_V2 else ()):
        np.testing.assert_array_equal(b[key], b0[key])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["n_q"] == 9 and a.configs["feature"]["seasonality"] is True and np.isfinite(rep["selection"]["raw_score"])


# ----------------------------------------------------------------------------------------------------- cross-only (L13)
def test_cross_only_reads_context_through_the_cross_channel_alone(async_world):
    w = async_world
    b = _batch(w, _items(w))
    tb = batch_to_torch(b, torch.device("cpu"))
    kw = dict(cross_channel=True, scale_pool_stats=("mean", "p90", "max"), pair_min_obs=8)
    net = Net(_net_cfg(w, context_fusion=False, **kw), lookback=w.dcfg.lookback).eval()
    self_net = Net(_net_cfg(w, mode="self", **kw), lookback=w.dcfg.lookback).eval()
    assert net.n_params() == self_net.n_params() == Net(_net_cfg(w, **kw), lookback=w.dcfg.lookback).n_params()
    self_net.load_state_dict(net.state_dict())
    with torch.no_grad():
        o0, s0 = net(tb), self_net(tb)
    for key in ("logits", "mu", "sigma", "scale_mult"):        # zero-initialised channel: exactly the self model
        assert torch.equal(o0[key], s0[key]), key
    assert o0["diag"]["selection_method"] == "cross_only" and int(o0["diag"]["n_pooled"].max()) > 0
    _perturb_zero_init(net)
    g = torch.Generator().manual_seed(9)
    seq = dict(tb)                                             # context SEQUENCES and scale states are never read ...
    for key in ("ctx_x", "ctx_q", "ctx_scale_state", "ctx_dt"):
        seq[key] = torch.where(tb["ctx_valid"].reshape(tb["ctx_valid"].shape + (1,) * (tb[key].dim() - 2)),
                               torch.randn(tb[key].shape, generator=g) * 3, tb[key]) if key != "ctx_dt" else tb[key]
    seq["ctx_cat"] = torch.zeros_like(tb["ctx_cat"])
    pair = dict(tb)                                            # ... the pair / fresh statistics are
    pair["fresh_z"] = -tb["fresh_z"]
    with torch.no_grad():
        o, o_seq, o_pair = net(tb), net(seq), net(pair)
    for key in ("logits", "mu", "sigma", "scale_mult"):
        assert torch.equal(o[key], o_seq[key]), key
    assert (o["mu"] - o_pair["mu"]).abs().max() > 1e-4
    with pytest.raises(ValueError):
        _net_cfg(w, context_fusion=False)                      # no cross channel: no context path at all
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "net.family=D", "net.context_fusion=false"])
    base = load_config(overrides=["label.span_slack_seconds=0"])
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "net.context_fusion")
    assert C.config_hash(base) == C.config_hash(stripped) and "context_fusion" not in NetConfig(cat_vocab_sizes=(2,) * 5).to_dict()


def test_cross_only_trains_and_the_grid_knows_the_d3_systems(v2_store, tmp_path):
    from test_score import load_script

    grid = load_script("grid")
    assert grid.SYSTEM_OVERRIDES["D3-rel"]["net.context_fusion"] is False and grid.SYSTEMS["D3-placebo"] == ("D", "placebo")
    store, _ = v2_store
    rep = trainer.train(_train_cfg(epochs=1, shape=PILOT_V2, net__context_fusion=False), tmp_path / "r", device="cpu",
                        weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["context_fusion"] is False and np.isfinite(rep["selection"]["raw_score"])


# ----------------------------------------------------------------------------------------------------- calendar-time HAR (L24)
def test_calendar_har_state_is_causal_calendar_scaled_and_hash_neutral(v2_store):
    from rmf.features import S_HAR, S_QUERY, S_SEASON, FeatureConfig, _vol_series, prepare, prepare_stream

    store, _ = v2_store
    base = load_config(overrides=["label.span_slack_seconds=0"])
    on = load_config(overrides=["label.span_slack_seconds=0", "feature.calendar_har=true"])
    both = load_config(overrides=["label.span_slack_seconds=0", "feature.calendar_har=true", "feature.seasonality=true"])
    f0, f1, f2 = (FeatureConfig.from_config(c) for c in (base, on, both))
    assert (f0.n_q, f1.n_q, f2.n_q) == (S_QUERY, S_QUERY + S_HAR, S_QUERY + S_SEASON + S_HAR) and S_HAR == 3
    assert len({f0.hash(), f1.hash(), f2.hash()}) == 3
    legacy = {k: v for k, v in base["feature"].items() if k not in ("calendar_har", "har_halflife_days")}
    assert FeatureConfig(**legacy).hash() == f0.hash()                       # neutral at the default ...
    assert FeatureConfig.from_config({"feature": legacy}) == f0               # ... and older artifacts still load
    stripped = copy.deepcopy(base)
    C._del_path(stripped, "feature.calendar_har")
    C._del_path(stripped, "feature.har_halflife_days")
    assert C.config_hash(base) == C.config_hash(stripped) != C.config_hash(on)
    with pytest.raises(ValueError):
        FeatureConfig(**{**legacy, "har_halflife_days": (1.0, 7.0)})
    p0, p1 = prepare(store, f0), prepare(store, f1)
    assert p1.calendar_har and p1.n_q == S_QUERY + S_HAR and not p0.calendar_har
    for sid, ps in p1.streams.items():
        q = p0.streams[sid]
        np.testing.assert_array_equal(ps.X, q.X)                              # the per-bar matrices do not change
        np.testing.assert_array_equal(ps.vol, q.vol)
        assert q.har_state is None and ps.har_state.shape == (ps.X.shape[0], S_HAR) and ps.har_state.dtype == np.float32
        assert (ps.har_state[~ps.obs] == 0).all() and np.isfinite(ps.har_state).all()
    # definition on one close-to-close stream: half-life = days * 86400 / bar_seconds bars, ratio to the model's vol^2
    sid = sorted(store.streams)[0]
    sd = store.data(sid)
    fc = FeatureConfig(**{**legacy, "vol_estimator": "close", "extra_scale_features": False, "calendar_har": True,
                          "har_halflife_days": (2.0, 7.0, 30.0)})
    ps = prepare_stream(sid, sd, fc)
    r = np.full(sd.n_rows, np.nan)
    r[1:] = np.diff(np.log(sd.ohlcv[:, 3]))
    vol = _vol_series(r, fc.vol_halflife_bars, fc.vol_floor)
    k = np.flatnonzero(ps.obs)[50]
    for j, days in enumerate(fc.har_halflife_days):
        hl = max(1.0, days * 86400.0 / sd.bar_seconds)
        want = np.clip(2 * (np.log(_vol_series(r, hl, fc.vol_floor)[k]) - np.log(vol[k])), -fc.clip_vr, fc.clip_vr)
        assert abs(float(ps.har_state[k, j]) - want) < 1e-5
    # causality: bars after k do not change the state up to k
    from types import SimpleNamespace
    cut = SimpleNamespace(n_rows=k + 1, ohlcv=sd.ohlcv[:k + 1], ohlc_present=sd.ohlc_present[:k + 1],
                          close_time=sd.close_time[:k + 1], available=sd.available[:k + 1], bar_seconds=sd.bar_seconds)
    np.testing.assert_array_equal(prepare_stream(sid, cut, fc).har_state, ps.har_state[:k + 1])
    # a 15-minute stream gets 96-bar memory for one day (calendar time, not bars)
    sd15 = SimpleNamespace(**{**{a: getattr(sd, a) for a in ("n_rows", "ohlcv", "ohlc_present", "close_time", "available")},
                              "bar_seconds": 900.0})
    ps15 = prepare_stream(sid, sd15, fc)
    want = np.clip(2 * (np.log(_vol_series(r, 2.0 * 96, fc.vol_floor)[k]) - np.log(vol[k])), -fc.clip_vr, fc.clip_vr)
    assert abs(float(ps15.har_state[k, 0]) - want) < 1e-5


@pytest.mark.parametrize("shape", ["release", PILOT_V2])
def test_calendar_har_appends_last_bar_state_to_target_and_context_queries_and_trains(v2_store, tmp_path, shape):
    from rmf.features import FeatureConfig, prepare

    store, truth = v2_store
    cfg = _train_cfg(epochs=1, shape=shape, feature__calendar_har=True, feature__seasonality=True)
    cfg0 = _train_cfg(epochs=1, shape=shape, feature__seasonality=True)
    prep, prep0 = prepare(store, FeatureConfig.from_config(cfg)), prepare(store, FeatureConfig.from_config(cfg0))
    tp = trainer.truncate_prepared(prep, iso_to_ns(SPLIT["validation_end"]))
    assert tp.calendar_har is True and all(ps.har_state.shape[0] == ps.X.shape[0] for ps in tp.streams.values())
    panel = trainer.panel_from_config(cfg["panels"][0], prep)
    dcfg = DataConfig.from_config(cfg)
    lo = truth["t0_ns"] + 150 * DAY_NS
    items = anchors_for(prep, panel, lo, lo + 20 * DAY_NS, dcfg)
    b = build_batch(prep, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    b0 = build_batch(prep0, items, panel, [0, 1], [1, 1], dcfg, exit_before_ns=None, with_labels=False)
    assert b["tgt_q"].shape[1] == 12 and b["ctx_q"].shape[2] == 12
    np.testing.assert_array_equal(b["tgt_q"][:, :9], b0["tgt_q"])                     # earlier scalars untouched
    np.testing.assert_array_equal(b["ctx_q"][:, :, :9], b0["ctx_q"])
    for i, sid in enumerate(b["target_sid"]):                 # each row carries its stream's state at the last visible bar
        ps = prep.streams[sid]
        k = int(np.searchsorted(ps.available, int(b["asof"][i]), side="right")) - 1
        np.testing.assert_array_equal(b["tgt_q"][i, 9:], ps.har_state[k] if ps.obs[k] else np.zeros(3, np.float32))
    assert (b["ctx_q"][~b["ctx_valid"]] == 0).all()
    assert np.abs(b["ctx_q"][:, :, 9:][b["ctx_valid"]]).sum() > 0
    assert ("fresh_z" in b0) is (shape == PILOT_V2)                                     # fresh pairs: the pilot only
    for key in ("tgt_x", "ctx_x", "pair_z", "tgt_pair_z") + (("fresh_z",) if shape == PILOT_V2 else ()):
        np.testing.assert_array_equal(b[key], b0[key])
    rep = trainer.train(cfg, tmp_path / "r", device="cpu", weights=WEIGHTS, store=store)
    a = art.load_artifact(tmp_path / "r" / "model.rmf")
    assert a.configs["net"]["n_q"] == 12 and a.configs["feature"]["calendar_har"] is True
    assert np.isfinite(rep["selection"]["raw_score"])
