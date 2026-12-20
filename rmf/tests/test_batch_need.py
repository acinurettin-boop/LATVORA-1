"""Reduced batches: ``build_batch(need=...)`` + ``models.net.batch_need`` (a performance option, never a different value).

Contract under test
* ``need=None`` is the earlier batch, key for key; a ``need`` set leaves out exactly the context arrays that were not asked
  for, every array that is returned is byte-identical to the full batch's, and the numpy generator ends in the same state
  (donor draws and augmentation draws are the same draws);
* ``batch_need`` is the one place that maps a network configuration / mode to the arrays ``Net.forward`` reads, and the
  network's outputs and diagnostics from a reduced batch are byte-identical to the ones from the full batch;
* a whole training run (losses, selection scores, checkpoints incl. the RNG states, artifact, model id), the evaluation
  records and the API predictions are identical with the reduced path on and off, for the self and the cross-only modes;
  the fusion modes and placebo stay on the full batch;
* a pooled-head network (``net.head_shape="pooled"``) has no encoder, so in the context
  modes it asks for the validity bits, the context scale state (if its scale MLP pools it) and the cross-only set (if its
  cross channel runs) -- never for a context sequence -- with the same bit-identity.

Synthetic panels only; CPU; tiny nets.  The last test prints the measured ``build_batch`` time and payload (no assertion on
wall time).
"""
from __future__ import annotations

import dataclasses
import json
import time
from typing import Mapping

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from conftest import build_world, small_overrides
from rmf import api, evaluate, trainer
from rmf import artifact as art
from rmf.api import Query, predict
from rmf.artifact import KIND_A
from rmf.bars import validate_bars
from rmf.config import load_config
from rmf.evaluate import Member, load_member, members_batch_need, write_records
from rmf.features import FeatureConfig, prepare
from rmf.ids import CATEGORY_FIELDS, MetaTable
from rmf.models import net as net_mod
from rmf.models.loc_signals import LOC_SIGNALS_NEED
from rmf.models.net import CROSS_ONLY_NEED, POOLED_HEAD_NEED, SELF_NEED, Net, NetConfig, batch_need
from rmf.sampler import BATCH_KEYS, CTX_ANY_KEY, CTX_NEED_KEYS, FRESH_KEYS, PanelSpec, anchors, build_batch
from rmf.store import Store
from rmf.synthetic import make_async_bars, make_synthetic_bars
from rmf.trainer import TORCH_BATCH_KEYS, batch_to_torch
from test_latvora_v2 import PILOT_V2, DAY, DAY_NS, PANEL, V2_DATA, WEIGHTS, _perturb_zero_init, _train_cfg

D_Q = np.array([0, 0, 1], dtype=np.int64)
H_Q = np.array([1, 3, 1], dtype=np.int64)
LATE_DAY = 250                               # the last stream of the async world has no bar before this day

# every way of asking for a reduced batch that the tests go through: the two sets the network derives, every single key,
# a statistic without its sequence (ctx_q's coverage scalar comes from the prefix counts then) and everything at once
NEEDS = {"self": SELF_NEED, "cross_only": CROSS_ONLY_NEED, **{f"only:{k}": frozenset({k}) for k in CTX_NEED_KEYS},
         "q+any": frozenset({"ctx_q", CTX_ANY_KEY}), "mask+pairs": frozenset({"ctx_mask", "pair_z", "fresh_n"}),
         "everything": frozenset(CTX_NEED_KEYS)}


# ----------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def async_world():
    """Two venues (fresh pairs, event anchors), extra scale features, seasonality; one stream starts late, so around
    ``LATE_DAY`` its context window is empty / shorter than ``min_observed`` / complete, depending on the anchor."""
    cfg = load_config(overrides=small_overrides() + V2_DATA + ["feature.vol_estimator=yang_zhang",
                                                               "feature.extra_scale_features=true",
                                                               "feature.seasonality=true"])
    bars, inst = make_async_bars(6, 500, DAY, 3)
    late = inst["instruments"][-1]["instrument_id"]
    cut = inst["truth"]["t0_ns"] + LATE_DAY * DAY_NS
    bars = bars[~((bars["instrument_id"] == late) & (bars["bar_close"] < cut))].reset_index(drop=True)
    return build_world(bars, inst, cfg, bar_seconds=DAY)


@pytest.fixture(scope="module")
def gap_world():
    """The pilot contract (no fresh pairs, close anchors, 9 features) on a panel with missing bars."""
    bars, inst = make_synthetic_bars("leadlag", 8, 600, DAY, 5, missing_fraction=0.2)
    return build_world(bars, inst, load_config(overrides=small_overrides()), bar_seconds=DAY)


@pytest.fixture(scope="module")
def v2_store():
    bars, inst = make_async_bars(4, 340, DAY, 7)
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name="need")


def _items(w, lo_day, n_days, n, mode="event"):
    lo = w.truth["t0_ns"] + lo_day * DAY_NS
    return anchors(w.prepared, w.panel, lo, lo + n_days * DAY_NS, mode=mode, event_max=1)[:n]


def _mixed_items(w):
    """Anchors spread over the weeks around the late start of the last stream (its context window grows from empty through
    ``min_observed`` to complete) plus late anchors; placebo donors exist for both groups."""
    return _items(w, LATE_DAY - 6, 36, 10_000)[::6] + _items(w, 400, 20, 24)


def _build(w, items, *, need=None, augment=False, placebo=False, seed=0, dcfg=None):
    rng = np.random.default_rng(seed)
    b = build_batch(w.prepared, items, w.panel, D_Q, H_Q, dcfg or w.dcfg, exit_before_ns=None, rng=rng, augment=augment,
                    placebo=placebo, with_labels=True, label_cfg=w.lcfg,
                    split_start_ns=w.truth["t0_ns"] + 50 * DAY_NS if placebo else None, need=need)
    return b, rng.bit_generator.state


def _same(a, b, where=""):
    """Byte equality of two values (arrays / tensors: dtype, shape and bytes; containers: recursively)."""
    if torch.is_tensor(a):
        assert torch.is_tensor(b), where
        a, b = a.detach().cpu().numpy(), b.detach().cpu().numpy()
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, where
        assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes(), where
    elif isinstance(a, Mapping):
        assert isinstance(b, Mapping) and list(a) == list(b), where
        for k in a:
            _same(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    else:
        assert type(a) is type(b) and a == b, where


def _expected_keys(full: dict, need) -> list:
    dropped = set(CTX_NEED_KEYS) - set(need) - {"ctx_valid"}
    return [k for k in full if k not in dropped] + ([CTX_ANY_KEY] if CTX_ANY_KEY in need else [])


def _check_reduced(full: dict, red: dict, need, where=""):
    assert list(red) == _expected_keys(full, need), where
    for k in red:
        if k == CTX_ANY_KEY:                 # the one key that is not in the full batch: exactly ctx_mask.any(-1)
            _same(red[k], full["ctx_mask"].any(-1), f"{where}/{k}")
        else:
            _same(red[k], full[k], f"{where}/{k}")


def _payload(batch: Mapping) -> int:
    """Bytes ``batch_to_torch`` moves to the device."""
    return int(sum(np.asarray(batch[k]).nbytes for k in TORCH_BATCH_KEYS + FRESH_KEYS + (CTX_ANY_KEY,) if k in batch))


def _net_cfg(w, **kw) -> NetConfig:
    base = dict(family="D", d_model=16, heads=2, layers=2, r_latent=4, mixture_k=3, dropout=0.1,
                cat_vocab_sizes=tuple(len(w.meta.vocab[f]) + 1 for f in CATEGORY_FIELDS),
                n_features=w.prepared.n_features, n_q=w.prepared.n_q)
    base.update(kw)
    return NetConfig(**base).validate()


# ----------------------------------------------------------------------------------------------------- sampler
def test_default_is_the_earlier_batch_and_unknown_keys_are_refused(async_world, gap_world):
    for w, fresh in ((async_world, True), (gap_world, False)):
        full, _ = _build(w, _mixed_items(w)[:16])
        assert list(full) == list(BATCH_KEYS) + (list(FRESH_KEYS) if fresh else [])
        assert CTX_ANY_KEY not in full
    assert set(SELF_NEED) <= set(CTX_NEED_KEYS) and set(CROSS_ONLY_NEED) <= set(CTX_NEED_KEYS)
    assert (set(CTX_NEED_KEYS) - {CTX_ANY_KEY}) <= set(BATCH_KEYS) | set(FRESH_KEYS)
    with pytest.raises(ValueError, match="unknown context keys"):
        _build(async_world, _mixed_items(async_world)[:4], need={"ctx_x", "tgt_x"})


@pytest.mark.parametrize("augment,placebo", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("world", ["async", "gap"])
def test_reduced_batch_is_the_full_batch_minus_the_unrequested_arrays(world, augment, placebo, async_world, gap_world):
    w = async_world if world == "async" else gap_world
    items = _mixed_items(w)
    full, state = _build(w, items, augment=augment, placebo=placebo, seed=7)
    assert full["tgt_x"].shape[0] > 8 and full["ctx_valid"].any() and (~full["ctx_valid"]).any()
    if world == "async" and not augment and not placebo:
        # the late stream's column crosses the min_observed threshold inside the batch (too few bars -> enough bars)
        late = full["ctx_valid"][:, -1], full["econ_excl"][:, -1]
        assert (~late[0] & ~late[1]).any() and late[0].any()
    if augment:                              # the augmentation is really active: it removes contexts
        plain, _ = _build(w, items, placebo=placebo, seed=7)
        assert full["ctx_valid"].sum() < plain["ctx_valid"].sum()
    if placebo:
        assert (full["placebo_asof"] > 0).all()
    for name, need in NEEDS.items():
        red, state_r = _build(w, items, need=need, augment=augment, placebo=placebo, seed=7)
        _check_reduced(full, red, need, name)
        assert state_r == state, name        # the generator was consumed identically
    # the two derived sets: the context sequences are gone, and with them almost all of the payload
    red_self, _ = _build(w, items, need=SELF_NEED, augment=augment, placebo=placebo, seed=7)
    red_cross, _ = _build(w, items, need=CROSS_ONLY_NEED, augment=augment, placebo=placebo, seed=7)
    assert not [k for k in red_self if k in CTX_NEED_KEYS and k != "ctx_valid"]
    for k in ("ctx_x", "ctx_mask", "ctx_q", "ctx_cat", "ctx_scale_state"):
        assert k not in red_cross
    assert _payload(red_self) < _payload(red_cross) < _payload(full)


def test_ctx_any_is_the_mask_bit_even_where_it_differs_from_ctx_valid(async_world):
    """``min_observed=0`` (outside the config schema, allowed by the dataclass) makes a context with an EMPTY window valid:
    there ``ctx_mask.any(-1)`` is False although ``ctx_valid`` is True, the case ``ctx_any`` exists for."""
    w = async_world
    dcfg0 = dataclasses.replace(w.dcfg, min_observed=0)
    items = _items(w, LATE_DAY - 12, 10, 40)
    full, state = _build(w, items, dcfg=dcfg0, augment=True, seed=3)
    assert (full["ctx_valid"] & ~full["ctx_mask"].any(-1)).any()
    red, state_r = _build(w, items, dcfg=dcfg0, augment=True, seed=3, need=CROSS_ONLY_NEED)
    _check_reduced(full, red, CROSS_ONLY_NEED)
    assert state_r == state and not np.array_equal(red[CTX_ANY_KEY], red["ctx_valid"])
    # the cross-only network counts the same contexts from either batch (n_pooled reads exactly that bit)
    net = Net(_net_cfg(w, context_fusion=False, cross_channel=True, pair_min_obs=8), lookback=w.dcfg.lookback).eval()
    with torch.no_grad():
        o_full, o_red = net(batch_to_torch(full, "cpu")), net(batch_to_torch(red, "cpu"))
    _same(o_full["diag"]["n_pooled"], o_red["diag"]["n_pooled"])
    assert int(o_full["diag"]["n_pooled"].sum()) < int((full["ctx_valid"] & ~full["econ_excl"]).sum())


def test_batch_to_torch_moves_exactly_the_keys_that_exist(async_world):
    w = async_world
    items = _mixed_items(w)[:16]
    full, _ = _build(w, items)
    assert set(batch_to_torch(full, "cpu")) == set(TORCH_BATCH_KEYS) | set(FRESH_KEYS)
    red, _ = _build(w, items, need=SELF_NEED)
    t_self = batch_to_torch(red, "cpu")
    assert set(t_self) == (set(TORCH_BATCH_KEYS) - set(CTX_NEED_KEYS)) | {"ctx_valid"}
    red, _ = _build(w, items, need=CROSS_ONLY_NEED)
    t_cross = batch_to_torch(red, "cpu")
    assert set(t_cross) == (set(TORCH_BATCH_KEYS) - {"ctx_x", "ctx_mask", "ctx_q", "ctx_cat", "ctx_scale_state"}) \
        | set(FRESH_KEYS) | {CTX_ANY_KEY}
    for k, v in t_cross.items():
        _same(v, torch.from_numpy(np.ascontiguousarray(red[k])), k)
    broken = dict(full)
    del broken["tgt_x"]                       # a non-context key is still required
    with pytest.raises(KeyError):
        batch_to_torch(broken, "cpu")


# ----------------------------------------------------------------------------------------------------- the need
def test_batch_need_is_derived_from_the_network_mode_in_one_place(async_world, monkeypatch):
    w = async_world
    cross = dict(cross_channel=True, pair_min_obs=8)
    assert batch_need(_net_cfg(w, mode="self")) == SELF_NEED == frozenset()
    assert batch_need(_net_cfg(w, mode="self", **cross)) == SELF_NEED
    assert batch_need(_net_cfg(w, mode="self", family="C")) == SELF_NEED
    assert batch_need(_net_cfg(w, mode="self", family="B")) == SELF_NEED
    assert batch_need(_net_cfg(w, context_fusion=False, **cross)) == CROSS_ONLY_NEED
    assert batch_need(_net_cfg(w, family="B", context_fusion=False, **cross)) == CROSS_ONLY_NEED
    for full_cfg in (_net_cfg(w), _net_cfg(w, **cross), _net_cfg(w, family="C"), _net_cfg(w, mode="pooled"),
                     _net_cfg(w, mode="pooled", context_fusion=False, **cross),      # pooled never takes the cross-only path
                     _net_cfg(w, mode="placebo"), _net_cfg(w, mode="placebo", context_fusion=False, **cross)):
        assert batch_need(full_cfg) is None, full_cfg
    # placebo BATCHES are always full, whatever the network; an explicit mode / Net.set_mode is honoured
    assert batch_need(_net_cfg(w, mode="self"), placebo=True) is None
    assert batch_need(_net_cfg(w), "self") == SELF_NEED
    net = Net(_net_cfg(w, context_fusion=False, **cross), lookback=w.dcfg.lookback)
    assert net.batch_need() == CROSS_ONLY_NEED and net.batch_need(placebo=True) is None
    assert net.set_mode("self").batch_need() == SELF_NEED and net.set_mode("pooled").batch_need() is None
    # evaluation / API: the union over the members; the full batch as soon as one member needs it
    self_m = Member(None, art.KIND_NET, net=Net(_net_cfg(w, mode="self"), lookback=w.dcfg.lookback))
    cross_m = Member(None, art.KIND_NET, net=Net(_net_cfg(w, context_fusion=False, **cross), lookback=w.dcfg.lookback))
    rel_m = Member(None, art.KIND_NET, net=Net(_net_cfg(w, **cross), lookback=w.dcfg.lookback))
    assert members_batch_need([self_m, self_m]) == SELF_NEED and members_batch_need([cross_m]) == CROSS_ONLY_NEED
    assert members_batch_need([cross_m, rel_m]) is None and members_batch_need([Member(None, KIND_A)]) is None
    assert members_batch_need([self_m], placebo=True) is None
    # the switch: everything back on the full batch
    monkeypatch.setattr(net_mod, "REDUCED_BATCH", False)
    assert batch_need(_net_cfg(w, mode="self")) is None and net.set_mode("relational").batch_need() is None
    assert members_batch_need([self_m]) is None


NET_VARIANTS = {
    "D-self": dict(mode="self", cross_channel=True, pair_min_obs=8, scale_pool_stats=("mean", "p90", "max"),
                   scale_har_skip=True, context_dropout=0.3),
    "C-self": dict(mode="self", family="C"),
    "B-self": dict(mode="self", family="B"),
    "D-cross-only": dict(context_fusion=False, cross_channel=True, pair_min_obs=8, scale_pool_stats=("mean", "p90", "max"),
                         scale_har_skip=True, context_dropout=0.3),
    "B-cross-only": dict(family="B", context_fusion=False, cross_channel=True, pair_min_obs=8, context_dropout=0.3),
}


@pytest.mark.parametrize("variant", sorted(NET_VARIANTS))
@pytest.mark.parametrize("world", ["async", "gap"])
def test_network_outputs_and_diagnostics_are_identical_from_the_reduced_batch(variant, world, async_world, gap_world):
    w = async_world if world == "async" else gap_world
    torch.manual_seed(1)
    net = Net(_net_cfg(w, **NET_VARIANTS[variant]), lookback=w.dcfg.lookback)
    _perturb_zero_init(net)                  # the cross channel / scale branch are not at their zero start
    need = net.batch_need()
    assert need is not None
    items = _mixed_items(w)
    full, _ = _build(w, items, augment=True, seed=4)
    red, _ = _build(w, items, augment=True, seed=4, need=need)
    assert "ctx_x" not in red and "ctx_mask" not in red
    tf, tr = batch_to_torch(full, "cpu"), batch_to_torch(red, "cpu")
    for training in (True, False):           # training: dropout and the context-dropout mask draw from the torch RNG
        net.train(training)
        outs, states = [], []
        for tb in (tf, tr):
            torch.manual_seed(5)
            with torch.no_grad():
                outs.append(net(tb))
            states.append(torch.get_rng_state())
        _same(outs[0], outs[1], f"{variant}/train={training}")
        _same(states[0], states[1])          # the torch generator was consumed identically
        assert outs[0]["diag"]["selection_method"] == ("self" if net.mode == "self" else "cross_only")
    if net.mode != "self":
        assert int(outs[0]["diag"]["n_pooled"].max()) > 0
        other = dict(tr)
        other["pair_z"] = torch.roll(tr["pair_z"], 1, dims=-1)      # ... and the reduced batch carries what the channel reads
        with torch.no_grad():
            assert not torch.equal(net(other)["mu"], outs[1]["mu"])


# ----------------------------------------------------------------------------------------------------- pooled head (L19)
POOLED = dict(loc_mode="structured", head_scale="unit", head_shape="pooled")
_CROSS = dict(cross_channel=True, pair_min_obs=8)
_SEQUENCES = ("ctx_x", "ctx_mask", "ctx_q", "ctx_cat")
# name -> (net keys, mode set after construction | None, the context keys forward reads, selection_method)
POOLED_VARIANTS = {
    "rel": (dict(scale_pool_stats=("mean", "p90", "max"), scale_har_skip=True, context_dropout=0.3), None,
            POOLED_HEAD_NEED | {"ctx_scale_state"}, "pool_all"),
    "rel+cross": (dict(scale_pool_stats=("mean", "p90", "max"), scale_skip="termstruct", context_dropout=0.3, **_CROSS), None,
                  CROSS_ONLY_NEED | {"ctx_scale_state"}, "pool_all"),
    "cross-only": (dict(context_fusion=False, query_basis="termstruct", context_dropout=0.3, **_CROSS), None,
                   CROSS_ONLY_NEED, "cross_only"),
    "pooled-context": (dict(mode="pooled", scale_pool_stats=("mean", "max"), context_dropout=0.3, **_CROSS), None,
                       POOLED_HEAD_NEED | {"ctx_scale_state"}, "pooled_mean"),
    "self": (dict(mode="self", **_CROSS), None, SELF_NEED, "self"),
    # both elements: the config allows mode "self" only (no context path); a later set_mode still reads just the bits
    "no-mlp, set_mode": (dict(mode="self", scale_skip="termstruct", scale_mlp=False, context_dropout=0.3), "relational",
                         POOLED_HEAD_NEED, "pool_all"),
}


def _perturb_pooled(net: Net, seed=0):
    g = torch.Generator().manual_seed(seed)
    sb = net.scale_branch
    layers = list(sb.zero_init_layers()) + ([sb.har] if sb.har is not None else [])
    if net.cross is not None:
        layers += net.cross.zero_init_layers()
    with torch.no_grad():
        for p in net.head.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
        for lin in layers:
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.3)
        if sb.skip_names:
            sb.skip_w.copy_(0.02 * torch.randn(sb.skip_w.shape, generator=g))


def test_batch_need_of_a_pooled_head_network_names_no_context_sequence(async_world):
    w = async_world
    assert POOLED_HEAD_NEED == frozenset({"ctx_valid", CTX_ANY_KEY}) and POOLED_HEAD_NEED <= set(CTX_NEED_KEYS)
    for name, (kw, set_mode, need, _) in POOLED_VARIANTS.items():
        net = Net(_net_cfg(w, **POOLED, **kw), lookback=w.dcfg.lookback)
        if set_mode is not None:
            net.set_mode(set_mode)
        assert net.batch_need() == frozenset(need), name
        assert not (set(_SEQUENCES) & net.batch_need()) and net.batch_need() <= set(CTX_NEED_KEYS), name
        assert net.batch_need(placebo=True) is None and net.encoder is None and net.fusion is None
    assert batch_need(_net_cfg(w, mode="placebo", **POOLED)) is None                  # the audit reads the sequences
    # the same keys with the conditional head are the full batch (its encoder reads the sequences)
    cond = dict(loc_mode="structured", head_scale="unit")
    assert batch_need(_net_cfg(w, **cond)) is None and batch_need(_net_cfg(w, mode="pooled", **cond, **_CROSS)) is None
    assert batch_need(_net_cfg(w, scale_skip="termstruct", scale_mlp=False)) is None
    # evaluation / API: the union over the members
    rel = Member(None, art.KIND_NET, net=Net(_net_cfg(w, **POOLED), lookback=w.dcfg.lookback))
    crs = Member(None, art.KIND_NET, net=Net(_net_cfg(w, context_fusion=False, **POOLED, **_CROSS), lookback=w.dcfg.lookback))
    full = Member(None, art.KIND_NET, net=Net(_net_cfg(w, **cond), lookback=w.dcfg.lookback))
    assert members_batch_need([rel]) == POOLED_HEAD_NEED | {"ctx_scale_state"}
    assert members_batch_need([rel, crs]) == CROSS_ONLY_NEED | {"ctx_scale_state"}
    assert members_batch_need([rel, full]) is None and members_batch_need([rel], placebo=True) is None


@pytest.mark.parametrize("variant", sorted(POOLED_VARIANTS))
@pytest.mark.parametrize("world", ["async", "gap"])
def test_pooled_head_outputs_and_diagnostics_are_identical_from_the_reduced_batch(variant, world, async_world, gap_world):
    w = async_world if world == "async" else gap_world
    kw, set_mode, expect, method = POOLED_VARIANTS[variant]
    torch.manual_seed(1)
    net = Net(_net_cfg(w, **POOLED, **kw), lookback=w.dcfg.lookback)
    if set_mode is not None:
        net.set_mode(set_mode)
    _perturb_pooled(net)                     # head, scale branch and cross channel are not at their start
    need = net.batch_need()
    assert need == frozenset(expect)
    items = _mixed_items(w)
    full, _ = _build(w, items, augment=True, seed=4)
    red, _ = _build(w, items, augment=True, seed=4, need=need)
    assert not [k for k in _SEQUENCES if k in red] and all(k in full for k in _SEQUENCES)
    assert _payload(red) < _payload(full)
    tf, tr = batch_to_torch(full, "cpu"), batch_to_torch(red, "cpu")
    for training in (True, False):           # training: the context-dropout mask draws from the torch RNG
        net.train(training)
        outs, states = [], []
        for tb in (tf, tr):
            torch.manual_seed(5)
            with torch.no_grad():
                outs.append(net(tb))
            states.append(torch.get_rng_state())
        _same(outs[0], outs[1], f"{variant}/train={training}")
        _same(states[0], states[1])          # the torch generator was consumed identically
        assert outs[0]["diag"]["selection_method"] == method and "gate" not in outs[0]["diag"]
    ref = outs[1]                            # eval mode, reduced batch
    if net.mode == "self":
        assert int(ref["diag"]["n_pooled"].max()) == 0
        return
    assert int(ref["diag"]["n_pooled"].max()) > 0
    with torch.no_grad():                    # ... and the reduced batch carries what the network reads
        if "ctx_scale_state" in need:
            other = dict(tr)
            other["ctx_scale_state"] = tr["ctx_scale_state"] + 0.5
            assert not torch.equal(net(other)["scale_mult"], ref["scale_mult"])
        if "pair_z" in need:
            other = dict(tr)
            other["pair_z"] = torch.roll(tr["pair_z"], 1, dims=-1)
            assert not torch.equal(net(other)["mu"], ref["mu"])
        other = dict(tr)                     # the validity bit that stands in for the sequence mask
        other[CTX_ANY_KEY] = torch.zeros_like(tr[CTX_ANY_KEY])
        assert int(net(other)["diag"]["n_pooled"].max()) == 0


# ----------------------------------------------------------------------------------------------------- relative signals (L22)
# ``net.loc_signals="relative"`` reads the pair series and the context class codes in the
# relational mode: the two reduced sets grow by exactly those keys there, and by nothing where the element is not run.
# name -> (net keys, the context keys forward reads, selection_method); end-to-end runs: test_loc_signals.py
LOC_VARIANTS = {
    "pooled": (dict(drift_mode="zero", loc_signals="relative", context_dropout=0.3, **POOLED),
               POOLED_HEAD_NEED | {"ctx_scale_state"} | LOC_SIGNALS_NEED, "pool_all"),
    "pooled+cross": (dict(loc_signals="relative", scale_pool_stats=("mean", "p90", "max"), context_dropout=0.3, **POOLED, **_CROSS),
                     CROSS_ONLY_NEED | {"ctx_scale_state", "ctx_cat"}, "pool_all"),
    "pooled, no scale MLP": (dict(drift_mode="zero", loc_signals="relative", scale_skip="termstruct", scale_mlp=False, **POOLED),
                             POOLED_HEAD_NEED | LOC_SIGNALS_NEED, "pool_all"),
    "conditional cross-only": (dict(loc_mode="structured", loc_signals="relative", context_fusion=False, context_dropout=0.3,
                                    **_CROSS), CROSS_ONLY_NEED | {"ctx_cat"}, "cross_only"),
    "self": (dict(mode="self", loc_signals="relative", **POOLED, **_CROSS), SELF_NEED, "self"),
    "pooled-context": (dict(mode="pooled", loc_signals="relative", **POOLED, **_CROSS), POOLED_HEAD_NEED | {"ctx_scale_state"},
                       "pooled_mean"),
}


def test_batch_need_with_relative_location_signals_adds_the_pair_series_and_the_class_codes(async_world):
    w = async_world
    assert LOC_SIGNALS_NEED == frozenset({"pair_z", "pair_obs", "ctx_cat"}) and LOC_SIGNALS_NEED <= set(CTX_NEED_KEYS)
    for name, (kw, need, _) in LOC_VARIANTS.items():
        net = Net(_net_cfg(w, **kw), lookback=w.dcfg.lookback)
        assert net.batch_need() == frozenset(need), name
        assert not ({"ctx_x", "ctx_mask", "ctx_q"} & net.batch_need()) and net.batch_need() <= set(CTX_NEED_KEYS), name
        assert net.batch_need(placebo=True) is None and batch_need(net.cfg, "placebo") is None
        assert batch_need(net.cfg, "self") == SELF_NEED
        if net.mode == "relational":         # the keys are asked for exactly when the element runs
            assert LOC_SIGNALS_NEED <= net.batch_need()
            pooled_mode = net.set_mode("pooled").batch_need()    # (None = the conditional network's full batch)
            assert pooled_mode is None if net.encoder is not None else "ctx_cat" not in pooled_mode
    # the conditional fusion network reads the context sequences anyway: the full batch, with or without the element
    cond = dict(loc_mode="structured", head_scale="unit", loc_signals="relative")
    assert batch_need(_net_cfg(w, **cond)) is None and batch_need(_net_cfg(w, **cond, **_CROSS)) is None
    # the same networks without the element do not ask for the class codes
    assert "ctx_cat" not in batch_need(_net_cfg(w, **POOLED)) and "pair_z" not in batch_need(_net_cfg(w, **POOLED))
    assert "ctx_cat" not in batch_need(_net_cfg(w, context_fusion=False, **_CROSS))
    rel = Member(None, art.KIND_NET, net=Net(_net_cfg(w, loc_signals="relative", **POOLED), lookback=w.dcfg.lookback))
    plain = Member(None, art.KIND_NET, net=Net(_net_cfg(w, **POOLED), lookback=w.dcfg.lookback))
    assert members_batch_need([plain, rel]) == POOLED_HEAD_NEED | {"ctx_scale_state"} | LOC_SIGNALS_NEED
    assert members_batch_need([plain]) == POOLED_HEAD_NEED | {"ctx_scale_state"}


@pytest.mark.parametrize("variant", sorted(LOC_VARIANTS))
@pytest.mark.parametrize("world", ["async", "gap"])
def test_relative_location_signals_are_identical_from_the_reduced_batch(variant, world, async_world, gap_world):
    w = async_world if world == "async" else gap_world
    kw, expect, method = LOC_VARIANTS[variant]
    torch.manual_seed(1)
    net = Net(_net_cfg(w, **kw), lookback=w.dcfg.lookback)
    if net.encoder is None:
        _perturb_pooled(net)
    else:
        _perturb_zero_init(net)
    with torch.no_grad():                    # the element is not at its zero start
        net.loc_signals.weight.copy_(0.5 * torch.randn(net.loc_signals.weight.shape, generator=torch.Generator().manual_seed(2)))
    need = net.batch_need()
    assert need == frozenset(expect)
    items = _mixed_items(w)
    full, _ = _build(w, items, augment=True, seed=4)
    red, _ = _build(w, items, augment=True, seed=4, need=need)
    _check_reduced(full, red, need, variant)
    assert "ctx_x" not in red and "ctx_mask" not in red and _payload(red) < _payload(full)
    tf, tr = batch_to_torch(full, "cpu"), batch_to_torch(red, "cpu")
    for training in (True, False):           # training: the context-dropout mask draws from the torch RNG
        net.train(training)
        outs, states = [], []
        for tb in (tf, tr):
            torch.manual_seed(5)
            with torch.no_grad():
                outs.append(net(tb))
            states.append(torch.get_rng_state())
        _same(outs[0], outs[1], f"{variant}/train={training}")
        _same(states[0], states[1])          # the torch generator was consumed identically
        assert outs[0]["diag"]["selection_method"] == method
    ref = outs[1]                            # eval mode, reduced batch
    if net.mode != "relational":             # self / pooled-context: the element is not run and its arrays are not there
        assert "loc_rel_peers" not in ref["diag"] and "ctx_cat" not in red
        return
    assert int(ref["diag"]["loc_rel_peers"].max()) >= 2          # rows with enough same-class peers exist ...
    with torch.no_grad():                    # ... and the reduced batch carries what the element reads
        other = dict(tr)
        other["ctx_cat"] = torch.zeros_like(tr["ctx_cat"])       # no known class: no peers, no relative shift
        assert not torch.equal(net(other)["mu"], ref["mu"])
        assert int(net(other)["diag"]["loc_rel_peers"].max()) == 0


# ----------------------------------------------------------------------------------------------------- end to end
def _spy(monkeypatch) -> list:
    """Record ``(caller module, need argument, context keys of the batch)`` of every ``build_batch`` call."""
    calls: list = []
    for mod in (trainer, evaluate, api):
        def wrapped(*a, _name=mod.__name__, **kw):
            b = build_batch(*a, **kw)
            calls.append((_name, kw.get("need"), frozenset(k for k in b if k in CTX_NEED_KEYS)))
            return b
        monkeypatch.setattr(mod, "build_batch", wrapped)
    return calls


def _history(hist) -> list:
    return [{k: v for k, v in h.items() if k != "wall_s"} for h in hist]


def _checkpoint(path) -> dict:
    ck = torch.load(path, weights_only=True)
    ck.pop("device_report")                  # memory counters of the process, not a result
    ck["state"] = dict(ck["state"])
    ck["state"]["history"] = _history(json.loads(ck["state"]["history"]))
    return ck


def _train_twice(cfg, tmp_path, store, monkeypatch):
    """The same configuration from the same seed with the full batch path forced, then with the automatic choice."""
    calls = _spy(monkeypatch)
    runs = {}
    for name, reduced in (("full", False), ("auto", True)):
        monkeypatch.setattr(net_mod, "REDUCED_BATCH", reduced)
        del calls[:]
        rep = trainer.train(cfg, tmp_path / name, device="cpu", weights=WEIGHTS, store=store)
        runs[name] = (rep, list(calls))
    monkeypatch.setattr(net_mod, "REDUCED_BATCH", True)
    del calls[:]
    return runs, calls


def _assert_same_run(tmp_path, runs):
    (rf, _), (ra, _) = runs["full"], runs["auto"]
    assert rf["epochs_run"] == ra["epochs_run"] >= 2 and rf["best_epoch"] == ra["best_epoch"]
    _same(_history(rf["history"]), _history(ra["history"]), "history")      # train loss, selection scores, rows, lr
    assert all(np.isfinite(h["train_loss"]) and np.isfinite(h["selection_score"]) for h in ra["history"])
    for key in ("model_id", "selection", "calibration", "calibration_comparison", "anchors", "n_params", "config_hash"):
        _same(rf[key], ra[key], key)
    assert rf.get("selection_weights") == ra.get("selection_weights")
    af, aa = art.load_artifact(tmp_path / "full" / "model.rmf"), art.load_artifact(tmp_path / "auto" / "model.rmf")
    assert af.model_id == aa.model_id == ra["model_id"]
    _same(dict(af.tensors), dict(aa.tensors), "artifact tensors")
    _same(af.configs, aa.configs, "configs")
    _same(af.scope, aa.scope, "scope")
    _same(af.calibration, aa.calibration, "calibration")
    for ck in ("last.pt", "best.pt"):        # weights, optimizer, scheduler, EMA shadow and every RNG state
        _same(_checkpoint(tmp_path / "full" / ck), _checkpoint(tmp_path / "auto" / ck), ck)


def _records_and_predictions(cfg, tmp_path, store, tag):
    """Evaluation records (parquet table) and API predictions of the ``auto`` run's artifact."""
    path = tmp_path / "auto" / "model.rmf"
    prep = prepare(store, FeatureConfig.from_config(cfg))
    out = tmp_path / f"rec_{tag}.parquet"
    info = write_records([path], None, None, start="2015-11-15T00:00:00+00:00", end="2015-12-05T00:00:00+00:00", dh=None,
                         out_parquet=out, system="S", variant="v", seed=11, fold="T", panel=PANEL, device="cpu", prepared=prep)
    tab = pq.read_table(out)
    sids = sorted(store.streams)
    preds = []
    for asof in ("2015-11-20T00:00:00+00:00", "2015-11-20T12:00:00+00:00", "2015-11-27T12:00:00+00:00"):
        preds.append(predict(path, store, sids, None, asof=asof, issued_at="2016-01-01T00:00:00+00:00", device="cpu",
                             queries=[Query(0, 1), Query(1, 1, threshold_bps=50.0), Query(0, 3, confidence=0.5)]))
    return tab, {k: v for k, v in info.items() if k not in ("seconds", "out_parquet")}, preds


def _assert_same_outputs(cfg, tmp_path, store, monkeypatch, calls, expect_ctx):
    """Records and predictions with the full path forced vs the automatic choice; ``expect_ctx`` = the context keys the
    automatic batches must hold (None: the full set)."""
    got = {}
    for tag, reduced in (("full", False), ("auto", True)):
        monkeypatch.setattr(net_mod, "REDUCED_BATCH", reduced)
        del calls[:]
        got[tag] = _records_and_predictions(cfg, tmp_path, store, tag) + (list(calls),)
    monkeypatch.setattr(net_mod, "REDUCED_BATCH", True)
    (tab_f, info_f, preds_f, calls_f), (tab_a, info_a, preds_a, calls_a) = got["full"], got["auto"]
    assert tab_f.num_rows > 0 and tab_f.schema.equals(tab_a.schema, check_metadata=True) and tab_f.equals(tab_a)
    assert "OK" in set(tab_a.column("status").to_pylist())
    _same(info_f, info_a, "record report")
    assert preds_f == preds_a and all(p.status == "OK" for ps in preds_a for p in ps)
    _same([[p.to_dict(include_distribution=True) for p in ps] for ps in preds_a],
          [[p.to_dict(include_distribution=True) for p in ps] for ps in preds_f], "predictions")
    for mod in ("rmf.evaluate", "rmf.api"):
        assert [c for c in calls_f if c[0] == mod] and all(c[1] is None and "ctx_x" in c[2] for c in calls_f if c[0] == mod)
        auto = [c for c in calls_a if c[0] == mod]
        assert auto
        if expect_ctx is None:
            assert all(c[1] is None and "ctx_x" in c[2] for c in auto)
        else:
            assert all(c[1] is not None and c[2] == expect_ctx for c in auto), (mod, auto[0])
    return tab_a, preds_a


CROSS_CTX = frozenset(CROSS_ONLY_NEED)       # with data.fresh_pairs every key of the set exists
E2E = {
    # D2-self preset: event anchors, fresh pairs, EMA, context dropout configured (never drawn in self mode)
    "self": (dict(mode="self", train__ema_decay=0.9, net__context_dropout=0.1), frozenset({"ctx_valid"})),
    # D3 preset (cross-only): the context-dropout mask and the gate penalty are active
    "cross_only": (dict(net__context_fusion=False, train__ema_decay=0.9, train__gate_l1=1e-4, net__context_dropout=0.1),
                   CROSS_CTX),
    # the pilot contract in self mode with the family C attention block (no fresh pairs, close anchors, no EMA)
    "self_C_pilot": (dict(mode="self", net__family="C", net__cross_channel=False, net__scale_pool_stats=["mean"],
                          net__scale_har_skip=False, data__fresh_pairs=False, data__anchor_mode="target_close"),
                     frozenset({"ctx_valid"})),
    # D2-rel (fusion + cross channel): must stay on the full batch
    "relational_stays_full": (dict(train__ema_decay=0.9, net__context_dropout=0.1), None),
    # pooled shape head (L19), relational with the cross channel: no context sequence; the scale pool, the
    # pair / fresh statistics and the context-dropout mask stay
    "pooled_head_rel": (dict(net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                             train__ema_decay=0.9, net__context_dropout=0.1),
                        frozenset(CROSS_ONLY_NEED | {"ctx_scale_state"})),
    # ... without the channel: the validity bits and the context scale state only
    "pooled_head_scale_pool": (dict(net__loc_mode="structured", net__head_scale="unit", net__head_shape="pooled",
                                    net__cross_channel=False, net__context_dropout=0.1),
                               frozenset(POOLED_HEAD_NEED | {"ctx_scale_state"})),
}


@pytest.mark.parametrize("case", sorted(E2E))
def test_training_evaluation_and_api_are_bit_identical_with_and_without_the_reduced_path(case, v2_store, tmp_path, monkeypatch):
    kw, expect_ctx = E2E[case]
    cfg = _train_cfg(epochs=2, shape=PILOT_V2, **kw)
    assert cfg["data"]["universe_dropout_p"] > 0 and cfg["data"]["context_dropout"] > 0       # sampler augmentation is on
    runs, calls = _train_twice(cfg, tmp_path, v2_store, monkeypatch)
    calls_f, calls_a = runs["full"][1], runs["auto"][1]
    assert len(calls_f) == len(calls_a) > 10 and all(c[1] is None and "ctx_x" in c[2] for c in calls_f)
    if expect_ctx is None:
        assert all(c[1] is None and "ctx_x" in c[2] for c in calls_a)
    else:                                    # every training AND selection batch was a reduced one
        assert all(c[1] is not None and c[2] == expect_ctx for c in calls_a), calls_a[0]
        assert not any("ctx_x" in c[2] or "ctx_mask" in c[2] for c in calls_a)
    _assert_same_run(tmp_path, runs)
    tab, preds = _assert_same_outputs(cfg, tmp_path, v2_store, monkeypatch, calls, expect_ctx)
    if case == "cross_only":                 # the context is really used: pooled counts and a non-trivial selection hash
        assert max(tab.column("n_context_pooled").to_pylist()) > 0
        assert set(tab.column("selection_method").to_pylist()) == {"cross_only"}
        assert max(p.forecast.n_context_pooled for ps in preds for p in ps) > 0
    if case.startswith("pooled_head"):       # the context is counted (and, through the scale pool / channel, used)
        assert max(tab.column("n_context_pooled").to_pylist()) > 0
        assert set(tab.column("selection_method").to_pylist()) == {"pool_all"}
        names = set(art.load_artifact(tmp_path / "auto" / "model.rmf").tensors)
        assert not any("encoder." in k or "fusion." in k for k in names) and any(k.endswith("head.shape_lin.weight") for k in names)
    if case.startswith("self"):
        assert set(tab.column("selection_method").to_pylist()) == {"self"}
        assert len(set(tab.column("selection_hash").to_pylist())) > 1      # still the hash of the valid context set


def test_placebo_training_and_evaluation_stay_on_the_full_batch(v2_store, tmp_path, monkeypatch):
    calls = _spy(monkeypatch)
    cfg = _train_cfg(epochs=1, mode="placebo", shape=PILOT_V2, net__context_fusion=False)
    rep = trainer.train(cfg, tmp_path / "p", device="cpu", weights=WEIGHTS, store=v2_store)
    assert rep["placebo_audit"] is not None and len(calls) > 10
    assert all(c[1] is None and {"ctx_x", "ctx_mask"} <= c[2] for c in calls)
    del calls[:]
    # placebo batches for a self model: the audit reads the context sequences, so they are full as well
    trainer.train(_train_cfg(epochs=1, mode="self", shape=PILOT_V2), tmp_path / "s", device="cpu", weights=WEIGHTS, store=v2_store)
    assert calls and all(c[1] == SELF_NEED for c in calls)
    del calls[:]
    prep = prepare(v2_store, FeatureConfig.from_config(cfg))
    info = write_records([tmp_path / "s" / "model.rmf"], None, None, start="2015-11-15T00:00:00+00:00",
                         end="2015-12-05T00:00:00+00:00", dh=None, out_parquet=tmp_path / "rec.parquet", system="S",
                         variant="v", seed=11, fold="T", panel=PANEL, device="cpu", prepared=prep, placebo=True,
                         placebo_split_start="2015-03-01T00:00:00+00:00")
    assert "placebo_audit" in info and calls and all(c[1] is None and "ctx_x" in c[2] for c in calls)
    assert load_member(tmp_path / "s" / "model.rmf", torch.device("cpu")).net.batch_need() == SELF_NEED


# ----------------------------------------------------------------------------------------------------- measurement
def test_measure_build_batch_time_and_payload_full_vs_reduced():
    """A measurement for the report (printed with ``-s``); the only assertions are on sizes, never on wall time."""
    cfg = load_config(overrides=["label.span_slack_seconds=0", "data.fresh_pairs=true"])     # default windows 64 / 64 / 128
    bars, inst = make_synthetic_bars("null", 70, 1500, DAY, 1)
    w = build_world(bars, inst, cfg, bar_seconds=DAY)
    sids = w.store.streams
    panel = PanelSpec("perf", sids[:8], sids[1:], DAY)                                       # Nc = 69
    its = [(s, 800 + j, int(w.prepared.streams[s].available[800 + j])) for j in range(4) for s in sids[:8]]
    kw = dict(exit_before_ns=None, label_cfg=w.lcfg, augment=True)
    rows = []
    full = None
    for name, need in (("full", None), ("cross_only", CROSS_ONLY_NEED), ("self", SELF_NEED)):
        b = build_batch(w.prepared, its, panel, D_Q, H_Q, w.dcfg, rng=np.random.default_rng(0), need=need, **kw)   # warm-up
        full = b if full is None else full
        times = []
        for i in range(30):
            rng = np.random.default_rng(i)
            t0 = time.perf_counter()
            build_batch(w.prepared, its, panel, D_Q, H_Q, w.dcfg, rng=rng, need=need, **kw)
            times.append(time.perf_counter() - t0)
        rows.append((name, float(np.median(times)) * 1e3, _payload(b)))
        if need is not None:
            _check_reduced(full, b, need, name)
    assert full["ctx_x"].shape == (32, 69, 64, 9)
    assert rows[2][2] < rows[1][2] < rows[0][2]
    print("\nbuild_batch B=32 Nc=69 Lt=Lc=64 Lp=128 F=9 (synthetic 70x1500, augment on, fresh pairs on):")
    for name, ms, nbytes in rows:
        print(f"  {name:<10} median {ms:6.2f} ms   payload {nbytes / 1e6:7.3f} MB   "
              f"({ms / rows[0][1]:.2f}x time, {nbytes / rows[0][2]:.3f}x bytes of full)")
