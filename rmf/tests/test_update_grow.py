"""Growth of a trained model: ``update.grow`` / ``update.extend_range`` (rmf/update.py) and the registry entry of an update.

Synthetic panels only (the level-shift panel of ``test_update_gate``); CPU; the release shape at test size.  Under test:

* both keys are off by default, hash-neutral, and off they refuse exactly what they refused before;
* ``update.extend_range``: a child trained on a wider query range (larger ``data.horizon_max``, more ``data.delays``);
  its v2 ``scope.dh_range`` is the new range, the comparison grid stays the parent's, a narrower range is refused; the
  child serves a cell the parent refuses;
* ``update.grow``: for every block that can be added, the grown network at its start gives the parent's outputs BIT FOR
  BIT (logits, means, widths, scale multiplier; the parent's own network against the grown one on the same batch); the
  update's epoch 0 is the parent; ``update.grow_trainable="new"`` leaves every parent tensor byte-equal; a change that
  is not function-preserving is refused before any step;
* the update report carries a ready-to-register entry; ``--register`` records a candidate and never promotes.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import artifact as art
from rmf import config as C
from rmf import trainer, update
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.config import ConfigError, load_config
from rmf.evaluate import load_member
from rmf.ids import MetaTable
from rmf.models.net import Net, NetConfig
from rmf.registry import Registry, candidate_entry
from rmf.sampler import build_batch, eval_queries
from rmf.store import Store
from rmf.synthetic import T0_NS
from rmf.update import UpdateError
from test_update_gate import DAY, PANEL, SPANS, SPLIT, WEIGHTS, _parent, _tensors, _update, gate_cfg, panel_store

OUT = ("logits", "mu", "sigma", "scale_mult")
REL = dict(net__rel="xs", net__rel_stats=["z2"], net__rel_min_peers=2, net__mode="relational", net__context_pool="none",
           data__xs_stats=True, train__dedupe_bars=False)
CRYPTO, EQUITY = ("C", 5, "crypto", "24x7", 0.0), ("E", 4, "equity", "XNYS", 0.0)


def market_store(seed: int, markets, *, n_days: int = 500, bar_seconds: float = DAY, name: str = "mk") -> Store:
    """Streams grouped in markets: ``markets`` = ``(prefix, n_streams, asset_class, calendar_id, phi)``.  Every market has
    its OWN persistent two-state volatility regime shared by its streams (given the regime the returns of the streams are
    independent), so the last bar of the same-market peers says more about the current regime than the last bar of the
    target alone -- the information the relational term reads.  ``phi``: AR(1) coefficient of the returns of the market
    (0 = none; with it the variance of an h-bar return is not h times the one-bar variance).  A stream is generated from
    ``(seed, prefix, stream index)`` alone: the same stream is bit-identical in every store that holds it."""
    bar_ns = int(round(bar_seconds * 1e9))
    close_t = T0_NS + (np.arange(n_days, dtype=np.int64) + 1) * bar_ns
    frames, recs = [], []
    for prefix, n, cls, cal, phi in markets:
        key = sum(ord(c) * 131 ** j for j, c in enumerate(prefix)) % (2 ** 31)
        u = np.random.default_rng([seed, 0x6D6B, key]).random(n_days)
        state = np.zeros(n_days, dtype=np.int64)
        for t in range(1, n_days):
            state[t] = state[t - 1] if u[t] < 0.92 else 1 - state[t - 1]
        sig = np.where(state == 1, 2.2, 0.6) * 0.01
        for i in range(n):
            eps = sig * np.random.default_rng([seed, 0x6D6B, key, i]).standard_normal(n_days)
            r = eps.copy()
            if phi:
                for t in range(1, n_days):
                    r[t] = phi * r[t - 1] + math.sqrt(1.0 - phi ** 2) * eps[t]
            c = 100.0 * (i + 1) * np.exp(np.cumsum(r))
            o = np.concatenate([[c[0]], c[:-1]])
            inst = f"{prefix}{i:02d}"
            frames.append(pd.DataFrame({
                "instrument_id": inst, "bar_seconds": bar_seconds, "bar_open": close_t - bar_ns, "bar_close": close_t,
                "available_at": close_t, "received_at": close_t, "revision_id": 0, "open": o,
                "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998, "close": c, "volume": 1.0e3}))
            recs.append({"instrument_id": inst, "economic_id": inst, "asset_class": cls, "quote_currency": "USD",
                         "venue": "SYN", "calendar_id": cal, "volume_kind": "base", "price_adjustment": "none",
                         "roll_policy": None, "effective_from_ns": int(T0_NS), "effective_to_ns": None,
                         "available_at_ns": int(T0_NS), "revision_id": 0})
    bars, _ = validate_bars(pd.concat(frames, ignore_index=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict({"instruments": recs}), name=name)
# every growth this module admits on the release shape: name -> (config keys, the tensors the parent does not have)
GROWTHS = {
    "shape_state": (dict(net__shape_state=True), ["head.shape_state_b", "head.shape_state_w"]),
    "scale_class": (dict(net__scale_class=True), ["scale_branch.class_w"]),
    "har_skip": (dict(net__scale_har_skip=True), ["scale_branch.har.weight"]),
    "loc_own": (dict(net__loc_own=True), None),
    "skip_q": (dict(net__scale_skip="termstruct_q"), []),              # no new tensor: skip_w grows by zero rows
    "xs": (REL, ["xs.B"]),
    "encoder": (dict(net__scale_encoder="gru", net__scale_encoder_width=8), None),
    "encoder_shape": (dict(net__scale_encoder="summary", net__scale_encoder_width=8, net__scale_encoder_shape=True), None),
    "encoder_alibi_rough": (dict(net__scale_encoder="transformer", net__scale_encoder_width=8,
                                 net__scale_encoder_alibi=True, net__scale_encoder_rough_vol=True), None),
    "xs_readout": ({**REL, "net__rel_hidden": 8, "net__rel_norm_readout": True,
                    "net__rel_structured_mask": True}, None),
    "several": (dict(net__shape_state=True, net__scale_class=True, **REL),
                ["head.shape_state_b", "head.shape_state_w", "scale_branch.class_w", "xs.B"]),
}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The level-shift panel (the parent was trained before the shift, so an update has something to learn) with a v1
    and a v2 parent of the same training."""
    root = tmp_path_factory.mktemp("grow")
    store = panel_store(3, phi_after=0.8)
    p1 = _parent(root, store, name="p1")
    p2 = _parent(root, store, name="p2", artifact__schema="v2")
    return {"root": root, "store": store, "p1": p1, "p2": p2, "sha1": art.file_sha256(p1), "sha2": art.file_sha256(p2)}


def _bits(a, b) -> bool:
    x, y = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


# ================================================================================================ defaults
def test_keys_are_off_by_default_hash_neutral_and_validated():
    cfg = load_config(overrides=["label.span_slack_seconds=0"])
    defaults = {"grow": False, "grow_trainable": "all", "extend_range": False}
    for key, value in defaults.items():
        assert cfg["update"][key] == value == C.HASH_NEUTRAL_DEFAULTS[f"update.{key}"] == update.UPDATE_DEFAULTS[key]
    stripped = json.loads(json.dumps(cfg))
    for key in defaults:
        del stripped["update"][key]
    assert C.config_hash(cfg) == C.config_hash(stripped)             # a config written before the keys hashes the same
    for on in ("update.grow=true", "update.extend_range=true"):
        assert C.config_hash(load_config(overrides=["label.span_slack_seconds=0", on])) != C.config_hash(cfg), on
    with pytest.raises(ConfigError):
        load_config(overrides=["label.span_slack_seconds=0", "update.grow_trainable=some"])
    assert update.update_options({}) == update.UPDATE_DEFAULTS
    assert update.update_options({"grow": True, "grow_trainable": "new"})["grow_trainable"] == "new"
    with pytest.raises(UpdateError, match="needs update.grow=true"):
        update.update_options({"grow_trainable": "new"})
    with pytest.raises(UpdateError, match="two different trainable sets"):
        update.update_options({"grow": True, "grow_trainable": "new", "trainable": "core"})
    with pytest.raises(UpdateError, match="must be a bool"):
        update.update_options({"grow": "yes"})
    assert trainer.TRAINABLE == ("all", "core") and trainer.TRAINABLE_WARM == ("all", "core", "rel", "new", "scale_encoder")


def test_without_the_keys_growth_and_a_wider_range_are_refused_as_before(world, tmp_path):
    with pytest.raises(UpdateError, match="architecture must be identical"):
        _update(world["p1"], tmp_path / "a", world["store"], net__shape_state=True)
    with pytest.raises(UpdateError, match="cannot change"):
        _update(world["p1"], tmp_path / "b", world["store"], data__horizon_max=5)
    with pytest.raises(UpdateError, match="cannot change"):
        _update(world["p1"], tmp_path / "c", world["store"], data__delays=[0, 1, 2])
    assert not any((tmp_path / n).exists() for n in "abc")


# ================================================================================================ extend_range
def test_range_extension_rule():
    base = {"delays": [0, 1], "horizon_min": 1, "horizon_max": 3}
    assert update.range_extension(base, base) == {"parent": {"delays": [0, 1], "h_min": 1, "h_max": 3},
                                                  "child": {"delays": [0, 1], "h_min": 1, "h_max": 3}, "widened": False}
    wide = update.range_extension(base, {"delays": [2, 0, 1], "horizon_min": 1, "horizon_max": 8})
    assert wide["widened"] is True and wide["child"] == {"delays": [0, 1, 2], "h_min": 1, "h_max": 8}
    for bad in ({"delays": [0], "horizon_min": 1, "horizon_max": 3}, {"delays": [0, 1], "horizon_min": 2, "horizon_max": 3},
                {"delays": [0, 1], "horizon_min": 1, "horizon_max": 2}, {"delays": [1, 2], "horizon_min": 1, "horizon_max": 9}):
        with pytest.raises(UpdateError, match="does not cover"):
            update.range_extension(base, bad)


def test_extend_range_trains_a_child_with_a_wider_range_and_the_parents_grid(world, tmp_path):
    store, p2 = world["store"], world["p2"]
    wide = dict(update__extend_range=True, data__horizon_max=6, data__delays=[0, 1, 2], artifact__schema="v2",
                update__replay_fraction=0.0)
    seen = {}
    rep = update.incremental_update(p2, gate_cfg(**wide), tmp_path / "wide", device="cpu", weights=WEIGHTS, store=store,
                                    hooks={"anchors": lambda kind, items: seen.__setitem__(kind, len(items))}, **SPANS)
    parent, child = art.load_artifact(p2), art.load_artifact(tmp_path / "wide" / "model.rmf")
    assert rep.outcome == "updated" and child.parent_model_id == parent.model_id and child.is_v2
    assert parent.scope["dh_range"] == {"delays": [0, 1], "h_min": 1, "h_max": 3}
    assert child.scope["dh_range"] == {"delays": [0, 1, 2], "h_min": 1, "h_max": 6}       # the child's own, wider range
    assert child.scope["supported"][0]["dh"] == parent.scope["supported"][0]["dh"]         # the comparison grid: unchanged
    assert child.configs["data"]["horizon_max"] == 6 and child.configs["data"]["delays"] == [0, 1, 2]
    ext = child.configs["update"]["settings"]["extend_range"]
    assert ext == rep.settings["extend_range"] and ext["widened"] is True
    assert ext["parent"] == parent.scope["dh_range"] and ext["child"] == child.scope["dh_range"]
    # same network: epoch 0 is the parent's own score on the validation block; the longest label purges more anchors
    assert rep.history[0]["candidate"] == "parent"
    assert rep.history[0]["selection_score"] == rep.new_validation_block["before"]["score"]
    assert rep.spans["max_label_bars"] == 8 and set(_tensors(p2)) == set(child.tensors)
    assert art.file_sha256(p2) == world["sha2"] and rep.growth is None
    # the child serves a cell of the wider range (off the measured grid: UNVALIDATED), the parent refuses it
    sid = sorted(store.streams)[0]
    asof = "2016-04-20T00:00:00+00:00"
    qs = [Query(2, 6), Query(0, 3)]
    pc = predict(tmp_path / "wide" / "model.rmf", store, [sid], [], asof=asof, queries=qs, device="cpu", scope_mode="range")
    pp = predict(p2, store, [sid], [], asof=asof, queries=qs, device="cpu", scope_mode="range")
    assert [p.status for p in pc] == ["OK", "OK"] and "UNVALIDATED_COMBINATION" in pc[0].forecast.warnings
    assert [p.status for p in pp] == ["UNSUPPORTED_SCOPE", "OK"]
    # refused: a narrower range, another comparison grid, any other contract key -- also with the key on
    for bad, msg in ((dict(data__horizon_max=2), "does not cover"), (dict(data__delays=[0]), "does not cover"),
                     (dict(data__eval_dh=[[0, 1], [0, 3]]), "cannot change"), (dict(data__lookback=24), "cannot change")):
        with pytest.raises(UpdateError, match=msg):
            _update(p2, tmp_path / "bad", store, update__extend_range=True, artifact__schema="v2", **bad)
    # a schema-v1 parent: the child's data config holds the wider range (a v1 scope has no dh_range)
    r1 = _update(world["p1"], tmp_path / "wide1", store, update__extend_range=True, data__horizon_max=5,
                 update__replay_fraction=0.0, update__epochs=2)
    if r1.outcome == "updated":
        c1 = art.load_artifact(tmp_path / "wide1" / "model.rmf")
        assert c1.configs["data"]["horizon_max"] == 5 and "dh_range" not in c1.scope and not c1.is_v2
    assert r1.settings["extend_range"]["child"]["h_max"] == 5


# ================================================================================================ grow: function preservation
def _grown_and_parent(world, extra: dict):
    """``(parent net, grown net, growth info, batch)``: the parent's own network, the child's network holding
    ``update.grown_tensors`` of the parent, and one selection batch built from the child's data config."""
    cfg = gate_cfg(command="train", **extra)
    run = trainer.prepare_run(cfg, "unused", device="cpu", weights=WEIGHTS, store=world["store"])
    parent = art.load_artifact(world["p1"])
    ncfg = update._check_net(parent, cfg, run.prep, grow=True)
    child_net = trainer.build_net(ncfg, run.dcfg, cfg, run.dev)
    tensors, info = update.grown_tensors(child_net, parent.tensors)
    trainer.load_init_tensors(child_net, tensors)
    p_net = Net(NetConfig.from_dict(parent.configs["net"]), lookback=run.dcfg.lookback)
    trainer.load_init_tensors(p_net, parent.tensors)
    items, _ = trainer.selection_items(run.prep, run.panel, run.sel_start, run.sel_end, run.dcfg, cfg["train"])
    d_q, h_q = eval_queries(run.dcfg)
    batch = build_batch(run.prep, items[:96], run.panel, d_q, h_q, run.dcfg, exit_before_ns=run.sel_end, augment=False,
                        placebo=False, with_labels=False)
    return p_net.eval(), child_net.eval(), info, trainer.batch_to_torch(batch, "cpu"), parent


@pytest.mark.parametrize("name", sorted(GROWTHS))
def test_a_grown_network_starts_bit_equal_to_its_parent(world, name):
    extra, new = GROWTHS[name]
    p_net, c_net, info, batch, parent = _grown_and_parent(world, extra)
    with torch.no_grad():
        a, b = p_net(batch), c_net(batch)
    for k in OUT:                                                    # bit for bit, not merely close
        assert _bits(a[k].numpy(), b[k].numpy()), (name, k)
    assert float(a["scale_mult"].std()) > 0                          # the parent is a trained model, not the sqrt(h) start
    # every parent tensor sits in the grown network under its name; what is new is what the configuration added
    sd = c_net.state_dict()
    for k, v in parent.tensors.items():
        n = v.shape[0] if v.ndim else 0
        assert _bits(sd[k].numpy() if k not in info["padded_rows"] else sd[k].numpy()[:n], v), k
    assert sorted(info["new_tensors"]) == sorted(set(sd) - set(parent.tensors))
    assert new is None or sorted(info["new_tensors"]) == sorted(new)
    assert c_net.n_params() > p_net.n_params()
    if name == "skip_q":
        rows = info["padded_rows"]["scale_branch.skip_w"]
        assert rows == [parent.tensors["scale_branch.skip_w"].shape[0], rows[0] + 5]       # + the five query scalars
        assert not sd["scale_branch.skip_w"].numpy()[rows[0]:].any()
    else:
        assert info["padded_rows"] == {}
    if name in ("encoder", "encoder_shape"):
        assert all(n.startswith("scale_encoder.") for n in info["new_tensors"]) and len(info["new_tensors"]) > 2


def test_growth_that_changes_a_parent_tensor_or_the_function_is_refused(world, tmp_path):
    store = world["store"]
    # another shape of a parent tensor: not a growth this module can make function-preserving
    for extra in (dict(net__scale_hidden=48), dict(net__mixture_k=6), dict(net__scale_layers=3)):
        with pytest.raises(UpdateError, match="update.grow admits only"):
            _update(world["p1"], tmp_path / "x", store, update__grow=True, **extra)
    cfg = gate_cfg(command="train", net__scale_hidden=48)
    run = trainer.prepare_run(cfg, "unused", device="cpu", weights=WEIGHTS, store=store)
    net = trainer.build_net(trainer.net_config_from(cfg["net"], run.prep.meta), run.dcfg, cfg, run.dev)
    with pytest.raises(UpdateError, match="does not fit the child's"):
        update.grown_tensors(net, _tensors(world["p1"]))
    # a block removed: the parent holds a tensor the child's network lacks
    small = gate_cfg(command="train", net__scale_skip="none")
    net = trainer.build_net(trainer.net_config_from(small["net"], run.prep.meta), run.dcfg, small, run.dev)
    with pytest.raises(UpdateError, match="only ADDS blocks"):
        update.grown_tensors(net, _tensors(world["p1"]))
    # an admitted key whose change is NOT function-preserving: the scale MLP starts reading the context pool
    with pytest.raises(UpdateError, match="does not reproduce the parent"):
        _update(world["p1"], tmp_path / "ctx", store, update__grow=True, net__mode="relational", train__dedupe_bars=False)
    assert not (tmp_path / "x").exists() and not (tmp_path / "ctx" / "model.rmf").exists()
    assert art.file_sha256(world["p1"]) == world["sha1"]
    # same_rows itself
    a = {k: np.arange(6.0) for k in update.ROW_KEYS}
    assert update.same_rows(a, {k: v.copy() for k, v in a.items()}) == {"equal": True, "rows": 6, "max_abs_diff": 0.0}
    b = {k: v.copy() for k, v in a.items()}
    b["sigma"][2] += 1e-12
    assert update.same_rows(a, b)["equal"] is False and update.same_rows(a, b)["max_abs_diff"] == pytest.approx(1e-12)
    assert update.same_rows(a, {k: v[:5] for k, v in a.items()})["equal"] is False and update.same_rows(a, None)["equal"] is False


# ================================================================================================ grow: the update
def test_grown_update_starts_at_the_parent_and_trains_the_whole_child(world, tmp_path):
    store, p1 = world["store"], world["p1"]
    plain = _update(p1, tmp_path / "plain", store, update__replay_fraction=0.0)
    rep = _update(p1, tmp_path / "g", store, update__grow=True, net__shape_state=True, net__scale_class=True,
                  update__replay_fraction=0.0)
    g = rep.growth
    assert g["net_keys"] == ["scale_class", "shape_state"] and g["padded_rows"] == {}
    assert g["new_tensors"] == ["head.shape_state_w", "head.shape_state_b", "scale_branch.class_w"]
    assert g["epoch0_equals_parent"]["new"]["equal"] is True and g["epoch0_equals_parent"]["old"]["equal"] is True
    assert g["epoch0_equals_parent"]["new"]["max_abs_diff"] == 0.0 and g["epoch0_equals_parent"]["new"]["rows"] > 500
    # epoch 0 of the grown update IS the parent: the same numbers as the plain update's parent, block for block
    assert rep.history[0]["selection_score"] == plain.history[0]["selection_score"]
    assert rep.new_validation_block["before"] == plain.new_validation_block["before"]
    assert rep.old_block_regression_check["before"] == plain.old_block_regression_check["before"]
    assert rep.outcome == "updated" and rep.best_epoch >= 1
    child = art.load_artifact(tmp_path / "g" / "model.rmf")
    assert child.configs["net"]["shape_state"] is True and child.configs["net"]["scale_class"] is True
    assert child.configs["update"]["settings"]["grow"] == {"net_keys": g["net_keys"], "new_tensors": g["new_tensors"],
                                                           "padded_rows": {}, "trainable": "all"}
    assert set(child.tensors) == set(_tensors(p1)) | set(g["new_tensors"])
    assert child.tensors["head.shape_state_w"].any() and child.tensors["scale_branch.class_w"].any()     # they trained
    assert not np.array_equal(child.tensors["scale_branch.mlp.0.weight"], _tensors(p1)["scale_branch.mlp.0.weight"])
    on_disk = json.loads((tmp_path / "g" / "update.json").read_text(encoding="utf-8"))
    assert on_disk["growth"] == rep.to_dict()["growth"] and "growth" not in json.loads(
        (tmp_path / "plain" / "update.json").read_text(encoding="utf-8"))
    # the child is an ordinary artifact: the evaluator's strict loader takes it, and it can be updated again
    assert load_member(tmp_path / "g" / "model.rmf", torch.device("cpu")).net.head.shape_state_w is not None
    with pytest.raises(UpdateError, match="architecture must be identical"):           # ... with its OWN architecture
        _update(tmp_path / "g" / "model.rmf", tmp_path / "g2", store, spans=dict(
            new_start="2016-05-01T00:00:00+00:00", new_end="2016-05-10T00:00:00+00:00"))
    assert art.file_sha256(p1) == world["sha1"]


@pytest.fixture(scope="module")
def markets(tmp_path_factory):
    """Two markets with their own volatility regimes and a schema-v2 SELF parent (with the class offset) trained on them."""
    root = tmp_path_factory.mktemp("grow_markets")
    store = market_store(1, [CRYPTO, EQUITY])
    trainer.train(gate_cfg(command="train", artifact__schema="v2", net__scale_class=True, train__max_epochs=8), root / "p",
                  device="cpu", weights=WEIGHTS, store=store)
    return {"root": root, "store": store, "parent": root / "p" / "model.rmf"}


def test_only_the_new_blocks_train_with_grow_trainable_new(markets, tmp_path):
    """A SELF parent grown by the relational term; only ``xs.B`` trains.  On this panel the last bars of the peers carry
    the volatility regime of the market, so the term alone beats the parent."""
    store, pm = markets["store"], markets["parent"]
    sha = art.file_sha256(pm)
    extra = dict(update__grow=True, update__grow_trainable="new", artifact__schema="v2", update__replay_fraction=0.0,
                 update__lr=1e-2, net__scale_class=True, **REL)
    rep = _update(pm, tmp_path / "new", store, **extra)
    print("relational term on a SELF parent (only xs.B trains): selection "
          + " -> ".join(f"{h['selection_score']:.5f}" for h in rep.history))
    assert rep.growth["new_tensors"] == ["xs.B"]
    assert rep.growth["net_keys"] == ["context_pool", "mode", "rel", "rel_min_peers", "rel_stats"]
    assert rep.growth["epoch0_equals_parent"]["new"]["equal"] and rep.growth["epoch0_equals_parent"]["old"]["equal"]
    assert rep.settings["grow"]["trainable"] == "new" and rep.outcome == "updated" and rep.best_epoch >= 1
    parent, child = art.load_artifact(pm), art.load_artifact(tmp_path / "new" / "model.rmf")
    for k, v in parent.tensors.items():
        assert child.tensors[k].tobytes() == v.tobytes(), k           # every parent tensor: byte-equal in the child
    B = child.tensors["xs.B"]
    assert B.shape[0] == 3 and not B[0].any() and B[1].any() and B[2].any()     # UNKNOWN stays zero; both markets trained
    tj = json.loads((tmp_path / "new" / "training.json").read_text(encoding="utf-8"))
    assert tj["trainable"] == {"mode": "new", "tensors": ["xs.B"]}
    assert child.configs["net"]["mode"] == "relational" and child.configs["data"]["xs_stats"] is True
    # a relational term on a byte-equal SELF parent: the v2 header names that base
    assert parent.variant == "SELF" and child.variant == "REL" and child.base_model_id == parent.model_id
    assert child.parent_model_id == parent.model_id and child.update_kind == "incremental"
    assert rep.registry_entry["variant"] == "REL" and rep.registry_entry["parent_model_id"] == parent.model_id
    # the whole grown network may train instead: the tensors of the parent move too, and no base is named
    full = _update(pm, tmp_path / "all", store, **{**extra, "update__grow_trainable": "all"})
    if full.outcome == "updated":
        c = art.load_artifact(tmp_path / "all" / "model.rmf")
        assert c.base_model_id is None and any(c.tensors[k].tobytes() != v.tobytes() for k, v in parent.tensors.items())
    # nothing new to train: refused
    with pytest.raises(UpdateError, match="no tensor the parent lacks"):
        _update(pm, tmp_path / "none", store, update__grow=True, update__grow_trainable="new", artifact__schema="v2",
                net__scale_class=True)
    assert art.file_sha256(pm) == sha


# ================================================================================================ registry
def test_update_report_carries_a_ready_to_register_entry_and_registering_never_promotes(world, tmp_path, capsys):
    store, p1 = world["store"], world["p1"]
    rep = _update(p1, tmp_path / "u", store, update__replay_fraction=0.0)
    kept = _update(p1, tmp_path / "k", store, update__lr=1e-30, update__epochs=1)
    assert rep.outcome == "updated" and kept.outcome == "parent_kept" and kept.registry_entry is None
    e = rep.registry_entry
    assert e == candidate_entry(tmp_path / "u" / "model.rmf") and e["status"] == "unregistered"
    assert e["id"] == rep.child_model_id and e["parent_model_id"] == rep.parent_model_id and e["update_kind"] == "incremental"
    assert e["slot"] == "86400" and e["variant"] == "SELF" and e["sha256"] == art.file_sha256(tmp_path / "u" / "model.rmf")
    # update.json is the earlier file: the entry travels with the returned report only
    assert "registry_entry" not in rep.to_dict() and rep.to_dict(with_registry=True)["registry_entry"] == e
    assert "registry_entry" not in json.loads((tmp_path / "u" / "update.json").read_text(encoding="utf-8"))
    assert rep.registered is False and rep.promoted is False
    reg_dir = tmp_path / "registry"
    assert update.register_report(kept, reg_dir) is None and not reg_dir.exists()       # nothing to register
    got = update.register_report(rep, reg_dir, actor="tester", note="unit")
    reg = Registry(reg_dir)
    assert got["status"] == "candidate" and {k: got[k] for k in e if k != "status"} == {k: e[k] for k in e if k != "status"}
    assert reg.champions() == {} and [x["id"] for x in reg.entries()] == [rep.child_model_id]
    assert [r["action"] for r in reg.log()] == ["register"]
    assert update.register_report(rep, reg_dir)["registered_seq"] == 0 and len(reg.log()) == 1      # idempotent
    # the command line: --register <dir> records the child of the run as a candidate and prints it
    store.save(tmp_path / "store")
    cfg_file = tmp_path / "exp.json"
    exp = json.loads(json.dumps(gate_cfg(update__replay_fraction=0.0, update__epochs=2)))
    exp["panels"][0]["path"] = str(tmp_path / "store")
    cfg_file.write_text(json.dumps(exp), encoding="utf-8")
    weights_file = tmp_path / "weights.json"
    weights_file.write_text(json.dumps({"version": "protocol_weights_v1",
                                        "cells": {PANEL: {"0,1": 1.0, "0,3": 1.0, "1,1": 1.0}}}), encoding="utf-8")
    cli_reg = tmp_path / "registry_cli"
    code = update.main(["--parent", str(p1), "--config", str(cfg_file), "--out", str(tmp_path / "cli"), "--device", "cpu",
                        "--new-start", SPANS["new_start"], "--new-end", SPANS["new_end"], "--old-eval-start",
                        SPANS["old_eval_start"], "--old-eval-end", SPANS["old_eval_end"], "--weights", str(weights_file),
                        "--register", str(cli_reg), "--actor", "cli"])
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and line["outcome"] == "updated"
    creg = Registry(cli_reg)
    assert line["registry"] == {"dir": str(cli_reg), "id": line["child_model_id"], "status": "candidate", "variant": "SELF",
                                "slot": "86400"}
    assert creg.champions() == {} and creg.entries()[0]["registered_by"] == "cli" and len(creg.log()) == 1
    assert art.file_sha256(p1) == world["sha1"] and DAY == 86400.0 and SPLIT["train_end"] == SPANS["old_eval_start"]
