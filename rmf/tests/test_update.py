"""Incremental update (rmf/update.py).  Synthetic asynchronous panel; CPU; tiny family D nets.

The parent is trained on Jan-Jun 2015 (selection Jul-Aug); the update continues it on Sep-Dec 2015.  The old block of the
regression check is the parent's own selection span.  The store holds bars beyond the end of the new period, so the tests
can change "the future" and prove it is never read.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import release_shape as RS
from rmf import artifact as art
from rmf import calibration as cal_mod
from rmf import trainer, update
from rmf.api import Query, predict
from rmf.bars import validate_bars
from rmf.calibration import ProtocolWeights
from rmf.config import iso_to_ns, load_config
from rmf.evaluate import load_member
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.labels import LabelConfig
from rmf.sampler import DataConfig, anchors_for, data_config_dict
from rmf.store import Store
from rmf.synthetic import make_async_bars, make_synthetic_bars
from rmf.update import UpdateError, incremental_update

DAY = 86400.0
PANEL = "P-UPD"
WEIGHTS = ProtocolWeights({(PANEL, 0, 1): 1.0, (PANEL, 0, 3): 1.0, (PANEL, 1, 1): 1.0})
SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-07-01T00:00:00+00:00",
         "validation_start": "2015-07-01T00:00:00+00:00", "validation_end": "2015-09-01T00:00:00+00:00"}
NEW_START, NEW_END = "2015-09-01T00:00:00+00:00", "2016-01-01T00:00:00+00:00"
OLD_START, OLD_END = SPLIT["validation_start"], SPLIT["validation_end"]          # the parent's selection span
NS0, NS1, OS0, OS1 = (iso_to_ns(x) for x in (NEW_START, NEW_END, OLD_START, OLD_END))
P_TRAIN = (iso_to_ns(SPLIT["train_start"]), iso_to_ns(SPLIT["train_end"]))
VAL_START = NS1 - (NS1 - NS0) // 4                                              # update.validation_fraction = 0.25
SPANS = dict(new_start=NEW_START, new_end=NEW_END, old_eval_start=OLD_START, old_eval_end=OLD_END)
MAX_LABEL_BARS = 4                                                              # max(d + h): delays <= 1, horizon_max = 3


# The pilot network of this file's first fixture (family D relational, conditional head, cross channel L11, L3b, L2, fresh
# pairs): removed by later purge phases; a test that still needs it asks for it explicitly (``shape=PILOT_V2``).  The
# default is the release network (``release_shape.py``) at this fixture's small sizes.
PILOT_V2 = "pilot_v2"
PILOT_V2_NET = {"family": "D", "mode": "relational", "d_model": 16, "heads": 2, "layers": 2, "r_latent": 4, "mixture_k": 3,
                "cross_channel": True, "scale_pool_stats": ["mean", "p90", "max"], "scale_har_skip": True,
                "pair_min_obs": 8, "dropout": 0.0}


def _exp(path="<memory>", shape="release", mode=None, **extra) -> dict:
    """``shape="release"``: the release network (``mode`` "self" (default) / "relational"); ``shape=PILOT_V2``: the pilot."""
    if shape == PILOT_V2:
        net = {**PILOT_V2_NET, **({"mode": mode} if mode else {})}
        data_extra, feat_extra, upd_lr = {"fresh_pairs": True}, {}, 1e-3
    elif shape == "release":
        v = mode or "self"
        net = {**RS.net_section(v), "mixture_k": 3}
        data_extra, feat_extra = RS.data_section(v), RS.feature_section(v)
        # re-derived for the release network (purge phase 2): at 1e-3 the strict gate keeps the parent on this panel; at
        # 3e-3 the reference update is accepted (best epoch 1), as the pilot's was at 1e-3
        upd_lr = 3e-3
    else:
        raise ValueError(f"_exp: unknown shape {shape!r}")
    exp = {
        "schema_version": "rmf-config/v1",
        "data": {"lookback": 16, "context_lookback": 16, "pair_window": 32, "min_observed": 8, "horizon_max": 3,
                 "eval_dh": [[0, 1], [0, 3], [1, 1]], "batch": 32, "horizons_per_step": 2, "delays": [0, 1],
                 "anchor_mode": "event", "event_anchor_max": 1, **data_extra},
        "feature": {"vol_estimator": "yang_zhang", "extra_scale_features": True, **feat_extra},
        "net": net,
        "train": {"max_epochs": 1, "patience": 5, "warmup_steps": 5, "seed": 11, "deterministic": True},
        "update": {"lr": upd_lr, "epochs": 3, "replay_fraction": 0.5, "validation_fraction": 0.25},
        "label": {"span_slack_seconds": 0.0},
        "device": {"name": "cpu"},
        "panels": [{"name": PANEL, "path": str(path), "bar_seconds": DAY}],
        "split": SPLIT,
    }
    for k, v in extra.items():
        sec, key = k.split("__")
        exp.setdefault(sec, {})[key] = v
    return exp


def _cfg(path="<memory>", command="update", **extra) -> dict:
    return load_config(_exp(path, **extra), command=command)


def _store(bars: pd.DataFrame, inst: dict, name="upd") -> Store:
    bars, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict(inst), name=name)


def _tamper(bars: pd.DataFrame, from_ns: int, *, drop: bool, seed: int = 5) -> pd.DataFrame:
    """Change every bar that becomes available at or after ``from_ns`` (prices and volume), optionally dropping some."""
    b = bars.copy().reset_index(drop=True)
    late = (b["available_at"] >= from_ns).to_numpy()
    rng = np.random.default_rng(seed)
    f = np.where(late, np.exp(0.2 * rng.standard_normal(len(b))) * 1.3, 1.0)
    for c in ("open", "high", "low", "close"):
        b[c] = b[c].to_numpy() * f
    b["volume"] = b["volume"].to_numpy() * np.where(late, 3.0, 1.0)
    if drop:
        b = b[~late | (np.arange(len(b)) % 3 != 0)]
    return b.reset_index(drop=True)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("upd")
    bars, inst = make_async_bars(4, 420, DAY, 7)                     # bars until late February 2016
    store = _store(bars, inst)
    store.save(root / "store")
    trainer.train(_cfg(root / "store", command="train"), root / "parent", device="cpu", weights=WEIGHTS)
    parent = root / "parent" / "model.rmf"
    return {"root": root, "bars": bars, "inst": inst, "store": store, "dir": root / "store", "parent": parent,
            "parent_sha": art.file_sha256(parent), "sids": inst["truth"]["sids"]}


@pytest.fixture(scope="module")
def updated(world):
    """The reference update: store read from disk, replay 0.5, three epochs."""
    seen = {}
    out = world["root"] / "u_ref"
    rep = incremental_update(world["parent"], _cfg(world["dir"]), out, device="cpu", weights=WEIGHTS, **SPANS,
                             hooks={"anchors": lambda kind, items: seen.__setitem__(kind, list(items))})
    return rep, out, seen


def _tensors_equal(a: art.Artifact, b: art.Artifact) -> bool:
    return set(a.tensors) == set(b.tensors) and all(np.array_equal(a.tensors[k], b.tensors[k]) for k in a.tensors)


def _independent_scores(model_path, store: Store, start_ns: int, end_ns: int) -> tuple[float, float]:
    """Raw and calibrated the evaluation balanced sCRPS of an artifact on a block, built from the artifact file alone
    (its own configs, the evaluator's network loader, the UNCUT store, another batch size)."""
    m = load_member(model_path, torch.device("cpu"))
    c = m.art.configs
    d = dict(c["data"])
    dcfg = DataConfig(**{**d, "eval_dh": tuple(tuple(x) for x in d["eval_dh"]), "delays": tuple(d["delays"]),
                         "placebo_match_keys": tuple(d["placebo_match_keys"])})
    prep = prepare(store, FeatureConfig(**c["feature"]))
    panel = trainer.panel_from_dict(c["panel"])
    items = anchors_for(prep, panel, start_ns, end_ns, dcfg)
    res = trainer.selection_pass(m.net, prep, panel, items, dcfg, LabelConfig(**c["label"]), exit_before_ns=end_ns,
                                 split_start_ns=start_ns, device=torch.device("cpu"), placebo=False, eval_seed=0,
                                 batch_size=50, collect=True)
    raw = trainer.balanced_score(WEIGHTS, panel.name, res["per_dh"])
    rows = res["rows"]
    record = m.art.calibration
    packet = dict(weights=rows["w"], loc=rows["mu"], scale=rows["sigma"], d=rows["d"], h=rows["h"])
    if record["method"] == cal_mod.STACK:
        packet["stack_x"] = cal_mod.stack_feature_matrix(prep, rows["sid"], rows["asof"], record["stack"]["season"])
    if record.get("group_by") == "calendar":
        packet["groups"] = cal_mod.row_calendar_groups(prep, rows["sid"], rows["asof"])
    crps = cal_mod.apply_calibration(packet, record["method"], record).crps(rows["z"])
    cells = {cell: crps[(rows["d"] == cell[0]) & (rows["h"] == cell[1])].mean()
             for cell, count in res["counts"].items() if count}
    cal = trainer.balanced_score(WEIGHTS, panel.name, cells)
    return raw, cal


@pytest.mark.parametrize("method", [cal_mod.STACK, "calendar"])
def test_incremental_report_scores_the_parent_and_child_calibration(world, tmp_path, method):
    if method == cal_mod.STACK:
        options = {"calibration__method": method, "calibration__stack_min_rows": 15}
        trainer.train(_cfg(command="train", **options), tmp_path / "parent", device="cpu",
                      store=world["store"], weights=WEIGHTS)
        parent_path = tmp_path / "parent" / "model.rmf"
    else:
        options = {"calibration__method": "sigma_scale", "calibration__group_by": "calendar"}
        parent = art.load_artifact(world["parent"])
        # Inject a fitted calendar knot different from the pooled knot. The
        # synthetic fixture has one calendar, so fitting the same data gives
        # identical values and would not expose a missing group at scoring.
        record = dict(parent.calibration)
        calendar = {**record, "knots": [{**knot, "scale": 1.8} for knot in record["knots"]]}
        record.update(group_by="calendar", groups={g: calendar for g in world["store"].meta.vocab["calendar_id"]})
        configs = {**parent.configs, "calibration": {**parent.configs["calibration"], "group_by": "calendar"}}
        scope = {**parent.scope, "versions": {**parent.scope["versions"], "calibration": cal_mod.calibration_version(record)}}
        parent_path = tmp_path / "calendar.rmf"
        art.save_artifact(parent_path, kind=art.KIND_NET, tensors=parent.tensors, configs=configs,
                          scope=scope, calibration=record)
    result = incremental_update(parent_path, _cfg(**options), tmp_path / "child", device="cpu",
                                store=world["store"], weights=WEIGHTS, **SPANS)
    assert result.outcome == "updated"
    for block in (result.new_validation_block, result.old_block_regression_check):
        for side, path in (("before", parent_path), ("after", result.artifact_path)):
            raw, calibrated = _independent_scores(path, world["store"], *block["span"])
            assert block[side]["score"] == pytest.approx(raw, rel=1e-9)
            assert block[side]["score_calibrated"] == pytest.approx(calibrated, rel=1e-9)


# ----------------------------------------------------------------------------------------------------- the child
def test_child_differs_from_parent_and_carries_its_lineage(world, updated):
    rep, out, _ = updated
    parent, child = art.load_artifact(world["parent"]), art.load_artifact(out / "model.rmf")
    assert rep.outcome == "updated" and rep.kind == "incremental" and rep.best_epoch >= 1
    assert rep.child_model_id == child.model_id != parent.model_id and rep.artifact_path == str(out / "model.rmf")
    assert child.parent_model_id == parent.model_id == rep.parent_model_id
    assert child.update_kind == "incremental" and parent.update_kind == "train" and parent.parent_model_id is None
    assert set(child.tensors) == set(parent.tensors) and not _tensors_equal(child, parent)
    # scope: nothing is validated by an update; the parent's evidence is history only; the supported scope is unchanged
    assert child.scope["validated"] == [] and child.scope["parent_validated"] == parent.scope["validated"]
    assert rep.validated == [] and rep.registered is False and rep.promoted is False
    assert child.scope["supported"] == parent.scope["supported"]
    assert child.scope["train_span"] == [P_TRAIN[0], VAL_START] and child.scope["selection_span"] == [VAL_START, NS1]
    assert child.scope["available_from"] < NS1
    assert set(parent.scope["seen_economic_ids"]) <= set(child.scope["seen_economic_ids"])
    # configs: the same network / features / labels, the update settings and the vocabulary it was updated with
    for k in ("net", "feature", "label"):
        assert child.configs[k] == parent.configs[k], k
    u = child.configs["update"]
    assert u["kind"] == "incremental" and u["parent_model_id"] == parent.model_id
    assert u["settings"] == {"lr": 3e-3, "epochs": 3, "replay_fraction": 0.5, "validation_fraction": 0.25, "seed": 11}
    assert child.configs["train"]["lr"] == 3e-3 and child.configs["train"]["max_epochs"] == 3       # the fixture's update.lr
    assert child.configs["cat_vocab"] == world["store"].meta.vocab
    # the calibration was re-fitted on the validation block of the update
    assert child.calibration["fit_span"] == [VAL_START, NS1] and child.calibration != parent.calibration
    # outputs: artifact, the trainer's report, the update report (the same content as the returned object)
    for f in ("model.rmf", "training.json", "update.json", "config.json", "best.pt", "last.pt"):
        assert (out / f).exists(), f
    on_disk = json.loads((out / "update.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(rep.to_dict(), allow_nan=False))
    # epoch 0 is the parent; the best epoch beat it on the validation block
    h = rep.history
    assert h[0]["epoch"] == 0 and h[0]["candidate"] == "parent" and [e["epoch"] for e in h] == [0, 1, 2, 3]
    assert h[rep.best_epoch]["selection_score"] < h[0]["selection_score"]
    assert rep.epochs_run == 3 and rep.duration_s > 0 and rep.timings["train_s"] > 0


def test_parent_file_is_byte_identical_after_the_update(world, updated):
    rep, _, _ = updated
    assert art.file_sha256(world["parent"]) == world["parent_sha"] == rep.parent_sha256 and rep.parent_unchanged is True
    assert art.load_artifact(world["parent"]).model_id == rep.parent_model_id            # still loads, still verifies


def test_future_data_after_new_end_cannot_change_the_child(world, updated, tmp_path):
    rep, out, _ = updated
    late = _tamper(world["bars"], NS1, drop=True)                    # everything at/after new_end is different or gone
    st2 = _store(late, world["inst"], name="other-future")
    assert st2.data_version != world["store"].data_version
    rep2 = incremental_update(world["parent"], _cfg(world["dir"]), tmp_path / "u", device="cpu", weights=WEIGHTS, store=st2,
                              **SPANS)
    a, b = art.load_artifact(out / "model.rmf"), art.load_artifact(tmp_path / "u" / "model.rmf")
    assert _tensors_equal(a, b) and a.calibration == b.calibration
    assert rep2.child_model_id == rep.child_model_id and rep2.data_version == rep.data_version
    assert [e["selection_score"] for e in rep2.history] == [e["selection_score"] for e in rep.history]
    for blk in ("old_block_regression_check", "new_validation_block"):
        for side in ("before", "after"):
            assert getattr(rep2, blk)[side]["score"] == getattr(rep, blk)[side]["score"]
    assert rep.max_available_loaded < NS1 and rep2.max_available_loaded < NS1
    assert max(int(world["store"].data(s).available.max()) for s in world["store"].streams) > NS1   # the future exists


def test_in_memory_cut_equals_the_disk_cut_and_respects_the_seal(world):
    cut = update.cut_store(world["store"], NS1)
    disk = trainer.load_store_cut(world["dir"], NS1)
    assert cut.data_version == disk.data_version != world["store"].data_version
    assert all(int(cut.data(s).available.max()) < NS1 for s in cut.streams)
    with pytest.raises(trainer.SealViolation):
        update.cut_store(world["store"], iso_to_ns("2025-01-01T00:00:00+00:00") + 1_000)


# ----------------------------------------------------------------------------------------------------- training set
def test_replay_fraction_sets_the_share_of_old_anchors_in_the_training_set(world, updated, tmp_path):
    rep, _, seen = updated
    seen0 = {}
    rep0 = incremental_update(world["parent"], _cfg(update__replay_fraction=0.0, update__epochs=1), tmp_path / "f0",
                              device="cpu", weights=WEIGHTS, store=world["store"], **SPANS,
                              hooks={"anchors": lambda kind, items: seen0.__setitem__(kind, list(items))})
    # replay 0: the training set is exactly the anchors of the new training block
    new_only = seen0["train"]
    assert seen0["replay"] == [] and rep0.anchors["replay"] == 0 and rep0.anchors["replay_fraction_realised"] == 0.0
    assert new_only and all(NS0 <= t < VAL_START for _, _, t in new_only) and len(new_only) == rep0.anchors["new_train"]
    # replay 0.5: as many replay anchors as new ones, all from the parent's training span, the new part unchanged
    replay = seen["replay"]
    assert len(replay) == len(new_only) == rep.anchors["replay"] == rep.anchors["new_train"]
    assert rep.anchors["replay_fraction_realised"] == 0.5 and len(set(replay)) == len(replay)
    assert all(P_TRAIN[0] <= t < P_TRAIN[1] for _, _, t in replay)
    assert set(seen["train"]) == set(new_only) | set(replay) and len(seen["train"]) == 2 * len(new_only)
    assert rep.anchors["replay_pool"] > len(replay) and rep.spans["replay"] == list(P_TRAIN)
    # only matured labels: the longest label of every replay anchor exits on a bar available before the parent's train end
    for sid, k, _ in replay:
        av = world["store"].data(sid).available
        assert k + MAX_LABEL_BARS < av.shape[0] and av[k + MAX_LABEL_BARS] < P_TRAIN[1]
    assert rep.spans["max_label_bars"] == MAX_LABEL_BARS
    # the replay anchors really reach the loss: more label rows per epoch than without replay
    assert rep.history[1]["train_rows"] > rep0.history[1]["train_rows"]
    assert rep.history[1]["steps"] == 2 * rep0.history[1]["steps"]


def test_replay_sample_is_sized_by_the_fraction_seeded_and_capped_by_the_pool():
    pool = [("s", i, 1000 + i) for i in range(1000)]
    a = update.replay_sample(pool, 400, 0.2, 11)
    assert len(a) == 100 and set(a) <= set(pool) and a == sorted(a, key=lambda t: t[2])   # 100 / (100 + 400) = 0.2
    assert a == update.replay_sample(pool, 400, 0.2, 11) and a != update.replay_sample(pool, 400, 0.2, 12)
    assert update.replay_sample(pool, 400, 0.0, 11) == []
    assert len(update.replay_sample(pool, 400, 0.9, 11)) == 1000                           # capped: the whole pool
    with pytest.raises(UpdateError):
        update.replay_sample(pool, 400, 1.0, 11)


def test_replay_checks_span_validity_and_actual_availability():
    day = int(DAY * 1e9)
    clocks = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9]) * day
    stream = SimpleNamespace(available=clocks, close_time=clocks, logc=np.arange(len(clocks)),
                             bar_seconds=DAY)
    prep = SimpleNamespace(streams={"a": stream})
    items = [("a", k, clocks[k]) for k in (3, 1, 4, 2, 0)]
    checks = dict(label_cfg=LabelConfig(1.5, 0.), required_spans=(1, 2, 4))
    assert update.matured_anchors(prep, items, 4, 9 * day, **checks) == [items[i] for i in (0, 3, 4)]
    assert items[1] in update.matured_anchors(prep, items, 4, 9 * day)


def test_gate_scores_do_not_activate_zero_mass_components():
    bare = {"w": [[1.]], "mu": [[0.]], "sigma": [[1.]], "z": [0.2], "d": [0], "h": [1],
            "asof": [0], "sid": ["A@86400.0"]}
    padded = {**bare, "w": [[1., 0.]], "mu": [[0., np.nan]], "sigma": [[1., np.nan]]}
    np.testing.assert_array_equal(update._loss_rows({"rows": bare})["loss"],
                                  update._loss_rows({"rows": padded})["loss"])


def test_paired_update_gate_keeps_stream_and_realized_label_identity():
    rows = {"w": [[1.], [1.]], "mu": [[0.], [.1]], "sigma": [[1.], [1.]], "z": [-.2, .3],
            "sid": ["A@86400.0", "B@86400.0"], "asof": [8, 8], "d": [0, 0], "h": [1, 1]}
    parent = update._loss_rows({"rows": rows})
    child = update._loss_rows({"rows": {**rows, "mu": [[.1], [.2]]}})
    np.testing.assert_array_equal(update._paired_gate_delta(child, parent), child["loss"] - parent["loss"])
    for mismatched in ({"sid": rows["sid"][::-1]}, {"z": rows["z"][::-1]}):
        other = update._loss_rows({"rows": {**rows, **mismatched}})
        with pytest.raises(update.UpdateError, match="scored on different rows"):
            update._paired_gate_delta(other, parent)


@pytest.mark.parametrize(("key", "where", "value"), [
    ("xs_peer_universe", "data", ["x"]),
    ("xs_target_peers_only", "data", False),
    ("xs_min_peers", "net", 3),
    ("xs_fresh_bars", "net", 2.),
    ("context_max", "data", 2),
])
def test_update_keeps_frozen_peer_contract(world, key, where, value):
    parent = art.load_artifact(world["parent"])
    cfg = _cfg(mode="relational", feature__calendar_har=parent.configs["feature"].get("calendar_har", False),
               data__xs_stats=True, data__xs_target_peers_only=True,
               data__xs_peer_universe=["a", "b"], net__rel_stats=["z2"], net__rel_min_peers=2, net__rel_fresh_bars=1.5)
    parent.configs["data"] = data_config_dict(DataConfig.from_config(cfg))
    cfg["data"]["xs_peer_universe"].reverse()
    update.check_compatible(parent, cfg)
    cfg[where][{"xs_min_peers": "rel_min_peers", "xs_fresh_bars": "rel_fresh_bars"}.get(key, key)] = value
    if key == "xs_target_peers_only":
        cfg["data"]["xs_peer_universe"] = []
    with pytest.raises(UpdateError, match=key):
        update.check_compatible(parent, cfg)


def test_validation_block_is_the_chronological_tail_and_is_purged_from_training(world, updated, tmp_path):
    rep, _, seen = updated
    assert rep.spans["validation"] == [VAL_START, NS1] and rep.spans["new_train"] == [NS0, VAL_START]
    assert rep.spans["purge_boundary"] == VAL_START
    assert rep.spans_iso["validation"] == ["2015-12-01T12:00:00+00:00", NEW_END] and rep.spans_iso["new"] == [NEW_START, NEW_END]
    assert update.validation_start_ns(NS0, NS1, 0.25) == VAL_START
    sel, tr = seen["selection"], seen["train"]
    assert sel and all(VAL_START <= t < NS1 for _, _, t in sel) and len(sel) == rep.anchors["validation"]
    assert max(t for _, _, t in tr) < VAL_START <= min(t for _, _, t in sel)
    # every anchor of the new period at/after the boundary is validation, none of them is trained on
    assert not set(sel) & set(tr)
    # purge, behaviourally: changing every bar of the validation block changes what is scored there but not one training
    # batch (features and labels of the training steps never touch a bar available at/after the boundary)
    cfg = _cfg(update__epochs=1)
    a = incremental_update(world["parent"], cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=world["store"], **SPANS)
    st2 = _store(_tamper(world["bars"], VAL_START, drop=False), world["inst"])
    b = incremental_update(world["parent"], cfg, tmp_path / "b", device="cpu", weights=WEIGHTS, store=st2, **SPANS)
    assert a.history[1]["train_loss"] == b.history[1]["train_loss"] and a.history[1]["train_rows"] == b.history[1]["train_rows"]
    assert a.history[0]["selection_score"] != b.history[0]["selection_score"]
    assert a.old_block_regression_check["before"]["score"] == b.old_block_regression_check["before"]["score"]


# ----------------------------------------------------------------------------------------------------- parent kept
def test_parent_is_kept_when_no_epoch_beats_it(world, tmp_path):
    out = tmp_path / "kept"
    rep = incremental_update(world["parent"], _cfg(update__lr=1e-30, update__epochs=2), out, device="cpu", weights=WEIGHTS,
                             store=world["store"], **SPANS)
    assert rep.outcome == "parent_kept" and rep.child_model_id is None and rep.artifact_path is None
    assert not (out / "model.rmf").exists()                           # nothing was learned: no new model is minted
    assert rep.best_epoch == 0 and rep.epochs_run == 2 and [e["epoch"] for e in rep.history] == [0, 1, 2]
    assert all(e["selection_score"] >= rep.history[0]["selection_score"] - 1e-12 for e in rep.history[1:])
    for blk in (rep.old_block_regression_check, rep.new_validation_block):
        assert blk["after"] == blk["before"] and blk["change"] == 0.0 and blk["before"]["model_id"] == rep.parent_model_id
    assert rep.old_block_regression_check["regressed"] is False and rep.new_validation_block["improved"] is False
    assert rep.new_validation_block["child_calibration_fitted_here"] is False
    tj = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert tj["initial_kept"] is True and tj["model_id"] is None and tj["parent_model_id"] == rep.parent_model_id
    assert json.loads((out / "update.json").read_text(encoding="utf-8"))["outcome"] == "parent_kept"
    assert art.file_sha256(world["parent"]) == world["parent_sha"] and rep.parent_unchanged is True


# ----------------------------------------------------------------------------------------------------- the report
def test_report_scores_equal_an_independent_evaluation_of_parent_and_child(world, updated):
    rep, out, _ = updated
    blocks = {"old_block_regression_check": (OS0, OS1), "new_validation_block": (VAL_START, NS1)}
    models = {"before": world["parent"], "after": out / "model.rmf"}
    for name, (lo, hi) in blocks.items():
        blk = getattr(rep, name)
        assert blk["span"] == [lo, hi] and blk["is_test_set"] is False
        for side, path in models.items():
            raw, cal = _independent_scores(path, world["store"], lo, hi)
            assert blk[side]["score"] == pytest.approx(raw, rel=1e-9), (name, side)
            assert blk[side]["score_calibrated"] == pytest.approx(cal, rel=1e-9), (name, side)
            assert blk[side]["n_anchors"] > 0 and sum(blk[side]["rows"].values()) > 0
        assert blk["change"] == blk["after"]["score"] - blk["before"]["score"]
        assert blk["before"]["model_id"] == rep.parent_model_id and blk["after"]["model_id"] == rep.child_model_id
    old, new = rep.old_block_regression_check, rep.new_validation_block
    assert old["regressed"] == (old["change"] > 0) and new["improved"] is True and new["change"] < 0
    assert old["overlaps_parent_train_span"] is False and old["overlaps_parent_selection_span"] is True
    assert new["used_for_selection"] is True and new["child_calibration_fitted_here"] is True
    # the validation block's "before" is the trainer's epoch-0 candidate, its "after" the selected epoch
    assert new["before"]["score"] == pytest.approx(rep.history[0]["selection_score"], rel=1e-12)
    assert new["after"]["score"] == pytest.approx(rep.history[rep.best_epoch]["selection_score"], rel=1e-6)


# ----------------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("extra, word", [
    ({"feature__vol_halflife_bars": 33.0}, "feature"),
    ({"feature__extra_scale_features": False}, "feature"),
    ({"label__max_span_factor": 9.0}, "label"),
    ({"net__d_model": 32}, "net"),
    ({"net__mode": "relational"}, "net"),           # the parent is a release SELF network (purge phase 2 re-base)
    ({"net__mixture_k": 2}, "net"),
    ({"data__lookback": 24}, "data"),
    ({"data__eval_dh": [[0, 1], [0, 2], [1, 1]]}, "data"),
    ({"data__anchor_mode": "target_close"}, "data"),
])
def test_incompatible_config_is_refused(world, tmp_path, extra, word):
    out = tmp_path / "bad"
    with pytest.raises(UpdateError, match=word):
        incremental_update(world["parent"], _cfg(**extra), out, device="cpu", weights=WEIGHTS, store=world["store"], **SPANS)
    assert not out.exists() and art.file_sha256(world["parent"]) == world["parent_sha"]


def test_other_panels_kinds_and_vocabularies_are_refused(world, tmp_path):
    kw = dict(device="cpu", weights=WEIGHTS, store=world["store"], **SPANS)
    cfg = _cfg()
    for key, val, word in (("bar_seconds", 3600.0, "bar_seconds"), ("name", "P-OTHER", "panel name")):
        bad = json.loads(json.dumps(cfg))
        bad["panels"][0][key] = val
        with pytest.raises(UpdateError, match=word):
            incremental_update(world["parent"], bad, tmp_path / "p", **kw)
    # a family A reference and a placebo control are not updated
    p = art.load_artifact(world["parent"])
    a_path, plc_path = tmp_path / "a.rmf", tmp_path / "plc.rmf"
    art.save_artifact(a_path, kind=art.KIND_A, tensors=p.tensors, configs=p.configs, scope=p.scope, calibration=p.calibration)
    art.save_artifact(plc_path, kind=p.kind, tensors=p.tensors, configs={**p.configs, "net": {**p.configs["net"], "mode": "placebo"}},
                      scope=p.scope, calibration=p.calibration)
    with pytest.raises(UpdateError, match="neural"):
        incremental_update(a_path, cfg, tmp_path / "p", **kw)
    with pytest.raises(UpdateError, match="placebo"):
        incremental_update(plc_path, cfg, tmp_path / "p", **kw)
    # a new category value (another vocabulary size) is a new data kind -> adapt, not an incremental update
    inst2 = json.loads(json.dumps({"instruments": world["inst"]["instruments"]}))
    inst2["instruments"][0]["asset_class"] = "commodity"
    with pytest.raises(UpdateError, match="adapt"):
        incremental_update(world["parent"], cfg, tmp_path / "p", **{**kw, "store": _store(world["bars"], inst2)})
    # context streams of another bar size change the context contract -> adapt
    hb, hi = make_synthetic_bars("null", 2, 24 * 420, 3600.0, 3, prefix="HR")
    inst3 = {"instruments": world["inst"]["instruments"] + hi["instruments"]}
    with pytest.raises(UpdateError, match="context contract"):
        incremental_update(world["parent"], cfg, tmp_path / "p",
                           **{**kw, "store": _store(pd.concat([world["bars"], hb], ignore_index=True), inst3)})
    # the config must name the device it runs on, and replay 1.0 would train no new data
    with pytest.raises(UpdateError, match="device"):
        incremental_update(world["parent"], cfg, tmp_path / "p", **{**kw, "device": "cuda"})
    with pytest.raises(UpdateError, match="replay_fraction"):
        incremental_update(world["parent"], _cfg(update__replay_fraction=1.0), tmp_path / "p", **kw)
    assert not (tmp_path / "p").exists() and art.file_sha256(world["parent"]) == world["parent_sha"]


def test_spans_that_are_not_an_honest_update_are_refused(world, tmp_path):
    kw = dict(device="cpu", weights=WEIGHTS, store=world["store"])
    cfg, out = _cfg(), tmp_path / "s"

    def run(**spans):
        return incremental_update(world["parent"], cfg, out, **kw, **{**SPANS, **spans})

    with pytest.raises(UpdateError, match="training span"):             # the new period reaches into the parent's training
        run(new_start="2015-06-01T00:00:00+00:00", old_eval_start="2015-03-01T00:00:00+00:00",
            old_eval_end="2015-05-01T00:00:00+00:00")
    with pytest.raises(UpdateError, match="selection"):                 # the validation block was already used by the parent
        run(new_start="2015-07-01T00:00:00+00:00", new_end="2015-09-01T00:00:00+00:00",
            old_eval_start="2015-05-01T00:00:00+00:00", old_eval_end="2015-07-01T00:00:00+00:00")
    with pytest.raises(UpdateError, match="old evaluation block"):      # the "old" block lies in the new period
        run(old_eval_end="2015-10-01T00:00:00+00:00")
    with pytest.raises(UpdateError, match="empty new period"):
        run(new_end=NEW_START)
    with pytest.raises(UpdateError, match="microsecond"):
        run(new_end=NS1 + 1)
    with pytest.raises(UpdateError, match="no anchors in the old"):     # an old block before the data starts
        run(old_eval_start="2014-01-01T00:00:00+00:00", old_eval_end="2014-06-01T00:00:00+00:00")
    with pytest.raises(trainer.SealViolation):                          # sealed periods stay closed, also from memory
        run(new_end="2026-01-01T00:00:00+00:00")
    assert not out.exists()


def test_existing_output_directory_is_refused(world, updated, tmp_path):
    _, out, _ = updated
    kw = dict(device="cpu", weights=WEIGHTS, store=world["store"], **SPANS)
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        incremental_update(world["parent"], _cfg(), out, **kw)                          # a finished update
    with pytest.raises(FileExistsError):
        incremental_update(world["parent"], _cfg(), world["parent"].parent, **kw)      # the parent's own run directory
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "note.txt").write_text("x")
    with pytest.raises(FileExistsError):
        incremental_update(world["parent"], _cfg(), stray, **kw)
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == before and sorted(p.name for p in stray.iterdir()) == ["note.txt"]
    with pytest.raises(FileNotFoundError):
        incremental_update(tmp_path / "missing.rmf", _cfg(), tmp_path / "x", **kw)
    assert art.file_sha256(world["parent"]) == world["parent_sha"]


# ----------------------------------------------------------------------------------------------------- use of the child
def test_child_predicts_through_the_unchanged_api(world, updated):
    rep, out, _ = updated
    sids = world["sids"][:2]
    asof = "2016-01-20T00:00:00+00:00"                                 # after the update's data: a live-style request
    qs = [Query(0, 1), Query(1, 1, threshold_bps=25.0)]
    child = predict(out / "model.rmf", world["store"], sids, None, asof=asof, queries=qs, device="cpu")
    parent = predict(world["parent"], world["store"], sids, None, asof=asof, queries=qs, device="cpu")
    assert len(child) == len(parent) == 4
    for c, p in zip(child, parent):
        assert c.status == "OK" and p.status == "OK"
        assert c.forecast.model_id == rep.child_model_id and p.forecast.model_id == rep.parent_model_id
        assert "UNVALIDATED_COMBINATION" in c.warnings and "RETROSPECTIVE" not in c.warnings
        assert np.isfinite(c.numbers["expected_return_bps"]) and 0.0 < c.numbers["p_up"] < 1.0
        assert c.forecast.loc != p.forecast.loc                        # other weights, another forecast
        assert c.forecast.forecast_id != p.forecast.forecast_id
    # a request the parent's scope does not support is not supported by the child either (no scope growth)
    bad = predict(out / "model.rmf", world["store"], sids[:1], None, asof=asof, queries=[Query(0, 2)], device="cpu")
    assert bad[0].status == "UNSUPPORTED_SCOPE"


def test_resume_uses_saved_legacy_replay_set_after_span_rule_change(world, tmp_path, monkeypatch):
    bars = world["bars"]
    day = int(DAY * 1e9)
    gaps = ((bars["bar_close"] < P_TRAIN[1]) & ((bars["bar_close"] // day) % 9 < 3)
            & (bars["instrument_id"] == bars["instrument_id"].iloc[0]))
    store = _store(bars.loc[~gaps], world["inst"])
    cfg = _cfg(label__max_span_factor=1.5, update__epochs=2)
    parent_dir = tmp_path / "parent"
    trainer.train(_cfg(command="train", label__max_span_factor=1.5), parent_dir,
                  device="cpu", weights=WEIGHTS, store=store)
    parent = parent_dir / "model.rmf"
    out = tmp_path / "update"
    kw = dict(device="cpu", store=store, weights=WEIGHTS, **SPANS)
    seen = []
    mature = update.matured_anchors

    def record_replay(kind, items):
        if kind == "replay":
            seen.append(items)

    with monkeypatch.context() as old:
        old.setattr(update, "matured_anchors", lambda *args, **kwargs: mature(*args))
        rep = incremental_update(parent, cfg, out, **kw, hooks={"stop_after_epoch": 1, "anchors": record_replay})
    assert rep.outcome == update.OUTCOME_INTERRUPTED
    corrected = incremental_update(parent, cfg, tmp_path / "fresh", **kw,
                                   hooks={"stop_after_epoch": 1, "anchors": record_replay})
    assert corrected.anchors["replay_pool"] < rep.anchors["replay_pool"]
    assert set(seen[0]) != set(seen[1])
    resumed = incremental_update(parent, cfg, out, **kw, resume=True, hooks={"anchors": record_replay})
    assert seen[2] == seen[0]
    assert resumed.anchors["replay_pool"] == rep.anchors["replay_pool"]


def test_interrupted_update_resumes_to_the_same_child(world, updated, tmp_path):
    rep, _, _ = updated
    out = tmp_path / "r"
    kw = dict(device="cpu", weights=WEIGHTS, store=world["store"], **SPANS)
    cfg = _cfg(world["dir"])                                           # the reference config (in-memory data, same cut)
    part = incremental_update(world["parent"], cfg, out, hooks={"stop_after_epoch": 1}, **kw)
    assert part.outcome == "interrupted" and part.child_model_id is None
    assert not (out / "model.rmf").exists() and not (out / "update.json").exists() and (out / "last.pt").exists()
    ck = torch.load(out / "last.pt", weights_only=True)
    assert ck["state"]["epoch"] == 1 and ck["state"]["epoch0"]["selection_score"] == rep.history[0]["selection_score"]
    with pytest.raises(FileExistsError):
        incremental_update(world["parent"], cfg, out, **kw)            # without resume the directory is refused
    done = incremental_update(world["parent"], cfg, out, resume=True, **kw)
    assert done.outcome == "updated" and done.child_model_id == rep.child_model_id
    assert [e["selection_score"] for e in done.history] == [e["selection_score"] for e in rep.history]
    with pytest.raises(UpdateError, match="finished"):
        incremental_update(world["parent"], cfg, out, resume=True, **kw)
    with pytest.raises(FileNotFoundError):
        incremental_update(world["parent"], cfg, tmp_path / "nothing", resume=True, **kw)
    # a crash between the trainer's report and the update report: resume only re-measures and writes the report
    (out / "update.json").unlink()
    child_sha = art.file_sha256(out / "model.rmf")
    again = incremental_update(world["parent"], cfg, out, resume=True, **kw)
    assert again.child_model_id == rep.child_model_id and art.file_sha256(out / "model.rmf") == child_sha
    assert again.old_block_regression_check["after"]["score"] == rep.old_block_regression_check["after"]["score"]
    assert (out / "update.json").exists()
    # the trainer refuses to continue a warm-started run as a plain one (and the reverse)
    with pytest.raises(trainer.TrainingError, match="warm-started"):
        (tmp_path / "w").mkdir()
        for f in ("last.pt", "best.pt", "config.json"):
            (tmp_path / "w" / f).write_bytes((out / f).read_bytes())
        trainer.train(json.loads((out / "config.json").read_text(encoding="utf-8")), tmp_path / "w", device="cpu",
                      weights=WEIGHTS, store=update.cut_store(world["store"], NS1), resume=True)


def test_a_child_can_be_updated_again_with_ema(world, updated, tmp_path):
    rep, out, _ = updated
    child = art.load_artifact(out / "model.rmf")
    seen = {}
    spans = dict(new_start=NEW_END, new_end="2016-02-20T00:00:00+00:00", old_eval_start=OLD_START, old_eval_end=OLD_END)
    rep2 = incremental_update(out / "model.rmf", _cfg(update__epochs=1, train__ema_decay=0.9), tmp_path / "g", device="cpu",
                              weights=WEIGHTS, store=world["store"], **spans,
                              hooks={"anchors": lambda kind, items: seen.__setitem__(kind, list(items))})
    assert rep2.parent_model_id == child.model_id and rep2.outcome in ("updated", "parent_kept")
    assert rep2.spans["replay"] == child.scope["train_span"] == [P_TRAIN[0], VAL_START]
    assert all(P_TRAIN[0] <= t < VAL_START for _, _, t in seen["replay"]) and seen["replay"]
    assert not any("vocabulary" in w for w in rep2.warnings)          # the child records its vocabulary: fully checked
    assert any("vocabulary" in w for w in rep.warnings)               # the plain-trained parent does not
    assert rep2.old_block_regression_check["before"]["score"] == pytest.approx(
        rep.old_block_regression_check["after"]["score"], rel=1e-12)  # the same model on the same old block
    tj = json.loads((tmp_path / "g" / "training.json").read_text(encoding="utf-8"))
    assert tj["history"][0]["selection_weights"] in ("raw", "ema")
    if rep2.outcome == "updated":
        g = art.load_artifact(tmp_path / "g" / "model.rmf")
        assert g.parent_model_id == child.model_id and g.update_kind == "incremental" and g.scope["validated"] == []
        assert g.scope["train_span"][0] == P_TRAIN[0] and g.configs["cat_vocab"] == child.configs["cat_vocab"]
    assert art.file_sha256(out / "model.rmf") == rep2.parent_sha256 and rep2.parent_unchanged is True


# ----------------------------------------------------------------------------------------------------- trainer seam
def test_trainer_warm_start_parameters_are_refused_for_family_a_and_checked_strictly(world, tmp_path):
    p = art.load_artifact(world["parent"])
    cfg = load_config({**_exp(), "net": {"family": "A", "mode": "relational"}, "feature": {}}, command="train")
    with pytest.raises(trainer.TrainingError, match="neural"):
        trainer.train(cfg, tmp_path / "a", device="cpu", weights=WEIGHTS, store=world["store"], init_tensors=p.tensors)
    # tensors of another architecture cannot be loaded
    with pytest.raises(trainer.TrainingError, match="initial tensor"):
        trainer.train(_cfg(command="train", net__scale_hidden=16), tmp_path / "b", device="cpu", weights=WEIGHTS,
                      store=world["store"], init_tensors=p.tensors)
    some = {k: v for i, (k, v) in enumerate(sorted(p.tensors.items())) if i > 0}
    with pytest.raises(trainer.TrainingError, match="do not match"):
        trainer.train(_cfg(command="train"), tmp_path / "c", device="cpu", weights=WEIGHTS, store=world["store"],
                      init_tensors=some)


# ----------------------------------------------------------------------------------------------------- command line
def test_script_runs_an_update_and_keeps_exit_codes(world, tmp_path):
    repo = Path(__file__).resolve().parents[2]
    exp = _exp(world["dir"], update__epochs=2)        # re-derived for the release network: one epoch keeps the parent
    del exp["device"]
    (tmp_path / "exp.json").write_text(json.dumps(exp))
    wj = tmp_path / "weights.json"
    wj.write_text(json.dumps({"version": "protocol_weights_v1", "cells": {PANEL: {"0,1": 1.0, "0,3": 1.0, "1,1": 1.0}}}))
    out = tmp_path / "cli"
    cmd = [sys.executable, str(repo / "rmf" / "scripts" / "update.py"), "--parent", str(world["parent"]), "--config",
           str(tmp_path / "exp.json"), "--out", str(out), "--device", "cpu", "--new-start", NEW_START, "--new-end", NEW_END,
           "--old-eval-start", OLD_START, "--old-eval-end", OLD_END, "--weights", str(wj), "--tag", "system=D2-rel"]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    line = json.loads(r.stdout.strip().splitlines()[-1])
    rep = json.loads((out / "update.json").read_text(encoding="utf-8"))
    assert line["outcome"] == rep["outcome"] == "updated" and line["child_model_id"] == rep["child_model_id"]
    assert art.load_artifact(out / "model.rmf").parent_model_id == rep["parent_model_id"]
    assert art.load_artifact(out / "model.rmf").meta["system"] == "D2-rel"
    r2 = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)       # existing directory: refused
    assert r2.returncode == 1 and "FileExistsError" in r2.stderr
    assert art.file_sha256(world["parent"]) == world["parent_sha"]
