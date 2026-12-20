"""The memory-efficient training path (``data.prepare_mode="streaming"``; ``trainer._prepare_streamed``, ``bartable``).

Contract under test: a training on the streamed path is the memory path's training bit for bit -- model id, config hash,
every artifact tensor, the per-epoch history, the selection block, the calibration, the checkpoints (raw and averaged
weights) -- for the SELF release profile with close anchors (hourly), with the L26 intraday store bound by path, with the
L35 finer store bound by role, with event anchors on a multi-market daily panel, in blocks (``data.prepare_block_rows``),
across an interrupted run and its resume, and for the relational stage C.  The key never reaches a config hash, a model
id or an artifact.  The prepared table lives in ``<run>/prepared_table`` while the run needs it and is removed at the end.

Also here: bars published at the same instant (a backfill) are no anchor -- they used to stop the first batch of a
training ("k is not the last bar visible at asof"); ``truncate_prepared`` copies nothing when nothing lies after the bound.

CPU; small synthetic stores written to disk (the streamed path reads store DIRECTORIES).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rmf import config as C
from rmf import latvora as L
from rmf import profiles as P
from rmf import relational, trainer
from rmf.artifact import load_artifact
from rmf.bars import validate_bars
from rmf.features import FeatureConfig, prepare
from rmf.ids import MetaTable
from rmf.sampler import DataConfig, anchors, build_batch, eval_queries
from rmf.store import Store
from rmf.synthetic import make_synthetic_bars

from test_release_identity import B_SPLIT, D_SPLIT, daily_store

HOUR, DAY = 3600.0, 86400.0
H_SPLIT = {"train_start": "2015-01-01T00:00:00+00:00", "train_end": "2015-01-25T00:00:00+00:00",
           "validation_start": "2015-01-25T00:00:00+00:00", "validation_end": "2015-02-02T00:00:00+00:00"}
EXTRA = {"train.max_epochs": 2, "train.warmup_steps": 5, "train.deterministic": True, "data.batch": 256,
         "train.rel_min_group_rows": 400, "net.rel_min_peers": 3}


def _syn(kind, n, n_bars, bar, seed, prefix, calendar, **kw):
    bars, inst = make_synthetic_bars(kind, n, n_bars, bar, seed, prefix=prefix, **kw)
    for r in inst["instruments"]:
        r["calendar_id"] = calendar
    return bars, inst["instruments"]


def _build(frames, recs, name) -> Store:
    bars, _ = validate_bars(pd.concat(frames, ignore_index=True), ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    return Store.build(bars, MetaTable.from_dict({"instruments": recs}), name=name)


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    root = tmp_path_factory.mktemp("streaming_train")
    h, rh = _syn("regime", 4, 800, HOUR, 21, "HC", "XA", missing_fraction=0.02)
    f, rf = _syn("regime", 4, 3200, 900.0, 22, "HC", "XA", missing_fraction=0.02)
    _build([h], rh, "s-hourly").save(root / "hourly")
    _build([f], rf, "s-fine").save(root / "fine")
    daily_store().save(root / "daily")
    return root


CASES = {
    # name: (bar, split, panel extra, profile kwargs, extra keys)
    "hourly_close": (HOUR, H_SPLIT, {}, {}, {}),
    "hourly_rv_l26": (HOUR, B_SPLIT, {"sources": True}, {}, {}),
    "hourly_ladder_l35": (HOUR, B_SPLIT, {"sources": True}, {"external": True}, {}),
    "daily_event": (DAY, D_SPLIT, {}, {}, {}),
    "hourly_blocks": (HOUR, H_SPLIT, {}, {}, {"data.prepare_block_rows": 97}),
}


def _cfg(root: Path, name: str, mode: str) -> dict:
    bar, split, pextra, pkw, extra = CASES[name]
    entry = {"name": "P-STR", "path": str(root / ("daily" if bar == DAY else "hourly")), "bar_seconds": bar}
    if pextra.get("sources"):
        entry["sources"] = [{"bar_seconds": 900.0, "path": str(root / "fine")}]
    cfg = P.profile_config("SELF", bar, panels=[entry], split=split, device="cpu", extra={**EXTRA, **extra}, **pkw)
    cfg["data"]["prepare_mode"] = mode
    return cfg


def _train(cfg, out, **kw):
    wts, _ = L.protocol_weights(cfg)
    return trainer.train(copy.deepcopy(cfg), out, device="cpu", weights=wts, **kw)


def _strip(hist):
    return [{k: v for k, v in e.items() if k != "wall_s"} for e in hist]


def _same(rep_a, dir_a: Path, rep_b, dir_b: Path) -> None:
    a, b = load_artifact(dir_a / "model.rmf"), load_artifact(dir_b / "model.rmf")
    assert a.model_id == b.model_id == rep_a["model_id"] == rep_b["model_id"]
    assert rep_a["config_hash"] == rep_b["config_hash"] == a.configs["config_hash"] == b.configs["config_hash"]
    assert set(a.tensors) == set(b.tensors) and all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    assert a.configs == b.configs and a.scope == b.scope and a.calibration == b.calibration
    assert _strip(rep_a["history"]) == _strip(rep_b["history"]) and rep_a["selection"] == rep_b["selection"]
    assert rep_a["data_version"] == rep_b["data_version"] and rep_a["anchors"] == rep_b["anchors"]
    for ck in ("last.pt", "best.pt"):
        x, y = torch.load(dir_a / ck, weights_only=True), torch.load(dir_b / ck, weights_only=True)
        assert all(torch.equal(x["model"][k], y["model"][k]) for k in x["model"])
        if "ema" in x:
            assert all(torch.equal(x["ema"]["shadow"][k], y["ema"]["shadow"][k]) for k in x["ema"]["shadow"])
        assert x["data_versions"] == y["data_versions"] and x["config_hash"] == y["config_hash"]


# ================================================================================================ the keys
def test_the_keys_are_hash_and_id_neutral_at_every_value_and_validated():
    base = C.load_config(overrides=["label.span_slack_seconds=0"])
    assert base["data"]["prepare_mode"] == "memory" and base["data"]["prepare_block_rows"] == 0
    h = C.config_hash(base)
    for over in (["data.prepare_mode=streaming"], ["data.prepare_block_rows=1000"],
                 ["data.prepare_mode=streaming", "data.prepare_block_rows=7"]):
        assert C.config_hash(C.load_config(overrides=["label.span_slack_seconds=0"] + over)) == h
    stripped = copy.deepcopy(base)
    del stripped["data"]["prepare_mode"], stripped["data"]["prepare_block_rows"]
    assert C.config_hash(stripped) == h                          # a config written before the keys hashes the same
    for bad in ("data.prepare_mode=disk", "data.prepare_block_rows=-1"):
        with pytest.raises(C.ConfigError):
            C.load_config(overrides=["label.span_slack_seconds=0", bad])
    assert trainer.prepare_options({"data": {}}) == {"mode": "memory", "block_rows": None}
    assert not ({"prepare_mode", "prepare_block_rows"} & set(DataConfig.__dataclass_fields__))
    with pytest.raises(trainer.TrainingError):
        trainer.prepare_options({"data": {"prepare_mode": "x"}})


# ================================================================================================ equality
@pytest.mark.parametrize("name", sorted(CASES))
def test_a_streamed_training_is_the_memory_training_bit_for_bit(stores, tmp_path, name):
    mem = _train(_cfg(stores, name, "memory"), tmp_path / "mem")
    seen = {}
    st = _train(_cfg(stores, name, "streaming"), tmp_path / "str",
                hooks={"fit_start": lambda r: seen.update(table=(r.table_dir is not None and
                                                                 (r.table_dir / "table.json").is_file()))})
    _same(mem, tmp_path / "mem", st, tmp_path / "str")
    assert seen["table"] is True                                 # the rows were read from the memory-mapped table
    assert not (tmp_path / "str" / trainer.PREPARED_TABLE_DIR).exists()          # ... removed at the end
    assert sorted(p.name for p in (tmp_path / "str").iterdir()) == sorted(p.name for p in (tmp_path / "mem").iterdir())
    a = load_artifact(tmp_path / "str" / "model.rmf")
    assert "prepare_mode" not in a.configs["data"] and "prepare_block_rows" not in a.configs["data"]
    if name == "daily_event":
        assert mem["config"]["data"]["anchor_mode"] == "event"
    if name == "hourly_rv_l26":
        assert mem["config"]["feature"]["rv_store"] and not mem["config"]["feature"]["ladder"]
    if name == "hourly_ladder_l35":
        assert mem["config"]["feature"]["ladder"] and a.scope["requires"]


def test_an_interrupted_streamed_run_reuses_its_checked_table_and_resumes_bit_equal(stores, tmp_path):
    mem = _train(_cfg(stores, "hourly_close", "memory"), tmp_path / "mem")
    cfg = _cfg(stores, "hourly_close", "streaming")
    out = tmp_path / "s"
    part = _train(cfg, out, hooks={"stop_after_epoch": 1})
    table = out / trainer.PREPARED_TABLE_DIR
    assert part["interrupted"] and (table / "table.json").is_file() and (out / "last.pt").is_file()
    # the resume verifies the table against the store and the sources at the cut and reads it again
    res = _train(cfg, out, resume=True)
    _same(mem, tmp_path / "mem", res, out)
    assert not table.exists()
    # a table that is not the one the inputs give now is refused (never used for a resume)
    out2 = tmp_path / "s2"
    _train(cfg, out2, hooks={"stop_after_epoch": 1})
    head = json.loads((out2 / trainer.PREPARED_TABLE_DIR / "table.json").read_text(encoding="utf-8"))
    bad = dict(head, data_version="0" * 64)
    (out2 / trainer.PREPARED_TABLE_DIR / "table.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(trainer.TrainingError, match="prepared table"):
        _train(cfg, out2, resume=True)
    assert not (out2 / "model.rmf").exists()
    # an unfinished table (a crash while it was written: no table.json) is built again; the result is the same
    (out2 / trainer.PREPARED_TABLE_DIR / "table.json").unlink()
    _same(mem, tmp_path / "mem", _train(cfg, out2, resume=True), out2)
    # a stop before the first checkpoint of a streamed run removes its table: the directory is empty again
    from rmf import controls as CTL

    out3 = tmp_path / "s3"
    calls = []
    with pytest.raises(CTL.TrainingCancelled) as e:
        _train(cfg, out3, controls=CTL.TrainControls(should_stop=lambda: len(calls) > 0 or calls.append(1) is not None))
    assert e.value.resumable is False and not any(out3.iterdir())


def test_relational_stage_c_on_the_streamed_path_is_the_memory_stage(stores, tmp_path):
    cfg = _cfg(stores, "daily_event", "memory")
    _train(cfg, tmp_path / "base")
    parent = tmp_path / "base" / "model.rmf"
    rel = P.profile_config("REL", DAY, panels=cfg["panels"], split=D_SPLIT, device="cpu", extra=EXTRA)
    wts, _ = L.protocol_weights(rel)
    reps = {}
    for mode in ("memory", "streaming"):
        c = copy.deepcopy(rel)
        c["data"]["prepare_mode"] = mode
        reps[mode] = relational.train_relational(parent, c, tmp_path / mode, device="cpu", weights=wts)
    a, b = load_artifact(tmp_path / "memory" / "model.rmf"), load_artifact(tmp_path / "streaming" / "model.rmf")
    assert a.model_id == b.model_id and a.configs == b.configs
    assert all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    def strip(o):                                               # wall clock and the run's own paths / config aside
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ("timings", "config", "peak_ram_bytes", "seconds")}
        return [strip(v) for v in o] if isinstance(o, list) else o
    assert json.dumps(strip(reps["memory"]), sort_keys=True, default=str) == json.dumps(strip(reps["streaming"]),
                                                                                      sort_keys=True, default=str)
    assert reps["memory"]["relational"]["trained_groups"] == ["XA"]           # the stage did fit something


def test_a_stopped_streamed_preparation_leaves_no_half_table(stores, tmp_path):
    from rmf import controls as CTL
    from rmf.bartable import StoreDir, prepare_streaming

    def stop_at(n):
        polls = []
        return lambda: polls.append(1) is None and len(polls) >= n

    events = []
    cfg = _cfg(stores, "hourly_close", "streaming")
    fcfg = FeatureConfig.from_config(cfg)
    with CTL.session(CTL.TrainControls(on_progress=events.append, should_stop=stop_at(3))):
        with pytest.raises(CTL.TrainingCancelled) as e:
            prepare_streaming(StoreDir(stores / "hourly"), fcfg, out_dir=tmp_path / "t")
    assert e.value.phase == "prepare" and not (tmp_path / "t").exists()           # no directory, no half table
    assert [(ev["phase"], ev["step"], ev["steps_per_epoch"]) for ev in events] == [("prepare", 0, 4), ("prepare", 1, 4)]
    # through the trainer: a fresh streamed run stopped between two streams of its preparation leaves its directory empty
    out = tmp_path / "run"
    with pytest.raises(CTL.TrainingCancelled) as e:
        _train(cfg, out, controls=CTL.TrainControls(should_stop=stop_at(3)))
    assert e.value.resumable is False and not any(out.iterdir())


def test_a_streamed_run_resumed_on_the_memory_path_removes_its_table_and_is_bit_equal(stores, tmp_path):
    mem = _train(_cfg(stores, "hourly_close", "memory"), tmp_path / "mem")
    out = tmp_path / "s"
    _train(_cfg(stores, "hourly_close", "streaming"), out, hooks={"stop_after_epoch": 1})
    assert (out / trainer.PREPARED_TABLE_DIR / "table.json").is_file()
    seen = {}
    res = _train(_cfg(stores, "hourly_close", "memory"), out, resume=True,
                 hooks={"fit_start": lambda r: seen.update(table=(out / trainer.PREPARED_TABLE_DIR).exists())})
    assert seen["table"] is False                                # removed before the fit, never read
    _same(mem, tmp_path / "mem", res, out)


# ================================================================================================ backfill
def _backfill_store(tmp_path: Path) -> tuple[Path, list[int]]:
    """Hourly bars of four streams; on stream 0 four runs of five bars are published together (each run's ``available``
    = the availability of its last bar) -- in the training span and in the selection span."""
    h, rh = _syn("regime", 4, 800, HOUR, 31, "BF", "XA")
    sid0 = sorted(h["instrument_id"].unique())[0]
    rows = np.flatnonzero(h["instrument_id"].to_numpy() == sid0)
    av = h["available_at"].to_numpy().copy()
    tied = []
    for start in (100, 260, 610, 700):                         # 610 / 700: in the selection span
        run = rows[start:start + 5]
        av[run] = av[run[-1]]
        tied += [int(r) for r in run[:-1]]
    h = h.assign(available_at=av, received_at=av)
    d = tmp_path / "bf"
    _build([h], rh, "backfill").save(d)
    return d, tied


def test_bars_published_at_the_same_instant_are_no_anchor_and_the_training_runs(tmp_path):
    d, _ = _backfill_store(tmp_path)
    store = Store.load(d)
    entry = {"name": "P-BF", "path": str(d), "bar_seconds": HOUR}
    cfg = P.profile_config("SELF", HOUR, panels=[entry], split=H_SPLIT, device="cpu", extra=EXTRA)
    prep = prepare(store, FeatureConfig.from_config(cfg))
    run = trainer.prepare_run(cfg, "unused", device="cpu", store=store, weights=L.protocol_weights(cfg)[0])
    dcfg = DataConfig.from_config(cfg)
    lo, hi = C.iso_to_ns(H_SPLIT["train_start"]), C.iso_to_ns(H_SPLIT["validation_end"])
    every = anchors(prep, run.panel, lo, hi, stride=1)
    vis = anchors(prep, run.panel, lo, hi, stride=1, visible_only=True)
    hidden = sorted(set(every) - set(vis))
    assert len(hidden) == 16 and all(prep.streams[s].available[k] == prep.streams[s].available[k + 1] for s, k, _ in hidden)
    # such an anchor is refused by the batch builder: before the fix the first batch containing one stopped the training
    d_q, h_q = eval_queries(dcfg)
    with pytest.raises(ValueError, match="last bar visible"):
        build_batch(prep, hidden[:1], run.panel, d_q, h_q, dcfg, exit_before_ns=hi, augment=False, placebo=False,
                    with_labels=True, label_cfg=run.lcfg)
    # the trainer's anchors (training, rotation phases, dense selection) are the visible bars only
    tr = trainer.anchor_arrays(prep, run.panel, lo, hi, dcfg, stride=1, mode="target_close").tolist()
    assert tr == vis
    ev = trainer.anchor_arrays(prep, run.panel, lo, hi, dcfg, stride=3, mode="event").tolist()
    assert not set(hidden) & {(s, k, a) for s, k, a in ev}
    seen = {}
    rep = _train(cfg, tmp_path / "mem", hooks={"anchors": lambda kind, items: seen.__setitem__(kind, items)})
    assert rep["model_id"] and not set(hidden) & set(seen["train"]) and not set(hidden) & set(seen["selection"])
    st = _train({**cfg, "data": {**cfg["data"], "prepare_mode": "streaming"}}, tmp_path / "str")
    _same(rep, tmp_path / "mem", st, tmp_path / "str")


# ================================================================================================ truncation
def test_truncate_prepared_returns_its_input_when_nothing_lies_after_the_bound(stores):
    store = Store.load(stores / "hourly")
    prep = prepare(store, FeatureConfig.from_config(C.load_config()))
    end = max(int(ps.available[-1]) for ps in prep.streams.values())
    assert trainer.truncate_prepared(prep, end + 1) is prep               # nothing after the bound: no copy
    cut = trainer.truncate_prepared(prep, end)
    assert cut is not prep and all(int(ps.available[-1]) < end for ps in cut.streams.values() if ps.available.size)
    for sid, ps in cut.streams.items():                                   # the prefix, copied
        n = ps.available.shape[0]
        assert np.array_equal(ps.X, prep.streams[sid].X[:n], equal_nan=True) and not np.shares_memory(ps.X, prep.streams[sid].X)
