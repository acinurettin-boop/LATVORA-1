"""Expanding the supervised universe with no mature outcome cannot change an ordinary training pass."""
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from rmf import trainer as T
from rmf.store import Store
from test_trainer_options import WEIGHTS, daily_store, release_cfg


def _iso(ns):
    return datetime.fromtimestamp(int(ns) / 1.e9, tz=timezone.utc).isoformat()


def _panel():
    original = daily_store()
    ids = sorted(original.streams)
    dense = original.data(ids[0])
    start, end, stop = dense.available[[100, 170, 240]]
    extra = original.data(ids[-1])
    idx = np.flatnonzero((extra.available >= start) & (extra.available < end))[-1]
    # Preserve genuine context history. Its last new bar has no subsequent
    # publication before the training cut, so every training horizon is unreachable.
    mask = (extra.available < start) | (np.arange(len(extra.available)) == idx)
    cols = ("close_time", "available", "revision", "ohlcv", "ohlc_present", "first_avail")
    sparse = replace(extra, **{k: getattr(extra, k)[mask] for k in cols})
    streams = {s: original.data(s) for s in ids}
    streams[ids[-1]] = sparse
    split = dict(train_start=_iso(start), train_end=_iso(end), validation_start=_iso(end), validation_end=_iso(stop))
    return Store("late-observation", original.meta, streams), ids, split


def _config(split, targets, peers, **extra):
    c = release_cfg(epochs=2, split=split, train__repeated_time_lr=True, train__dedupe_bars=False, **extra)
    c["panels"][0].update(target_streams=targets, context_streams=peers)
    return c


@pytest.mark.parametrize("budget", [0, 32])
def test_unlabelable_target_preserves_weights_anchors_and_context(tmp_path, budget):
    store, ids, split = _panel()
    histories, states, anchors = [], [], []
    for name, targets in (("reference", ids[:-1]), ("expanded", ids)):
        cfg = _config(split, targets, ids, train__anchor_max_rows=budget)
        actual = []
        rep = T.train(cfg, tmp_path/name, device="cpu", store=store, weights=WEIGHTS,
                      hooks={"epoch_anchors": lambda epoch, rows: actual.append(rows)})
        anchors.append(actual)
        histories.append([(e["train_loss"], e["selection_score"], e["steps"]) for e in rep["history"]])
        states.append(T.read_checkpoint(tmp_path/name/"last.pt", map_location="cpu")["model"])
    assert anchors[0] == anchors[1]
    assert histories[0] == histories[1]
    assert all(torch.equal(t, states[1][k]) for k, t in states[0].items())


def test_explicit_replay_can_keep_the_original_unlabelable_positions(tmp_path):
    store, ids, split = _panel()
    c = _config(split, ids, ids)
    run = T.prepare_run(c, tmp_path, device="cpu", store=store, weights=WEIGHTS)
    rows = T.anchor_arrays(run.prep, run.panel, run.train_start, run.train_end, run.dcfg, stride=1)
    assert ids[-1] in {x[0] for x in rows.tolist()}
    T.prepare_fit(run, train_items=rows)
    assert run.train_items.tolist() == rows.tolist()


def test_strict_exit_and_the_actual_sampled_horizons():
    streams = {name: SimpleNamespace(available=np.array(av), obs=np.ones(len(av), dtype=bool))
               for name, av in {"on_cut": [5, 10, 20], "before_cut": [5, 10, 19, 20],
                                "three_bars": [10, 15, 16, 17, 20]}.items()}
    dc = SimpleNamespace(horizon_sampling="grid_mix", horizons_per_step=1, horizon_min=1,
                         delays=[0], eval_dh=[(0, 3)])
    run = SimpleNamespace(panel=SimpleNamespace(target_streams=list(streams)), train_start=10, train_end=20,
                          dcfg=dc, prep=SimpleNamespace(streams=streams))
    assert T._targets_without_training_exits(run) == {"on_cut", "before_cut"}
    dc.horizons_per_step = 2  # the sampler now includes the free one-bar horizon
    assert T._targets_without_training_exits(run) == {"on_cut"}


@pytest.mark.parametrize("legacy", [False, True])
def test_interrupted_wide_fit_resumes_its_original_supervised_rows(tmp_path, monkeypatch, legacy):
    store, ids, split = _panel()
    config = _config(split, ids, ids)
    with monkeypatch.context() as original:
        if legacy:
            original.setattr(T, "_targets_without_training_exits", lambda r: frozenset())
        expected = T.train(config, tmp_path/"full", device="cpu", store=store, weights=WEIGHTS)
        T.train(config, tmp_path/"partial", device="cpu", store=store, weights=WEIGHTS, hooks={"stop_after_epoch": 1})
    checkpoint = T.read_checkpoint(tmp_path/"partial"/"last.pt", map_location="cpu")
    assert checkpoint.get("train_target_exit_version", 0) == int(not legacy)
    actual = T.train(config, tmp_path/"partial", device="cpu", store=store, weights=WEIGHTS, resume=True)
    assert actual["model_id"] == expected["model_id"]
    assert [e["train_loss"] for e in actual["history"]] == [e["train_loss"] for e in expected["history"]]
