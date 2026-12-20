"""Training outputs must identify the actual scoring objective for a reported best epoch."""
import hashlib
import json
import math

import pytest

from rmf import calibration as C, trainer as T
from rmf.artifact import load_artifact
from test_weights_equal import _plain_cfg, world as world


def test_same_version_distinct_objective_is_recoverable_from_training_outputs(world, tmp_path):
    cfg = _plain_cfg(world, calibration__weights_version=C.EQUAL_EVAL_DH)
    name = cfg["panels"][0]["name"]
    cfg["data"]["eval_dh"] = [[0, 1], [1, 1]]
    grid = [tuple(x) for x in cfg["data"]["eval_dh"]]
    uniform = C.ProtocolWeights({(name, d, h): 1. for d, h in grid}, version=C.EQUAL_EVAL_DH)
    identities = []
    for label, weights in (("native", None), ("uniform", uniform)):
        dest = tmp_path / label
        trials = tmp_path / (label + ".jsonl")
        report = T.train(cfg, dest, device="cpu", weights=weights, store=world["hourly"], trials_path=trials)
        metric = report["selection_metric"]
        # Independent serialization of the existing checkpoint contract.
        cells = [[d, h, float(label == "uniform" or d == 1)] for d, h in sorted(set(grid))]
        payload = json.dumps([C.EQUAL_EVAL_DH, name, cells], separators=(",", ":")).encode()
        expected = hashlib.sha256(payload).hexdigest()
        assert metric == {"panel": name, "version": C.EQUAL_EVAL_DH, "cells": cells, "sha256": expected}
        for checkpoint in ("last.pt", "best.pt"):
            assert T.read_checkpoint(dest / checkpoint)["selection_weights_sha256"] == expected
        assert load_artifact(dest / "model.rmf").scope["versions"]["selection_weights_sha256"] == expected
        assert json.loads(trials.read_text())["selection_weights_sha256"] == expected
        assert report["weights_sha256"] is None
        for epoch in report["history"]:
            data = epoch["selection_per_dh"]
            available = [(data[f"{d},{h}"], w) for d, h, w in cells if w and data.get(f"{d},{h}") is not None]
            score = sum(sc * w for sc, w in available) / sum(w for _, w in available)
            assert epoch["selection_score"] == pytest.approx(score)
        identities.append(expected)
    assert identities[0] != identities[1]




@pytest.mark.parametrize("legacy", [False, True])
def test_facade_resume_keeps_selection_rule_across_upgrade(world, tmp_path, legacy):
    from rmf import latvora

    version = C.EQUAL_EVAL_DH_D0H1
    cfg = _plain_cfg(world, calibration__weights_version=version, train__max_epochs=2)
    name = cfg["panels"][0]["name"]
    old = C.ProtocolWeights({(name, 1, 1): 1.0}, version)
    weights = old if legacy else None
    store = world["hourly"]
    opts = dict(device="cpu", store=store, weights=weights)
    ref = T.train(cfg, tmp_path / "full", **opts)
    dest = tmp_path / "stop"
    T.train(cfg, dest, hooks={"stop_after_epoch": 1}, **opts)
    resumed = latvora.resume(dest, "cpu", store=store)
    assert resumed["model_id"] == ref["model_id"]
    assert resumed["weights"]["cells"] == ([[1, 1]] if legacy else [[0, 1], [1, 1]])
    assert json.loads((dest / "training.json").read_bytes())["selection_metric"] == ref["selection_metric"]


def test_named_weights_bind_before_facade_reports_cells():
    from rmf import latvora

    grid = [[0, 1], [0, 5], [1, 1]]
    for version, selected in [(C.EQUAL_ALL_DH, grid), (C.EQUAL_EVAL_DH_D0H1, [[0, 1], [1, 1]])]:
        cfg = {"calibration": {"weights_version": version}, "panels": [{"name": "P"}], "data": {"eval_dh": grid}}
        w, info = latvora.protocol_weights(cfg, C.ProtocolWeights.load(version))
        assert info["cells"] == selected
        assert w.cells("P") == list(map(tuple, selected))


def test_strict_grid_single_panel_is_independent_of_other_bound_panels():
    w = C.EqualAllWeights().bind("A", [(0, 1)]).bind("B", [(1, 5)])
    assert w.balanced_single_panel("A", {(0, 1): .4}) == pytest.approx(.4)
    assert math.isnan(w.balanced_single_panel("B", {(0, 1): .4}))
    assert math.isnan(w.balanced_single_panel("B", {(1, 5): None}))
    assert w.incomplete == {"B": [("B", 1, 5)]}
    assert math.isnan(w.balanced({("A", 0, 1): .4}))
