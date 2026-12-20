"""Fast safety tests of the seed-wise, candidate-only native continuation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import latvora, seed_update
from rmf.artifact import KIND_NET


@pytest.fixture
def world(tmp_path, monkeypatch):
    parents = []
    for i in range(3):
        p = tmp_path / f"seed_{i}.rmf"
        p.write_bytes(f"parent{i}".encode())
        parents.append(p)

    def art(path):
        p = Path(path)
        if p.name == "model.rmf":
            i = int(p.parent.name.rsplit("_", 1)[-1])
            model_id, parent_id = f"child{i}", f"seed{i}"
        else:
            i = int(p.stem.rsplit("_", 1)[-1])
            model_id, parent_id = f"seed{i}", None
        return SimpleNamespace(
            kind=KIND_NET, model_id=model_id, parent_model_id=parent_id,
            configs={"net": {"mode": "rel"}, "feature": {"vol_floor": 1e-6},
                     "label": {"horizon_clock": "target_bars"}, "data": {"history_bars": 12}},
            calibration={"method": "sigma_scale"},
            scope={"supported": [{"target_bar_seconds": 300.0, "history_bars": 12,
                                  "dh": [[0, 1]], "context_contract": "xs:300"}],
                   "seen_economic_ids": ["X", "Y"], "validated": []},
            tensors={"layer.weight": np.zeros((3, 4), dtype=np.float32)},
        )

    monkeypatch.setattr(seed_update, "load_artifact", art)
    args = {"out_dir": tmp_path / "candidate", "device": "cpu",
            "new_start": "2025-01-01T00:00:00+00:00",
            "new_end": "2025-06-01T00:00:00+00:00",
            "old_eval_start": "2024-01-01T00:00:00+00:00",
            "old_eval_end": "2024-06-01T00:00:00+00:00"}
    return parents, args


def _successful_update(seen):
    def action(parent, **kw):
        idx = int(Path(parent).stem.rsplit("_", 1)[-1])
        seen.append((idx, bool(kw["resume"]), kw["extra"]))
        out = Path(kw["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        child = out / "model.rmf"
        child.write_bytes(f"child{idx}".encode())
        return {"outcome": "updated", "artifact_path": str(child),
                "child_model_id": f"child{idx}"}
    return action


def test_all_seeds_complete_as_unvalidated_candidate_and_resume_is_idempotent(world, monkeypatch):
    parents, args = world
    calls = []
    monkeypatch.setattr(latvora, "update", _successful_update(calls))
    result = latvora.update_seed_ensemble(parents, **args)
    assert result["state"] == "candidate_needs_independent_validation"
    assert result["n_completed"] == result["n_seeds"] == 3
    assert not result["promoted"] and not result["validated"]
    assert result["requires_forward_ensemble_validation"]
    assert [i for i, _, _ in calls] == [0, 1, 2]
    assert all(policy["update.gate"] == "se_bound" and policy["update.replay_fraction"] > 0
               and policy["update.accept_fraction"] > 0 for _, _, policy in calls)
    before = [p.read_bytes() for p in parents]
    assert result == latvora.update_seed_ensemble(parents, resume=True, **args)
    assert [p.read_bytes() for p in parents] == before and len(calls) == 3
    record = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert record["state"] == result["state"] and len(record["members"]) == 3


def test_rejection_keeps_partial_candidates_and_stops_later_seeds(world, monkeypatch):
    parents, args = world
    seen = []
    success = _successful_update(seen)

    def action(parent, **kw):
        if Path(parent).stem == "seed_1":
            seen.append((1, bool(kw["resume"]), kw["extra"]))
            return {"outcome": "parent_kept", "artifact_path": None}
        return success(parent, **kw)

    monkeypatch.setattr(latvora, "update", action)
    result = latvora.update_seed_ensemble(parents, **args)
    assert result["state"] == "blocked" and result["n_completed"] == 1
    assert [i for i, _, _ in seen] == [0, 1]
    assert not result["promoted"] and not result["validated"]


def test_interrupted_member_resumes_without_rerunning_previous_seeds(world, monkeypatch):
    parents, args = world
    seen = []
    successful = _successful_update(seen)
    once = {"stopped": False}

    def action(parent, **kw):
        if Path(parent).stem == "seed_1" and not once["stopped"]:
            once["stopped"] = True
            seen.append((1, bool(kw["resume"]), kw["extra"]))
            out = Path(kw["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "last.pt").write_bytes(b"incomplete")
            return {"outcome": "interrupted"}
        return successful(parent, **kw)

    monkeypatch.setattr(latvora, "update", action)
    first = latvora.update_seed_ensemble(parents, **args)
    assert first["state"] == "paused" and first["n_completed"] == 1
    second = latvora.update_seed_ensemble(parents, resume=True, **args)
    assert second["state"] == "candidate_needs_independent_validation"
    assert [(i, restart) for i, restart, _ in seen] == [
        (0, False), (1, False), (1, True), (2, False)]
    assert second["n_completed"] == 3


def test_invalid_seed_and_unsafe_gate_rejected_before_writes(world, monkeypatch):
    parents, args = world
    with pytest.raises(seed_update.SeedUpdateError, match="more than once"):
        latvora.update_seed_ensemble([parents[0], parents[0]], **args)
    with pytest.raises(seed_update.SeedUpdateError, match="se_bound"):
        latvora.update_seed_ensemble(parents, extra={"update.gate": "strict"}, **args)
    with pytest.raises(seed_update.SeedUpdateError, match="replay_fraction"):
        latvora.update_seed_ensemble(parents, extra={"update.replay_fraction": 0}, **args)
    with pytest.raises(seed_update.SeedUpdateError, match="accept_fraction"):
        latvora.update_seed_ensemble(parents, extra={"update.accept_fraction": 0}, **args)
    assert not args["out_dir"].exists()


def test_wrong_parent_request_or_candidate_bytes_block_resume(world, monkeypatch):
    parents, args = world
    monkeypatch.setattr(latvora, "update", _successful_update([]))
    latvora.update_seed_ensemble(parents, **args)
    wrong = {**args, "new_end": "2025-07-01T00:00:00+00:00"}
    with pytest.raises(seed_update.SeedUpdateError, match="request or policy changed"):
        latvora.update_seed_ensemble(parents, resume=True, **wrong)
    child = args["out_dir"] / "member_00" / "model.rmf"
    child.write_bytes(b"tampered")
    with pytest.raises(seed_update.SeedUpdateError, match="SHA-256"):
        latvora.update_seed_ensemble(parents, resume=True, **args)


@pytest.mark.parametrize("changed", ["config", "weights"])
def test_resume_detects_a_changed_file_at_the_same_path(world, monkeypatch, tmp_path, changed):
    parents, args = world
    cfg = tmp_path / "fit.json"
    cfg.write_text(json.dumps({"train": {"w_crps": 1.}}), encoding="utf-8")
    w = tmp_path / "weights.json"
    w.write_text(json.dumps({"weights": [{"panel": "X", "d": 0, "h": 1, "w": 1.}]}), encoding="utf-8")
    seen = []
    monkeypatch.setattr(latvora, "update", _successful_update(seen))
    options = dict(configs=[cfg]*3, weights=w)
    latvora.update_seed_ensemble(parents, **args, **options)
    if changed == "config":
        cfg.write_text(json.dumps({"train": {"w_crps": 2.}}), encoding="utf-8")
    else:
        w.write_text(json.dumps({"weights": [{"panel": "X", "d": 0, "h": 1, "w": 2.}]}), encoding="utf-8")
    with pytest.raises(seed_update.SeedUpdateError, match="config or protocol weights"):
        latvora.update_seed_ensemble(parents, resume=True, **args, **options)
    assert len(seen) == 3

@pytest.mark.parametrize("bad",[float("nan"),float("inf"),-float("inf"),True])
def test_invalid_forgetting_policy_refused_before_writes(world,bad):
    parents,args=world
    with pytest.raises(seed_update.SeedUpdateError,match="forget_max"):
        latvora.update_seed_ensemble(parents,extra={"update.forget_max":bad},**args)
    assert not args["out_dir"].exists()


@pytest.mark.parametrize("field", ["child_sha256", "child_model_id", "index"])
def test_resume_refuses_missing_child_identity_or_bad_sequence(world, monkeypatch, field):
    parents, args = world
    calls = []
    monkeypatch.setattr(latvora, "update", _successful_update(calls))
    result = latvora.update_seed_ensemble(parents, **args)
    path = Path(result["manifest_path"])
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["members"][0][field]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(seed_update.SeedUpdateError, match="missing|sequence"):
        latvora.update_seed_ensemble(parents, resume=True, **args)
    assert len(calls) == 3
