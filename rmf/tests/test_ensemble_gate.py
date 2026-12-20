"""Bounded, mocked-artifact ensemble gate tests with real native CRPS and SE-bound statistics."""
from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import ensemble_gate as G, latvora, seed_update
from rmf.artifact import file_sha256


def ns(d):
    return int(datetime.fromisoformat(d).timestamp() * 1_000_000_000)


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    root = tmp_path / "candidate"
    root.mkdir()
    entries, members = [], []
    for i in range(3):
        p = tmp_path / f"seed_{i}.rmf"
        p.write_bytes(f"parent{i}".encode())
        child = root / f"member_{i:02d}" / "model.rmf"
        child.parent.mkdir()
        child.write_bytes(f"child{i}".encode())
        entries.append({"path": str(p.resolve()), "model_id": f"seed{i}",
                        "sha256": file_sha256(p)})
        members.append({"index": i, "outcome": "updated", "artifact_path": str(child),
                        "child_model_id": f"child{i}", "child_sha256": file_sha256(child)})

    def fake_load(p):
        p = Path(p)
        if p.name == "model.rmf":
            i = int(p.parent.name.rsplit("_", 1)[-1])
            return SimpleNamespace(kind="net", model_id=f"child{i}",
                                   parent_model_id=f"seed{i}", scope={"validated": []})
        i = int(p.stem.rsplit("_", 1)[-1])
        return SimpleNamespace(kind="net", model_id=f"seed{i}", parent_model_id=None,
                               scope={"validated": []})

    monkeypatch.setattr(G, "load_artifact", fake_load)
    monkeypatch.setattr(seed_update, "load_artifact", fake_load)
    record = {
        "schema": seed_update.SCHEMA,
        "state": "candidate_needs_independent_validation",
        "parents": entries, "members": members, "validated": False, "promoted": False,
        "request": {"new_start": "2024-07-01T00:00:00+00:00",
                    "new_end": "2025-01-01T00:00:00+00:00",
                    "old_eval_start": "2024-01-01T00:00:00+00:00",
                    "old_eval_end": "2024-06-01T00:00:00+00:00"},
    }
    manifest = root / "seed_update.json"
    manifest.write_text(json.dumps(record), encoding="utf-8")

    def rows(start, *, new=False, forget=False):
        anchor = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        out = []
        for i in range(24):
            asof = anchor + timedelta(days=7 * i)
            t = int(asof.timestamp() * 1_000_000_000)
            y = 0.06 if new else 0.0
            p = [{"model_id": f"seed{k}", "weights": [1.0],
                  "loc": [0.0], "scale": [0.05]} for k in range(3)]
            c = [{"model_id": f"child{k}", "weights": [1.0],
                  "loc": [0.06 if new else 0.2 if forget else 0.0],
                  "scale": [0.005 if new else 0.05]} for k in range(3)]
            out.append({"target_stream": "TEST@86400.0", "asof": t, "d": 0, "h": 1,
                        "label_available_at": t + 86_400_000_000_000, "y": y,
                        "normalizer": 0.05, "parent": p, "child": c})
        return out

    # Training ends 2025-01-01; old data strictly before native old_eval block.
    return manifest, rows("2023-01-01"), rows("2025-01-05", new=True), rows


def _call(scenario, **changes):
    manifest, old, new, _ = scenario
    opts = dict(old_rows=old, new_rows=new, eval_cutoff="2025-08-01T00:00:00+00:00",
                min_blocks=3, block_days=7)
    opts.update(changes)
    return latvora.validate_seed_ensemble_candidate(manifest, **opts)


def test_true_new_improvement_and_no_forgetting_is_accepted_as_only_candidate(scenario):
    result = _call(scenario)
    assert result["decision"] == "accepted"  # quality gate, never a registry promotion
    assert result["quality_accepted"] is True
    assert result["promoted"] is False and result["provenance_verified"] is False
    assert result["gate"]["new"]["pass"] and result["gate"]["old"]["pass"]
    assert result["new"]["child_mean_scrps"] < result["new"]["parent_mean_scrps"]
    assert result["old"]["child_mean_scrps"] == pytest.approx(result["old"]["parent_mean_scrps"])
    assert Path(result["report_path"]).is_file()
    assert "validated" not in result or result.get("validated") is False
    with pytest.raises(FileExistsError):
        _call(scenario)


def test_simultaneous_validation_preserves_first_report(scenario, monkeypatch):
    barrier = Barrier(2, timeout=10)
    write = G._write_atomic

    def concurrent_write(*args, **kwargs):
        barrier.wait()
        return write(*args, **kwargs)

    monkeypatch.setattr(G, "_write_atomic", concurrent_write)
    manifest, old, new, _ = scenario
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(G.validate_seed_ensemble_candidate, manifest, old_rows=old, new_rows=new,
                               eval_cutoff="2025-08-01T00:00:00+00:00", gain_se_mult=gain)
                   for gain in (1.0, 2.0)]
    refused = [f.exception() for f in results if f.exception() is not None]
    assert len(refused) == 1 and isinstance(refused[0], FileExistsError)
    winner = next(f.result() for f in results if f.exception() is None)
    report = Path(winner.pop("report_path"))
    assert json.loads(report.read_text(encoding="utf-8")) == winner
    assert not list(report.parent.glob(".seed-update-*.tmp"))


def test_new_improvement_cannot_hide_old_forgetting(scenario):
    manifest, old, new, build = scenario
    forgotten = build("2023-01-01", forget=True)
    result = _call(scenario, old_rows=forgotten)
    assert result["decision"] == "rejected"
    assert result["gate"]["new"]["pass"] is True
    assert result["gate"]["old"]["pass"] is False
    assert not result["quality_accepted"] and not result["promoted"]


def test_sparse_holdout_is_inconclusive(scenario):
    manifest, old, new, _ = scenario
    result = _call(scenario, old_rows=old[:2], new_rows=new[:2])
    assert result["decision"] == "inconclusive"
    assert not result["quality_accepted"]


def test_non_matured_and_train_leaked_rows_fail_before_report(scenario):
    manifest, old, new, _ = scenario
    immature = copy.deepcopy(new)
    immature[0]["label_available_at"] = ns("2026-01-01T00:00:00+00:00")
    with pytest.raises(seed_update.SeedUpdateError, match="not mature"):
        _call(scenario, new_rows=immature)
    leaked = copy.deepcopy(new)
    leaked[0]["asof"] = ns("2024-12-31T00:00:00+00:00")
    leaked[0]["label_available_at"] = ns("2025-01-01T00:00:00+00:00")
    with pytest.raises(seed_update.SeedUpdateError, match="overlaps training"):
        _call(scenario, new_rows=leaked)
    old_leak = copy.deepcopy(old)
    old_leak[0]["asof"] = ns("2024-02-01T00:00:00+00:00")
    old_leak[0]["label_available_at"] = ns("2024-02-02T00:00:00+00:00")
    with pytest.raises(seed_update.SeedUpdateError, match="overlaps update"):
        _call(scenario, old_rows=old_leak)
    assert not (manifest.parent / G.REPORT).exists()


def test_update_training_rows_cannot_be_used_to_measure_forgetting(scenario):
    manifest, _, _, build = scenario
    in_training = build("2024-07-01")
    with pytest.raises(seed_update.SeedUpdateError, match="old holdout overlaps update"):
        _call(scenario, old_rows=in_training)
    assert not (manifest.parent / G.REPORT).exists()


@pytest.mark.parametrize("anchor", ["2023-12-31", "2024-06-30"])
def test_old_label_maturing_at_a_protected_boundary_is_refused(scenario, anchor):
    manifest, old, _, build = scenario
    crossing = build(anchor)[0]
    with pytest.raises(seed_update.SeedUpdateError, match="old holdout overlaps update"):
        _call(scenario, old_rows=old + [crossing])
    assert not (manifest.parent / G.REPORT).exists()


def test_old_holdout_can_start_at_native_old_eval_end(scenario):
    _, old, _, build = scenario
    at_end = build("2024-06-01")[0]
    result = _call(scenario, old_rows=old + [at_end])
    assert result["quality_accepted"] and result["old"]["rows"] == len(old) + 1


@pytest.mark.parametrize("update_start", [None, "bad-date", "2024-05-01T00:00:00Z", "2025-01-01T00:00:00Z"])
def test_invalid_update_start_disallows_validation(scenario, update_start):
    manifest, *_ = scenario
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if update_start is None:
        del record["request"]["new_start"]
    else:
        record["request"]["new_start"] = update_start
    manifest.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(seed_update.SeedUpdateError, match="candidate evaluation spans"):
        _call(scenario)
    assert not (manifest.parent / G.REPORT).exists()


def test_manifest_accepts_serialized_integer_update_spans(scenario):
    manifest, *_ = scenario
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["request"] = {name: str(ns(value)) for name, value in record["request"].items()}
    manifest.write_text(json.dumps(record), encoding="utf-8")

    result = _call(scenario)
    assert result["quality_accepted"] and result["training_end"] == ns("2025-01-01T00:00:00Z")


def test_seed_identity_changed_or_bad_distribution_fail(scenario):
    manifest, old, new, _ = scenario
    wrong = copy.deepcopy(new)
    wrong[1]["child"][2]["model_id"] = "another-model"
    with pytest.raises(seed_update.SeedUpdateError, match="model_id/order"):
        _call(scenario, new_rows=wrong)
    broken = copy.deepcopy(new)
    broken[2]["parent"][0]["scale"] = [-1.0]
    with pytest.raises(seed_update.SeedUpdateError, match="invalid Gaussian"):
        _call(scenario, new_rows=broken)
    assert not (manifest.parent / G.REPORT).exists()


def test_duplicate_or_malformed_values_fail(scenario):
    manifest, old, new, _ = scenario
    with pytest.raises(seed_update.SeedUpdateError, match="duplicate matched"):
        _call(scenario, new_rows=new + [new[0]])
    zero = copy.deepcopy(new)
    zero[0]["normalizer"] = 0
    with pytest.raises(seed_update.SeedUpdateError, match="normalizer must be positive"):
        _call(scenario, new_rows=zero)


def test_too_short_time_block_is_refused(scenario):
    manifest, old, new, _ = scenario
    long_maturity = copy.deepcopy(new)
    long_maturity[0]["label_available_at"] = long_maturity[0]["asof"] + 8 * G.DAY_NS
    with pytest.raises(seed_update.SeedUpdateError, match="shorter than a label"):
        _call(scenario, new_rows=long_maturity)


def test_tampered_child_bytes_refused(scenario):
    manifest, old, new, _ = scenario
    child = manifest.parent / "member_01" / "model.rmf"
    child.write_bytes(b"tampered")
    with pytest.raises(seed_update.SeedUpdateError, match="SHA-256"):
        _call(scenario)


def test_no_unverified_candidate_can_pass(scenario):
    manifest, old, new, _ = scenario
    d = json.loads(manifest.read_text(encoding="utf-8"))
    d["state"] = "blocked"
    manifest.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(seed_update.SeedUpdateError, match="incomplete or not ready"):
        _call(scenario)


def test_real_artifact_hash_and_parent_child_lineage_gate(tmp_path, scenario, monkeypatch):
    """Native on-disk artifacts, not mock headers: validate provenance/lineage and score."""
    from rmf.artifact import KIND_NET, load_artifact, make_scope, save_artifact
    from rmf.calibration import identity_calibration

    # The earlier scenario patches artifact loading for isolation. This test
    # deliberately restores the production verifier to exercise real .rmf files.
    monkeypatch.setattr(G, "load_artifact", load_artifact)
    monkeypatch.setattr(seed_update, "load_artifact", load_artifact)
    root = tmp_path / "real_candidate"
    root.mkdir()
    base = scenario
    rows_old, rows_new = copy.deepcopy(base[1]), copy.deepcopy(base[2])
    scope = make_scope(
        target_bar_seconds=86400.0, history_bars=12, dh=[[0, 1]],
        context_contract="test:86400", train_span=[1, 2],
        selection_span=[2, 3], available_from=3, seen_economic_ids=["TEST"],
        data_version="sealed")
    cfg = {"net": {"mode": "self"}, "data": {"history_bars": 12},
           "feature": {"vol_floor": 1e-5}, "label": {"horizon_clock": "target_bars"}}
    cal = identity_calibration([(0, 1)], method="none", fit_span=[2, 3], data_version="sealed")
    entries, members, parent_ids, child_ids = [], [], [], []
    for i in range(3):
        parent = tmp_path / f"native_seed{i}.rmf"
        pid = save_artifact(
            parent, kind=KIND_NET, tensors={"w": np.asarray([i], dtype=np.float32)},
            configs=cfg, scope=scope, calibration=cal)
        child = root / f"member_{i:02d}" / "model.rmf"
        cid = save_artifact(
            child, kind=KIND_NET, tensors={"w": np.asarray([i + 100], dtype=np.float32)},
            configs=cfg, scope=scope, calibration=cal, parent_model_id=pid,
            update_kind="incremental")
        parent_ids.append(pid)
        child_ids.append(cid)
        entries.append({"path": str(parent), "model_id": pid,
                        "sha256": file_sha256(parent)})
        members.append({"index": i, "outcome": "updated",
                        "artifact_path": str(child), "child_model_id": cid,
                        "child_sha256": file_sha256(child)})
    for rows in (rows_old, rows_new):
        for row in rows:
            for i in range(3):
                row["parent"][i]["model_id"] = parent_ids[i]
                row["child"][i]["model_id"] = child_ids[i]
    manifest = root / G.MANIFEST
    manifest.write_text(json.dumps({
        "schema": seed_update.SCHEMA, "state": "candidate_needs_independent_validation",
        "promoted": False, "validated": False, "parents": entries, "members": members,
        "request": {"new_start": "2024-07-01T00:00:00+00:00",
                    "new_end": "2025-01-01T00:00:00+00:00",
                    "old_eval_start": "2024-01-01T00:00:00+00:00",
                    "old_eval_end": "2024-06-01T00:00:00+00:00"}
    }), encoding="utf-8")
    rep = G.validate_seed_ensemble_candidate(manifest, old_rows=rows_old,
                                                new_rows=rows_new,
                                                eval_cutoff="2025-08-01T00:00:00+00:00")
    assert rep["quality_accepted"] and not rep["promoted"]
    assert rep["parent_model_ids"] == parent_ids
    assert rep["child_model_ids"] == child_ids
    assert all(load_artifact(row["artifact_path"]).parent_model_id == pid
               for row, pid in zip(members, parent_ids))

@pytest.mark.parametrize("bad",[True,np.nextafter(0.,1.)])
def test_invalid_normalizer_does_not_publish_gate_report(scenario,bad):
    manifest,old,new,_=scenario
    new=copy.deepcopy(new);new[0]["normalizer"]=bad
    with pytest.raises(seed_update.SeedUpdateError,match="normalizer|finite"):
        _call(scenario,new_rows=new)
    assert not (manifest.parent/G.REPORT).exists()

def test_repeated_seed_identity_cannot_masquerade_as_three_members(scenario):
    manifest,old,new,_=scenario
    rec=json.loads(manifest.read_text())
    rec["parents"][1]=copy.deepcopy(rec["parents"][0])
    rec["members"][1]=copy.deepcopy(rec["members"][0])
    rec["members"][1]["index"]=1
    manifest.write_text(json.dumps(rec),encoding="utf-8")
    with pytest.raises(seed_update.SeedUpdateError,match="distinct|duplicate"):
        _call(scenario)
    assert not (manifest.parent/G.REPORT).exists()

@pytest.mark.parametrize("raw",[b"[]",b"not-json",b'{"schema":1,"schema":2}'])
def test_malformed_manifest_has_typed_refusal(scenario,raw):
    manifest,_,_,_=scenario
    manifest.write_bytes(raw)
    with pytest.raises(seed_update.SeedUpdateError,match="manifest|JSON"):
        _call(scenario)

def test_manifest_size_limit_prevents_read(scenario,monkeypatch):
    from rmf import security
    manifest,_,_,_=scenario
    monkeypatch.setattr(security,"MAX_MANIFEST_BYTES",32)
    with pytest.raises(seed_update.SeedUpdateError,match="manifest|limit"):
        _call(scenario)

def test_inconclusive_gate_writes_strict_json(scenario):
    manifest,old,new,_=scenario
    result=_call(scenario,old_rows=old[:1],new_rows=new[:1])
    assert result["decision"]=="inconclusive"
    def reject(value):raise AssertionError(f"nonstandard JSON constant {value}")
    record=json.loads((manifest.parent/G.REPORT).read_text(),parse_constant=reject)
    assert record["gate"]["new"]["se"] is None
    assert record["gate"]["old"]["upper_bound"] is None
