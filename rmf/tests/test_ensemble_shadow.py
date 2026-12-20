"""Fast Store-to-native-forecast-to-mature-label tests for ensemble shadow replay."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rmf import api, ensemble_shadow as S, latvora, seed_update
from rmf.bars import validate_bars
from rmf.ids import MetaTable
from rmf.store import Store
from rmf.synthetic import make_async_bars

from test_ensemble_gate import scenario as original_candidate
from test_api_scale import world as api_world


@pytest.fixture(scope="module")
def sample_store():
    bars, inst = make_async_bars(4, 420, 86400.0, 7)
    clean, _ = validate_bars(bars, ohlc_tol=1e-6, allow_close_only=True, build_cutoff_ns=None)
    store = Store.build(clean, MetaTable.from_dict(inst), name="shadow-sample")
    return store, list(inst["truth"]["sids"])


@pytest.fixture
def fixture(original_candidate, sample_store, monkeypatch):
    manifest, _, _, _ = original_candidate
    store, sids = sample_store
    rec = json.loads(manifest.read_text(encoding="utf-8"))
    rec["request"]["new_start"] = "2015-10-01T00:00:00+00:00"
    rec["request"]["new_end"] = "2016-01-01T00:00:00+00:00"
    rec["request"]["old_eval_start"] = "2015-07-01T00:00:00+00:00"
    rec["request"]["old_eval_end"] = "2015-09-01T00:00:00+00:00"
    manifest.write_text(json.dumps(rec), encoding="utf-8")

    def fake_artifact(p):
        p = Path(p)
        if p.name == "model.rmf":
            index = int(p.parent.name[-2:])
            mid = f"child{index}"
        else:
            index = int(p.stem.rsplit("_", 1)[-1])
            mid = f"seed{index}"
        return SimpleNamespace(
            model_id=mid, parent_model_id=f"seed{index}" if mid.startswith("child") else None,
            kind="net", scope={"validated": []}, configs={"label": {
                "max_span_factor": 2.0, "span_slack_seconds": 0.0, "horizon_clock": "target_bars"
            }})
    monkeypatch.setattr(S, "load_artifact", fake_artifact)
    monkeypatch.setattr(seed_update, "load_artifact", fake_artifact)
    monkeypatch.setattr(__import__("rmf.evaluate", fromlist=["load_member"]), "load_member",
                        lambda p, dev: SimpleNamespace(art=fake_artifact(p)))
    calls = []

    def fake_predict(member, data, targets, context, *, asof, queries, device, issued_at,
                     sources=None, stable_cpu=False, **kw):
        assert isinstance(data, Store) and asof == issued_at
        assert context is None and device == "cpu"
        q = queries[0]
        calls.append((member.art.model_id, asof, len(targets)))
        result = []
        for sid in targets:
            last = data.view(asof).last_bar(sid)
            sd = data.data(sid)
            ref = float(sd.ohlcv[last.k, 3])
            f = SimpleNamespace(
                model_id=member.art.model_id, target_stream=sid, status="OK",
                asof=asof, d=q.d, h=q.h, warnings=[],
                last_target_event_time=last.close_time, reference_price=ref,
                weights=[1.0], loc=[0.004 if member.art.model_id.startswith("child") else 0.0],
                scale=[0.04])
            result.append(SimpleNamespace(status="OK", forecast=f, extra_warnings=[]))
        return result

    monkeypatch.setattr(api, "predict", fake_predict)
    sid = sids[0]
    sd = store.data(sid)
    def anchors(indices):
        return [{"target_stream": sid, "asof": int(sd.available[j]), "d": 0, "h": 1}
                for j in indices]
    old, new = anchors([65, 75, 85]), anchors([367, 377, 387])
    cutoff = int(sd.available[-1])
    return manifest, store, sid, sd, old, new, cutoff, calls


def test_genuine_store_labels_are_mature_and_asof_normalized(fixture):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    out = S.build_shadow_rows(manifest, store, old, eval_cutoff=cutoff,
                              lookback=8, max_rows=5)
    assert len(out) == 3 and len(calls) == 3 * 6
    for a, row in zip(old, out):
        k = store.visible_count(sid, a["asof"]) - 1
        assert row["y"] == pytest.approx(np.log(sd.ohlcv[k + 1, 3] / sd.ohlcv[k, 3]))
        assert row["label_available_at"] == int(sd.available[k + 1])
        assert row["source_data_version"] == store.data_version
        assert row["evidence_mode"] == "retrospective_shadow"
        assert row["normalizer"] > 0 and np.isfinite(row["normalizer"])
        assert [p["model_id"] for p in row["parent"]] == ["seed0", "seed1", "seed2"]
        assert [p["model_id"] for p in row["child"]] == ["child0", "child1", "child2"]


def test_end_to_end_store_gate_writes_source_provenance_without_promotion(fixture):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    result = latvora.validate_ensemble_from_store(
        manifest, store, old_anchors=old, new_anchors=new,
        eval_cutoff=cutoff, lookback=8, max_rows=8,
        min_blocks=3, block_days=7)
    assert result["decision"] in ("accepted", "rejected", "inconclusive")
    assert not result["promoted"] and not result["validated"] and not result["provenance_verified"]
    assert result["evidence_mode"] == "retrospective_shadow"
    assert result["source_data_version"] == store.data_version
    disk = json.loads((manifest.parent / "ensemble_validation.json").read_text(encoding="utf-8"))
    assert disk["evidence_mode"] == "retrospective_shadow"
    assert disk["source_data_version"] == store.data_version
    assert disk["old"]["rows"] == disk["new"]["rows"] == 3
    assert len(calls) == 6 * 6  # 6 as-of batches, 3 parents + 3 children


def test_unmatured_label_or_future_window_is_fail_closed(fixture):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    with pytest.raises(seed_update.SeedUpdateError, match="outcome not mature"):
        S.build_shadow_rows(manifest, store, [new[0]], eval_cutoff=new[0]["asof"],
                            lookback=8)
    with pytest.raises(seed_update.SeedUpdateError, match="incomplete past or future"):
        last = {"target_stream": sid, "asof": int(sd.available[-1]), "d": 0, "h": 1}
        S.build_shadow_rows(manifest, store, [last], eval_cutoff=cutoff,
                            lookback=8)


def test_target_revision_is_refused_until_vintage_aware_ledger_available(fixture):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    # Test the safety guard without making a mutation in the live user's data.
    altered = copy.copy(store)
    altered._sd = dict(store._sd)
    altered._sd[sid] = copy.copy(sd)
    altered._sd[sid].has_revisions = True
    with pytest.raises(seed_update.SeedUpdateError, match="revisions"):
        S.build_shadow_rows(manifest, altered, [old[0]], eval_cutoff=cutoff,
                            lookback=8)


def test_duplicate_anchor_and_incomplete_source_gates(fixture, monkeypatch):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    with pytest.raises(seed_update.SeedUpdateError, match="duplicate shadow anchor"):
        S.build_shadow_rows(manifest, store, old[:1] * 2, eval_cutoff=cutoff, lookback=8)
    with pytest.raises(seed_update.SeedUpdateError, match="at most"):
        S.validate_ensemble_from_store(manifest, store, old_anchors=old, new_anchors=new,
                                       eval_cutoff=cutoff, lookback=8, max_rows=5)
    original = api.predict

    def missing_source(*args, **kwargs):
        v = original(*args, **kwargs)
        v[0].forecast.warnings = ["SOURCE_MISSING"]
        return v
    monkeypatch.setattr(api, "predict", missing_source)
    with pytest.raises(seed_update.SeedUpdateError, match="finer data"):
        S.build_shadow_rows(manifest, store, old[:1], eval_cutoff=cutoff, lookback=8)


@pytest.mark.parametrize("pit", [False, True])
def test_native_trained_seed_models_produce_mature_shadow_rows(api_world, tmp_path, pit):
    """Real trained tiny neural .rmf members + native as-of inference (no mocks)."""
    from rmf import artifact as art
    from rmf.artifact import KIND_NET, save_artifact, schema_key_of, v2_fields_of

    root, store, truth, arts = api_world
    pairs, entries, updated = [], [], []
    for i, source in enumerate((arts["self"], arts["self23"])):
        if pit:
            from test_pit_pool import _with_map
            source = _with_map(source, tmp_path / f"pit{i}.rmf", .3 if i == 0 else .5)
        parent = art.load_artifact(source)
        child_path = tmp_path / f"child_{i}" / "model.rmf"
        child_id = save_artifact(
            child_path, kind=KIND_NET, tensors=parent.tensors,
            configs=parent.configs, scope=parent.scope, calibration=parent.calibration,
            parent_model_id=parent.model_id, update_kind="incremental",
            schema=schema_key_of(parent), v2=v2_fields_of(parent))
        entries.append({"path": str(source), "model_id": parent.model_id,
                        "sha256": art.file_sha256(source)})
        updated.append({"index": i, "outcome": "updated",
                        "artifact_path": str(child_path), "child_model_id": child_id,
                        "child_sha256": art.file_sha256(child_path)})
        pairs.append((parent.model_id, child_id))
    manifest = tmp_path / "seed_update.json"
    manifest.write_text(json.dumps({
        "schema": seed_update.SCHEMA, "state": "candidate_needs_independent_validation",
        "validated": False, "promoted": False, "parents": entries, "members": updated,
        "request": {"new_start": "2015-10-01T00:00:00+00:00",
                    "new_end": "2015-11-01T00:00:00+00:00",
                    "old_eval_start": "2015-09-01T00:00:00+00:00",
                    "old_eval_end": "2015-10-01T00:00:00+00:00"}
    }), encoding="utf-8")
    sid = truth["sids"][0]
    sd = store.data(sid)
    asof = int(sd.available[305])
    assert asof < int(sd.available[-1])
    rows = S.build_shadow_rows(
        manifest, store, [{"target_stream": sid, "asof": asof, "d": 0, "h": 1}],
        eval_cutoff=int(sd.available[309]), lookback=8, context=[],
        stable_cpu=True, device="cpu")
    assert len(rows) == 1
    r = rows[0]
    assert r["asof"] == asof and r["label_available_at"] == int(sd.available[306])
    assert r["source_data_version"] == store.data_version
    assert [item["model_id"] for item in r["parent"]] == [p for p, _ in pairs]
    assert [item["model_id"] for item in r["child"]] == [c for _, c in pairs]
    if not pit:
        assert r["parent"][0]["loc"] == pytest.approx(r["child"][0]["loc"], abs=1e-9)
        return
    from rmf.ensemble_gate import _score_side
    from rmf import api
    assert "pit_pool" in r["parent"][0] and "weights" in r["parent"][1]
    forecast = api.predict([entry["path"] for entry in entries], store, [sid], [], asof=asof,
                           issued_at=asof, queries=[api.Query(0,1)], device="cpu", stable_cpu=True)[0].forecast
    ref = float(forecast.pit_pool.crps([r["y"]])[0])
    for side, ids in (("parent", [p for p,_ in pairs]), ("child", [c for _,c in pairs])):
        assert _score_side(r,ids,side,r["y"],()) == pytest.approx(ref, abs=1e-10)
    r["parent"][0]["weights"] = [1.]
    with pytest.raises(seed_update.SeedUpdateError):
        _score_side(r,[p for p,_ in pairs],"parent",r["y"],())
    del r["parent"][0]["weights"]
    r["parent"][0]["pit_pool"]["members"][0]["pit_g"] = [0.,2.,1.]
    with pytest.raises(seed_update.SeedUpdateError):
        _score_side(r,[p for p,_ in pairs],"parent",r["y"],())


def test_verified_disk_store_and_checksum_mismatch(fixture, tmp_path):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    directory = tmp_path / "stored"
    store.save(directory)
    rows = S.build_shadow_rows(manifest, directory, old[:1], eval_cutoff=cutoff,
                               lookback=8)
    assert rows[0]["source_data_version"] == store.data_version
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    meta["data_version"] = "0" * 64
    (directory / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="data_version"):
        S.build_shadow_rows(manifest, directory, old[:1], eval_cutoff=cutoff, lookback=8)


def test_future_outcome_change_does_not_change_asof_forecast(fixture):
    manifest, store, sid, sd, old, new, cutoff, calls = fixture
    before = S.build_shadow_rows(manifest, store, old[:1], eval_cutoff=cutoff, lookback=8)[0]
    asof = old[0]["asof"]
    k = store.visible_count(sid, asof) - 1
    modified = copy.copy(store)
    modified._sd = dict(store._sd)
    changed = copy.copy(sd)
    changed.ohlcv = sd.ohlcv.copy()
    changed.ohlcv[k + 1, 3] *= 1.07  # outcome only, unavailable to the as-of model
    modified._sd[sid] = changed
    modified._data_version = None
    after = S.build_shadow_rows(manifest, modified, old[:1], eval_cutoff=cutoff, lookback=8)[0]
    assert before["y"] != after["y"]
    assert before["normalizer"] == after["normalizer"]
    assert before["parent"] == after["parent"]
    assert before["child"] == after["child"]
    assert before["source_data_version"] != after["source_data_version"]
