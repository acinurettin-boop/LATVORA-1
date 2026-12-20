"""Fast real-artifact multi-resolution final candidate tests (no training)."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from rmf import bundle as B
from rmf import multires_final as M
from rmf.artifact import KIND_NET, CORE_VERSION, load_artifact, save_artifact


def _art(path, *, bar, seed, rel=False, parent_id=None, status="admitted", max_h=300):
    scope = {"supported": [{"target_bar_seconds": float(bar), "history_bars": 64,
                            "dh": [[0, 1], [0, max_h]],
                            "context_contract": f"ctx-v1:{bar:g};pair=anchor-v1"}],
             "validated": [],
             "dh_range": {"delays": [0, 1], "h_min": 1, "h_max": max_h},
             "scope_mode": "range"}
    c = {"net": {"mode": "relational" if rel else "self", "rel": "xs" if rel else "none"},
         "data": {"history_bars": 64}, "feature": {}, "label": {"horizon_clock": "target_bars"},
         "panel": {"name": "p", "bar_seconds": bar}}
    v2 = {"cat_vocab": {}, "feature_schema": {"features": [], "query_scalars": []},
          "basis_version": "fourier-v1", "core_version": CORE_VERSION,
          "variant": "REL" if rel else "SELF",
          "base_model_id": parent_id if rel else None,
          "predict_limits": {"max_age_bars": 2.0, "max_store_age_bars": 2.0}}
    meta = {"rel_acceptance": {"version": "rel-acceptance/1", "source": "stage_c",
                               "inferred": False, "markets": {"24x7": {"status": status}}}} if rel else {}
    tensors = {"w": np.array([float(seed), float(bar), float(rel)], dtype=np.float32)}
    if rel:
        tensors["xs.B"] = np.full((2, 2), 0.02 if status == "admitted" else 0.0, dtype=np.float32)
    return save_artifact(path, kind=KIND_NET,
                         tensors=tensors,
                         configs=c, scope=scope, calibration={"method": "none"}, meta=meta,
                         parent_model_id=parent_id, update_kind="stage_c" if rel else "train",
                         schema="v2", v2=v2)


@pytest.fixture
def world(tmp_path):
    stages = []
    for name,bar,max_h,rel_status in [("1m",60,1440,"admitted"),
                                       ("5m",300,288,"rejected"),
                                       ("1d",86400,21,"admitted")]:
        base = tmp_path / name
        pairs = []
        for seed in (11,23,47):
            sp = base / f"s{seed}" / "self" / "model.rmf"
            rp = base / f"s{seed}" / "rel" / "model.rmf"
            pid = _art(sp,bar=bar,seed=seed,max_h=max_h)
            _art(rp,bar=bar,seed=seed,max_h=max_h,
                 rel=True,parent_id=pid,status=rel_status)
            pairs.append((sp,rp))
        stages.append({"id":name, "self":[str(s) for s,_ in pairs],
                       "rel":[str(r) for _,r in pairs]})
    return stages, tmp_path


def test_native_three_seed_horizon_router_and_self_fallback(world):
    stages, root = world
    candidate = root / "final_candidate.json"
    report = M.make_multires_final(stages,candidate)
    assert report["model_kind"] == "routed_multi_resolution_seed_ensemble"
    assert report["resolutions"] == ["1m","5m","1d"]
    assert [s["variant"] for s in report["stages"]] == ["REL","SELF","REL"]
    assert not report["promoted"] and not report["quality_validated"]
    route = report["routing"]
    assert route[0]["h_min_seconds"] == 60
    assert route[0]["h_max_seconds"] == 86400
    assert route[1]["h_min_seconds"] == 300
    assert route[1]["h_max_seconds"] == 86400
    assert route[2]["h_min_seconds"] == 86400
    b = B.load_bundle(candidate,verify=True)
    assert len(b.members) == 3 and report["bundle_id"] == b.bundle_id
    assert b.pool_rule == B.COARSEST_NATIVE_RULE
    assert [m.bar_seconds for m in b.members if m.routed(86400)] == [60, 300, 86400]
    assert all(len(m.paths)==3 for m in b.members)
    assert [str(load_artifact(m.paths[0]).variant) for m in b.members] == ["REL","SELF","REL"]
    assert B.inspect_bundle(candidate)["ok"]


def test_reordered_input_produces_identical_identity_not_a_new_training(world):
    stages,root=world
    first = M.make_multires_final(stages,root/"one.json")
    other = M.make_multires_final(list(reversed(stages)),root/"two.json")
    assert first["bundle_id"] == other["bundle_id"]
    assert first["routing"] == other["routing"]


def test_four_hour_stage_routes_at_its_physical_duration(world):
    stages, root = world
    self_paths, rel_paths = [], []
    for seed in (11, 23, 47):
        own = root / "4h" / f"s{seed}" / "self" / "model.rmf"
        relation = root / "4h" / f"s{seed}" / "rel" / "model.rmf"
        parent = _art(own, bar=14400, seed=seed, max_h=6)
        _art(relation, bar=14400, seed=seed, rel=True, parent_id=parent, max_h=6)
        self_paths.append(str(own))
        rel_paths.append(str(relation))
    stages.append({"id": "4h", "self": self_paths, "rel": rel_paths})
    candidate = root / "with_four_hours.json"
    report = M.make_multires_final(stages, candidate)
    assert report["resolutions"] == ["1m", "5m", "4h", "1d"]
    entry = report["routing"][2]
    assert entry["h_min_seconds"] == 14400 and entry["h_max_seconds"] == 86400
    assert not report["promoted"]
    bundle = B.load_bundle(candidate, verify=True)
    assert len(bundle.members[2].paths) == 3 and bundle.members[2].routed(3 * 14400)


def test_tampered_rel_lineage_or_member_cannot_pass(world):
    stages,root=world
    rel = Path(stages[1]["rel"][1])
    rel.write_bytes(rel.read_bytes()+b"corrupt")
    with pytest.raises(Exception, match="digest|integrity|hash|trailer|checksum|corrupt"):
        M.make_multires_final(stages,root/"invalid.json")
    assert not (root/"invalid.json").exists()


def test_gap_in_native_range_fails_before_a_manifest_is_written(world):
    stages,root=world
    fake = deepcopy(stages)
    # The 1m seed cannot serve the next stage's 5-minute threshold.
    for i, seed in enumerate((11, 23, 47)):
        # Create a whole new stage, not a mutation of any immutable artifact.
        narrow_parent=root/"narrow"/f"s{seed}"/"self"/"model.rmf"
        narrow_rel=root/"narrow"/f"s{seed}"/"rel"/"model.rmf"
        mid=_art(narrow_parent,bar=60,seed=seed,max_h=3)
        _art(narrow_rel,bar=60,seed=seed,max_h=3,rel=True,parent_id=mid)
        fake[0]["self"][i] = str(narrow_parent)
        fake[0]["rel"][i] = str(narrow_rel)
    with pytest.raises(M.MultiResolutionFinalError,match="gap"):
        M.make_multires_final(fake,root/"gap.json")
    assert not (root/"gap.json").exists()


def test_incompatible_rel_parent_fails_before_manifest(world):
    stages,root=world
    fake=deepcopy(stages)
    rel=root/"wrong"/"rel"/"model.rmf"
    _art(rel,bar=300,seed=23,max_h=288,rel=True,parent_id="wrong-parent")
    fake[1]["rel"][1]=str(rel)
    with pytest.raises(M.MultiResolutionFinalError,match="lineage"):
        M.make_multires_final(fake,root/"wrong.json")
    assert not (root/"wrong.json").exists()


def test_rel_artifacts_cannot_be_used_as_the_self_fallback(world):
    stages, root = world
    stage = stages[0]
    stage["self"] = stage["rel"]
    stage["rel"] = []
    for seed, parent in zip((11, 23, 47), stage["self"]):
        rel = root / f"second_rel_{seed}.rmf"
        _art(rel, bar=60, seed=seed, max_h=1440, rel=True, status="rejected",
             parent_id=load_artifact(parent).model_id)
        stage["rel"].append(rel)
    out = root / "bad_fallback.json"
    with pytest.raises(M.MultiResolutionFinalError, match="SELF seeds"):
        M.make_multires_final(stages, out)
    assert not out.exists()


# ---- jointly trained XS REL seeds (the Full Hybrid default: train.rel_stage = "joint", no SELF parent) ----------
def _joint(path, *, bar, seed, max_h, loading=0.02, rel_stage="joint"):
    scope = {"supported": [{"target_bar_seconds": float(bar), "history_bars": 64,
                            "dh": [[0, 1], [0, max_h]],
                            "context_contract": f"ctx-v1:{bar:g};pair=anchor-v1"}],
             "validated": [],
             "dh_range": {"delays": [0, 1], "h_min": 1, "h_max": max_h},
             "scope_mode": "range"}
    c = {"net": {"mode": "relational", "rel": "xs"}, "train": {"rel_stage": rel_stage},
         "data": {"history_bars": 64}, "feature": {}, "label": {"horizon_clock": "target_bars"},
         "panel": {"name": "p", "bar_seconds": bar}}
    v2 = {"cat_vocab": {}, "feature_schema": {"features": [], "query_scalars": []},
          "basis_version": "fourier-v1", "core_version": CORE_VERSION, "variant": "REL", "base_model_id": None,
          "predict_limits": {"max_age_bars": 2.0, "max_store_age_bars": 2.0}}
    tensors = {"w": np.array([float(seed), float(bar), 2.0], dtype=np.float32),
               "xs.B": np.full((2, 2), loading, dtype=np.float32)}
    return save_artifact(path, kind=KIND_NET, tensors=tensors, configs=c, scope=scope, calibration={"method": "none"},
                         meta={"fold": "joint", "seed": seed}, parent_model_id=None, update_kind="train",
                         schema="v2", v2=v2)


def _joint_stage(root, name, bar, max_h, **kw):
    paths = []
    for seed in (11, 23, 47):
        path = root / name / f"j{seed}" / "rel" / "model.rmf"
        _joint(path, bar=bar, seed=seed, max_h=max_h, **kw)
        paths.append(str(path))
    return paths


def test_a_jointly_trained_rel_stage_is_rel_without_self_seeds(world):
    stages, root = world
    stages[1] = {"id": "5m", "rel": _joint_stage(root, "5m-joint", 300, 288)}          # no "self" key at all
    report = M.make_multires_final(stages, root / "joint.json")
    assert [s["variant"] for s in report["stages"]] == ["REL", "REL", "REL"]
    assert [s["rel_route"] for s in report["stages"]] == ["stage_c", "joint", "stage_c"]
    assert report["stages"][1]["rel_admitted"] is True
    b = B.load_bundle(root / "joint.json", verify=True)
    assert [str(load_artifact(m.paths[0]).variant) for m in b.members] == ["REL", "REL", "REL"]
    assert [load_artifact(p).configs["train"]["rel_stage"] for p in b.members[1].paths] == ["joint"] * 3
    assert report["routing"][1] == {"bar_seconds": 300.0, "h_min_seconds": 300.0, "h_max_seconds": 86400.0}


def test_a_joint_stage_keeps_rel_when_self_seeds_are_given(world):
    stages, root = world
    stages[1]["rel"] = _joint_stage(root, "5m-joint", 300, 288)                       # SELF seeds of the stage stay
    report = M.make_multires_final(stages, root / "joint_self.json")
    assert report["stages"][1]["variant"] == "REL" and report["stages"][1]["rel_route"] == "joint"
    assert all("j" in Path(p).parent.parent.name for p in report["stages"][1]["artifact_paths"])


def test_joint_rel_stages_are_refused_when_invalid(world):
    stages, root = world
    cases = {
        "mixes jointly trained and Stage-C": lambda: [*_joint_stage(root, "m1", 300, 288)[:2], stages[1]["rel"][2]],
        "no active relational loading": lambda: _joint_stage(root, "m2", 300, 288, loading=0.0),
    }
    for message, rel in cases.items():
        bad = deepcopy(stages)
        bad[1] = {"id": "5m", "rel": rel()}
        out = root / f"bad_{len(message)}.json"
        with pytest.raises(M.MultiResolutionFinalError, match=message):
            M.make_multires_final(bad, out)
        assert not out.exists()
    # a parentless REL that is not jointly trained is still a broken lineage, not a joint stage
    bad = deepcopy(stages)
    bad[1]["rel"] = _joint_stage(root, "m3", 300, 288, rel_stage="frozen")
    with pytest.raises(M.MultiResolutionFinalError, match="lineage"):
        M.make_multires_final(bad, root / "bad_lineage.json")
    # the same artifact three times is not three seeds
    one = _joint_stage(root, "m4", 300, 288)[0]
    bad = deepcopy(stages)
    copies = []
    for i in range(3):
        q = root / "m4" / f"copy{i}" / "model.rmf"
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(Path(one).read_bytes())
        copies.append(str(q))
    bad[1] = {"id": "5m", "rel": copies}
    with pytest.raises(M.MultiResolutionFinalError, match="independent"):
        M.make_multires_final(bad, root / "bad_copies.json")
