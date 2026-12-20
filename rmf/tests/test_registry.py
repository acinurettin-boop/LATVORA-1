"""Model registry (rmf/registry.py).  Hand-made artifacts (the
registry reads identity and integrity only, it never runs a model); a simulated clock; no training."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from rmf.artifact import file_sha256, load_artifact, make_scope, save_artifact
from rmf.bundle import make_bundle
from rmf.registry import (LOG_NAME, REGISTRY_SCHEMA, STATE_NAME, STATUS_CANDIDATE, STATUS_CHAMPION, STATUS_RETIRED, Registry,
                          RegistryError, slot_key)

HOUR, M15 = 3600.0, 900.0


class Clock:
    def __init__(self, now=1_700_000_000 * 10**9):
        self.now = int(now)

    def __call__(self):
        self.now += 10**9                    # one second per reading: every record gets its own time
        return self.now


def _art(path, seed, *, bar=HOUR, mode="self", parent=None, update_kind="train"):
    scope = make_scope(target_bar_seconds=bar, history_bars=8, dh=[[0, 1], [0, 4]],
                       context_contract=f"ctx-v1:{bar:g};pair=anchor-v1", train_span=[0, 1], selection_span=[1, 2],
                       available_from=None, seen_economic_ids=["X"], data_version="dv", versions={"code": "0.1.0"})
    configs = {"net": {"mode": mode}, "panel": {}, "data": {}, "feature": {}, "label": {}}
    mid = save_artifact(path, kind="net", tensors={"w": np.full(4, seed, dtype=np.float32)}, configs=configs, scope=scope,
                        calibration={"method": "none"}, meta={"seed": seed}, parent_model_id=parent, update_kind=update_kind)
    return mid


@pytest.fixture
def arts(tmp_path):
    """Three hourly SELF artifacts (a, b = an update child of a, c), one 15-minute SELF, one hourly REL."""
    d = tmp_path / "arts"
    out = {}
    out["a"] = (d / "a.rmf", _art(d / "a.rmf", 1))
    out["b"] = (d / "b.rmf", _art(d / "b.rmf", 2, parent=out["a"][1], update_kind="update"))
    out["c"] = (d / "c.rmf", _art(d / "c.rmf", 3))
    out["m"] = (d / "m.rmf", _art(d / "m.rmf", 4, bar=M15))
    out["r"] = (d / "r.rmf", _art(d / "r.rmf", 5, mode="relational"))
    return out


@pytest.fixture
def reg(tmp_path):
    return Registry(tmp_path / "registry", clock=Clock())


def _log_bytes(reg) -> bytes:
    return reg.log_path.read_bytes() if reg.log_path.exists() else b""


# ----------------------------------------------------------------------------------------------------- register
def test_the_location_is_explicit_and_an_empty_registry_reads_as_empty(tmp_path):
    assert inspect.signature(Registry.__init__).parameters["root"].default is inspect.Parameter.empty
    for bad in (None, ""):
        with pytest.raises(RegistryError):
            Registry(bad)
    reg = Registry(tmp_path / "nowhere" / "registry")
    assert reg.entries() == [] and reg.log() == [] and reg.champions() == {} and reg.current("SELF", HOUR) is None
    assert not (tmp_path / "nowhere").exists()                       # reading creates nothing
    assert slot_key(3600) == slot_key(3600.0) == slot_key("3600") == "3600" and slot_key("bundle") == "bundle"
    for bad in ("hourly", -1, 0, None):
        with pytest.raises(RegistryError):
            slot_key(bad)


def test_register_records_a_candidate_and_never_moves_a_pointer(reg, arts):
    path, mid = arts["a"]
    e = reg.register(path, actor="trainer", note="first")
    assert e["id"] == mid and e["kind"] == "artifact" and e["status"] == STATUS_CANDIDATE
    assert e["variant"] == "SELF" and e["slot"] == "3600" and e["bar_seconds"] == HOUR
    assert e["sha256"] == file_sha256(path) and e["path"] == str(path.resolve()) and e["code_version"] == "0.1.0"
    assert e["parent_model_id"] is None and e["update_kind"] == "train" and e["registered_by"] == "trainer"
    assert e["registered_seq"] == 0 and e["registered_at_ns"] > 0 and e["registered_at"].startswith("2023-")
    assert "core_version" in e and e["members"] is None
    child = reg.register(arts["b"][0])
    assert child["parent_model_id"] == mid and child["update_kind"] == "update" and child["registered_seq"] == 1
    for k in ("c", "m", "r"):
        reg.register(arts[k][0])
    assert reg.entry(arts["r"][1])["variant"] == "REL" and reg.entry(arts["m"][1])["slot"] == "900"
    # nothing is promoted automatically, however many artifacts are registered
    assert reg.champions() == {} and all(e["status"] == STATUS_CANDIDATE for e in reg.entries())
    assert reg.current("SELF", HOUR) is None and reg.current("SELF", M15) is None and reg.current("REL", HOUR) is None
    assert [e["id"] for e in reg.entries()] == [arts[k][1] for k in "abcmr"]
    log = reg.log()
    assert [r["action"] for r in log] == ["register"] * 5 and [r["seq"] for r in log] == list(range(5))
    assert log[0]["actor"] == "trainer" and log[0]["reason"] == "first" and log[0]["entry"]["id"] == mid
    # the same file again: the existing entry, nothing written
    before = _log_bytes(reg)
    again = reg.register(path)
    assert again["id"] == mid and again["registered_seq"] == 0 and _log_bytes(reg) == before
    # a second registry object on the same directory sees the same state
    assert [e["id"] for e in Registry(reg.root).entries()] == [e["id"] for e in reg.entries()]


def test_register_refuses_what_is_not_an_intact_artifact_or_bundle(reg, arts, tmp_path):
    path, mid = arts["a"]
    with pytest.raises(RegistryError, match="no such file"):
        reg.register(tmp_path / "missing.rmf")
    junk = tmp_path / "junk.rmf"
    junk.write_text("{\"hello\": 1}", encoding="utf-8")
    with pytest.raises(RegistryError):
        reg.register(junk)
    broken = tmp_path / "broken.rmf"
    raw = bytearray(path.read_bytes())
    raw[-40] ^= 1                                                     # a flipped tensor bit: the integrity digest fails
    broken.write_bytes(bytes(raw))
    with pytest.raises(RegistryError, match="integrity"):
        reg.register(broken)
    with pytest.raises(RegistryError, match="variant"):               # a variant label, when given, is a real string
        reg.register(path, variant="")
    assert reg.entries() == [] and not reg.log_path.exists()
    # an explicit variant label is used when given
    assert reg.register(path, variant="SELF-2026Q4")["variant"] == "SELF-2026Q4"
    with pytest.raises(RegistryError, match="already registered"):
        reg.register(path, variant="OTHER")
    # the same model id in a file with other bytes (written again: another creation time) is refused: an id = one file
    twin = tmp_path / "twin.rmf"
    assert _art(twin, 1) == mid and file_sha256(twin) != file_sha256(path)
    before = _log_bytes(reg)
    with pytest.raises(RegistryError, match="already registered"):
        reg.register(twin, variant="SELF-2026Q4")
    assert _log_bytes(reg) == before


# ----------------------------------------------------------------------------------------------------- promote / rollback
def test_promote_and_rollback_move_the_pointer_and_only_append_to_the_log(reg, arts):
    a, b, c, m, r = (arts[k][1] for k in "abcmr")
    for k in "abcmr":
        reg.register(arts[k][0])
    snapshots = [_log_bytes(reg)]

    def step(fn, *args):
        out = fn(*args)
        now = _log_bytes(reg)
        assert now.startswith(snapshots[-1]) and now.count(b"\n") == snapshots[-1].count(b"\n") + 1   # exactly one new line
        snapshots.append(now)
        return out

    e = step(reg.promote, a, "owner", "first release")
    assert e["id"] == a and e["status"] == STATUS_CHAMPION and reg.current("SELF", HOUR)["id"] == a
    assert reg.current("SELF", 3600)["status"] == STATUS_CHAMPION and reg.current("SELF", M15) is None
    assert reg.current("REL", HOUR) is None and reg.current("SELF", "bundle") is None
    step(reg.promote, b, "owner", "update passed the gate")
    assert reg.current("SELF", HOUR)["id"] == b
    assert [reg.entry(x)["status"] for x in (a, b, c)] == [STATUS_RETIRED, STATUS_CHAMPION, STATUS_CANDIDATE]
    # other slots and variants have their own pointers
    step(reg.promote, m, "owner", "15-minute member")
    step(reg.promote, r, "owner", "relational variant")
    assert reg.champions() == {"SELF": {"3600": b, "900": m}, "REL": {"3600": r}}
    # rollback = the pointer goes back to an earlier registered artifact; the file is untouched
    digest = file_sha256(arts["a"][0])
    e = step(reg.rollback, a, "owner", "regression in live coverage")
    assert e["id"] == a and reg.current("SELF", HOUR)["id"] == a and file_sha256(arts["a"][0]) == digest
    assert [reg.entry(x)["status"] for x in (a, b, c)] == [STATUS_CHAMPION, STATUS_RETIRED, STATUS_CANDIDATE]
    assert reg.champions()["SELF"]["900"] == m and reg.champions()["REL"]["3600"] == r
    # forward again is a promotion, not a rollback
    with pytest.raises(RegistryError, match="promotion"):
        reg.rollback(b, "owner", "x")
    with pytest.raises(RegistryError, match="promotion"):
        reg.rollback(c, "owner", "x")
    step(reg.promote, c, "owner", "retrained")
    step(reg.rollback, b, "owner", "c failed")                       # back to any earlier registered artifact
    assert reg.current("SELF", HOUR)["id"] == b
    log = reg.log()
    moves = [(x["action"], x["id"], x["previous"], x["actor"], x["reason"], x["was_champion"]) for x in log[5:]]
    assert moves == [("promote", a, None, "owner", "first release", False),
                     ("promote", b, a, "owner", "update passed the gate", False),
                     ("promote", m, None, "owner", "15-minute member", False),
                     ("promote", r, None, "owner", "relational variant", False),
                     ("rollback", a, b, "owner", "regression in live coverage", True),
                     ("promote", c, a, "owner", "retrained", False),
                     ("rollback", b, c, "owner", "c failed", True)]
    assert [x["seq"] for x in log] == list(range(12)) and all(x["variant"] == "SELF" and x["slot"] == "3600"
                                                               for x in log[5:] if x["id"] in (a, b, c))
    assert [x["at_ns"] for x in log] == sorted(x["at_ns"] for x in log) and len({x["at_ns"] for x in log}) == 12
    assert [(x["action"], x["id"]) for x in reg.history("SELF", HOUR)] == [
        ("promote", a), ("promote", b), ("rollback", a), ("promote", c), ("rollback", b)]
    assert [x["id"] for x in reg.history("REL", HOUR)] == [r] and reg.history("SELF", "bundle") == []
    # the snapshot file is the replayed state (derived; the log is the registry)
    snap = json.loads(reg.state_path.read_text(encoding="utf-8"))
    assert snap["schema"] == REGISTRY_SCHEMA and snap["champions"] == reg.champions() and snap["log_records"] == 12
    assert {k: v["status"] for k, v in snap["entries"].items()} == {e["id"]: e["status"] for e in reg.entries()}
    reg.state_path.unlink()
    assert reg.current("SELF", HOUR)["id"] == b                      # nothing depends on the snapshot
    assert sorted(p.name for p in reg.root.iterdir()) == [".registry.lock", LOG_NAME]
    reg.register(arts["a"][0])                                       # a no-op writes nothing, also no snapshot
    assert sorted(p.name for p in reg.root.iterdir()) == [".registry.lock", LOG_NAME]


def test_refusals_leave_the_registry_unchanged(reg, arts):
    a, b, c, m = (arts[k][1] for k in "abcm")
    reg.register(arts["a"][0])
    reg.register(arts["b"][0])
    reg.register(arts["m"][0])

    def refused(fn, *args, match=None):
        before, champs = _log_bytes(reg), reg.champions()
        with pytest.raises(RegistryError, match=match):
            fn(*args)
        assert _log_bytes(reg) == before and reg.champions() == champs

    refused(reg.promote, c, "owner", "x", match="not registered")                    # never registered
    refused(reg.promote, "0" * 64, "owner", "x", match="not registered")
    refused(reg.rollback, c, "owner", "x", match="not registered")
    for actor, reason in (("", "x"), ("owner", ""), ("  ", "x"), (None, "x"), ("owner", None)):
        refused(reg.promote, a, actor, reason, match="non-empty")
    refused(reg.rollback, a, "owner", "x", match="no champion")                       # nothing to roll back from
    reg.promote(b, "owner", "go")
    refused(reg.promote, b, "owner", "again", match="already is the champion")
    refused(reg.rollback, b, "owner", "x", match="already is the champion")
    refused(reg.rollback, m, "owner", "x", match="no champion")                       # the 15-minute slot is another pointer
    # an artifact whose bytes changed after registration can be neither promoted nor rolled back to
    path = arts["a"][0]
    good = path.read_bytes()
    raw = bytearray(good)
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))
    refused(reg.rollback, a, "owner", "x", match="digest")
    refused(reg.promote, a, "owner", "x", match="digest")
    refused(reg.verify, a, match="digest")
    path.unlink()
    refused(reg.rollback, a, "owner", "x", match="missing")
    path.write_bytes(good)                                                            # the registered bytes are back
    assert reg.verify(a)["id"] == a and reg.rollback(a, "owner", "restored")["status"] == STATUS_CHAMPION
    # (a was registered before b but never was champion: a valid rollback target, and the log says so)
    assert reg.log()[-1]["action"] == "rollback" and reg.log()[-1]["was_champion"] is False
    # the champion's own file: current() reports the pointer; verify=True refuses a changed file
    path.write_bytes(bytes(raw))
    assert reg.current("SELF", HOUR)["id"] == a
    with pytest.raises(RegistryError, match="digest"):
        reg.current("SELF", HOUR, verify=True)
    refused(reg.verify, "f" * 64, match="not registered")


# ----------------------------------------------------------------------------------------------------- bundles
def test_a_bundle_is_registered_and_promoted_in_its_own_slot(reg, arts, tmp_path):
    a, m = arts["a"][1], arts["m"][1]
    man = tmp_path / "bundle.rmf"
    bid = make_bundle([arts["a"][0], arts["m"][0]], man)
    e = reg.register(man)
    assert e["id"] == bid and e["kind"] == "bundle" and e["slot"] == "bundle" and e["variant"] == "SELF"
    assert e["bar_seconds"] is None and e["core_version"] == "latvora-core/1" and e["sha256"] == file_sha256(man)
    assert [(x["bar_seconds"], x["model_id"]) for x in e["members"]] == [(M15, m), (HOUR, a)]
    assert all(x["sha256"] == file_sha256(x["path"]) for x in e["members"])
    assert reg.current("SELF", "bundle") is None and reg.current("SELF", HOUR) is None    # members are not registered by it
    reg.register(arts["a"][0])
    reg.promote(a, "owner", "member")
    assert reg.current("SELF", "bundle") is None                                          # ... nor promoted with them
    assert reg.promote(bid, "owner", "release 1.0")["status"] == STATUS_CHAMPION
    assert reg.current("SELF", "bundle")["id"] == bid and reg.current("SELF", HOUR)["id"] == a
    # a second bundle (other routing = other id), then back
    man2 = tmp_path / "bundle2.rmf"
    bid2 = make_bundle([arts["a"][0], arts["m"][0]], man2,
                       routing=[{"bar_seconds": HOUR, "h_min_seconds": HOUR, "h_max_seconds": HOUR}])
    assert bid2 != bid and reg.register(man2)["id"] == bid2
    reg.promote(bid2, "owner", "narrower routing")
    assert reg.rollback(bid, "owner", "back")["id"] == bid == reg.current("SELF", "bundle", verify=True)["id"]
    # a mixed bundle states no variant: the caller names it
    mixed = tmp_path / "mixed.rmf"
    make_bundle([arts["r"][0], arts["m"][0]], mixed)
    with pytest.raises(RegistryError, match="variant"):
        reg.register(mixed)
    assert reg.register(mixed, variant="MIXED")["variant"] == "MIXED"
    # a member file that changed makes the bundle unpromotable (and unregistrable)
    mpath = arts["m"][0]
    raw = bytearray(mpath.read_bytes())
    raw[-1] ^= 1
    mpath.write_bytes(bytes(raw))
    before = _log_bytes(reg)
    with pytest.raises(RegistryError, match="digest"):
        reg.promote(bid2, "owner", "x")
    with pytest.raises(RegistryError, match="digest"):
        reg.current("SELF", "bundle", verify=True)
    man3 = tmp_path / "bundle3.rmf"
    man3.write_text(man.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(RegistryError):
        Registry(tmp_path / "other").register(man3)
    assert _log_bytes(reg) == before and reg.current("SELF", "bundle")["id"] == bid


# ----------------------------------------------------------------------------------------------------- log integrity
def test_an_edited_log_is_detected(reg, arts):
    a, b = arts["a"][1], arts["b"][1]
    reg.register(arts["a"][0])
    reg.register(arts["b"][0])
    reg.promote(a, "owner", "go")
    reg.promote(b, "owner", "next")
    good = reg.log_path.read_bytes()
    lines = good.split(b"\n")[:-1]
    assert len(lines) == 4 and all(json.loads(x)["seq"] == i for i, x in enumerate(lines))
    cases = {
        "a record rewritten": b"\n".join([lines[0], lines[1], lines[2].replace(b'"owner"', b'"someone"'), lines[3]]) + b"\n",
        "a record removed": b"\n".join([lines[0], lines[1], lines[3]]) + b"\n",
        "records reordered": b"\n".join([lines[0], lines[1], lines[3], lines[2]]) + b"\n",
        "the first record removed": b"\n".join(lines[1:]) + b"\n",
        "a torn last record": good[:-20],
        "not json": good + b"oops\n",
    }
    for name, data in cases.items():
        reg.log_path.write_bytes(data)
        for call in (reg.entries, reg.log, lambda: reg.current("SELF", HOUR), lambda: reg.promote(a, "owner", "x"),
                     lambda: reg.register(arts["c"][0])):
            with pytest.raises(RegistryError):
                call()
        assert reg.log_path.read_bytes() == data, name               # a damaged log is never appended to
    # dropping the LAST record is the one edit a hash chain cannot see by itself: the state is simply the earlier one
    reg.log_path.write_bytes(b"\n".join(lines[:3]) + b"\n")
    assert reg.current("SELF", HOUR)["id"] == a
    reg.log_path.write_bytes(good)
    assert reg.current("SELF", HOUR)["id"] == b and load_artifact(arts["b"][0]).model_id == b

def test_concurrent_registrations_preserve_chain(reg, arts, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import time
    original=Registry._append
    def slower(self,*args,**kw):
        # Widen the read/append race without requiring a barrier inside
        # the critical section of a correctly serialized implementation.
        time.sleep(.05)
        return original(self,*args,**kw)
    monkeypatch.setattr(Registry,"_append",slower)
    start=Barrier(3,timeout=15)
    def register(k):
        start.wait()
        return Registry(reg.root).register(arts[k][0])
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(register,["a","b","c"]))
    assert len(reg.log())==3
    assert {r["id"] for r in result}=={r["id"] for r in reg.entries()}
    assert [r["seq"] for r in reg.log()]==[0,1,2]

def test_registry_os_lock_serializes_independent_processes(reg, arts):
    import subprocess,sys,os
    from pathlib import Path
    src=Path(__file__).resolve().parents[1]/"src"
    cmd="from rmf.registry import Registry; import sys; Registry(sys.argv[1]).register(sys.argv[2])"
    procs=[subprocess.Popen([sys.executable,"-B","-c",cmd,str(reg.root),str(arts[k][0])],
              env={**os.environ,"PYTHONPATH":str(src),"PYTHONDONTWRITEBYTECODE":"1"},
              stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for k in ("a","b","c")]
    try:
        for p in procs:
            out,err=p.communicate(timeout=60)
            assert p.returncode==0,out+err
    finally:
        for p in procs:
            if p.poll() is None:p.kill();p.wait()
    assert len(reg.entries())==len(reg.log())==3
    assert [r["seq"] for r in reg.log()]==[0,1,2]
