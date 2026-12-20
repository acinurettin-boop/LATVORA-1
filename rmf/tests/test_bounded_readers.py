"""Bounded readers (follow-up): every reader of ``rmf.security.LOADERS`` refuses an oversized, truncated or
lying file with a typed error BEFORE anything large is allocated from its header, and valid files load bit-equal.

* ``artifact.load_artifact`` / ``artifact.load_artifact_bytes`` -> ``ArtifactUnsafeError`` (an ``ArtifactIntegrityError``);
* ``FeatureState.load`` -> ``StateError``;
* bundle manifest -> ``BundleError``; registry log -> ``RegistryError``; ledger values bounded by SQLite's length limit;
* checkpoints: ``security.check_checkpoint_file`` / ``security.load_checkpoint``;
* ``features``: relative data paths resolve against the repository root in a checkout, against the working directory in
  an installed copy (never against the virtual environment's directory).
The allocation claim is measured with ``tracemalloc`` (numpy's buffers are traced): a refused 8 TB header costs < 1 MiB.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import tracemalloc
import zipfile
from pathlib import Path

import numpy as np
import pytest

import rmf
from rmf import artifact as A
from rmf import security as SEC
from rmf import smoke as S

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
BIG = 1 << 20                                                  # "small": a refusal must stay under 1 MiB of allocation


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One daily SELF + REL training on the bundled smoke bars (quick smoke): real artifacts, checkpoints, a store."""
    work = tmp_path_factory.mktemp("bounded") / "w"
    S.run_smoke(work, bars=[86400.0], full=False)
    base = work / "bar_86400"
    return {"self": base / "self" / "model.rmf", "rel": base / "rel" / "rel" / "model.rmf", "store": base / "store",
            "last": base / "self" / "last.pt", "best": base / "self" / "best.pt"}


def _peak(fn) -> int:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        fn()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def _forge(path: Path, header: dict, blob: bytes) -> Path:
    hb = json.dumps(header).encode("utf-8")
    body = A.MAGIC + struct.pack("<Q", len(hb)) + hb + blob
    path.write_bytes(body + hashlib.sha256(body).digest())         # a VALID digest: the digest is no bound
    return path


def _refused(fn, exc, match):
    def call():
        with pytest.raises(exc, match=match):
            fn()
    return _peak(call)


def test_small_valid_read_does_not_request_the_whole_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "tiny"
    expected = b"a small bounded file"
    path.write_bytes(expected)

    class CheckedReads(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 1 << 20
            return super().read(size)

    monkeypatch.setattr(SEC, "open", lambda *args: CheckedReads(expected), raising=False)
    assert SEC.read_bytes_bounded(path, SEC.MAX_ARTIFACT_BYTES) == expected


@pytest.mark.parametrize(("before", "body", "limit"), [
    (b"", b"", 0),
    (b"", b"x", 0),
    (b"a", b"abc", 5),
    (b"ab", b"abcde", 5),
    (b"ab", b"abcdefghi", 5),
])
def test_bounded_read_checks_actual_bytes_after_stat_and_handles_short_reads(tmp_path, monkeypatch,
                                                                             before, body, limit):
    path = tmp_path / "changing"
    path.write_bytes(before)
    received = []

    class ShortReads(io.BytesIO):
        def read(self, size=-1):
            assert size == limit - self.tell() + 1
            chunk = super().read(min(2, size))
            received.append(len(chunk))
            return chunk

    stream = ShortReads(body)
    monkeypatch.setattr(SEC, "open", lambda *args: stream, raising=False)
    if len(body) > limit:
        with pytest.raises(SEC.UnsafeFile, match="grew beyond the limit"):
            SEC.read_bytes_bounded(path, limit)
    else:
        assert SEC.read_bytes_bounded(path, limit) == body
    assert received and sum(received) == min(len(body), limit + 1)


def test_bounded_read_refuses_stat_oversize_before_open(tmp_path, monkeypatch):
    path = tmp_path / "already-large"
    path.write_bytes(b"x")

    def never_open(*args):
        pytest.fail("the size precheck should refuse before opening the file")

    monkeypatch.setattr(SEC, "open", never_open, raising=False)
    with pytest.raises(SEC.UnsafeFile, match="file of 1 bytes > the limit of 0"):
        SEC.read_bytes_bounded(path, 0)


# ------------------------------------------------------------------------------------------------------------ artifacts
def test_valid_artifacts_load_bit_equal_from_file_and_from_bytes(run):
    for p in (run["self"], run["rel"]):
        a = A.load_artifact(p)
        b = A.load_artifact_bytes(p.read_bytes())
        c = A.load_artifact_bytes(memoryview(bytearray(p.read_bytes())), path="x/model.rmf")
        assert a.path == str(p) and b.path is None and c.path == "x/model.rmf"
        for o in (b, c):
            assert o.model_id == a.model_id and o.schema == a.schema and o.configs == a.configs and o.scope == a.scope
            assert o.cat_vocab == a.cat_vocab and o.variant == a.variant and o.created_at == a.created_at
            assert set(o.tensors) == set(a.tensors)
            for k, t in a.tensors.items():
                assert o.tensors[k].dtype == t.dtype and o.tensors[k].shape == t.shape
                assert o.tensors[k].tobytes() == t.tobytes()
        # the earlier reader, verbatim, gives the same tensors (bit-equal "as before")
        data = p.read_bytes()
        (hlen,) = struct.unpack("<Q", data[8:16])
        header = json.loads(data[16:16 + hlen].decode("utf-8"))
        blob = memoryview(data[:-32])[16 + hlen:]
        for name, ix in header["tensors"].items():
            old = np.frombuffer(bytes(blob[ix["offset"]: ix["offset"] + ix["nbytes"]]), dtype=np.dtype(ix["dtype"]))
            assert old.reshape(ix["shape"]).tobytes() == a.tensors[name].tobytes()


def test_lying_truncated_and_oversized_artifacts_are_refused_before_any_large_allocation(run, tmp_path):
    ok = {"w": {"dtype": "float32", "shape": [2, 2], "offset": 0, "nbytes": 16}}
    head = {"schema": A.SCHEMA, "tensors": ok}
    huge = _forge(tmp_path / "huge.rmf", {**head, "tensors": {"w": {"dtype": "float64", "shape": [10 ** 12],
                                                                   "offset": 0, "nbytes": 8 * 10 ** 12}}}, b"\0" * 16)
    lie = _forge(tmp_path / "lie.rmf", {**head, "tensors": {"w": {**ok["w"], "shape": [10 ** 6, 10 ** 6]}}}, b"\0" * 16)
    obj = _forge(tmp_path / "obj.rmf", {**head, "tensors": {"w": {**ok["w"], "dtype": "object"}}}, b"\0" * 16)
    hl = tmp_path / "hlen.rmf"
    body = A.MAGIC + struct.pack("<Q", 1 << 40) + b"{}"
    hl.write_bytes(body + hashlib.sha256(body).digest())
    real = run["self"].read_bytes()
    trunc = tmp_path / "trunc.rmf"
    trunc.write_bytes(real[: len(real) // 2])                      # cut in the tensor blob
    cases = [(huge, "ends at byte"), (lie, "declares"), (obj, "dtype"), (hl, "header of"), (trunc, "ends at byte|header of")]
    for p, msg in cases:
        assert _refused(lambda: A.load_artifact(p), A.ArtifactUnsafeError, msg) < BIG, p.name
        assert _refused(lambda: A.load_artifact_bytes(p.read_bytes()), A.ArtifactUnsafeError, msg) < BIG + p.stat().st_size
        assert issubclass(A.ArtifactUnsafeError, A.ArtifactIntegrityError)
    # a file over the caller's limit is refused from its size alone (nothing is read)
    assert _refused(lambda: A.load_artifact(run["self"], max_bytes=1000), A.ArtifactUnsafeError, "limit") < BIG
    with pytest.raises(A.ArtifactUnsafeError, match="limit"):
        A.load_artifact_bytes(real, max_bytes=len(real) - 1)
    # not an artifact at all (a pickle stream) -- still the integrity error family
    (tmp_path / "pk.rmf").write_bytes(b"\x80\x04K\x01.")
    with pytest.raises(A.ArtifactIntegrityError, match="not an rmf artifact"):
        A.load_artifact(tmp_path / "pk.rmf")


def test_load_artifact_bytes_writes_no_file(run, tmp_path):
    code = ("import sys, json\n"
            "ev = []\n"
            "sys.addaudithook(lambda e, a: ev.append(e) if e in ('tempfile.mkstemp', 'tempfile.mkdtemp', 'os.mkdir') or "
            "(e == 'open' and isinstance(a[1], str) and any(c in a[1] for c in 'wax+')) else None)\n"
            "from rmf.artifact import load_artifact_bytes\n"
            "data = open(sys.argv[1], 'rb').read()\n"
            "a = load_artifact_bytes(data)\n"
            "print(json.dumps({'id': a.model_id, 'events': ev}))\n")
    r = subprocess.run([sys.executable, "-c", code, str(run["self"])], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["id"] == A.load_artifact(run["self"]).model_id and out["events"] == []


# ------------------------------------------------------------------------------------------------------- feature state
def _npy(shape, descr="<f8", data=b"\0" * 8) -> bytes:
    from numpy.lib import format as F

    buf = io.BytesIO()
    F.write_array_header_1_0(buf, {"descr": descr, "fortran_order": False, "shape": tuple(shape)})
    return buf.getvalue() + data


def test_feature_state_load_refuses_lying_npz_headers_and_loads_valid_states_bit_equal(run, tmp_path):
    from rmf.features import FeatureConfig
    from rmf.state import FeatureState, StateError
    from rmf.store import Store

    art = A.load_artifact(run["self"])
    st = FeatureState.from_store(Store.load(run["store"]), FeatureConfig(**art.configs["feature"]), tail_bars=64)
    p = st.save(tmp_path / "state.npz")
    back = FeatureState.load(p)
    q = back.save(tmp_path / "again.npz")
    with np.load(p, allow_pickle=False) as z1, np.load(q, allow_pickle=False) as z2:
        assert z1.files == z2.files and all(z1[k].tobytes() == z2[k].tobytes() for k in z1.files)
    forged = tmp_path / "forged.npz"                               # 80 GB declared over 8 bytes
    with zipfile.ZipFile(forged, "w") as z:
        z.writestr("__header__.npy", _npy((10 ** 10,)))
    assert _refused(lambda: FeatureState.load(forged), StateError, "declares") < BIG
    obj = tmp_path / "obj.npz"
    b = io.BytesIO()
    np.save(b, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with zipfile.ZipFile(obj, "w") as z:
        z.writestr("__header__.npy", b.getvalue())
    with pytest.raises(StateError, match="object dtype"):
        FeatureState.load(obj)
    cut = tmp_path / "cut.npz"
    cut.write_bytes(p.read_bytes()[:200])
    with pytest.raises(StateError, match="unsafe state file"):
        FeatureState.load(cut)


# ---------------------------------------------------------------------------------------------------------- checkpoints
def test_checkpoints_are_bounded_before_torch_load(run, tmp_path):
    import torch

    for p in (run["last"], run["best"]):
        info = SEC.check_checkpoint_file(p)
        assert info["members"] > 0 and info["declared_bytes"] <= info["file_bytes"]
        a, b = SEC.load_checkpoint(p), torch.load(p, weights_only=True)
        assert a["package_version"] == b["package_version"] == rmf.__version__
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in b["model"])
    raw = run["last"].read_bytes()
    (tmp_path / "trunc.pt").write_bytes(raw[: len(raw) // 2])
    with pytest.raises(SEC.UnsafeFile):
        SEC.check_checkpoint_file(tmp_path / "trunc.pt")
    with zipfile.ZipFile(tmp_path / "deflated.pt", "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("archive/data/0", b"\0" * (1 << 16))            # a compressed member: torch.save never writes one
    with pytest.raises(SEC.UnsafeFile, match="compressed"):
        SEC.check_checkpoint_file(tmp_path / "deflated.pt")
    with pytest.raises(SEC.UnsafeFile, match="limit"):
        SEC.check_checkpoint_file(run["last"], max_bytes=100)
    with pytest.raises(SEC.UnsafeFile, match="not a torch checkpoint"):
        (tmp_path / "x.pt").write_bytes(b"\0" * 64)
        SEC.check_checkpoint_file(tmp_path / "x.pt")


# --------------------------------------------------------------------------------------- bundle, registry, ledger
def test_bundle_manifest_and_registry_log_reads_are_bounded(run, tmp_path, monkeypatch):
    from rmf import bundle as B
    from rmf.registry import Registry, RegistryError

    man = tmp_path / "bundle.json"
    B.make_bundle([str(run["self"])], man)
    assert B.load_bundle(man).bundle_id
    reg = Registry(tmp_path / "reg")
    reg.register(run["self"])
    assert Registry(tmp_path / "reg").entries()
    monkeypatch.setattr(SEC, "MAX_MANIFEST_BYTES", man.stat().st_size - 1)
    with pytest.raises(B.BundleError, match="limit"):
        B.load_bundle(man)
    monkeypatch.setattr(SEC, "MAX_REGISTRY_LOG_BYTES", 10)
    with pytest.raises(RegistryError, match="limit"):
        Registry(tmp_path / "reg").entries()


def test_ledger_connections_bound_every_value(tmp_path):
    from rmf.ledger import Ledger

    led = Ledger(tmp_path / "ledger.sqlite")
    try:
        assert led._con.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == SEC.MAX_LEDGER_VALUE_BYTES
        with pytest.raises(sqlite3.DataError):
            led._con.execute("SELECT zeroblob(?)", (SEC.MAX_LEDGER_VALUE_BYTES + 1,)).fetchone()
    finally:
        led.close()


# ------------------------------------------------------------------------------------------- data paths when installed
def test_relative_data_paths_resolve_against_the_working_directory_in_an_installed_copy(tmp_path):
    from rmf import features as FT

    assert FT.REPO_ROOT == HERE.parents[1] and FT.data_root() == HERE.parents[1]        # this checkout: unchanged
    assert FT.source_checkout_root(tmp_path / "venv" / "Lib" / "site-packages" / "rmf" / "features.py") is None
    site = tmp_path / "venv" / "Lib" / "site-packages"
    shutil.copytree(SRC / "rmf", site / "rmf", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    work = tmp_path / "caller"
    (work / "stores" / "m15").mkdir(parents=True)
    (work / "stores" / "m15" / "manifest.json").write_text("{}", encoding="utf-8")
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from rmf import features as FT\n"
            "out = {'root': FT.REPO_ROOT, 'rv': str(FT.resolve_rv_store('stores/m15'))}\n"
            "try:\n    FT.resolve_funding_table('no/such.parquet')\nexcept FileNotFoundError as e:\n    out['err'] = str(e)\n"
            "print(json.dumps(out, default=str))\n")
    r = subprocess.run([sys.executable, "-c", code, str(site)], capture_output=True, text=True, timeout=300, cwd=str(work),
                       env={**os.environ, "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["root"] is None and Path(out["rv"]).resolve() == (work / "stores" / "m15").resolve()
    assert "working directory (installed package)" in out["err"]

def test_overlapping_artifact_tensor_regions_refused(tmp_path):
    tensor={"dtype":"float32","shape":[4],"offset":0,"nbytes":16}
    p=_forge(tmp_path/"overlap.rmf",{"schema":A.SCHEMA,"tensors":{"a":tensor,"b":dict(tensor,offset=8)}},b"\0"*32)
    with pytest.raises(SEC.UnsafeFile,match="overlap"):
        SEC.check_artifact_file(p)

def test_duplicate_npz_members_refused(tmp_path):
    p=tmp_path/"duplicate.npz"
    with zipfile.ZipFile(p,"w") as z:
        f=io.BytesIO();np.save(f,np.array([1.0]))
        z.writestr("x.npy",f.getvalue())
        with pytest.warns(UserWarning,match="Duplicate name"):
            z.writestr("x.npy",f.getvalue())
    with pytest.raises(SEC.UnsafeFile,match="duplicate"):
        SEC.check_npz_file(p)

def test_duplicate_artifact_json_key_refused(tmp_path):
    hb=b'{"schema":"rmf-artifact/v1","tensors":{},"tensors":{}}'
    body=A.MAGIC+struct.pack("<Q",len(hb))+hb
    p=tmp_path/"duplicate.rmf";p.write_bytes(body+hashlib.sha256(body).digest())
    with pytest.raises(SEC.UnsafeFile,match="duplicate"):
        SEC.check_artifact_file(p)

def test_state_load_rejects_impossible_tail_capacity_before_allocating(tmp_path, monkeypatch):
    from rmf import state as ST
    from rmf.config import load_config
    from rmf.features import FeatureConfig
    from rmf.ids import MetaTable
    state=ST.FeatureState(FeatureConfig.from_config(load_config()),MetaTable.from_records([]),tail_bars=8)
    p=state.save(tmp_path/"empty.npz")
    with np.load(p,allow_pickle=False) as z:header=json.loads(bytes(z["__header__"]))
    header["tail_bars"]=10**10
    header["streams"]=[{"sid":"X@3600","instrument_id":"X","bar_seconds":3600.,"tail_len":0}]
    # Ensure the test never triggers the potentially huge runtime allocation.
    monkeypatch.setattr(ST,"_Stream",lambda *a,**k:pytest.fail("allocation attempted before capacity check"))
    np.savez(p,__header__=np.frombuffer(json.dumps(header).encode(),dtype=np.uint8))
    with pytest.raises(ST.StateError,match="capacity"):
        ST.FeatureState.load(p)

def test_state_save_never_overwrites_racing_destination(tmp_path, monkeypatch):
    from rmf import state as ST
    from rmf.config import load_config
    from rmf.features import FeatureConfig
    from rmf.ids import MetaTable
    state=ST.FeatureState(FeatureConfig.from_config(load_config()),MetaTable.from_records([]),tail_bars=8)
    target=tmp_path/"state.npz"
    save=np.savez
    def competing(*args,**kw):
        target.write_bytes(b"another completed state")
        return save(*args,**kw)
    monkeypatch.setattr(np,"savez",competing)
    with pytest.raises(FileExistsError):state.save(target)
    assert target.read_bytes()==b"another completed state"
    assert sorted(p.name for p in tmp_path.iterdir())==["state.npz"]

def test_state_rejects_out_of_range_packed_owner(tmp_path):
    from rmf import state as ST
    from rmf.config import load_config
    from rmf.features import FeatureConfig
    from rmf.ids import MetaTable
    state=ST.FeatureState(FeatureConfig.from_config(load_config()),MetaTable.from_records([]),tail_bars=8)
    p=state.save(tmp_path/"invalid.npz")
    with np.load(p,allow_pickle=False) as z:packed=dict(z)
    packed.update({"x":np.array([1.]),"x#owner":np.array([0]),"x#shape":np.array([[1]])})
    np.savez(p,**packed)
    with pytest.raises(ST.StateError,match="owner"):
        ST.FeatureState.load(p)

@pytest.mark.parametrize("damage", ["scalar", "row_count", "shape", "dtype"])
def test_state_rejects_corrupt_internal_schema(run, tmp_path, damage):
    from rmf.features import FeatureConfig
    from rmf.state import FeatureState, StateError
    from rmf.store import Store
    art = A.load_artifact(run["self"])
    st = FeatureState.from_store(Store.load(run["store"]), FeatureConfig(**art.configs["feature"]), tail_bars=64)
    p = st.save(tmp_path / "state.npz")
    with np.load(p, allow_pickle=False) as z:
        packed = dict(z)
    header = json.loads(bytes(packed["__header__"]))
    match = "scalar"
    if damage == "scalar":
        header["streams"][0]["scalars"]["tail"] = 0
    elif damage == "row_count":
        header["streams"][0]["scalars"]["n"] = -1
        match = "row count"
    elif damage == "shape":
        packed["tail.logc#shape"] = packed["tail.logc#shape"].reshape(-1, 1)
        # Remove one value from the first stream while keeping packed size consistent.
        packed["tail.logc#shape"][0, 0] -= 1
        packed["tail.logc"] = packed["tail.logc"][1:]
        match = "shape or dtype"
    else:
        packed["tail.logc"] = packed["tail.logc"].astype(np.float32)
        match = "shape or dtype"
    packed["__header__"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
    np.savez(p, **packed)
    with pytest.raises(StateError, match=match):
        FeatureState.load(p)


def test_duplicate_checkpoint_archive_members_refused(tmp_path):
    p = tmp_path / "duplicate.pt"
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("archive/data/0", b"first")
        with pytest.warns(UserWarning, match="Duplicate name"):
            z.writestr("archive/data/0", b"second")
    with pytest.raises(SEC.UnsafeFile, match="duplicate checkpoint"):
        SEC.check_checkpoint_file(p)
