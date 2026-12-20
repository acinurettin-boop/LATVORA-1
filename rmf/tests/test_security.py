"""Security of the package (``rmf.security``): no network call, writes only under the given directories,
no untrusted pickle, bounded readers.

* static: the network-import scan and the loader scan are clean on the package and catch planted violations;
* dynamic: the whole smoke path (``python -m rmf.smoke``: fit, resume, save, load, predict, REL, fine-tune, update, both
  bundled bar sizes) runs under an audit-hook tracer (``fs_trace.py``) from an empty working directory with an empty
  temporary directory; every Python-level write is under the work directory, the working and temporary directories stay
  empty (they also catch native writes), and no socket / urllib / http event happens except ``socket.gethostname``
  (a local call made by torch's ROCm initialisation through ``platform.uname``);
* formats: ``check_artifact_file`` / ``check_npz_file`` accept real files and refuse forged headers before anything is
  allocated from them; the artifact size formula equals the real file sizes.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

import rmf
from rmf import security as SEC
from rmf.artifact import MAGIC, load_artifact

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
REPO = HERE.parents[1]


# ----------------------------------------------------------------------------------------------------------- static scans
def test_the_package_imports_no_network_module_and_ships_no_download_script():
    rep = SEC.scan_network()
    assert rep["files"] >= 40 and rep["findings"] == []
    assert [a["what"] for a in rep["allowed"]] == ["socket.gethostname"]           # rmf.hpo's lock record, local
    pkg = Path(rmf.__file__).resolve().parent
    assert not any(pkg.rglob("download_*.py"))                                   # data acquisition is the user's


def test_the_network_scan_catches_imports_dynamic_imports_and_other_socket_uses(tmp_path):
    (tmp_path / "a.py").write_text("import urllib.request\nfrom http import client\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import importlib\nimportlib.import_module('requests')\n__import__('socket')\n",
                                   encoding="utf-8")
    (tmp_path / "hpo.py").write_text("import socket\nsocket.gethostname()\nsocket.create_connection(('x', 1))\n",
                                     encoding="utf-8")
    (tmp_path / "c.py").write_text("from socket import socket\n", encoding="utf-8")
    rep = SEC.scan_network(tmp_path)
    what = sorted((f["file"], f["what"]) for f in rep["findings"])
    assert what == [("a.py", "import of http"), ("a.py", "import of urllib"), ("b.py", "dynamic import of requests"),
                    ("b.py", "dynamic import of socket"), ("c.py", "import of socket"),
                    ("hpo.py", "socket.create_connection")]
    assert [a["what"] for a in rep["allowed"]] == ["socket.gethostname"]


def test_every_loader_is_weights_only_and_nothing_pickle_capable_is_imported():
    rep = SEC.scan_loaders()
    assert rep["findings"] == []
    # the one torch.load of the package is rmf.security.load_checkpoint (weights_only=True, after the zip bound) ...
    assert [(x["file"], x["weights_only"]) for x in rep["torch_load"]] == [("security.py", True)]
    # ... and every checkpoint read of the training modules goes through it (trainer.load_checkpoint_file /
    # read_checkpoint -> security.load_checkpoint)
    reads = {}
    for x in rep["checkpoint_reads"]:
        reads.setdefault(x["file"], set()).add(x["call"])
    assert {"trainer.py", "adapt.py", "update.py"} <= set(reads)
    assert reads["trainer.py"] >= {"load_checkpoint", "load_checkpoint_file", "read_checkpoint",
                                   "_read_selected_checkpoint", "selected_candidate"}
    assert reads["adapt.py"] == reads["update.py"] == {"selected_candidate"}
    from rmf import trainer

    assert trainer.load_checkpoint_file.__module__ == "rmf.trainer" and hasattr(trainer, "CheckpointError")
    assert rep["np_load"] and all(x["allow_pickle"] in ("default (False)", "False") for x in rep["np_load"])
    import inspect

    assert inspect.signature(np.load).parameters["allow_pickle"].default is False   # what "default" means
    readers = {e["reader"] for e in SEC.LOADERS}
    assert any("artifact.load_artifact" in r for r in readers) and any("FeatureState.load" in r for r in readers)
    ck = [e for e in SEC.LOADERS if "load_checkpoint" in e["reader"]]
    assert len(ck) == 1 and "read_checkpoint" in ck[0]["reader"] and "check_checkpoint_file" in ck[0]["bound"]
    assert not any("(torch.load)" in r for r in readers) and all(e.get("bound") for e in SEC.LOADERS)


def test_the_loader_scan_catches_unsafe_calls(tmp_path):
    (tmp_path / "m.py").write_text(
        "import pickle\nimport torch\nimport numpy as np\nimport pandas as pd\n"
        "torch.load('x')\ntorch.load('x', weights_only=False)\ntorch.load('x', weights_only=True)\n"
        "np.load('x', allow_pickle=True)\nnp.load('x')\npd.read_pickle('x')\neval('1')\n", encoding="utf-8")
    rep = SEC.scan_loaders(tmp_path)
    raw = "raw torch.load outside rmf.security (use security.load_checkpoint)"
    assert sorted(f["what"] for f in rep["findings"]) == sorted([
        "import of pickle", "torch.load without weights_only=True", "torch.load without weights_only=True",
        raw, raw, raw, "np.load with allow_pickle", "pd.read_pickle", "call of eval"])
    assert [x["weights_only"] for x in rep["torch_load"]] == [False, False, True]
    # the same weights_only call is accepted only in the module that owns it
    (tmp_path / "security.py").write_text("import torch\ntorch.load('x', weights_only=True)\n", encoding="utf-8")
    assert not [f for f in SEC.scan_loaders(tmp_path)["findings"] if f["file"] == "security.py"]


def test_the_security_command_passes_on_this_copy():
    r = subprocess.run([sys.executable, "-m", "rmf.security"], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("PASS") == 2


# ---------------------------------------------------------------------------------------------------- the traced smoke run
@pytest.fixture(scope="module")
def traced(tmp_path_factory):
    root = tmp_path_factory.mktemp("traced")
    cwd, tmp, work = root / "cwd", root / "tmp", root / "work"
    cwd.mkdir()
    tmp.mkdir()
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1", "TMP": str(tmp), "TEMP": str(tmp),
           "TMPDIR": str(tmp)}
    events = root / "events.json"
    r = subprocess.run([sys.executable, str(HERE / "fs_trace.py"), str(events), "-m", "rmf.smoke", "--work-dir", str(work)],
                       cwd=str(cwd), env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return {"root": root, "cwd": cwd, "tmp": tmp, "work": work, "out": r.stdout,
            "events": json.loads(events.read_text(encoding="utf-8"))["events"]}


def _inside(p: str, d: Path) -> bool:
    try:
        return Path(p).resolve().is_relative_to(d.resolve())
    except (OSError, ValueError):
        return False


def test_the_smoke_path_writes_only_under_its_work_directory(traced):
    work = traced["work"]
    fs = [e for e in traced["events"] if e["event"] in ("open-write", "os.mkdir", "os.rename", "os.remove", "os.rmdir",
                                                         "os.truncate", "tempfile.mkstemp", "tempfile.mkdtemp",
                                                         "shutil.rmtree", "shutil.copyfile", "sqlite3.connect")]
    assert len(fs) > 50
    outside = [e for e in fs if not _inside(e["args"][0], work) and not (e["event"] == "open-write"
                                                                           and e["args"][0].lower() == os.devnull.lower())]
    assert outside == []
    for e in fs:                                                   # renames land inside as well
        if e["event"] == "os.rename":
            assert _inside(e["args"][1], work), e
    # native writers (torch checkpoints, parquet) are not audited: the empty directories show they wrote nowhere else
    assert list(traced["cwd"].iterdir()) == [] and list(traced["tmp"].iterdir()) == []
    written = sorted({Path(p).relative_to(work).as_posix() for p in (str(x) for x in work.rglob("*")) if Path(p).is_file()})
    tops = sorted({w.split("/")[1] for w in written})
    assert tops == ["ft", "rel", "self", "self_ref", "store", "up"]
    assert any(w.endswith("model.rmf") for w in written) and any(w.endswith("last.pt") for w in written)


def test_the_smoke_path_makes_no_network_call(traced):
    net = [e for e in traced["events"] if e["event"].startswith(("socket.", "urllib.", "http.", "ftplib.", "smtplib."))]
    assert {e["event"] for e in net} <= {"socket.gethostname"}, net
    procs = [e["args"][1] for e in traced["events"] if e["event"] == "subprocess.Popen"]
    # the only processes: git (rmf.trainer.code_identity, local) and the ROCm build's offload-arch probe at torch import
    assert all(p.startswith("git ") or "offload-arch" in p for p in procs), procs
    assert traced["out"].count("PASS") >= 20 and "FAIL" not in traced["out"]


# --------------------------------------------------------------------------------------------- bounded format pre-checks
def _forge(path: Path, header: dict, blob: bytes) -> Path:
    hb = json.dumps(header).encode("utf-8")
    body = MAGIC + struct.pack("<Q", len(hb)) + hb + blob
    path.write_bytes(body + hashlib.sha256(body).digest())         # a VALID digest: the digest alone is no bound
    return path


def test_check_artifact_file_accepts_the_real_artifacts_and_its_size_formula_is_exact(traced):
    arts = sorted(traced["work"].rglob("model.rmf"))
    assert len(arts) >= 6
    for p in arts:
        info = SEC.check_artifact_file(p)
        a = load_artifact(p)
        assert info["n_values"] == sum(int(t.size) for t in a.tensors.values()) and info["schema"] == a.schema
        shapes = {k: tuple(v.shape) for k, v in a.tensors.items()}
        assert SEC.artifact_size_bytes(info["header_bytes"], shapes) == info["file_bytes"] == p.stat().st_size


def test_check_artifact_file_refuses_forged_headers(tmp_path):
    ok_index = {"w": {"dtype": "float32", "shape": [2, 2], "offset": 0, "nbytes": 16}}
    good = _forge(tmp_path / "good.rmf", {"schema": "rmf-artifact/v1", "tensors": ok_index}, b"\0" * 16)
    assert SEC.check_artifact_file(good)["n_values"] == 4
    cases = {
        "past the blob": ({"w": {**ok_index["w"], "nbytes": 16, "offset": 8}}, b"\0" * 16, "ends at byte"),
        "declared size": ({"w": {**ok_index["w"], "shape": [10 ** 6, 10 ** 6]}}, b"\0" * 16, "declares"),
        "object dtype": ({"w": {**ok_index["w"], "dtype": "object"}}, b"\0" * 16, "dtype"),
        "negative shape": ({"w": {**ok_index["w"], "shape": [-1, 4]}}, b"\0" * 16, "shape"),
    }
    for name, (index, blob, msg) in cases.items():
        p = _forge(tmp_path / f"{name.replace(' ', '_')}.rmf", {"schema": "rmf-artifact/v1", "tensors": index}, blob)
        with pytest.raises(SEC.UnsafeFile, match=msg):
            SEC.check_artifact_file(p)
    # a header length larger than the file, and a file over the caller's limit
    big = tmp_path / "hlen.rmf"
    body = MAGIC + struct.pack("<Q", 1 << 40) + b"{}"
    big.write_bytes(body + hashlib.sha256(body).digest())
    with pytest.raises(SEC.UnsafeFile, match="header of"):
        SEC.check_artifact_file(big)
    with pytest.raises(SEC.UnsafeFile, match="limit"):
        SEC.check_artifact_file(good, max_bytes=good.stat().st_size - 1)
    with pytest.raises(SEC.UnsafeFile, match="not an rmf artifact"):
        (tmp_path / "x.rmf").write_bytes(b"NOTANART" + b"\0" * 64)
        SEC.check_artifact_file(tmp_path / "x.rmf")


def _npy_member(shape, descr="<f8", data=b"\0" * 8) -> bytes:
    from numpy.lib import format as F

    buf = io.BytesIO()
    F.write_array_header_1_0(buf, {"descr": descr, "fortran_order": False, "shape": tuple(shape)})
    return buf.getvalue() + data


def test_check_npz_file_accepts_real_states_and_refuses_forged_member_headers(traced, tmp_path):
    from rmf import smoke as S
    from rmf.features import FeatureConfig
    from rmf.state import FeatureState
    from rmf.store import Store

    for bar in S.BAR_SIZES:                                         # the bundled data
        info = SEC.check_npz_file(S.data_path(bar))
        assert set(info["members"]) >= {"dclose", "close0"} and info["declared_bytes"] < 1 << 20
    art = load_artifact(next(traced["work"].rglob("self/model.rmf")))
    store = Store.load(next(traced["work"].rglob("store")))
    st = FeatureState.from_store(store, FeatureConfig(**art.configs["feature"]), tail_bars=64)
    p = st.save(tmp_path / "state.npz")
    info = SEC.check_npz_file(p)
    assert info["declared_bytes"] > 0 and SEC.load_npz_checked(p).keys() == info["members"].keys()
    FeatureState.load(p)                                            # the real reader agrees the file is fine
    # a member whose header declares 80 GB over 8 bytes of data: refused WITHOUT reading it (np.load would allocate it)
    forged = tmp_path / "forged.npz"
    with zipfile.ZipFile(forged, "w") as z:
        z.writestr("a.npy", _npy_member((10 ** 10,)))
    with pytest.raises(SEC.UnsafeFile, match="declares"):
        SEC.check_npz_file(forged)
    # an object array (a pickle inside the npz)
    obj = tmp_path / "obj.npz"
    b = io.BytesIO()
    np.save(b, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with zipfile.ZipFile(obj, "w") as z:
        z.writestr("o.npy", b.getvalue())
    with pytest.raises(SEC.UnsafeFile, match="object dtype"):
        SEC.check_npz_file(obj)
    with pytest.raises(SEC.UnsafeFile, match="more than"):
        SEC.check_npz_file(p, max_bytes=info["declared_bytes"] - 1)
    with zipfile.ZipFile(tmp_path / "other.npz", "w") as z:
        z.writestr("x.txt", b"hello")
    with pytest.raises(SEC.UnsafeFile, match="not a .npy"):
        SEC.check_npz_file(tmp_path / "other.npz")

def test_source_scans_respect_python_encoding(tmp_path):
    (tmp_path / "bom.py").write_text("# Turkish: ğüş\nimport socket\n", encoding="utf-8-sig")
    (tmp_path / "latin.py").write_bytes(b"# coding: latin-1\n# caf\xe9\nimport pickle\n")
    assert [(v["file"],v["what"]) for v in SEC.scan_network(tmp_path)["findings"]] == [
        ("bom.py","import of socket")]
    assert [(v["file"],v["what"]) for v in SEC.scan_loaders(tmp_path)["findings"]] == [
        ("latin.py","import of pickle")]

def test_loader_scan_follows_explicit_import_aliases(tmp_path):
    (tmp_path / "m.py").write_text(
        "import torch as th\nimport numpy as n\nfrom torch import load as read_tensor\n"
        "from numpy import load as read_array\n"
        "th.load('x', weights_only=False)\nn.load('x', allow_pickle=True)\n"
        "read_tensor('x', weights_only=True)\nread_array('x', allow_pickle=True)\n",
        encoding="utf-8")
    rep=SEC.scan_loaders(tmp_path)
    assert len(rep["torch_load"])==2
    assert len(rep["np_load"])==2
    assert len(rep["findings"])==5

def test_loader_scan_rejects_unverified_keyword_expansion(tmp_path):
    (tmp_path / "m.py").write_text(
        "import numpy as np\nnp.load('x', **opts)\n",encoding="utf-8")
    assert any("allow_pickle" in v["what"] for v in SEC.scan_loaders(tmp_path)["findings"])

def test_loader_scan_checks_numpy_positional_pickle_flag(tmp_path):
    (tmp_path / "m.py").write_text("import numpy as np\nnp.load('x', None, True)\nnp.load('x', None, False)\n",encoding="utf-8")
    rep=SEC.scan_loaders(tmp_path)
    assert len(rep["findings"])==1
    assert [v["allow_pickle"] for v in rep["np_load"]]==["True","False"]
