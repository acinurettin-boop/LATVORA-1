"""Security properties of the ``rmf`` package as code: a network-import scan, a loader scan, the size limits
of the readers and bounded pre-checks of the two binary formats a consumer may receive from elsewhere.

    python -m rmf.security                      # scans THIS installed copy; exit 0 = clean, 1 = a finding
    python -m rmf.security --json <new file>

Network.  :func:`scan_network` parses every module of the package (AST, no import) and reports any import of a network
module (:data:`NETWORK_MODULES`) and any dynamic import of one.  The one accepted use is :data:`ALLOWED_NETWORK_USES`:
``rmf.hpo`` calls ``socket.gethostname()`` (a local call: the host name in a study's lock record); any other attribute of
``socket`` there is a finding.  Data download scripts are not part of the package (``data/scripts`` of the repository).

Loaders.  :func:`scan_loaders` lists every ``torch.load`` / ``np.load`` call and every checkpoint read
(:data:`CHECKPOINT_READERS`), and fails on a ``torch.load`` anywhere but in this module (every checkpoint read goes
through :func:`load_checkpoint`), a ``torch.load`` without ``weights_only=True``, an ``np.load`` with ``allow_pickle`` other than ``False`` (numpy's default is ``False``), an import
of ``pickle`` / ``dill`` / ``cloudpickle`` / ``joblib`` / ``shelve`` / ``marshal``, ``pandas.read_pickle``, ``yaml`` or a
call of ``eval`` / ``exec``.  :data:`LOADERS` is the documented table of every reader and its format.

Size limits (wired into the readers).  ``rmf.artifact.load_artifact`` first runs :func:`check_artifact_file` (reads only
the 16-byte prefix and the header: file <= :data:`MAX_ARTIFACT_BYTES`, header <= :data:`MAX_HEADER_BYTES`, every tensor of
an allowed dtype, inside the blob, ``nbytes == prod(shape) * itemsize``), then reads the file with
:func:`read_bytes_bounded` and repeats the checks on the bytes read (:func:`check_artifact_bytes`, also the whole check of
``rmf.artifact.load_artifact_bytes``); a refusal is ``ArtifactUnsafeError``.  ``numpy.load`` of an ``.npz`` member
allocates the array its HEADER declares before reading the data: ``rmf.state.FeatureState.load`` runs
:func:`check_npz_file` first (declared bytes == the member's size, total <= :data:`MAX_STATE_BYTES`; ``StateError``).
Bundle manifests and the registry log are read with :func:`read_bytes_bounded` (:data:`MAX_MANIFEST_BYTES`,
:data:`MAX_REGISTRY_LOG_BYTES`); a ledger connection sets SQLite's per-value limit (:data:`MAX_LEDGER_VALUE_BYTES`).
torch checkpoints: :func:`check_checkpoint_file` / :func:`load_checkpoint` (every member stored, inside the file, sizes
summing to at most the file).  A forged file can carry a valid digest, so these structure checks are the bound; the
digest and the model id are verified after them.

Standard library + numpy only (no torch).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
import tokenize
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping

SECURITY_SCHEMA = "rmf-security/v1"
NETWORK_MODULES = ("socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp", "ftplib", "smtplib",
                   "poplib", "imaplib", "telnetlib", "nntplib", "xmlrpc", "websocket", "websockets", "webbrowser",
                   "asyncio", "socketserver", "paramiko", "grpc", "zmq", "curl_cffi", "pycurl", "huggingface_hub")
ALLOWED_NETWORK_USES = {("hpo.py", "socket"): ("gethostname",)}   # module file, network module -> attributes it may use
CHECKPOINT_READERS = ("load_checkpoint", "load_checkpoint_file", "read_checkpoint",
                      "_read_selected_checkpoint", "selected_candidate")
TORCH_LOAD_HOME = "security.py"                     # the one module allowed to call torch.load (in load_checkpoint)
PICKLE_MODULES = ("pickle", "_pickle", "cPickle", "dill", "cloudpickle", "joblib", "shelve", "marshal", "yaml")
MAX_ARTIFACT_BYTES = 4 << 30          # 4 GiB: about 1.07e9 float32 parameters (default network: 2 841 -> 18 kB)
MAX_HEADER_BYTES = 64 << 20           # 64 MiB of header JSON (the default artifact's header: a few kB)
MAX_STATE_BYTES = 8 << 30             # 8 GiB of declared array bytes in one feature-state .npz
MAX_CHECKPOINT_BYTES = 32 << 30       # 32 GiB torch checkpoint (weights + two AdamW moments + EMA at the artifact limit)
MAX_MANIFEST_BYTES = 16 << 20         # 16 MiB bundle manifest (JSON; a two-member manifest is about 2 kB)
MAX_REGISTRY_LOG_BYTES = 1 << 30      # 1 GiB registry log (JSON lines; one record is under 2 kB)
MAX_LEDGER_VALUE_BYTES = 64 << 20     # 64 MiB: SQLite's per-value limit on a ledger connection (SQLITE_LIMIT_LENGTH)
ARTIFACT_DTYPES = ("float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
                   "uint64", "bool")
_ART_MAGIC = b"RMFART1\n"

# every reader of the package and its format
LOADERS = (
    {"reader": "rmf.artifact.load_artifact", "files": "model.rmf",
     "format": "magic + uint64 header length + JSON header + raw little-endian tensor bytes + SHA-256 trailer; numpy "
               "frombuffer of declared dtypes; no pickle", "verifies": "trailer digest, recomputed model id",
     "bound": "check_artifact_file + read_bytes_bounded + check_artifact_bytes (in the reader)"},
    {"reader": "rmf.security.load_checkpoint (via rmf.trainer.load_checkpoint_file / read_checkpoint; used by "
               "rmf.trainer, rmf.adapt, rmf.update)", "files": "last.pt, best.pt (training, fine-tune, update)",
     "format": "torch zip checkpoint: check_checkpoint_file, then torch.load(weights_only=True) -- tensors, numbers, "
               "strings, lists, dicts only; no other torch.load in the package", "verifies": "config hash and data "
               "version against the run; a refusal is trainer.CheckpointError (read_checkpoint)",
     "bound": "check_checkpoint_file (in the reader)"},
    {"reader": "rmf.state.FeatureState.load", "files": "state .npz", "format": "numpy npz, np.load(allow_pickle=False), "
     "numeric arrays + one JSON header (uint8 bytes)", "verifies": "the header's state format",
     "bound": "check_npz_file (in the reader)"},
    {"reader": "rmf.store.Store.load, rmf.bartable", "files": "store directory (manifest.json, meta.json, *.parquet; "
     "bartable: table.json + *.npy)", "format": "JSON + Apache Parquet (pyarrow) + .npy via np.load(mmap_mode='r', "
     "allow_pickle default False)", "verifies": "manifest entries",
     "bound": "the caller's own data; .npy memory-mapped (a header larger than the file fails the mapping, nothing "
              "allocated); Parquet bounded by pyarrow's own reader"},
    {"reader": "rmf.features (funding table)", "files": "feature.funding_table parquet", "format": "Apache Parquet "
     "(pandas.read_parquet / pyarrow)", "verifies": "columns",
     "bound": "the caller's own file; Parquet bounded by pyarrow's own reader"},
    {"reader": "rmf.bundle.load_bundle / inspect_bundle", "files": "bundle manifest", "format": "JSON",
     "verifies": "member artifact files against the manifest's SHA-256",
     "bound": "read_bytes_bounded(MAX_MANIFEST_BYTES) (in the reader)"},
    {"reader": "rmf.registry.Registry", "files": "registry_log.jsonl", "format": "JSON lines, append-only",
     "verifies": "hash chain (each line carries the sha256 of the previous one); artifacts loaded with verification",
     "bound": "read_bytes_bounded(MAX_REGISTRY_LOG_BYTES) (in the reader)"},
    {"reader": "rmf.ledger.Ledger", "files": "forecast ledger", "format": "SQLite (sqlite3; JSON text columns)",
     "verifies": "append-only triggers",
     "bound": "SQLITE_LIMIT_LENGTH = MAX_LEDGER_VALUE_BYTES on the connection; SQLite allocates no size from a header"},
    {"reader": "rmf.hpo", "files": "study.db, study.json, trial.json", "format": "Optuna RDB storage on SQLite "
     "(Optuna's own format) + JSON", "verifies": "records against storage",
     "bound": "a study directory the caller owns; SQLite allocates no size from a header"},
    {"reader": "rmf.config / rmf.profiles / rmf.trainer.load_weights", "files": "defaults.json, protocol_weights*.json, "
     "configs", "format": "JSON", "verifies": "schema validation",
     "bound": "package data or the caller's own config files (kilobytes); schema-validated"},
    {"reader": "rmf.smoke.read_smoke_arrays", "files": "rmf/_data/smoke_bars_*.npz", "format": "numpy npz, "
     "np.load(allow_pickle=False), integer arrays", "verifies": "the generator (test_release.py)",
     "bound": "load_npz_checked = check_npz_file, then np.load (in the reader)"},
)


class UnsafeFile(ValueError):
    """A file failed a structural pre-check (the message says which bound)."""


# =====================================================================================================================
# static scans (AST; nothing is imported)
# =====================================================================================================================
def package_root() -> Path:
    return Path(__file__).resolve().parent


def _modules(root: Path) -> Iterable[tuple[str, ast.AST]]:
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        # Python source encoding, including BOM and PEP 263 cookies.
        with tokenize.open(p) as source:
            yield p.relative_to(root).as_posix(), ast.parse(source.read(), filename=str(p))


def _top(name: str | None) -> str:
    return (name or "").split(".")[0]


def scan_network(root: str | Path | None = None) -> dict:
    """Imports of network modules in the package (module docstring).  ``findings`` empty = clean."""
    root = Path(root) if root is not None else package_root()
    findings, allowed, files = [], [], 0
    for rel, tree in _modules(root):
        files += 1
        name = rel.rsplit("/", 1)[-1]
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            mods: list[tuple[str, str]] = []
            if isinstance(node, ast.Import):
                mods = [(_top(a.name), a.asname or a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                mods = [(_top(node.module), a.asname or a.name) for a in node.names]
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(
                    node.args[0].value, str):
                f = node.func
                fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
                if fname in ("import_module", "__import__") and _top(node.args[0].value) in NETWORK_MODULES:
                    findings.append({"file": rel, "line": node.lineno, "what": f"dynamic import of {node.args[0].value}"})
            for mod, bound in mods:
                if mod not in NETWORK_MODULES:
                    continue
                if (name, mod) in ALLOWED_NETWORK_USES and isinstance(node, ast.Import):
                    aliases[bound] = mod
                    continue
                findings.append({"file": rel, "line": node.lineno, "what": f"import of {mod}"})
        for node in ast.walk(tree):                              # attributes used of an allowed import
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                mod = aliases[node.value.id]
                ok = node.attr in ALLOWED_NETWORK_USES[(name, mod)]
                (allowed if ok else findings).append({"file": rel, "line": node.lineno, "what": f"{mod}.{node.attr}"})
    return {"root": str(root), "files": files, "findings": findings, "allowed": allowed}


def _kw(call: ast.Call, name: str):
    for k in call.keywords:
        if k.arg == name:
            return k.value
    return None


def scan_loaders(root: str | Path | None = None) -> dict:
    """Every ``torch.load`` / ``np.load`` call and every pickle-capable import (module docstring)."""
    root = Path(root) if root is not None else package_root()
    out: dict = {"root": str(root), "torch_load": [], "np_load": [], "checkpoint_reads": [], "findings": []}
    for rel, tree in _modules(root):
        # Resolve explicit import aliases. This is a static convention scan,
        # not a general proof against dynamic Python execution.
        modules = {"torch": "torch", "np": "numpy", "numpy": "numpy", "pd": "pandas"}
        direct = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("torch", "numpy", "pandas"):
                        modules[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and not node.level:
                for a in node.names:
                    if (node.module, a.name) in (("torch", "load"), ("numpy", "load"), ("pandas", "read_pickle")):
                        direct[a.asname or a.name] = (node.module, a.name)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for n in names:
                    if _top(n) in PICKLE_MODULES:
                        out["findings"].append({"file": rel, "line": node.lineno, "what": f"import of {n}"})
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if isinstance(f, ast.Name) and f.id in ("eval", "exec"):
                out["findings"].append({"file": rel, "line": node.lineno, "what": f"call of {f.id}"})
            fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if fname in CHECKPOINT_READERS:
                out["checkpoint_reads"].append({"file": rel, "line": node.lineno, "call": fname})
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                owner, attr = modules.get(f.value.id, f.value.id), f.attr
                display = f"{f.value.id}.{attr}"
            elif isinstance(f, ast.Name) and f.id in direct:
                owner, attr = direct[f.id]
                display = f"{owner}.{attr}"
            else:
                continue
            if attr == "read_pickle":
                out["findings"].append({"file": rel, "line": node.lineno, "what": display})
            if owner == "torch" and attr == "load":
                wo = _kw(node, "weights_only")
                safe = (isinstance(wo, ast.Constant) and wo.value is True
                        and not any(k.arg is None for k in node.keywords)
                        and not any(isinstance(a, ast.Starred) for a in node.args))
                out["torch_load"].append({"file": rel, "line": node.lineno, "weights_only": safe})
                if rel.rsplit("/", 1)[-1] != TORCH_LOAD_HOME:
                    out["findings"].append({"file": rel, "line": node.lineno,
                                            "what": "raw torch.load outside rmf.security (use security.load_checkpoint)"})
                if not safe:
                    out["findings"].append({"file": rel, "line": node.lineno, "what": "torch.load without weights_only=True"})
            if owner == "numpy" and attr == "load":
                ap = _kw(node, "allow_pickle")
                # numpy.load(file, mmap_mode, allow_pickle, ...): account for
                # positional arguments and unresolved star expansions too.
                unknown = any(k.arg is None for k in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args)
                if len(node.args) >= 3:
                    ap = node.args[2]
                safe = not unknown and (ap is None or (isinstance(ap, ast.Constant) and ap.value is False))
                out["np_load"].append({"file": rel, "line": node.lineno,
                                       "allow_pickle": "unverified expansion" if unknown else ("default (False)" if ap is None else ast.unparse(ap))})
                if not safe:
                    out["findings"].append({"file": rel, "line": node.lineno, "what": "np.load with allow_pickle"})
    return out


# =====================================================================================================================
# bounded structural pre-checks
# =====================================================================================================================
def _check_tensor_index(index: Any, blob_bytes: int, where: str) -> tuple[int, int]:
    import numpy as np

    if not isinstance(index, Mapping):
        raise UnsafeFile(f"{where}: the tensor index is not an object")
    total = values = 0
    regions = []
    for name, ix in index.items():
        if not isinstance(ix, Mapping) or set(ix) != {"dtype", "shape", "offset", "nbytes"}:
            raise UnsafeFile(f"{where}: tensor {name!r} has no dtype / shape / offset / nbytes entry")
        if ix["dtype"] not in ARTIFACT_DTYPES:
            raise UnsafeFile(f"{where}: tensor {name!r} has dtype {ix['dtype']!r} (allowed: {ARTIFACT_DTYPES})")
        shape, off, nb = ix["shape"], ix["offset"], ix["nbytes"]
        if not (isinstance(shape, list) and all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape)):
            raise UnsafeFile(f"{where}: tensor {name!r} has shape {shape!r}")
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (off, nb)):
            raise UnsafeFile(f"{where}: tensor {name!r} has offset / nbytes {off!r} / {nb!r}")
        n = math.prod(shape)
        if nb != n * np.dtype(ix["dtype"]).itemsize:
            raise UnsafeFile(f"{where}: tensor {name!r} declares {nb} bytes for shape {shape} of {ix['dtype']}")
        if off + nb > blob_bytes:
            raise UnsafeFile(f"{where}: tensor {name!r} ends at byte {off + nb} of a {blob_bytes}-byte blob")
        if nb:
            regions.append((off, off + nb, name))
        total += nb
        values += n
    # Each stored tensor owns a disjoint byte range. Otherwise the sum
    # of copied tensor buffers can be much larger than the bounded file.
    end = 0
    for start, stop, name in sorted(regions):
        if start < end:
            raise UnsafeFile(f"{where}: tensor {name!r} overlaps another tensor region")
        end = stop
    return total, values


def _artifact_header(prefix: bytes, read_header, size: int, where: str, max_bytes: int,
                     max_header_bytes: int) -> tuple[dict, dict]:
    """Shared bounds of an artifact: total size, magic, header length (before the header is read), header JSON, tensor
    index.  ``read_header(hlen)`` returns the header bytes; nothing larger than ``max_header_bytes`` is ever read."""
    if size > max_bytes:
        raise UnsafeFile(f"{where}: {size} bytes > the limit of {max_bytes}")
    if size < len(_ART_MAGIC) + 8 + 32 or prefix[:len(_ART_MAGIC)] != _ART_MAGIC:
        raise UnsafeFile(f"{where}: not an rmf artifact")
    (hlen,) = struct.unpack("<Q", prefix[len(_ART_MAGIC):len(_ART_MAGIC) + 8])
    room = size - len(_ART_MAGIC) - 8 - 32
    if hlen > max_header_bytes or hlen > room:
        raise UnsafeFile(f"{where}: header of {hlen} bytes (limit {max_header_bytes}, room {room})")
    raw = read_header(hlen)
    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj
    try:
        header = json.loads(bytes(raw).decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise UnsafeFile(f"{where}: the header is not UTF-8 JSON ({exc})") from None
    if not isinstance(header, Mapping):
        raise UnsafeFile(f"{where}: the header is not an object")
    tbytes, values = _check_tensor_index(header.get("tensors"), room - hlen, where)
    info = {"file_bytes": size, "header_bytes": int(hlen), "tensor_bytes": tbytes, "n_tensors": len(header["tensors"]),
            "n_values": values, "schema": header.get("schema")}
    return info, header


def check_artifact_file(path: str | Path, *, max_bytes: int = MAX_ARTIFACT_BYTES,
                        max_header_bytes: int = MAX_HEADER_BYTES) -> dict:
    """Structure of an ``rmf`` artifact file within bounds, reading only the prefix and the header (module docstring).
    Returns ``{"file_bytes", "header_bytes", "tensor_bytes", "n_tensors", "n_values", "schema"}``; raises
    :class:`UnsafeFile`."""
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as fh:
        prefix = fh.read(len(_ART_MAGIC) + 8)
        info, _ = _artifact_header(prefix, fh.read, size, str(p), max_bytes, max_header_bytes)
    return info


def check_artifact_bytes(data, *, max_bytes: int = MAX_ARTIFACT_BYTES, max_header_bytes: int = MAX_HEADER_BYTES,
                         where: str = "<artifact bytes>") -> tuple[dict, dict]:
    """:func:`check_artifact_file` for artifact bytes in memory (``bytes`` / ``bytearray`` / ``memoryview``); returns
    ``(info, header)``.  Nothing is copied but the header."""
    mv = memoryview(data).cast("B")
    n = len(_ART_MAGIC) + 8
    return _artifact_header(bytes(mv[:n]), lambda hlen: mv[n:n + hlen], mv.nbytes, where, max_bytes, max_header_bytes)


def read_bytes_bounded(path: str | Path, max_bytes: int, what: str = "file") -> bytes:
    """The bytes of ``path`` if it holds at most ``max_bytes`` (checked before reading, and again while reading: a file
    that grows beyond the limit is refused too); :class:`UnsafeFile` otherwise.

    Bound individual read requests independently of the file size limit. The returned bytes still hold the whole file.
    """
    p = Path(path)
    size = p.stat().st_size
    if size > max_bytes:
        raise UnsafeFile(f"{p}: {what} of {size} bytes > the limit of {max_bytes}")
    chunks = []
    remaining = max_bytes
    with open(p, "rb") as fh:
        # Read one byte past the allowed length at most, including when the file matched the limit at stat.
        while chunk := fh.read(min(1 << 20, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise UnsafeFile(f"{p}: {what} grew beyond the limit of {max_bytes} bytes while being read")
            chunks.append(chunk)
    return b"".join(chunks)


def check_checkpoint_file(path: str | Path, *, max_bytes: int = MAX_CHECKPOINT_BYTES) -> dict:
    """A torch checkpoint (zip) within bounds before ``torch.load``: file <= ``max_bytes``, every member STORED
    (uncompressed, as ``torch.save`` writes it) with its declared size inside the file, the declared sizes summing to at
    most the file size.  torch's reader allocates each record by the size its zip entry declares; this bounds it.
    Returns ``{"file_bytes", "members", "declared_bytes"}``; raises :class:`UnsafeFile`."""
    p = Path(path)
    size = p.stat().st_size
    if size > max_bytes:
        raise UnsafeFile(f"{p}: checkpoint of {size} bytes > the limit of {max_bytes}")
    try:
        zf = zipfile.ZipFile(p)
    except (zipfile.BadZipFile, OSError) as exc:
        raise UnsafeFile(f"{p}: not a torch checkpoint (zip): {exc}") from None
    total = 0
    with zf:
        infos = zf.infolist()
        if len({i.filename for i in infos}) != len(infos):
            raise UnsafeFile(f"{p}: duplicate checkpoint archive member")
        for info in infos:
            if info.compress_type != zipfile.ZIP_STORED or info.file_size != info.compress_size:
                raise UnsafeFile(f"{p}: member {info.filename!r} is compressed (torch.save stores members)")
            if info.header_offset + info.file_size > size:
                raise UnsafeFile(f"{p}: member {info.filename!r} declares {info.file_size} bytes past the end of the file")
            total += info.file_size
    if total > size:
        raise UnsafeFile(f"{p}: members declare {total} bytes in a {size}-byte file")
    return {"file_bytes": size, "members": len(infos), "declared_bytes": total}


def load_checkpoint(path: str | Path, *, max_bytes: int = MAX_CHECKPOINT_BYTES, map_location=None):
    """:func:`check_checkpoint_file`, then ``torch.load(path, weights_only=True)`` -- the one checkpoint reader the
    package's training modules are meant to call."""
    import torch

    check_checkpoint_file(path, max_bytes=max_bytes)
    return torch.load(path, weights_only=True, map_location=map_location)


def check_npz_file(path: str | Path, *, max_bytes: int = MAX_STATE_BYTES) -> dict:
    """An ``.npz`` whose every member is a ``.npy`` without object dtype, whose declared array bytes equal the member's
    size, and whose total is <= ``max_bytes`` -- read from the zip directory and each member's ``.npy`` header only.
    Returns ``{"members", "declared_bytes", "file_bytes"}``; raises :class:`UnsafeFile`."""
    import numpy as np
    from numpy.lib import format as F

    p = Path(path)
    try:
        zf = zipfile.ZipFile(p)
    except (zipfile.BadZipFile, OSError) as exc:
        raise UnsafeFile(f"{p}: not a zip archive ({exc})") from None
    total, members = 0, {}
    with zf:
        for info in zf.infolist():
            if not info.filename.endswith(".npy"):
                raise UnsafeFile(f"{p}: member {info.filename!r} is not a .npy array")
            if info.filename[:-4] in members:
                raise UnsafeFile(f"{p}: duplicate npz member {info.filename!r}")
            total += info.file_size
            if total > max_bytes:
                raise UnsafeFile(f"{p}: more than {max_bytes} bytes of arrays")
            with zf.open(info) as fh:
                try:
                    major, _ = F.read_magic(fh)
                    reader = F.read_array_header_1_0 if major == 1 else F.read_array_header_2_0
                    shape, _fortran, dtype = reader(fh)
                except ValueError as exc:
                    raise UnsafeFile(f"{p}: member {info.filename!r} has no valid .npy header ({exc})") from None
                hdr = fh.tell() if hasattr(fh, "tell") else None
            if dtype.hasobject:
                raise UnsafeFile(f"{p}: member {info.filename!r} has an object dtype (pickle)")
            declared = math.prod(shape) * np.dtype(dtype).itemsize
            if hdr is None or declared + hdr != info.file_size:
                raise UnsafeFile(f"{p}: member {info.filename!r} declares {declared} array bytes in a "
                                 f"{info.file_size}-byte member")
            members[info.filename[:-4]] = {"dtype": str(dtype), "shape": list(shape), "bytes": declared}
    return {"members": members, "declared_bytes": total, "file_bytes": p.stat().st_size}


def load_npz_checked(path: str | Path, *, max_bytes: int = MAX_STATE_BYTES) -> dict:
    """:func:`check_npz_file`, then ``np.load(allow_pickle=False)`` of every member."""
    import numpy as np

    check_npz_file(path, max_bytes=max_bytes)
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def artifact_size_bytes(header_bytes: int, tensor_shapes: Mapping[str, tuple], dtype: str = "float32") -> int:
    """The exact size of an artifact file from its header length and tensors (8-byte aligned blob, 32-byte trailer):
    ``8 + 8 + header_bytes + blob + 32`` -- the formula the size table is checked against."""
    import numpy as np

    item = np.dtype(dtype).itemsize
    blob = 0
    for name in sorted(tensor_shapes):
        blob += (-blob) % 8
        blob += math.prod(tensor_shapes[name]) * item
    return len(_ART_MAGIC) + 8 + int(header_bytes) + blob + 32


# =====================================================================================================================
def report() -> dict:
    net, load = scan_network(), scan_loaders()
    return {"schema": SECURITY_SCHEMA, "package_root": str(package_root()), "network": net, "loaders": load,
            "limits": {"max_artifact_bytes": MAX_ARTIFACT_BYTES, "max_header_bytes": MAX_HEADER_BYTES,
                       "max_state_bytes": MAX_STATE_BYTES, "max_checkpoint_bytes": MAX_CHECKPOINT_BYTES,
                       "max_manifest_bytes": MAX_MANIFEST_BYTES, "max_registry_log_bytes": MAX_REGISTRY_LOG_BYTES,
                       "max_ledger_value_bytes": MAX_LEDGER_VALUE_BYTES, "artifact_dtypes": list(ARTIFACT_DTYPES)},
            "clean": not net["findings"] and not load["findings"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rmf.security", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None, help="write the report to this NEW file")
    args = ap.parse_args(argv)
    if args.json and Path(args.json).exists():
        print(f"request error: {args.json} exists", file=sys.stderr)
        return 2
    rep = report()
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    net, load = rep["network"], rep["loaders"]
    print(f"{'PASS' if not net['findings'] else 'FAIL'}  network imports: {net['files']} modules, "
          f"{len(net['findings'])} findings, allowed uses {[a['what'] for a in net['allowed']]}  ({net['root']})")
    print(f"{'PASS' if not load['findings'] else 'FAIL'}  loaders: torch.load x{len(load['torch_load'])} (all in "
          f"{TORCH_LOAD_HOME}, weights_only=True: {all(x['weights_only'] for x in load['torch_load'])}), checkpoint reads "
          f"x{len(load['checkpoint_reads'])}, np.load x{len(load['np_load'])}, "
          f"{len(load['findings'])} findings")
    for f in net["findings"] + load["findings"]:
        print(f"      {f['file']}:{f['line']}  {f['what']}")
    return 0 if rep["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
