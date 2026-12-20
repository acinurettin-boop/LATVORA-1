"""Artifact: weights + configs + scope + calibration with an integrity hash (minimal).

File layout (no pickle anywhere, so loading is weights-only by construction):

    magic  b"RMFART1\\n"                       8 bytes
    uint64 little-endian  header_len
    header  UTF-8 JSON (schema, model_id, kind, configs, scope, calibration, meta, parent_model_id,
                        update_kind, created_at, tensors{name: dtype/shape/offset/nbytes})
    blob    concatenated raw little-endian tensor bytes (each tensor 8-byte aligned)
    trailer sha256 over every preceding byte (whole-file integrity digest)

``model_id = sha256(tensors + configs + scope.supported + calibration + parent + update_kind)``; it does not
depend on ``created_at`` or ``meta`` so identical training results give the same id.  ``load_artifact`` verifies
both the trailer and the recomputed ``model_id`` and raises ``ArtifactIntegrityError`` on any mismatch.

Schema v2 (``artifact.schema="v2"``; default ``"v1"``, whose files are
written and read byte-for-byte as before).  Same layout and magic; the header's ``schema`` is ``rmf-artifact/v2`` and it
carries, besides the v1 fields, the fields of :data:`V2_HEADER_FIELDS`:

    cat_vocab       {category field: ordered values} used at training (code = position + 1, 0 = UNKNOWN); inference maps
                    category VALUES through it, never through the store's own lists
    feature_schema  {"features": [...], "query_scalars": [...]} ordered column names actually present
    basis_version   version of the query basis (e.g. "termstruct-v1")
    core_version    "latvora-core/1"
    variant         "SELF" | "REL" | null
    base_model_id   null (reserved: the SELF model a REL model is built on)
    predict_limits  {"max_age_bars", "max_store_age_bars"} in force at training (``api.predict`` reads them from here)

and in ``scope``: ``dh_range = {"delays": [...], "h_min", "h_max"}`` (the trained range) and ``scope_mode`` ("grid" |
"range").  The v2 ``model_id`` additionally covers all of these (:func:`v2_identity`).  Under either schema a scope with
``research_evidence = false`` (``protocol.seal_policy="external"``, ``rmf.policy``) enters the id as well, so the flag cannot
be removed without changing the id; a scope without the flag hashes exactly as before.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import struct
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SCHEMA",
    "SCHEMA_V2",
    "SCHEMAS",
    "CORE_VERSION",
    "V2_HEADER_FIELDS",
    "V2_SCOPE_FIELDS",
    "VARIANTS",
    "MAGIC",
    "KIND_NET",
    "KIND_A",
    "ArtifactIntegrityError",
    "ArtifactUnsafeError",
    "Artifact",
    "v2_identity",
    "identity_extra",
    "compute_model_id",
    "schema_key_of",
    "v2_fields_of",
    "make_scope",
    "save_artifact",
    "load_artifact",
    "load_artifact_bytes",
    "file_sha256",
]

SCHEMA = "rmf-artifact/v1"
SCHEMA_V2 = "rmf-artifact/v2"
SCHEMAS = {"v1": SCHEMA, "v2": SCHEMA_V2}                     # config value (``artifact.schema``) -> header string
CORE_VERSION = "latvora-core/1"
V2_HEADER_FIELDS = (
    "cat_vocab",
    "feature_schema",
    "basis_version",
    "core_version",
    "variant",
    "base_model_id",
    "predict_limits",
)
V2_SCOPE_FIELDS = ("dh_range", "scope_mode")                  # the v2 fields that live in ``scope``
VARIANTS = ("SELF", "REL", None)
MAGIC = b"RMFART1\n"
KIND_NET = "net"
KIND_A = "reference_a"
_ALIGN = 8
_TRAILER_BYTES = 32
_ALLOWED_DTYPE_KINDS = frozenset({"b", "i", "u", "f", "c"})
_REQUIRED_V1_HEADER_FIELDS = (
    "schema",
    "model_id",
    "kind",
    "configs",
    "scope",
    "calibration",
    "parent_model_id",
    "update_kind",
    "created_at",
    "tensors",
)


class ArtifactIntegrityError(RuntimeError):
    """Raised when an artifact fails integrity, schema, or structural verification."""


class ArtifactUnsafeError(ArtifactIntegrityError):
    """An artifact refused by a structural bound (``rmf.security``: size, header length, tensor index) before anything was
    allocated from its header.  A subclass of :class:`ArtifactIntegrityError`, so existing handlers keep working."""


def information_end(scope: Mapping) -> int:
    """Exclusive next-data boundary including acceptance rows of older update artifacts."""
    selection = scope.get("selection_span") or scope["validation_span"]
    acceptance = (scope.get("acceptance_span") or
                  ((scope.get("update") or {}).get("spans") or {}).get("acceptance"))
    end = max(int(selection[1]), int(acceptance[1])) if acceptance else int(selection[1])
    last = scope.get("available_from")
    return end if last is None else max(end, int(last) + 1)


def _is_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _is_finite_number(x: Any) -> bool:
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    )


def _is_distinct_str_seq(x: Any) -> bool:
    return (
        isinstance(x, (list, tuple))
        and all(isinstance(item, str) for item in x)
        and len(set(x)) == len(x)
    )


def _canon(obj: Any) -> bytes:
    """Canonical deterministic UTF-8 JSON bytes (RFC 8259 compliant; rejects NaN/Infinity)."""
    def default(o: Any) -> Any:
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, frozenset)):
            return sorted(o, key=_canon)
        if isinstance(o, Mapping):
            return dict(o)
        raise TypeError(f"not JSON serialisable: {type(o)}")

    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=default,
    ).encode("utf-8")


def _canonical_dtype_str(dt: np.dtype) -> str:
    """Endian-agnostic canonical dtype name (e.g. ``'float32'``, ``'int64'``, ``'bool'``)."""
    return dt.newbyteorder("=").name


def _to_numpy(t: Any) -> np.ndarray:
    """Convert array-like or torch tensor to a C-contiguous little-endian NumPy array without altering ndim."""
    if isinstance(t, np.ndarray):
        a = t
    elif hasattr(t, "detach"):  # torch tensor
        a = t.detach().cpu().contiguous().numpy()
    else:
        a = np.asarray(t)
    if a.dtype.hasobject or a.dtype.kind not in _ALLOWED_DTYPE_KINDS:
        raise TypeError(f"unsupported tensor dtype for artifact storage: {a.dtype!r}")
    if a.dtype.byteorder == ">" or (
        a.dtype.byteorder == "=" and sys.byteorder != "little" and a.dtype.itemsize > 1
    ):
        a = a.astype(a.dtype.newbyteorder("<"), order="C", copy=True)
    elif not a.flags.c_contiguous:
        a = np.array(a, order="C", copy=True)
    return a


def _as_byte_view(a: np.ndarray) -> memoryview:
    """Zero-copy 1-D byte memoryview over a C-contiguous NumPy array (handles 0-D and empty arrays)."""
    return memoryview(a.reshape(-1).view(np.uint8))


def _check_research_evidence_flag(scope: Mapping[str, Any]) -> None:
    if "research_evidence" in scope and not isinstance(scope["research_evidence"], bool):
        raise ValueError(
            f"scope['research_evidence'] must be a bool when present, got {type(scope['research_evidence']).__name__}"
        )


def v2_identity(fields: Mapping[str, Any], scope: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a v2 header the model id covers besides the v1 payload: every :data:`V2_HEADER_FIELDS` entry and the
    :data:`V2_SCOPE_FIELDS` of the scope (a missing entry is ``None``)."""
    out = {k: fields.get(k) for k in V2_HEADER_FIELDS}
    out.update({k: scope.get(k) for k in V2_SCOPE_FIELDS})
    return out


def identity_extra(
    schema: str,
    scope: Mapping[str, Any],
    fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Additional entries of the hashed payload: empty for a v1 artifact under the research seal policy (the id is exactly
    the earlier one); ``v2`` for a v2 artifact; ``research_evidence = false`` when the scope carries it."""
    if schema not in (SCHEMA, SCHEMA_V2):
        raise ValueError(f"unsupported schema {schema!r} (expected {SCHEMA!r} or {SCHEMA_V2!r})")
    _check_research_evidence_flag(scope)
    extra: dict[str, Any] = {}
    if schema == SCHEMA_V2:
        extra["v2"] = v2_identity(fields or {}, scope)
    if scope.get("research_evidence", True) is False:
        extra["research_evidence"] = False
    return extra


def compute_model_id(
    kind: str,
    tensors: Mapping[str, Any],
    configs: Mapping[str, Any],
    supported: list[Any],
    calibration: Mapping[str, Any],
    parent_model_id: str | None,
    update_kind: str,
    *,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """``extra`` (:func:`identity_extra`): entries added to the hashed payload; None / empty = the v1 payload unchanged."""
    payload: dict[str, Any] = {
        "kind": kind,
        "configs": configs,
        "supported": supported,
        "calibration": calibration,
        "parent": parent_model_id,
        "update_kind": update_kind,
    }
    for k, v in (extra or {}).items():
        if k in payload:
            raise ValueError(f"identity entry {k!r} collides with the v1 payload")
        payload[k] = v
    h = hashlib.sha256()
    h.update(_canon(payload))
    for name in sorted(tensors):
        if not isinstance(name, str):
            raise TypeError(f"tensor names must be str, got {type(name).__name__}")
        a = _to_numpy(tensors[name])
        h.update(name.encode("utf-8"))
        h.update(_canonical_dtype_str(a.dtype).encode("ascii"))
        h.update(_canon(list(a.shape)))
        mv = _as_byte_view(a)
        try:
            h.update(mv)
        finally:
            mv.release()
    return h.hexdigest()


@dataclass
class Artifact:
    path: str | None
    kind: str
    model_id: str
    configs: dict[str, Any]
    scope: dict[str, Any]
    calibration: dict[str, Any]
    meta: dict[str, Any]
    parent_model_id: str | None
    update_kind: str
    created_at: str
    tensors: dict[str, np.ndarray] = field(repr=False, default_factory=dict)  # name -> np.ndarray
    schema: str = SCHEMA
    # ---- schema v2 header fields (None for a v1 artifact) ----
    cat_vocab: dict[str, list[str]] | None = None
    feature_schema: dict[str, list[str]] | None = None
    basis_version: str | None = None
    core_version: str | None = None
    variant: str | None = None
    base_model_id: str | None = None
    predict_limits: dict[str, Any] | None = None

    @property
    def is_v2(self) -> bool:
        return self.schema == SCHEMA_V2

    @property
    def research_evidence(self) -> bool:
        """False only for an artifact trained under ``protocol.seal_policy="external"`` (``rmf.policy``)."""
        return self.scope.get("research_evidence", True) is not False

    def state_dict(self, device: Any = None) -> dict[str, Any]:
        """Tensors as a torch state dict (lazy torch import)."""
        import torch

        sd = {}
        for k, v in self.tensors.items():
            t = torch.from_numpy(np.array(v, order="C", copy=True))
            sd[k] = t.to(device) if device is not None else t
        return sd


def schema_key_of(art: Artifact) -> str:
    """``"v1"`` | ``"v2"``: the ``schema`` argument of :func:`save_artifact` that re-writes ``art`` in its own schema."""
    return "v2" if art.is_v2 else "v1"


def v2_fields_of(art: Artifact) -> dict[str, Any] | None:
    """The ``v2`` argument of :func:`save_artifact` for a derived artifact that keeps ``art``'s header fields (None for v1)."""
    return {k: copy.deepcopy(getattr(art, k)) for k in V2_HEADER_FIELDS} if art.is_v2 else None


def make_scope(
    *,
    target_bar_seconds: float,
    history_bars: int,
    dh: list[Any],
    context_contract: str,
    train_span: list[Any],
    selection_span: list[Any],
    available_from: int | None,
    seen_economic_ids: list[Any],
    data_version: str,
    versions: Mapping[str, Any] | None = None,
    self_only_supported: bool = True,
) -> dict[str, Any]:
    """Validation scope.  ``validated`` starts empty (only protocol-measured combinations may enter)."""
    if not _is_finite_number(target_bar_seconds) or float(target_bar_seconds) <= 0:
        raise ValueError(f"target_bar_seconds must be a positive finite number, got {target_bar_seconds!r}")
    if not _is_int(history_bars) or int(history_bars) < 0:
        raise ValueError(f"history_bars must be a non-negative integer, got {history_bars!r}")
    if available_from is not None and not _is_int(available_from):
        raise ValueError(f"available_from must be an integer or None, got {available_from!r}")
    parsed_dh: list[list[int]] = []
    for pair in dh:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"each dh entry must be a (delay, horizon) pair, got {pair!r}")
        d, h = pair
        if not _is_int(d) or not _is_int(h) or int(d) < 0 or int(h) < 1:
            raise ValueError(f"each dh pair must satisfy delay >= 0 and horizon >= 1, got {pair!r}")
        parsed_dh.append([int(d), int(h)])
    entry = {
        "target_bar_seconds": float(target_bar_seconds),
        "history_bars": int(history_bars),
        "dh": parsed_dh,
        "context_contract": str(context_contract),
    }
    return {
        "supported": [entry],
        "validated": [],
        "parent_validated": [],
        "train_span": list(train_span),
        "validation_span": list(selection_span),
        "selection_span": list(selection_span),
        "available_from": None if available_from is None else int(available_from),
        "seen_economic_ids": sorted(set(seen_economic_ids)),
        "data_versions": {"train": str(data_version)},
        "versions": dict(versions or {}),
        "self_only_supported": bool(self_only_supported),
    }


def _check_v2(fields: Mapping[str, Any], scope: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the v2 header fields (:data:`V2_HEADER_FIELDS`) and the v2 scope fields; returns the header fields."""
    if not isinstance(fields, Mapping):
        raise ValueError("v2 header fields must be a mapping")
    unknown = set(fields) - set(V2_HEADER_FIELDS)
    missing = set(V2_HEADER_FIELDS) - set(fields)
    if unknown or missing:
        raise ValueError(f"v2 header fields: unknown {sorted(unknown)}, missing {sorted(missing)}")

    vocab = fields["cat_vocab"]
    if not isinstance(vocab, Mapping) or not all(
        isinstance(k, str) and bool(k) and _is_distinct_str_seq(v) for k, v in vocab.items()
    ):
        raise ValueError("cat_vocab must map every non-empty category field to a list of distinct string values")

    fs = fields["feature_schema"]
    if (
        not isinstance(fs, Mapping)
        or set(fs) != {"features", "query_scalars"}
        or not _is_distinct_str_seq(fs["features"])
        or not _is_distinct_str_seq(fs["query_scalars"])
    ):
        raise ValueError(
            "feature_schema must be {'features': [...], 'query_scalars': [...]} of distinct string names"
        )

    basis_version = fields["basis_version"]
    if not isinstance(basis_version, str) or not basis_version:
        raise ValueError(f"basis_version must be a non-empty str, got {basis_version!r}")

    if fields["core_version"] != CORE_VERSION:
        raise ValueError(f"core_version must be {CORE_VERSION!r}, got {fields['core_version']!r}")

    if fields["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {fields['variant']!r}")

    base_model_id = fields["base_model_id"]
    if base_model_id is not None and (not isinstance(base_model_id, str) or not base_model_id):
        raise ValueError(f"base_model_id must be None or a non-empty str, got {base_model_id!r}")

    lim = fields["predict_limits"]
    if not isinstance(lim, Mapping) or set(lim) != {"max_age_bars", "max_store_age_bars"}:
        raise ValueError("predict_limits must be {'max_age_bars', 'max_store_age_bars'}")
    for k in ("max_age_bars", "max_store_age_bars"):
        val = lim[k]
        if val is not None and (not _is_finite_number(val) or float(val) < 0):
            raise ValueError(f"predict_limits[{k!r}] must be None or a non-negative finite number, got {val!r}")

    rng = scope.get("dh_range")
    if not isinstance(rng, Mapping) or set(rng) != {"delays", "h_min", "h_max"}:
        raise ValueError("a v2 scope needs dh_range = {'delays': [...], 'h_min', 'h_max'}")
    delays = rng["delays"]
    if not isinstance(delays, (list, tuple)) or not delays or not all(_is_int(d) and int(d) >= 0 for d in delays):
        raise ValueError("dh_range['delays'] must be a non-empty list of non-negative integers")
    h_min, h_max = rng["h_min"], rng["h_max"]
    if not _is_int(h_min) or not _is_int(h_max) or not (1 <= int(h_min) <= int(h_max)):
        raise ValueError("dh_range needs integer h_min and h_max with 1 <= h_min <= h_max")

    if scope.get("scope_mode") not in ("grid", "range"):
        raise ValueError("a v2 scope needs scope_mode in {'grid', 'range'}")

    return {k: fields[k] for k in V2_HEADER_FIELDS}


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync for crash durability on POSIX."""
    if os.name == "nt":
        return
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dfd)
    except OSError:
        pass
    finally:
        os.close(dfd)


def _publish_new_file(draft: str | os.PathLike[str], target: Path) -> None:
    """Publish a complete file atomically and refuse an existing target."""
    if os.name == "nt":
        os.rename(draft, target)  # Windows rename refuses a destination that already exists.
    else:
        os.link(draft, target)  # POSIX rename can replace an existing destination.


def save_artifact(
    path: str | os.PathLike[str],
    *,
    kind: str,
    tensors: Mapping[str, Any],
    configs: Mapping[str, Any],
    scope: Mapping[str, Any],
    calibration: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
    parent_model_id: str | None = None,
    update_kind: str = "train",
    overwrite: bool = False,
    schema: str = "v1",
    v2: Mapping[str, Any] | None = None,
    created_at: str | datetime | None = None,
) -> str:
    """Write the artifact atomically and return its ``model_id``.

    Existing files are never overwritten unless ``overwrite=True``.

    ``schema``: ``"v1"`` (default; the file is exactly the earlier one) or ``"v2"`` with ``v2`` = the
    :data:`V2_HEADER_FIELDS` (the scope must then hold ``dh_range`` and ``scope_mode``; module docstring).
    ``created_at``: the header's ``created_at`` (an ISO-8601 time; default = now, UTC).  It is the only header field that
    differs between two identical trainings (it is outside the model id), so a pinned value gives identical file bytes
    (``rmf.controls.TrainControls.created_at``)."""
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(f"{path} is a directory")
    if os.path.lexists(path) and not overwrite:
        raise FileExistsError(f"{path} exists (artifacts are never overwritten)")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"kind must be a non-empty str, got {kind!r}")
    if not isinstance(update_kind, str) or not update_kind:
        raise ValueError(f"update_kind must be a non-empty str, got {update_kind!r}")
    if parent_model_id is not None and (not isinstance(parent_model_id, str) or not parent_model_id):
        raise ValueError(f"parent_model_id must be None or a non-empty str, got {parent_model_id!r}")
    if not isinstance(tensors, Mapping):
        raise TypeError("tensors must be a mapping")
    if not isinstance(configs, Mapping):
        raise TypeError("configs must be a mapping")
    if not isinstance(scope, Mapping):
        raise TypeError("scope must be a mapping")
    if not isinstance(calibration, Mapping):
        raise TypeError("calibration must be a mapping")
    if meta is not None and not isinstance(meta, Mapping):
        raise TypeError("meta must be a mapping or None")
    if schema not in SCHEMAS:
        raise ValueError(f"artifact.schema must be one of {sorted(SCHEMAS)}, got {schema!r}")
    if (schema == "v2") != (v2 is not None):
        raise ValueError("the v2 header fields are given exactly with schema='v2'")
    if schema == "v1" and any(k in scope for k in V2_SCOPE_FIELDS):
        # e.g. a v2 artifact re-written by a caller that does not pass its schema on: never downgraded silently (the file
        # would keep the trained range but lose the vocabulary and the limits)
        raise ValueError(
            f"a v1 artifact cannot carry the v2 scope fields {V2_SCOPE_FIELDS}: write it with schema='v2' and "
            "the v2 header fields (artifact.v2_fields_of(parent))"
        )
    _check_research_evidence_flag(scope)
    fields = _check_v2(v2, scope) if schema == "v2" else {}

    arrs: dict[str, np.ndarray] = {}
    for k, v in tensors.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"tensor names must be non-empty strings, got {k!r}")
        arrs[k] = _to_numpy(v)

    sorted_names = sorted(arrs)
    model_id = compute_model_id(
        kind,
        arrs,
        configs,
        scope.get("supported", []),
        calibration,
        parent_model_id,
        update_kind,
        extra=identity_extra(SCHEMAS[schema], scope, fields),
    )

    # First pass: build tensor index without allocating a full blob copy in RAM.
    index: dict[str, dict[str, Any]] = {}
    offset = 0
    for name in sorted_names:
        a = arrs[name]
        offset += (-offset) % _ALIGN
        nbytes = int(a.nbytes)
        index[name] = {
            "dtype": _canonical_dtype_str(a.dtype),
            "shape": list(a.shape),
            "offset": offset,
            "nbytes": nbytes,
        }
        offset += nbytes

    if created_at is None:
        created_at_str = datetime.now(timezone.utc).isoformat()
    elif isinstance(created_at, datetime):
        created_at_str = created_at.isoformat()
    else:
        created_at_str = str(created_at)

    header: dict[str, Any] = {
        "schema": SCHEMAS[schema],
        "model_id": model_id,
        "kind": kind,
        "configs": dict(configs),
        "scope": dict(scope),
        "calibration": dict(calibration),
        "meta": dict(meta) if meta is not None else {},
        "parent_model_id": parent_model_id,
        "update_kind": update_kind,
        "created_at": created_at_str,
        "tensors": index,
    }
    header.update(fields)  # v2 only; a v1 header has exactly the earlier keys
    hb = _canon(header)
    prefix = MAGIC + struct.pack("<Q", len(hb)) + hb

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f:
            hasher = hashlib.sha256()
            f.write(prefix)
            hasher.update(prefix)
            written_blob = 0
            for name in sorted_names:
                pad = (-written_blob) % _ALIGN
                if pad:
                    zeros = b"\x00" * pad
                    f.write(zeros)
                    hasher.update(zeros)
                    written_blob += pad
                mv = _as_byte_view(arrs[name])
                try:
                    if len(mv):
                        f.write(mv)
                        hasher.update(mv)
                        written_blob += len(mv)
                finally:
                    mv.release()
            f.write(hasher.digest())
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            os.replace(tmp, path)
        else:
            _publish_new_file(tmp, path)
        _fsync_dir(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return model_id


def load_artifact(
    path: str | os.PathLike[str],
    *,
    verify: bool = True,
    max_bytes: int | None = None,
) -> Artifact:
    """Weights-only load with integrity verification (trailer digest + model_id recomputation).

    Bounded (``rmf.security``): the file's prefix and header are checked first (:func:`rmf.security.check_artifact_file`:
    size <= ``max_bytes`` (default ``MAX_ARTIFACT_BYTES``), header length, every tensor of an allowed dtype inside the
    blob with ``nbytes = prod(shape) * itemsize``) without reading the tensors; only then is the file read, with a bounded
    read, and the same checks run again on the bytes actually read.  A refusal is :class:`ArtifactUnsafeError`."""
    from . import security as SEC

    path = Path(path)
    limit = SEC.MAX_ARTIFACT_BYTES if max_bytes is None else int(max_bytes)
    try:
        SEC.check_artifact_file(path, max_bytes=limit)
        data = SEC.read_bytes_bounded(path, limit, "artifact")
    except SEC.UnsafeFile as exc:
        raise ArtifactUnsafeError(str(exc)) from None
    return _load_from_bytes(data, where=str(path), path=str(path), verify=verify, max_bytes=limit)


def load_artifact_bytes(
    blob: bytes | bytearray | memoryview,
    *,
    verify: bool = True,
    max_bytes: int | None = None,
    path: str | None = None,
) -> Artifact:
    """:func:`load_artifact` of artifact bytes held in memory (``bytes`` / ``bytearray`` / ``memoryview``): the same
    bounds, digest and model-id checks, no temporary file.  ``path`` is only recorded in ``Artifact.path`` (default
    None)."""
    from . import security as SEC

    limit = SEC.MAX_ARTIFACT_BYTES if max_bytes is None else int(max_bytes)
    return _load_from_bytes(blob, where=path or "<artifact bytes>", path=path, verify=verify, max_bytes=limit)


def _validate_loaded_header(header: Any, where: str) -> tuple[str, dict[str, Any]]:
    if not isinstance(header, Mapping):
        raise ArtifactIntegrityError(f"{where}: header must be a JSON object")
    missing_v1 = [k for k in _REQUIRED_V1_HEADER_FIELDS if k not in header]
    if missing_v1:
        raise ArtifactIntegrityError(f"{where}: header lacks required fields {missing_v1}")
    schema = header["schema"]
    if schema not in (SCHEMA, SCHEMA_V2):
        raise ArtifactIntegrityError(f"{where}: unsupported schema {schema!r}")
    for key in ("kind", "model_id", "update_kind", "created_at"):
        if not isinstance(header[key], str) or not header[key]:
            raise ArtifactIntegrityError(f"{where}: header[{key!r}] must be a non-empty string")
    parent_id = header["parent_model_id"]
    if parent_id is not None and (not isinstance(parent_id, str) or not parent_id):
        raise ArtifactIntegrityError(f"{where}: header['parent_model_id'] must be None or a non-empty string")
    for key in ("configs", "scope", "calibration", "tensors"):
        if not isinstance(header[key], Mapping):
            raise ArtifactIntegrityError(f"{where}: header[{key!r}] must be a JSON object")
    meta = header.get("meta", {})
    if not isinstance(meta, Mapping):
        raise ArtifactIntegrityError(f"{where}: header['meta'] must be a JSON object")
    scope = header["scope"]
    try:
        _check_research_evidence_flag(scope)
    except ValueError as exc:
        raise ArtifactIntegrityError(f"{where}: {exc}") from None

    if schema == SCHEMA:
        if any(k in scope for k in V2_SCOPE_FIELDS):
            raise ArtifactIntegrityError(
                f"{where}: v1 artifact must not carry v2 scope fields {V2_SCOPE_FIELDS}"
            )
        return schema, {}

    missing_v2 = [k for k in V2_HEADER_FIELDS if k not in header]
    if missing_v2:
        raise ArtifactIntegrityError(f"{where}: v2 header lacks {missing_v2}")
    fields = {k: header[k] for k in V2_HEADER_FIELDS}
    try:
        fields = _check_v2(fields, scope)
    except ValueError as exc:
        raise ArtifactIntegrityError(f"{where}: invalid v2 metadata: {exc}") from None
    return schema, fields


def _decode_tensor(blob: memoryview, name: str, ix: Any, where: str) -> np.ndarray:
    if not isinstance(ix, Mapping):
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} index must be a JSON object")
    try:
        offset = ix["offset"]
        nbytes = ix["nbytes"]
        shape = ix["shape"]
        dtype_name = ix["dtype"]
    except KeyError as exc:
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} missing index field {exc}") from None

    if not _is_int(offset) or not _is_int(nbytes) or int(offset) < 0 or int(nbytes) < 0:
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} has invalid offset/nbytes")
    offset_i, nbytes_i = int(offset), int(nbytes)
    if offset_i + nbytes_i > len(blob):
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} exceeds blob bounds")
    if not isinstance(shape, list) or not all(_is_int(d) and int(d) >= 0 for d in shape):
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} has invalid shape {shape!r}")
    shape_tuple = tuple(int(d) for d in shape)

    if not isinstance(dtype_name, str):
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} dtype must be a string")
    try:
        dt = np.dtype(dtype_name)
    except (TypeError, ValueError) as exc:
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} has invalid dtype {dtype_name!r}: {exc}") from None
    if dt.hasobject or dt.kind not in _ALLOWED_DTYPE_KINDS or dt.byteorder == ">":
        raise ArtifactIntegrityError(f"{where}: tensor {name!r} has disallowed dtype {dtype_name!r}")

    elem_count = math.prod(shape_tuple) if shape_tuple else 1
    if elem_count * dt.itemsize != nbytes_i:
        raise ArtifactIntegrityError(
            f"{where}: tensor {name!r} nbytes ({nbytes_i}) != prod(shape)*itemsize ({elem_count * dt.itemsize})"
        )

    dt_le = dt.newbyteorder("<") if dt.byteorder == "=" and dt.itemsize > 1 else dt
    dt_native = dt.newbyteorder("=") if dt.itemsize > 1 else dt

    if nbytes_i == 0:
        return np.empty(shape_tuple, dtype=dt_native)

    view: np.ndarray | None = None
    try:
        view = np.frombuffer(blob, dtype=dt_le, count=elem_count, offset=offset_i).reshape(shape_tuple)
        if sys.byteorder != "little" and dt_le.byteorder == "<" and dt_le.itemsize > 1:
            return view.astype(dt_native, order="C", copy=True)
        return np.array(view, order="C", copy=True)
    finally:
        view = None


def _load_from_bytes(
    data: bytes | bytearray | memoryview,
    *,
    where: str,
    path: str | None,
    verify: bool,
    max_bytes: int,
) -> Artifact:
    from . import security as SEC

    try:
        _, header = SEC.check_artifact_bytes(data, max_bytes=max_bytes, where=where)
    except SEC.UnsafeFile as exc:
        raise ArtifactUnsafeError(str(exc)) from None

    schema, fields = _validate_loaded_header(header, where)

    raw_mv = memoryview(data)
    mv: memoryview | None = None
    body: memoryview | None = None
    trailer: memoryview | None = None
    blob: memoryview | None = None
    try:
        mv = raw_mv.cast("B")
        min_size = len(MAGIC) + 8 + _TRAILER_BYTES
        if len(mv) < min_size:
            raise ArtifactIntegrityError(f"{where}: truncated artifact ({len(mv)} bytes)")
        body, trailer = mv[:-_TRAILER_BYTES], mv[-_TRAILER_BYTES:]
        if verify and not hmac.compare_digest(hashlib.sha256(body).digest(), trailer):
            raise ArtifactIntegrityError(f"{where}: integrity digest mismatch")
        (hlen,) = struct.unpack_from("<Q", body, len(MAGIC))
        hstart = len(MAGIC) + 8
        if hstart + hlen > len(body):
            raise ArtifactIntegrityError(f"{where}: header length {hlen} exceeds body bounds")
        blob = body[hstart + hlen:]
        tensors = {name: _decode_tensor(blob, name, ix, where) for name, ix in header["tensors"].items()}
    finally:
        for view_obj in (blob, trailer, body, mv, raw_mv):
            if view_obj is not None:
                view_obj.release()

    if verify:
        mid = compute_model_id(
            header["kind"],
            tensors,
            header["configs"],
            header["scope"].get("supported", []),
            header["calibration"],
            header["parent_model_id"],
            header["update_kind"],
            extra=identity_extra(schema, header["scope"], fields),
        )
        if not hmac.compare_digest(mid, header["model_id"]):
            raise ArtifactIntegrityError(f"{where}: model_id mismatch")

    return Artifact(
        path=path,
        kind=header["kind"],
        model_id=header["model_id"],
        configs=header["configs"],
        scope=header["scope"],
        calibration=header["calibration"],
        meta=header.get("meta", {}),
        parent_model_id=header["parent_model_id"],
        update_kind=header["update_kind"],
        created_at=header["created_at"],
        tensors=tensors,
        schema=schema,
        **fields,
    )


def file_sha256(path: str | os.PathLike[str]) -> str:
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()