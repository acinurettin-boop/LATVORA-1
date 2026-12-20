"""Safe continuation of a same-resolution seed ensemble using the native update engine.

Only candidate artifacts are produced. No registry mutation or promotion occurs.
Each seed keeps its own parent, full native replay/forgetting gate and checkpoint.
A partially completed run can resume without retraining successful seed members.
Cross-resolution stages and ensemble-level forward acceptance are deliberately NOT
claimed or silently inferred from individually accepted members.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .artifact import KIND_NET, _publish_new_file, file_sha256, load_artifact
from .calibration import EqualEvalWeights, ProtocolWeights
from . import security as SEC
import numpy as np

SCHEMA = "latrova-seed-update/v1"
MANIFEST = "seed_update.json"


class SeedUpdateError(ValueError):
    """Invalid or incompatible seed-ensemble continuation request."""


def _read_manifest(path: Path, *, native_report: bool = False) -> dict:
    """Read bounded JSON; reject ambiguous duplicate object keys.

    Old native update reports can contain nonfinite diagnostics, unlike our
    own manifest. They are read for outcome/identity only.
    """
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key {key!r}")
            out[key] = value
        return out
    def reject(value):
        raise ValueError(f"nonstandard JSON constant {value}")
    try:
        options = {"object_pairs_hook": unique}
        if not native_report:
            options["parse_constant"] = reject
        record = json.loads(SEC.read_bytes_bounded(path, SEC.MAX_MANIFEST_BYTES,
                                                   "seed manifest"), **options)
        if not isinstance(record, dict):
            raise ValueError("manifest must be a JSON object")
    except (OSError, ValueError, RecursionError, SEC.UnsafeFile) as exc:
        raise SeedUpdateError(f"invalid seed manifest {path}: {exc}") from exc
    return record


def _manifest_members(record):
    parents, children = record.get("parents"), record.get("members")
    if (not isinstance(parents, list) or not isinstance(children, list)
            or len(parents) < 2 or len(parents) != len(children)
            or any(not isinstance(v, dict) for v in parents + children)):
        raise SeedUpdateError("invalid or incomplete seed manifest membership")
    ids = ([p.get("model_id") for p in parents],
           [c.get("child_model_id") for c in children])
    for group in ids:
        if any(not isinstance(v, str) or not v for v in group) or len(set(group)) != len(group):
            raise SeedUpdateError("seed manifest requires distinct model identities")
    return parents, children


def _parent(path) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / "model.rmf"
    if not p.is_file():
        raise SeedUpdateError(f"parent artifact does not exist: {p}")
    return p.resolve()


def _config_snapshot(parent: Path, source):
    if isinstance(source, Mapping):
        config = copy.deepcopy(dict(source))
        raw = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    else:
        path = parent.parent / "config.json" if source is None else Path(source)
        if source is None and not path.is_file():
            return None, None
        raw = SEC.read_bytes_bounded(path, SEC.MAX_MANIFEST_BYTES, "seed training config")
        config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError("seed training config must be a JSON object")
    return config, hashlib.sha256(raw).hexdigest()


def _weights_snapshot(weights):
    if weights is None:
        return None, None
    if isinstance(weights, ProtocolWeights):
        snapshot = copy.deepcopy(weights)
    else:
        raw = SEC.read_bytes_bounded(Path(weights), SEC.MAX_MANIFEST_BYTES, "seed protocol weights")
        snapshot = ProtocolWeights.from_obj(json.loads(raw))
        snapshot.source_sha256 = hashlib.sha256(raw).hexdigest()
    if isinstance(snapshot, EqualEvalWeights):
        identity = {"rule": snapshot.version}
    else:
        identity = [snapshot.version, [(p, d, h, w) for (p, d, h), w in sorted(snapshot.table.items())]]
    raw = json.dumps(identity, allow_nan=False, separators=(",", ":")).encode()
    return snapshot, hashlib.sha256(raw).hexdigest()


def _contract(art) -> str:
    """Ignore seed weights/calibration values, compare trained input/output contract."""
    return json.dumps({
        "kind": art.kind,
        "net": art.configs.get("net"),
        "feature": art.configs.get("feature"),
        "label": art.configs.get("label"),
        "data": art.configs.get("data"),
        "supported": art.scope.get("supported"),
        "data_versions": art.scope.get("data_versions"),
        "cat_vocab": getattr(art, "cat_vocab", None),
        "research_evidence": art.scope.get("research_evidence"),
        "seen_economic_ids": sorted(art.scope.get("seen_economic_ids") or []),
        "dh_range": art.scope.get("dh_range"),
        "scope_mode": art.scope.get("scope_mode"),
        "history_free": art.scope.get("history_free"),
        "min_history_bars": art.scope.get("min_history_bars"),
        "calibration_method": art.calibration.get("method"),
        "tensor_shapes": {k: list(v.shape) for k, v in art.tensors.items()},
    }, sort_keys=True)


def _write_atomic(path: Path, obj: dict, *, replace: bool = True) -> None:
    """Publish complete JSON. Replacement is for the mutable run manifest."""
    draft = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".seed-update-", suffix=".tmp", delete=False) as fd:
            draft = Path(fd.name)
            json.dump(obj, fd, sort_keys=True, indent=2, default=str, allow_nan=False)
            fd.flush()
            os.fsync(fd.fileno())
        if replace:
            os.replace(draft, path)
        else:
            _publish_new_file(draft, path)
    finally:
        if draft is not None:
            draft.unlink(missing_ok=True)


def _verify_child(index: int, parent: dict, report: dict) -> None:
    child_path = report.get("artifact_path")
    if not child_path:
        raise SeedUpdateError(f"member {index}: updated but child artifact path is empty")
    path = Path(child_path)
    child = load_artifact(path)
    if child.kind != KIND_NET or child.parent_model_id != parent["model_id"]:
        raise SeedUpdateError(f"member {index}: child lineage does not match its parent")
    if not isinstance(report.get("child_model_id"), str) or child.model_id != report["child_model_id"]:
        raise SeedUpdateError(f"member {index}: child model ID missing or mismatch")
    if child.scope.get("validated"):
        raise SeedUpdateError(f"member {index}: update incorrectly inherited validated evidence")
    expected_sha = report.get("child_sha256")
    if not isinstance(expected_sha, str) or file_sha256(path) != expected_sha:
        raise SeedUpdateError(f"member {index}: child SHA-256 missing or changed")


def update_seed_ensemble(parents: Sequence, *, out_dir, device: str, new_start, new_end,
                         old_eval_start, old_eval_end, update_fn: Callable,
                         configs: Sequence | None = None, extra: Mapping | None = None,
                         store=None, store_path: str | None = None, weights=None,
                         resume: bool = False, controls=None) -> dict:
    """Continue every compatible seed from its own weights.

    Return a manifest of individual updates, NOT a validated/published ensemble.
    Conservative defaults: SE-bound gate, replay, and independent acceptance slice.
    A declined seed blocks the candidate; successful prior seeds remain resumable.
    """
    if isinstance(parents, (str, os.PathLike)) or not isinstance(parents, Sequence) or len(parents) < 2:
        raise SeedUpdateError("parents must contain at least two distinct seed artifacts")
    paths = [_parent(p) for p in parents]
    if len(set(paths)) != len(paths):
        raise SeedUpdateError("a parent artifact was supplied more than once")
    if configs is not None and (not isinstance(configs, Sequence) or
                               isinstance(configs, (str, bytes, os.PathLike)) or len(configs) != len(paths)):
        raise SeedUpdateError("configs must have one entry per parent seed")
    if extra is not None and not isinstance(extra, Mapping):
        raise SeedUpdateError("extra must be a mapping")
    policy = {"update.gate": "se_bound", "update.replay_fraction": 0.25,
              "update.accept_fraction": 0.25, "update.forget_max": 0.0, **dict(extra or {})}
    if policy["update.gate"] != "se_bound":
        raise SeedUpdateError("ensemble update requires update.gate=se_bound")
    for k in ("update.replay_fraction", "update.accept_fraction", "update.forget_max"):
        try:
            value = float(policy[k])
        except (TypeError, ValueError, OverflowError) as exc:
            raise SeedUpdateError(f"{k} must be finite") from exc
        if isinstance(policy[k], (bool, np.bool_)) or not math.isfinite(value):
            raise SeedUpdateError(f"{k} must be finite and numeric")
        if k == "update.forget_max":
            if value < 0:
                raise SeedUpdateError(f"{k} must be non-negative")
        elif not 0 < value < 1:
            raise SeedUpdateError(f"{k} must be strictly between 0 and 1")

    entries = []
    contracts = []
    for path in paths:
        art = load_artifact(path)
        if art.kind != KIND_NET:
            raise SeedUpdateError("only neural seed artifacts can be incrementally updated")
        entries.append({"path": str(path), "model_id": art.model_id, "sha256": file_sha256(path)})
        contracts.append(_contract(art))
    if len({e["model_id"] for e in entries}) != len(entries):
        raise SeedUpdateError("each seed must have a distinct model ID")
    if len(set(contracts)) != 1:
        raise SeedUpdateError("seed artifacts have incompatible model/input contracts")

    try:
        snapshots = [_config_snapshot(path, None if configs is None else configs[i]) for i, path in enumerate(paths)]
        weights, weights_identity = _weights_snapshot(weights)
    except (OSError, TypeError, ValueError, SEC.UnsafeFile) as exc:
        raise SeedUpdateError(f"cannot capture seed update inputs: {exc}") from exc
    input_identity = {"configs": [identity for _, identity in snapshots], "weights": weights_identity}
    request = {"device": str(device), "new_start": str(new_start), "new_end": str(new_end),
               "old_eval_start": str(old_eval_start), "old_eval_end": str(old_eval_end),
               "store_path": str(store_path) if store_path is not None else None,
               "store_version": getattr(store, "data_version", None) if store is not None else None,
               "configs": [str(c) for c in configs] if configs is not None else None}
    out = Path(out_dir).resolve()
    report_path = out / MANIFEST
    if resume:
        if not report_path.is_file():
            raise SeedUpdateError("resume requires the existing seed_update.json")
        record = _read_manifest(report_path)
        if record.get("schema") != SCHEMA or record.get("parents") != entries:
            raise SeedUpdateError("parent artifacts changed since the interrupted run")
        if record.get("policy") != policy or record.get("request") != request:
            raise SeedUpdateError("update request or policy changed; start a new candidate instead")
        if "input_identity" in record and record["input_identity"] != input_identity:
            raise SeedUpdateError("seed config or protocol weights changed since the interrupted run")
        record.setdefault("input_identity", input_identity)
    else:
        if out.exists():
            raise FileExistsError(f"{out} already exists; refusing to overwrite seed updates")
        out.mkdir(parents=True)
        record = {"schema": SCHEMA, "state": "in_progress", "parents": entries,
                  "policy": policy, "request": request, "input_identity": input_identity,
                  "members": [], "promoted": False, "validated": False}
        _write_atomic(report_path, record)

    members = record.get("members")
    if (not isinstance(members, list) or len(members) > len(entries)
            or any(not isinstance(m, dict) or type(m.get("index")) is not int or m["index"] != i
                   or m.get("outcome") not in ("updated", "parent_kept", "interrupted")
                   or (i < len(members) - 1 and m["outcome"] != "updated")
                   for i, m in enumerate(members))):
        raise SeedUpdateError("invalid resume member sequence")
    if record.get("promoted") is not False or record.get("validated") is not False:
        raise SeedUpdateError("seed update manifest cannot be promoted or validated")
    for i, entry in enumerate(entries):
        if i < len(members) and members[i].get("outcome") == "updated":
            _verify_child(i, entry, members[i])
            continue
        if i < len(members) and members[i].get("outcome") == "parent_kept":
            record["state"] = "blocked"
            _write_atomic(report_path, record)
            break
        member_dir = out / f"member_{i:02d}"
        resuming_member = bool(resume and member_dir.exists() and any(member_dir.iterdir()))
        if resuming_member and (member_dir / "update.json").exists():
            # Native update finished before our manifest write. Recover without
            # training the member again or overwriting its artifact.
            native = _read_manifest(member_dir / "update.json", native_report=True)
            result = {"outcome": native["outcome"], "child_model_id": native.get("child_model_id"),
                      "artifact_path": str(member_dir / "model.rmf") if native["outcome"] == "updated" else None}
        else:
            try:
                result = update_fn(
                    entry["path"], out_dir=member_dir, device=device,
                    new_start=new_start, new_end=new_end,
                    old_eval_start=old_eval_start, old_eval_end=old_eval_end,
                    config=snapshots[i][0], extra=policy,
                    store=store, store_path=store_path, weights=weights,
                    resume=resuming_member, controls=controls)
            except Exception:
                record["state"] = "failed"
                _write_atomic(report_path, record)
                raise
        if file_sha256(entry["path"]) != entry["sha256"]:
            raise SeedUpdateError(f"member {i}: parent artifact changed")
        outcome = result.get("outcome")
        if outcome not in ("updated", "parent_kept", "interrupted"):
            raise SeedUpdateError(f"member {i}: unknown native update outcome: {outcome!r}")
        row = {"index": i, "outcome": outcome, "artifact_path": result.get("artifact_path"),
               "child_model_id": result.get("child_model_id")}
        if outcome == "updated":
            if not row["artifact_path"]:
                raise SeedUpdateError(f"member {i}: no updated artifact")
            row["child_sha256"] = file_sha256(row["artifact_path"])
            _verify_child(i, entry, row)
        members = members[:i] + [row]
        record["members"] = members
        record["state"] = "paused" if outcome == "interrupted" else "blocked" if outcome == "parent_kept" else "in_progress"
        _write_atomic(report_path, record)
        if outcome != "updated":
            break
    else:
        if len(members) == len(entries) and all(m["outcome"] == "updated" for m in members):
            children = [load_artifact(m["artifact_path"]) for m in members]
            if len({_contract(a) for a in children}) != 1:
                raise SeedUpdateError("child seed artifacts are not mutually compatible")
            record["state"] = "candidate_needs_independent_validation"
            _write_atomic(report_path, record)
    return {"schema": SCHEMA, "action": "update_seed_ensemble", "state": record["state"],
            "n_seeds": len(entries), "n_completed": sum(m["outcome"] == "updated" for m in record["members"]),
            "members": record["members"], "manifest_path": str(report_path),
            "promoted": False, "validated": False, "requires_forward_ensemble_validation": True}
