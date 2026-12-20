"""Independent, fail-closed evaluation of a native seed-update candidate.

This gate reads immutable model artifacts and caller-supplied matched, matured
shadow-prediction rows. It does NOT generate training labels, retrain weights,
modify the ensemble, register models or promote champions.

For a row each seed's calibrated law is combined with equal seed weights,
exactly as native api.predict does. CRPS is standardized by a positive
as-of normalizer shared between parent and child. Time-block paired
statistics and the native se_bound acceptance rule reject uncertain wins
or unacceptable forgetting. Source-record provenance must be audited by
the calling evaluator; a row-level gate cannot prove externally supplied
market data genuine.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import dist as D
from . import update as U
from .artifact import file_sha256, load_artifact
from .config import iso_to_ns
from .seed_update import (MANIFEST, SCHEMA as SEED_SCHEMA, SeedUpdateError, _verify_child,
                          _write_atomic, _read_manifest, _manifest_members)

SCHEMA = "latrova-ensemble-forward-gate/v1"
REPORT = "ensemble_validation.json"
DAY_NS = 86_400_000_000_000


def _ns(value) -> int:
    if isinstance(value, bool):
        raise SeedUpdateError("timestamp cannot be bool")
    if isinstance(value, (int, np.integer)):
        return int(value)
    return iso_to_ns(value)


def _manifest_ns(value) -> int:
    # The seed-update manifest stringifies both ISO timestamps and integer UTC ns.
    if isinstance(value, str):
        digits = value.removeprefix("-")
        if digits.isascii() and digits.isdecimal():
            value = int(value)
    return _ns(value)


def _float(value, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise SeedUpdateError(f"{field} must be a finite number, not bool")
    try:
        val = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SeedUpdateError(f"{field} must be a finite number") from exc
    if not math.isfinite(val):
        raise SeedUpdateError(f"{field} must be a finite number")
    return val


def _mixture(member: Mapping, model_id: str, row_id) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(member, Mapping) or member.get("model_id") != model_id:
        raise SeedUpdateError(f"{row_id}: forecast member model_id/order mismatch")
    try:
        w = np.asarray(member["weights"], dtype=np.float64)
        loc = np.asarray(member["loc"], dtype=np.float64)
        scale = np.asarray(member["scale"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise SeedUpdateError(f"{row_id}: invalid Gaussian mixture") from exc
    if (w.ndim != 1 or not 1 <= w.size <= 256 or w.shape != loc.shape or w.shape != scale.shape
            or not np.isfinite(w).all() or not np.isfinite(loc).all() or not np.isfinite(scale).all()
            or (w < 0).any() or (scale <= 0).any()
            or abs(float(w.sum()) - 1.0) > 1e-5):
        raise SeedUpdateError(f"{row_id}: invalid Gaussian weights, locations or scales")
    return w / w.sum(), loc, scale


def _seed_pool(member: Mapping, model_id: str, row_id):
    from .calibration import CalibratedMixture
    from .forecast_distribution import PITPool

    if not isinstance(member, Mapping) or member.get("model_id") != model_id:
        raise SeedUpdateError(f"{row_id}: forecast member model_id/order mismatch")
    if "pit_pool" not in member:
        w, loc, scale = _mixture(member, model_id, row_id)
        return PITPool([CalibratedMixture(w[None], loc[None], scale[None])])
    if any(name in member for name in ("weights", "loc", "scale")):
        raise SeedUpdateError(f"{row_id}: ambiguous seed distribution")
    wire = member["pit_pool"]
    entries = wire.get("members") if isinstance(wire, Mapping) else None
    if not isinstance(entries, list) or len(entries) != 1:
        raise SeedUpdateError(f"{row_id}: expected a single PIT member per seed")
    try:
        pool = PITPool.from_dict(wire)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SeedUpdateError(f"{row_id}: invalid PIT seed distribution") from exc
    if pool.members[0].weights.shape[1] > 256:
        raise SeedUpdateError(f"{row_id}: too many PIT seed components")
    return pool


def _score_side(row: Mapping, ids: list[str], key: str, y: float, row_id: tuple) -> float:
    ms = row.get(key)
    if not isinstance(ms, (list, tuple)) or len(ms) != len(ids):
        raise SeedUpdateError(f"{row_id}: {key} requires one mixture per seed")
    if any(isinstance(m, Mapping) and "pit_pool" in m for m in ms):
        from .forecast_distribution import PITPool
        pools = [_seed_pool(m, model_id, row_id) for m, model_id in zip(ms, ids)]
        score = float(PITPool.union(pools).crps(np.asarray([y]))[0])
        if not math.isfinite(score) or score < -1e-10:
            raise SeedUpdateError(f"{row_id}: non-finite or invalid ensemble CRPS")
        return max(score, 0.0)
    w, loc, scale = [], [], []
    for index, model_id in enumerate(ids):
        a, b, c = _mixture(ms[index], model_id, row_id)
        w.extend((a / len(ids)).tolist())
        loc.extend(b.tolist())
        scale.extend(c.tolist())
    weights = np.asarray(w, dtype=np.float64)
    logits = np.full(weights.shape, -np.inf)
    positive = weights > 0
    logits[positive] = np.log(weights[positive])
    score = float(D.gmm_crps_np(logits[None], np.asarray(loc)[None],
                                np.asarray(scale)[None], np.asarray([y]))[0])
    if not math.isfinite(score) or score < -1e-10:
        raise SeedUpdateError(f"{row_id}: non-finite or invalid ensemble CRPS")
    return max(score, 0.0)


def _evaluate(rows: Sequence[Mapping], *, partition: str, parent_ids: list[str], child_ids: list[str],
              update_span: tuple[int, int], old_eval: tuple[int, int], cutoff: int) -> dict:
    if not isinstance(rows, (list, tuple)) or not rows:
        raise SeedUpdateError(f"{partition}: at least one mature matched row is required")
    update_start, update_end = update_span
    old_eval_start, old_eval_end = old_eval
    seen: set[tuple] = set()
    dt: list[float] = []
    original: list[float] = []
    updated: list[float] = []
    times: list[int] = []
    delays: list[int] = []
    horizons: list[int] = []
    max_span = 0
    audit = hashlib.sha256()
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise SeedUpdateError(f"{partition}[{i}]: row must be a mapping")
        sid = row.get("target_stream")
        if not isinstance(sid, str) or not sid.strip() or "@" not in sid:
            raise SeedUpdateError(f"{partition}[{i}]: invalid target stream")
        asof, mature = _ns(row["asof"]), _ns(row["label_available_at"])
        d, h = row.get("d"), row.get("h")
        if (isinstance(d, bool) or isinstance(h, bool) or not isinstance(d, int)
                or not isinstance(h, int) or d < 0 or h < 1):
            raise SeedUpdateError(f"{partition}[{i}]: invalid (d,h)")
        key = (sid, asof, d, h)
        if key in seen:
            raise SeedUpdateError(f"{partition}: duplicate matched forecast {key}")
        seen.add(key)
        if not (asof < mature <= cutoff):
            raise SeedUpdateError(f"{key}: label was not mature at the evaluation cutoff")
        if partition == "new":
            if asof < update_end:
                raise SeedUpdateError(f"{key}: forward holdout overlaps training")
        elif not (mature < update_start and (mature < old_eval_start or asof >= old_eval_end)):
            raise SeedUpdateError(f"{key}: old holdout overlaps update/old acceptance data")
        y = _float(row.get("y"), f"{key}.y")
        normalizer = _float(row.get("normalizer"), f"{key}.normalizer")
        if normalizer <= 0:
            raise SeedUpdateError(f"{key}: normalizer must be positive")
        before = _score_side(row, parent_ids, "parent", y, key) / normalizer
        after = _score_side(row, child_ids, "child", y, key) / normalizer
        if not math.isfinite(before) or not math.isfinite(after):
            raise SeedUpdateError(f"{key}: normalizer yields non-finite standardized score")
        original.append(before)
        updated.append(after)
        dt.append(after - before)
        times.append(asof)
        delays.append(d)
        horizons.append(h)
        max_span = max(max_span, mature - asof)
        # Canonical hashes bind reported evidence to the supplied rows.
        audit.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        audit.update(b"\n")
    return {"delta": np.asarray(dt), "old_loss": np.asarray(original),
            "new_loss": np.asarray(updated), "times": np.asarray(times, dtype=np.int64),
            "d": np.asarray(delays), "h": np.asarray(horizons),
            "rows": len(seen), "max_label_span_ns": max_span,
            "input_sha256": audit.hexdigest()}


class _EqualWeights:
    def weight(self, panel_name, d, h) -> float:
        return 1.0


def validate_seed_ensemble_candidate(manifest, *, old_rows: Sequence[Mapping],
                                     new_rows: Sequence[Mapping], eval_cutoff,
                                     min_blocks: int = 3, block_days: int = 7,
                                     gain_se_mult: float = 1.0,
                                     forget_se_mult: float = 1.0,
                                     forget_max: float = 0.0,
                                     evidence_mode: str = 'caller_supplied',
                                     source_data_version: str | None = None) -> dict:
    """Evaluate independently labelled old/new rows, never promote the candidate.

    ``new_rows`` start at or after the update end. The interval from asof to
    label availability for each ``old_rows`` entry must precede the update and
    be disjoint from the native per-seed old evaluation block. Both partitions
    require labels mature by eval_cutoff. An accepted result is a reviewed CANDIDATE,
    not validation of data provenance or authorization for registry promotion.
    """
    if evidence_mode not in ('caller_supplied', 'retrospective_shadow'):
        raise SeedUpdateError('unsupported evidence_mode')
    if source_data_version is not None and (not isinstance(source_data_version, str) or
                                            len(source_data_version) != 64 or
                                            any(c not in '0123456789abcdef' for c in source_data_version)):
        raise SeedUpdateError('invalid source_data_version checksum')
    manifest = Path(manifest)
    if manifest.is_dir():
        manifest = manifest / MANIFEST
    record = _read_manifest(manifest)
    if (record.get("schema") != SEED_SCHEMA
            or record.get("state") not in ("candidate_needs_independent_validation",)):
        raise SeedUpdateError("ensemble candidate is incomplete or not ready for validation")
    if record.get("promoted") or record.get("validated"):
        raise SeedUpdateError("unexpected published/validated candidate state")
    entries, members = _manifest_members(record)
    for i, (entry, member) in enumerate(zip(entries, members)):
        if member.get("index") != i or member.get("outcome") != "updated":
            raise SeedUpdateError("seed membership or order changed")
        if file_sha256(entry["path"]) != entry["sha256"]:
            raise SeedUpdateError("parent artifact changed since update")
        if load_artifact(entry["path"]).model_id != entry["model_id"]:
            raise SeedUpdateError("parent model identity changed")
        _verify_child(i, entry, member)
    parent_ids = [e["model_id"] for e in entries]
    child_ids = [m["child_model_id"] for m in members]
    if not all(isinstance(x, str) and x for x in child_ids):
        raise SeedUpdateError("child model identities missing")

    if (isinstance(min_blocks, bool) or isinstance(block_days, bool)
            or not isinstance(min_blocks, int) or min_blocks < 2
            or not isinstance(block_days, int) or block_days < 1):
        raise SeedUpdateError("min_blocks >= 2 and block_days >= 1 required")
    gain, forget, max_forget = (_float(v, n) for v, n in
                                ((gain_se_mult, "gain_se_mult"), (forget_se_mult, "forget_se_mult"),
                                 (forget_max, "forget_max")))
    if min(gain, forget, max_forget) < 0:
        raise SeedUpdateError("gate tolerances must be non-negative")
    cutoff = _ns(eval_cutoff)
    try:
        request = record["request"]
        update_start = _manifest_ns(request["new_start"])
        update_end = _manifest_ns(request["new_end"])
        old_eval_start = _manifest_ns(request["old_eval_start"])
        old_eval_end = _manifest_ns(request["old_eval_end"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SeedUpdateError("invalid candidate evaluation spans") from exc
    if not old_eval_start < old_eval_end <= update_start < update_end:
        raise SeedUpdateError("invalid candidate evaluation spans: old evaluation must precede the update")
    if cutoff <= update_end:
        raise SeedUpdateError("eval_cutoff must be later than the update training end")

    update_span = (update_start, update_end)
    old_eval = (old_eval_start, old_eval_end)
    old = _evaluate(old_rows, partition="old", parent_ids=parent_ids, child_ids=child_ids,
                    update_span=update_span, old_eval=old_eval, cutoff=cutoff)
    new = _evaluate(new_rows, partition="new", parent_ids=parent_ids, child_ids=child_ids,
                    update_span=update_span, old_eval=old_eval, cutoff=cutoff)
    if set((x["target_stream"], _ns(x["asof"]), x["d"], x["h"]) for x in old_rows) & set(
            (x["target_stream"], _ns(x["asof"]), x["d"], x["h"]) for x in new_rows):
        raise SeedUpdateError("old and new holdout rows overlap")
    # A time block must cover the longest label span: naive daily grouping
    # underestimates dependence for multi-day overlapping outcomes.
    longest = max(old["max_label_span_ns"], new["max_label_span_ns"])
    if block_days * DAY_NS < longest:
        raise SeedUpdateError("block_days is shorter than a label maturity span")
    stats = []
    for scores in (new, old):
        stat = U.paired_block_stat(scores["delta"], scores["d"], scores["h"], scores["times"],
                                   _EqualWeights(), "ensemble", block_days)
        stats.append(stat)
    gate = U.bound_gate(stats[0], stats[1], se_mult=gain, forget_tol_se=forget,
                        forget_max=max_forget, min_blocks=min_blocks)
    decision = "accepted" if gate["promoted"] else gate["decision"]  # not a registry promotion
    # A missing SE/bound is an inconclusive diagnostic, not a JSON NaN.
    gate = {**gate, **{k: {name: (None if isinstance(v, float) and not math.isfinite(v) else v)
                             for name, v in gate[k].items()} for k in ("old", "new")}}
    result = {"schema": SCHEMA, "decision": decision, "quality_accepted": bool(gate["promoted"]),
              "promoted": False, "validated": False, "provenance_verified": False,
              "evidence_mode": evidence_mode, "source_data_version": source_data_version,
              "note": "caller-supplied mature shadow records require independent provenance audit",
              "parent_model_ids": parent_ids, "child_model_ids": child_ids,
              "parent_sha256": [e["sha256"] for e in entries],
              "child_sha256": [m["child_sha256"] for m in members],
              "training_end": update_end, "evaluated_until": cutoff,
              "gate": gate, "policy": {"min_blocks": min_blocks, "block_days": block_days,
                                      "gain_se_mult": gain, "forget_se_mult": forget,
                                      "forget_max": max_forget},
              "old": {k: old[k] for k in ("rows", "input_sha256")},
              "new": {k: new[k] for k in ("rows", "input_sha256")}}
    for dst, src in (("old", old), ("new", new)):
        values = dict(parent_mean_scrps=float(np.mean(src["old_loss"])),
                      child_mean_scrps=float(np.mean(src["new_loss"])),
                      mean_delta=float(np.mean(src["delta"])))
        if not all(math.isfinite(v) for v in values.values()):
            raise SeedUpdateError("non-finite aggregate standardized score")
        result[dst].update(values)
    target = manifest.parent / REPORT
    try:
        _write_atomic(target, result, replace=False)
    except FileExistsError:
        raise FileExistsError(f"{target} already exists; evaluation is append-only") from None
    result["report_path"] = str(target)
    return result
