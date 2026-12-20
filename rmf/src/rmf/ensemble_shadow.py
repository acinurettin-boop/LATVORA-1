"""Build matched, mature native seed forecasts from one immutable as-of Store.

The seed ensemble gate historically accepted caller-supplied shadow records.
This module produces those rows with actual rmf.api.predict and target-bar
labels, while enforcing point-in-time inputs, fixed model lineage, bounded work
and the native label-span rule. Results are still *retrospective shadow*
evidence; to claim prospective/live evidence, use an immutable forecast ledger
created when forecasts were actually issued. No training or promotion occurs.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import api
from .artifact import file_sha256, load_artifact
from .ensemble_gate import _ns, validate_seed_ensemble_candidate
from .labels import LabelConfig, _span_limit_ns
from .seed_update import MANIFEST, SCHEMA, SeedUpdateError, _verify_child
from .store import Store

DEFAULT_MAX_ROWS = 256


def _normalizer(sd, k: int, h: int, lookback: int) -> float:
    """Past-only close-to-close RMS volatility times sqrt(h), bounded away from zero."""
    if k < lookback:
        raise SeedUpdateError("insufficient historical returns for normalization")
    close = sd.ohlcv[k - lookback:k + 1, 3]
    if not np.isfinite(close).all() or (close <= 0).any():
        raise SeedUpdateError("non-positive/non-finite historical close")
    returns = np.diff(np.log(close))
    val = float(np.sqrt(np.mean(returns * returns))) * math.sqrt(h)
    return max(val, 1e-5)


def build_shadow_rows(manifest, store: Store | str | Path, anchors: Sequence[Mapping], *,
                      eval_cutoff, device: str = "cpu", context: Sequence[str] | None = None,
                      sources: Mapping | None = None, stable_cpu: bool = False,
                      lookback: int = 20, max_rows: int = DEFAULT_MAX_ROWS) -> list[dict]:
    """Make paired parent/child mixtures and mature outcomes for selected targets/times.

    Each anchor: {target_stream, asof, d, h}. Both candidate and parent must
    produce valid native OK forecasts at the same as-of on the SAME bar store.
    Returns native-log-return outcomes with a *past-only* common normalization.

    A model with context requirements may use a supplied optional finer source
    store. Missing-source warnings are refused rather than silently scored.
    Multiple anchors at one (asof,d,h) are batched together for efficiency.
    """
    if isinstance(store, (str, Path)):
        store = Store.load(store)  # validates the on-disk data_version checksum
    if not isinstance(store, Store):
        raise SeedUpdateError("store must be a verified native Store or store directory")
    if (isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1 or
            isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 8):
        raise SeedUpdateError("max_rows >= 1 and lookback >= 8 are required")
    if (not isinstance(anchors, (tuple, list)) or not anchors or len(anchors) > max_rows):
        raise SeedUpdateError(f"anchors must contain 1..{max_rows} items")
    if device != "cpu" and stable_cpu:
        raise SeedUpdateError("stable_cpu is only supported on CPU")

    path = Path(manifest)
    if path.is_dir():
        path /= MANIFEST
    from .seed_update import _read_manifest, _manifest_members
    record = _read_manifest(path)
    if record.get("schema") != SCHEMA or record.get("state") != "candidate_needs_independent_validation":
        raise SeedUpdateError("seed candidate is incomplete")
    parent_entries, children = _manifest_members(record)
    paths = []
    hashes = []
    label_config = None
    for i, (parent, child) in enumerate(zip(parent_entries, children)):
        if child.get("outcome") != "updated" or child.get("index") != i:
            raise SeedUpdateError("seed member is incomplete or out of order")
        if file_sha256(parent["path"]) != parent["sha256"]:
            raise SeedUpdateError("parent file changed")
        art = load_artifact(parent["path"])
        if art.model_id != parent["model_id"]:
            raise SeedUpdateError("parent ID mismatch")
        _verify_child(i, parent, child)
        c = load_artifact(child["artifact_path"])
        if c.model_id != child["child_model_id"]:
            raise SeedUpdateError("child ID mismatch")
        lcfg = LabelConfig(**art.configs["label"])
        if label_config is None:
            label_config = lcfg
        if label_config != lcfg or LabelConfig(**c.configs["label"]) != label_config:
            raise SeedUpdateError("parent/child label contracts differ")
        paths.append((parent["path"], child["artifact_path"]))
        hashes.append((parent["sha256"], child["child_sha256"]))

    cutoff = _ns(eval_cutoff)
    grouped = defaultdict(list)
    seen = set()
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, Mapping):
            raise SeedUpdateError(f"anchor {index}: mapping required")
        sid = anchor.get("target_stream")
        if not isinstance(sid, str) or sid not in store.streams:
            raise SeedUpdateError(f"anchor {index}: unknown target_stream")
        asof = _ns(anchor["asof"])
        d, h = anchor.get("d"), anchor.get("h")
        if (type(d) is not int or type(h) is not int or d < 0 or h < 1):
            raise SeedUpdateError(f"anchor {index}: invalid (d,h)")
        key = (sid, asof, d, h)
        if key in seen:
            raise SeedUpdateError(f"duplicate shadow anchor {key}")
        seen.add(key)
        sd = store.data(sid)
        if sd.has_revisions:
            raise SeedUpdateError(f"{sid}: revisions require vintage-aware label settlement")
        k = store.visible_count(sid, asof) - 1
        endpoint = k + d + h
        if k < lookback or endpoint >= sd.n_rows:
            raise SeedUpdateError(f"{key}: incomplete past or future bar window")
        maturity = int(sd.available[endpoint])
        if not asof < maturity <= cutoff:
            raise SeedUpdateError(f"{key}: outcome not mature at evaluation cutoff")
        span = int(sd.close_time[endpoint]) - int(sd.close_time[k])
        if span > _span_limit_ns(label_config, d, h, sd.bar_seconds):
            raise SeedUpdateError(f"{key}: label span exceeds native clock rule")
        origin, dest = float(sd.ohlcv[k + d, 3]), float(sd.ohlcv[endpoint, 3])
        if not (math.isfinite(origin) and math.isfinite(dest) and origin > 0 and dest > 0):
            raise SeedUpdateError(f"{key}: invalid entry or exit close")
        y = math.log(dest / origin)
        normalizer = _normalizer(sd, k, h, lookback)
        grouped[(asof, d, h)].append((index, sid, k, maturity, y, normalizer))

    # Predict once per member per as-of/query batch. The same as-of Store and
    # context are passed to both parent and candidate; no future-label values
    # are passed into the model. The source store itself is read-only.
    from .device import resolve_device
    from .evaluate import load_member
    dev = resolve_device(device)
    members = [(load_member(p, dev), load_member(c, dev)) for p, c in paths]
    out = [None] * len(anchors)
    for (asof, d, h), batch in sorted(grouped.items()):
        targets = [item[1] for item in batch]
        all_predictions = []
        for parent, child in members:
            pair = []
            for member in (parent, child):
                predicted = api.predict(
                    member, store, targets, context, asof=asof,
                    queries=[api.Query(d, h)], device=device, issued_at=asof,
                    sources=sources, stable_cpu=stable_cpu)
                if len(predicted) != len(targets):
                    raise SeedUpdateError("native inference returned wrong number of forecasts")
                pair.append(predicted)
            all_predictions.append(pair)
        for j, (i, sid, k, maturity, y, norm) in enumerate(batch):
            sd = store.data(sid)
            parent_ms, child_ms = [], []
            for s, (p_preds, c_preds) in enumerate(all_predictions):
                for side, p in (("parent", p_preds[j]), ("child", c_preds[j])):
                    f = p.forecast
                    if (p.status != "OK" or f.target_stream != sid or int(f.asof) != asof or
                            int(f.d) != d or int(f.h) != h):
                        raise SeedUpdateError(f"invalid or unmatched {side} forecast: {sid} {asof}")
                    if ("SOURCE_MISSING" in (f.warnings or []) or
                            "SOURCE_MISSING" in getattr(p, "extra_warnings", [])):
                        raise SeedUpdateError(f"{side}: required finer data are missing")
                    if (int(f.last_target_event_time) != int(sd.close_time[k]) or
                            not math.isclose(float(f.reference_price), float(sd.ohlcv[k, 3]), rel_tol=1e-10)):
                        raise SeedUpdateError(f"{side}: forecast reference time/price changed")
                    model_id = parent_entries[s]["model_id"] if side == "parent" else children[s]["child_model_id"]
                    if f.model_id != model_id:
                        raise SeedUpdateError(f"{side}: model identity mismatch")
                    if getattr(f, "pit_pool", None) is not None:
                        dist = {"model_id": model_id, "pit_pool": f.pit_pool.as_dict()}
                    else:
                        dist = {"model_id": model_id, "weights": list(f.weights),
                                "loc": list(f.loc), "scale": list(f.scale)}
                    (parent_ms if side == "parent" else child_ms).append(dist)
            out[i] = {"target_stream": sid, "asof": asof, "d": d, "h": h,
                      "label_available_at": maturity, "y": y, "normalizer": norm,
                      "parent": parent_ms, "child": child_ms,
                      "source_data_version": store.data_version,
                      "evidence_mode": "retrospective_shadow",
                      "reference_time": int(sd.close_time[k])}
    for (parent_path, child_path), (parent_hash, child_hash) in zip(paths, hashes):
        if file_sha256(parent_path) != parent_hash or file_sha256(child_path) != child_hash:
            raise SeedUpdateError("model artifact changed during evaluation")
    return out


def validate_ensemble_from_store(manifest, store: Store | str | Path, *, old_anchors, new_anchors,
                                 eval_cutoff, device: str = "cpu", context=None,
                                 sources=None, stable_cpu: bool = False,
                                 lookback: int = 20, max_rows: int = DEFAULT_MAX_ROWS,
                                 min_blocks: int = 3, block_days: int = 7,
                                 gain_se_mult: float = 1.0, forget_se_mult: float = 1.0,
                                 forget_max: float = 0.0) -> dict:
    """Produce as-of parent/child evidence then run the existing SE-bound gate.

    End-to-end shadow replay, not live issuance. Never silently marks parent
    evidence validated or changes any model, manifest, training run or champion.
    """
    if len(old_anchors) + len(new_anchors) > max_rows:
        raise SeedUpdateError(f"at most {max_rows} combined rows per bounded evaluation")
    if isinstance(store, (str, Path)):
        store = Store.load(store)  # load ONCE for both evaluation partitions
    if not isinstance(store, Store):
        raise SeedUpdateError("store must be a verified native Store or store directory")
    common = dict(eval_cutoff=eval_cutoff, device=device, context=context,
                  sources=sources, stable_cpu=stable_cpu, lookback=lookback, max_rows=max_rows)
    old = build_shadow_rows(manifest, store, old_anchors, **common)
    new = build_shadow_rows(manifest, store, new_anchors, **common)
    result = validate_seed_ensemble_candidate(
        manifest, old_rows=old, new_rows=new, eval_cutoff=eval_cutoff,
        min_blocks=min_blocks, block_days=block_days,
        gain_se_mult=gain_se_mult, forget_se_mult=forget_se_mult,
        forget_max=forget_max, evidence_mode="retrospective_shadow",
        source_data_version=store.data_version)
    return result
