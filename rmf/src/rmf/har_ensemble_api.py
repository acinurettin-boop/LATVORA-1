"""Verified opt-in LATVORA SELF + causally-fitted HAR probabilistic forecast API.

Unlike a research score, this returns an actual, validated Forecast/Prediction
with full mixture components, derived numbers, unique model/forecast identities.
The HAR reference is fit separately on strictly earlier training data and
bound cryptographically to its parent SELF artifact.

Initial support: SINGLE daily SELF model, prefit delay=1 horizons in reference,
standard Store-backed asof queries. It is intentionally NOT the default of
`api.predict` (backwards compatibility for existing model IDs and consumers).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import api
from .dist import _np_log_weights
from .calibration import CalibratedMixture
from .forecast_distribution import PITPool
from .artifact import KIND_NET, load_artifact
from .features import FeatureConfig, prepare
from .forecast_key import KEY_SCHEMA, digest_hex, key_of
from .har_reference import checked_record, feature_matrix, predict_cell
from .research_ensemble import blend_gaussian_mixtures
from .sampler import PanelSpec, build_batch
from .trainer import load_store_cut, protocol_scale


def _har_weight_policy(har_weight):
    """Canonical scalar or horizon-specific HAR mix, without implicit fallback.

    Keep scalar mode unchanged for previously issued model/forecast identities.
    Horizon keys may be positive integers or canonical decimal strings; reject
    duplicate aliases, incomplete maps, booleans and extrapolation endpoints.
    """
    def valid_weight(value):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value < 1):
            raise ValueError("blended forecast requires 0 < har_weight < 1")
        return float(value)

    if not isinstance(har_weight, Mapping):
        return valid_weight(har_weight)
    if not har_weight:
        raise ValueError("horizon-specific HAR weights must not be empty")
    policy = {}
    for key, value in har_weight.items():
        if isinstance(key, bool) or not (
            type(key) is int or (type(key) is str and key.isdecimal()
                                 and key == str(int(key)))
        ):
            raise ValueError("HAR horizon keys must be positive canonical integers")
        h = int(key)
        if h < 1 or h in policy:
            raise ValueError("HAR horizon keys must be unique and positive")
        policy[h] = valid_weight(value)
    return {str(h): policy[h] for h in sorted(policy)}


def blended_model_id(parent_model_id: str, reference: dict, har_weight) -> str:
    """A stable, content-addressed ID; preserve legacy scalar identities."""
    rec = checked_record(reference, parent_model_id=parent_model_id)
    policy = _har_weight_policy(har_weight)
    if isinstance(policy, dict):
        identity_weight = ["per-horizon/v1", policy]
    else:
        identity_weight = policy
    body = json.dumps([parent_model_id, rec["digest"], identity_weight,
                       "latvora-har-ensemble/v1"], separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def predict_blended(artifact_path, har_record_path, store, targets, context, *,
                    asof, queries, device="cpu", har_weight=0.5, prepared=None,
                    history_bars=None, issued_at=None, limits=None, target_chunk=None):
    """Return validated SELF+HAR predictions with scalar or per-horizon weights.

    Call `scripts/fit_har_reference.py` once on the parent model's earlier
    TRAIN span, then pass the resulting JSON record. No labels/future bars are
    accessed at prediction time. Original `api.predict` remains unchanged.
    """
    art = load_artifact(artifact_path)
    if art.kind != KIND_NET:
        raise ValueError("HAR blend requires a neural SELF artifact")
    if art.configs["net"]["mode"] != "self" or float(art.configs["panel"]["bar_seconds"]) != 86400:
        raise ValueError("HAR blend only supports daily single-panel SELF models")
    if isinstance(har_record_path, dict):
        record = checked_record(har_record_path, parent_model_id=art.model_id)
    else:
        record = checked_record(json.loads(Path(har_record_path).read_text(encoding="utf8")),
                                parent_model_id=art.model_id)
    asof_ns = api._to_ns(asof)
    from .config import iso_to_ns
    parent_train_end = iso_to_ns(art.configs["split"]["train_end"])
    if int(record["train_end_ns"]) != parent_train_end:
        raise ValueError("HAR reference training cut differs from neural parent training cut")
    if asof_ns < parent_train_end:
        raise ValueError("HAR or neural training labels cannot extend beyond prediction asof")
    qs = [api._as_query(q) for q in queries]
    wanted = sorted({(int(q.d), int(q.h)) for q in qs})
    if any(d != 1 or str(h) not in record["cells"] for d, h in wanted):
        raise ValueError("HAR companion not fitted for all requested (delay=1, horizon) queries")
    policy = _har_weight_policy(har_weight)
    if isinstance(policy, dict) and any(str(h) not in policy for _, h in wanted):
        raise ValueError("missing horizon-specific HAR weight for a requested horizon")
    result = api.predict(
        artifact_path, store, targets, context, asof=asof, queries=queries,
        device=device, prepared=prepared, history_bars=history_bars,
        issued_at=issued_at, limits=limits, target_chunk=target_chunk)
    model_id = blended_model_id(art.model_id, record, har_weight)
    # Read the same point-in-time feature pipeline as the base artifact;
    # asof+1 is required because store cutoff uses an exclusive time bound.
    if prepared is None:
        source = load_store_cut(str(store), asof_ns + 1) if isinstance(store, (str, Path)) else store
        prep = prepare(api._store_upto(source, asof_ns), FeatureConfig(**art.configs["feature"]))
    else:
        prep = api._prepared_upto(prepared, asof_ns)
    fhash = prep.feature_hash
    from .features import prepared_feature_hash
    fcfg = FeatureConfig(**art.configs["feature"])
    if fhash != prepared_feature_hash(fcfg, getattr(prep, "rv_data_version", ""),
                                     getattr(prep, "funding_data_version", ""),
                                     getattr(prep, "ladder_data_versions", None)):
        raise ValueError("HAR input feature config differs from model")
    # Need only targets with an OK distribution; preserve non-OK statuses.
    good = [p for p in result if p.status == "OK"]
    per_target = {}
    for p in good:
        f = p.forecast
        sid = f.target_stream
        if sid in per_target:
            continue
        ps = prep.streams[sid]
        k = int(np.searchsorted(ps.close_time, f.last_target_event_time, side="right") - 1)
        if k < 0 or int(ps.close_time[k]) != int(f.last_target_event_time):
            raise ValueError("HAR target anchor differs from neural forecast anchor")
        if int(ps.available[k]) > asof_ns:
            raise ValueError("HAR would access a future/unavailable bar")
        per_target[sid] = k
    rows = [(sid, k, asof_ns) for sid, k in per_target.items()]
    features = feature_matrix(prep, rows)
    mixtures = {}
    if rows:
        d_q = np.array([d for d, h in wanted], dtype=np.int64)
        h_q = np.array([h for d, h in wanted], dtype=np.int64)
        panel = PanelSpec("har-ensemble", list(per_target), [], 86400.0)
        batch = build_batch(prep, rows, panel, d_q, h_q, api._dcfg_of(art),
                            exit_before_ns=None, with_labels=False, need=frozenset())
        refs = protocol_scale(prep, batch, h_q, np.asarray(batch["scale"], dtype=np.float64))
        for j, (_, h) in enumerate(wanted):
            lg, mu, sg = predict_cell(record, np.full(len(rows), h), features, refs[:, j])
            for i, sid in enumerate(per_target):
                mixtures[(sid, h)] = (lg[i:i+1], mu[i:i+1], sg[i:i+1])
    enriched = []
    for prediction, original_query in zip(result, [q for _ in targets for q in qs]):
        f = prediction.forecast
        fid = api.forecast_id(model_id, f.data_version, f.target_stream, f.asof, f.d, f.h)
        key_weight = (model_id if isinstance(policy, dict) else str(policy))
        k = (key_of(digest_hex(KEY_SCHEMA, "har-ensemble", f.forecast_key,
                               record["digest"], key_weight), f.d, f.h)
             if f.forecast_key is not None else None)
        fields = dict(model_id=model_id, forecast_id=fid, forecast_key=k,
                      calibration_version="harblend-" + model_id[:16])
        if f.status != "OK":
            enriched.append(replace(prediction, forecast=replace(f, **fields)))
            continue
        weight = policy[str(f.h)] if isinstance(policy, dict) else policy
        if f.pit_pool is not None:
            lg, loc, scale = mixtures[(f.target_stream, f.h)]
            ref = CalibratedMixture(np.exp(lg), loc, scale)
            pool = PITPool((*f.pit_pool.members, ref), [*((1 - weight) * w for w in f.pit_pool.weights), weight])
            forecast = replace(f, **fields, pit_pool=pool, selection_method="self+har")
            enriched.append(replace(prediction, forecast=forecast, _learned_direction=None, numbers=api._pit_pool_numbers(pool, [original_query])[0]))
            continue
        neural = (_np_log_weights(f.weights)[None, :],
                  np.asarray(f.loc, dtype=np.float64)[None, :],
                  np.asarray(f.scale, dtype=np.float64)[None, :])
        gmm = blend_gaussian_mixtures(neural, mixtures[(f.target_stream, f.h)],
                                      har_weight=weight)
        w = np.exp(gmm[0][0])
        fields.update(weights=w.tolist(), loc=gmm[1][0].tolist(),
                      scale=gmm[2][0].tolist(), selection_method="self+har")
        forecast = replace(f, **fields)
        forecast.validate()
        numbers = api._numbers(gmm[0][0], gmm[1][0], gmm[2][0], original_query)
        enriched.append(replace(prediction, forecast=forecast, _learned_direction=None, numbers=numbers))
    return enriched
