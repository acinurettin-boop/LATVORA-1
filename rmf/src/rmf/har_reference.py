"""Causal daily HAR reference features and validated fitted-parameter format.

The fitting algorithm remains in the research CLI; inference needs only numpy.
The reference may use ONLY information available at the forecast asof, and a
record fitted with matured labels whose final asof precedes the forecast.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

FEATURES = (
    "log_vol_over_vol_ref", "har_1d", "har_7d", "har_30d",
    "f9_vr_fast_mid", "f10_vr_mid_slow", "f11_gk_ratio",
    "abs_f0_ret", "f1_range", "f4_relvol", "log_vol",
)
SCHEMA = "latvora-har-reference/v1"


def feature_matrix(prepared, items: Sequence[tuple]) -> np.ndarray:
    """Daily counterpart of scripts/dense_diagnostic.py ref_feature_matrix(season=False).

    items=(target_stream_id, last_visible_bar_index, asof_ns); all values
    are already computed causally by the stock RMF feature pipeline.
    """
    n = len(items)
    out = np.zeros((n, len(FEATURES)), dtype=np.float64)
    if n == 0:
        return out
    sids = np.asarray([it[0] for it in items], dtype=object)
    ks = np.asarray([it[1] for it in items], dtype=np.int64)
    for sid in np.unique(sids):
        idx = np.flatnonzero(sids == sid)
        ps = prepared.streams[str(sid)]
        k = ks[idx]
        if (k < 0).any() or (k >= len(ps.available)).any():
            raise ValueError(f"HAR feature anchor is out of bounds for {sid}")
        asof = np.asarray([items[int(i)][2] for i in idx], dtype=np.int64)
        if np.any(ps.available[k] > asof):
            raise ValueError("HAR reference cannot read data unavailable at forecast asof")
        v = ps.vol[k].astype(np.float64)
        vr = ps.vol_ref[k].astype(np.float64) if ps.vol_ref is not None else v
        x = ps.X[k].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[idx, 0] = np.where((v > 0) & (vr > 0), np.log(v / vr), 0.0)
            if ps.har_state is not None:
                out[idx, 1:4] = ps.har_state[k].astype(np.float64)
            if x.shape[1] >= 12:
                out[idx, 4:7] = x[:, 9:12]
            out[idx, 7] = np.abs(x[:, 0])
            out[idx, 8] = x[:, 1]
            out[idx, 9] = x[:, 4]
            out[idx, 10] = np.where(v > 0, np.log(v), 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def record_digest(record: Mapping) -> str:
    """Hash of model parameters, training provenance and normalizer."""
    payload = {k: v for k, v in record.items() if k != "digest"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def checked_record(record: Mapping, *, parent_model_id: str | None = None) -> dict:
    """Reject corruption, missing future-data provenance and mismatched models."""
    rec = dict(record)
    if rec.get("schema") != SCHEMA or not isinstance(rec.get("parent_model_id"), str):
        raise ValueError("invalid HAR reference schema or missing parent_model_id")
    if parent_model_id is not None and rec["parent_model_id"] != parent_model_id:
        raise ValueError("HAR reference belongs to another neural model")
    if not isinstance(rec.get("train_end_ns"), int) or rec["train_end_ns"] <= 0:
        raise ValueError("HAR reference train_end_ns is missing")
    if rec.get("feature_names") != list(FEATURES):
        raise ValueError("unsupported HAR feature protocol/version")
    if not isinstance(rec.get("bar_seconds"), (int, float)) or rec["bar_seconds"] != 86400:
        raise ValueError("HAR reference only supports daily bars")
    if rec.get("digest") != record_digest(rec):
        raise ValueError("HAR reference digest mismatch (data or parameters altered)")
    mean = np.asarray(rec.get("feature_mean"), dtype=np.float64)
    std = np.asarray(rec.get("feature_std"), dtype=np.float64)
    mask = np.asarray(rec.get("feature_keep"), dtype=bool)
    if (mean.shape != (len(FEATURES),) or std.shape != mean.shape or
            mask.shape != mean.shape or not mask.any() or
            not np.isfinite(mean).all() or not np.isfinite(std).all() or
            (std[mask] <= 0).any()):
        raise ValueError("HAR normalizer has invalid shape or non-finite statistics")
    cells = rec.get("cells")
    if not isinstance(cells, dict) or not cells:
        raise ValueError("HAR reference contains no fitted horizons")
    for key, cell in cells.items():
        if not key.isdecimal() or int(key) < 1:
            raise ValueError("HAR cell horizon must be a positive integer")
        weight = np.asarray(cell.get("weights"), dtype=np.float64)
        sigma = np.asarray(cell.get("sigmas"), dtype=np.float64)
        coef = np.asarray(cell.get("coef"), dtype=np.float64)
        intercept = float(cell.get("intercept"))
        if (weight.ndim != 1 or len(weight) == 0 or weight.shape != sigma.shape or
                coef.shape != (int(mask.sum()),) or
                not all(np.isfinite(v).all() for v in (weight, sigma, coef)) or
                not math.isfinite(intercept) or
                (weight <= 0).any() or not np.isclose(weight.sum(), 1., rtol=0, atol=1e-8) or
                (sigma <= 0).any()):
            raise ValueError(f"invalid HAR cell parameters for h={key}")
    return rec


def predict_cell(record: Mapping, horizons: np.ndarray, features: np.ndarray,
                 protocol_scales: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return zero-mean HAR GMM, converted from protocol-z to actual log returns.

    The fixed mix wrapper can combine this output with api.Prediction.Forecast.
    Only same (delay=1, horizon in fitted cells) is supported by callers.
    """
    rec = checked_record(record)
    h = np.asarray(horizons, dtype=np.int64).reshape(-1)
    f = np.asarray(features, dtype=np.float64)
    sc = np.asarray(protocol_scales, dtype=np.float64).reshape(-1)
    if f.shape != (len(h), len(FEATURES)) or sc.shape != h.shape:
        raise ValueError("HAR features, horizons and protocol scales must align")
    if (sc <= 0).any() or not np.isfinite(sc).all():
        raise ValueError("HAR protocol scale must be finite and positive")
    mask = np.asarray(rec["feature_keep"], dtype=bool)
    x = (f[:, mask] - np.asarray(rec["feature_mean"])[mask]) / np.asarray(rec["feature_std"])[mask]
    logits, loc, sigmas = [], [], []
    for j, horizon in enumerate(h):
        if str(int(horizon)) not in rec["cells"]:
            raise ValueError(f"HAR horizon {horizon} is not fitted")
        cell = rec["cells"][str(int(horizon))]
        weights = np.asarray(cell["weights"], dtype=np.float64)
        shape = np.asarray(cell["sigmas"], dtype=np.float64)
        multiplier = math.exp(float(cell["intercept"]) + float(x[j] @ np.asarray(cell["coef"])))
        sigma = multiplier * sc[j] * shape
        if not np.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError("HAR scale overflow/underflow; refusing invalid forecast")
        logits.append(np.log(weights))
        loc.append(np.zeros_like(shape))
        sigmas.append(sigma)
    # For homogeneous K: always true for this fixed-K reference.
    return np.stack(logits), np.stack(loc), np.stack(sigmas)
