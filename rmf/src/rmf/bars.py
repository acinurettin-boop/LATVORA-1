"""Bar table validation.

Columns: instrument_id:str, bar_seconds:float, bar_open:int64, bar_close:int64, available_at:int64,
received_at:int64 (optional -> assumed = available_at), revision_id:int32 (optional -> 0),
open, high, low, close: float64, volume: float64 | NaN.

Every repair/drop is counted in the report; every contract violation raises ``ValueError``.
Timestamps are int64 UTC nanoseconds; float or datetime64 time columns are rejected on purpose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._timestamps import elapsed_ns

BAR_COLUMNS = (
    "instrument_id", "bar_seconds", "bar_open", "bar_close", "available_at", "received_at",
    "revision_id", "open", "high", "low", "close", "volume",
)
_REQUIRED = (
    "instrument_id", "bar_seconds", "bar_open", "bar_close", "available_at",
    "open", "high", "low", "close", "volume",
)
_TIME_COLS = ("bar_open", "bar_close", "available_at", "received_at")
_PRICE_COLS = ("open", "high", "low", "close")


def _first_bad(df: pd.DataFrame, mask: np.ndarray, what: str, n: int = 3) -> str:
    idx = np.flatnonzero(mask)[:n]
    rows = df.iloc[idx][["instrument_id", "bar_seconds", "bar_close"]].to_dict("records")
    return f"{what}: {int(mask.sum())} rows, e.g. {rows}"


def _revision_ids(values: pd.Series) -> np.ndarray:
    """Validate revision identities before converting them to the stored int32 type."""
    message = "revision_id must contain integers in [0, 2147483647]"
    try:
        ids = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not (pd.api.types.is_integer_dtype(ids.dtype) or pd.api.types.is_float_dtype(ids.dtype)):
        raise ValueError(message)
    if ids.isna().any() or (ids < 0).any() or (ids > np.iinfo(np.int32).max).any():
        raise ValueError(message)
    if pd.api.types.is_float_dtype(ids.dtype) and (ids % 1 != 0).any():
        raise ValueError(message)
    return ids.to_numpy(dtype=np.int32)


def validate_bars(
    df: pd.DataFrame,
    *,
    ohlc_tol: float,
    allow_close_only: bool,
    build_cutoff_ns: int | None,
) -> tuple[pd.DataFrame, dict]:
    """Validate/repair a long bar table; returns (clean sorted copy, report)."""
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"bar table is missing columns {missing}")
    d = df.copy()
    n_in = len(d)

    report: dict = {
        "n_input": n_in,
        "build_cutoff_ns": None if build_cutoff_ns is None else int(build_cutoff_ns),
        "unclosed_dropped": 0,
        "exact_duplicates_dropped": 0,
        "ohlc_repaired_high": 0,
        "ohlc_repaired_low": 0,
        "close_only_rows": 0,
        "volume_missing_rows": 0,
        "received_assumed": False,
        "vintage_available": False,
    }

    # ---- dtypes
    for c in _TIME_COLS:
        if c not in d.columns:
            continue
        if not pd.api.types.is_integer_dtype(d[c].dtype):
            raise ValueError(f"column {c} must be integer nanoseconds (int64), got {d[c].dtype}")
        if (d[c].isna().any() or (d[c] > np.iinfo(np.int64).max).any()
                or (d[c] == np.iinfo(np.int64).min).any()):
            raise ValueError(f"column {c} contains missing or out-of-range int64 nanoseconds")
    if "received_at" not in d.columns:
        d["received_at"] = d["available_at"].astype("int64")
        report["received_assumed"] = True
    d["revision_id"] = _revision_ids(d["revision_id"]) if "revision_id" in d.columns else np.int32(0)
    d["instrument_id"] = d["instrument_id"].astype(object)
    if d["instrument_id"].isna().any():
        raise ValueError("instrument_id contains nulls")
    if d["instrument_id"].map(lambda v: isinstance(v, str) and not v.strip()).any():
        raise ValueError("instrument_id contains empty strings")
    for c in ("bar_open", "bar_close", "available_at", "received_at"):
        d[c] = d[c].astype("int64")
    for c in ("bar_seconds",) + _PRICE_COLS + ("volume",):
        d[c] = d[c].astype("float64")
    if not (np.isfinite(d["bar_seconds"].to_numpy()) & (d["bar_seconds"].to_numpy() > 0)).all():
        raise ValueError("bar_seconds must be finite and > 0")

    # ---- unclosed bars at the build cutoff
    if build_cutoff_ns is not None:
        unclosed = ((d["bar_close"].to_numpy() > build_cutoff_ns) | (d["available_at"].to_numpy() > build_cutoff_ns)
                    | (d["received_at"].to_numpy() > build_cutoff_ns))
        report["unclosed_dropped"] = int(unclosed.sum())
        d = d.loc[~unclosed].copy()

    # ---- ordering + key uniqueness
    d = d.sort_values(
        ["instrument_id", "bar_seconds", "bar_close", "revision_id"], kind="mergesort"
    ).reset_index(drop=True)
    key = ["instrument_id", "bar_seconds", "bar_close", "revision_id"]
    dup_mask = d.duplicated(subset=key, keep="first").to_numpy()
    if dup_mask.any():
        full_dup = d.duplicated(subset=list(BAR_COLUMNS), keep="first").to_numpy()
        if (dup_mask & ~full_dup).any():
            raise ValueError(_first_bad(d, dup_mask & ~full_dup, "conflicting duplicate (stream, bar_close, revision)"))
        report["exact_duplicates_dropped"] = int(dup_mask.sum())
        d = d.loc[~dup_mask].reset_index(drop=True)

    bo = d["bar_open"].to_numpy()
    bc = d["bar_close"].to_numpy()
    av = d["available_at"].to_numpy()
    rc = d["received_at"].to_numpy()
    bs = d["bar_seconds"].to_numpy()

    # ---- time contract: bar_open < bar_close <= available_at <= received_at, span <= bar_seconds
    bad = bo >= bc
    if bad.any():
        raise ValueError(_first_bad(d, bad, "bar_open >= bar_close"))
    bad = bc > av
    if bad.any():
        raise ValueError(_first_bad(d, bad, "bar_close > available_at"))
    bad = av > rc
    if bad.any():
        raise ValueError(_first_bad(d, bad, "available_at > received_at"))
    with np.errstate(over="ignore"):
        max_span = np.rint(bs * 1e9)
    bad = elapsed_ns(bc, bo) > max_span
    if bad.any():
        raise ValueError(_first_bad(d, bad, "bar_close - bar_open > bar_seconds"))

    # ---- prices
    o = d["open"].to_numpy()
    h = d["high"].to_numpy()
    l_ = d["low"].to_numpy()
    c = d["close"].to_numpy()
    v = d["volume"].to_numpy()
    bad = ~(np.isfinite(c) & (c > 0))
    if bad.any():
        raise ValueError(_first_bad(d, bad, "close must be finite and > 0"))
    nan_o, nan_h, nan_l = np.isnan(o), np.isnan(h), np.isnan(l_)
    close_only = nan_o & nan_h & nan_l
    partial = (nan_o | nan_h | nan_l) & ~close_only
    if partial.any():
        raise ValueError(_first_bad(d, partial, "partially missing OHLC (open/high/low must be all present or all NaN)"))
    report["close_only_rows"] = int(close_only.sum())
    if close_only.any() and not allow_close_only:
        raise ValueError(_first_bad(d, close_only, "close-only bars present but bars.allow_close_only is false"))
    ohlc = ~close_only
    for name, arr in (("open", o), ("high", h), ("low", l_)):
        bad = ohlc & ~(np.isfinite(arr) & (arr > 0))
        if bad.any():
            raise ValueError(_first_bad(d, bad, f"{name} must be finite and > 0"))
    bad = np.isinf(v) | (v < 0)
    if bad.any():
        raise ValueError(_first_bad(d, bad, "volume must be >= 0 or NaN"))
    report["volume_missing_rows"] = int(np.isnan(v).sum())

    # ---- OHLC consistency (repair within relative ohlc_tol, else error)
    with np.errstate(invalid="ignore"):
        hi_floor = np.maximum(o, c)
        lo_ceil = np.minimum(o, c)
        viol_h = ohlc & (h < hi_floor)
        viol_l = ohlc & (l_ > lo_ceil)
        rel_h = np.where(viol_h, (hi_floor - h) / hi_floor, 0.0)
        rel_l = np.where(viol_l, (l_ - lo_ceil) / lo_ceil, 0.0)
    too_far = (viol_h & (rel_h > ohlc_tol)) | (viol_l & (rel_l > ohlc_tol))
    if too_far.any():
        raise ValueError(_first_bad(d, too_far, f"OHLC inconsistent beyond ohlc_tol={ohlc_tol}"))
    if viol_h.any():
        h = np.where(viol_h, hi_floor, h)
        d["high"] = h
    if viol_l.any():
        l_ = np.where(viol_l, lo_ceil, l_)
        d["low"] = l_
    report["ohlc_repaired_high"] = int(viol_h.sum())
    report["ohlc_repaired_low"] = int(viol_l.sum())

    # ---- revisions and per-stream availability monotonicity
    inst_codes, _ = pd.factorize(d["instrument_id"], sort=True)
    bs_codes, bs_u = pd.factorize(d["bar_seconds"], sort=True)
    stream_code = inst_codes.astype(np.int64) * max(len(bs_u), 1) + bs_codes.astype(np.int64)
    n = len(d)
    if n:
        same_bar = np.zeros(n, dtype=bool)
        same_bar[1:] = (stream_code[1:] == stream_code[:-1]) & (bc[1:] == bc[:-1])
        # within a bar: revision strictly increasing (guaranteed by sort+unique) and availability non-decreasing
        bad = np.zeros(n, dtype=bool)
        bad[1:] = same_bar[1:] & (av[1:] < av[:-1])
        if bad.any():
            raise ValueError(_first_bad(d, bad, "available_at decreases across revisions of the same bar"))
        report["vintage_available"] = bool((d["revision_id"].to_numpy() > 0).any())
        # first revision of every bar must have non-decreasing availability along the stream
        first = ~same_bar
        fi = np.flatnonzero(first)
        sc_f, av_f = stream_code[fi], av[fi]
        bad_f = np.zeros(len(fi), dtype=bool)
        bad_f[1:] = (sc_f[1:] == sc_f[:-1]) & (av_f[1:] < av_f[:-1])
        if bad_f.any():
            bad = np.zeros(n, dtype=bool)
            bad[fi[bad_f]] = True
            raise ValueError(_first_bad(d, bad, "available_at decreases along the stream (availability must be non-decreasing)"))
        report["n_streams"] = int(len(np.unique(stream_code)))
        report["n_bars"] = int(first.sum())
    else:
        report["n_streams"] = 0
        report["n_bars"] = 0
    report["n_output"] = n
    d = d[list(BAR_COLUMNS)]
    return d, report


def validate_bars_from_config(df: pd.DataFrame, cfg: dict, *, allow_close_only: bool):
    """:func:`validate_bars` with ``bars.ohlc_tol`` and ``bars.build_cutoff`` (ISO text or null) read from ``cfg``."""
    from .config import iso_to_ns
    b = cfg["bars"]
    cutoff = b.get("build_cutoff")
    return validate_bars(df, ohlc_tol=float(b["ohlc_tol"]), allow_close_only=allow_close_only,
                         build_cutoff_ns=None if cutoff in (None, "") else iso_to_ns(cutoff))
