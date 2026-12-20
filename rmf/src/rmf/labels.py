"""Labels.

    y = logc[k+d+h] - logc[k+d]        on the *target stream's own bar counter*
    (d = delay, h = horizon in bars; a missing bar is simply not a bar: no fill)

A label is valid only if
  * entry and exit bars exist,
  * span rule:  event[k+d+h] - event[k] <= max_span_factor * (d+h) * bar_seconds + span_slack_seconds,
  * purge (training/selection only):  available[k+d+h] < exit_before   (the label is knowable before the split ends).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from operator import index

import numpy as np

from ._timestamps import elapsed_ns
from .features import PreparedStream


@dataclass(frozen=True)
class LabelConfig:
    max_span_factor: float
    span_slack_seconds: float
    horizon_clock: str = "target_bars"

    def __post_init__(self):
        for name, value, positive in (("max_span_factor", self.max_span_factor, True),
                                      ("span_slack_seconds", self.span_slack_seconds, False)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0 or (positive and value == 0)):
                raise ValueError(f"invalid label {name}: {value!r}")
        if self.horizon_clock != "target_bars":
            raise ValueError("UNSUPPORTED_CLOCK: only label.horizon_clock='target_bars' is supported")

    @classmethod
    def from_config(cls, cfg: dict) -> "LabelConfig":
        lab = cfg["label"]
        return cls(
            max_span_factor=lab["max_span_factor"],
            span_slack_seconds=lab["span_slack_seconds"],
            horizon_clock=lab.get("horizon_clock", "target_bars"),
        )


def _span_limit_ns(cfg: LabelConfig, d, h, bar_seconds: float):
    """Largest accepted whole nanosecond, bounded by the full int64 timestamp span."""
    with np.errstate(over="ignore"):
        bars = np.asarray(d, dtype=np.float64) + np.asarray(h, dtype=np.float64)
        limit = (cfg.max_span_factor * bars * bar_seconds + cfg.span_slack_seconds) * 1e9
    # Comparing uint64 ages directly to a float rounds the ages above 2**53.
    # At or above 2**64 every possible ordered timestamp pair fits.
    if np.ndim(limit) == 0:
        return (2**64 - 1) if limit >= 2.0**64 else int(limit)
    saturated = limit >= 2.0**64
    whole_ns = np.where(saturated, 0., limit).astype(np.uint64)
    return np.where(saturated, np.iinfo(np.uint64).max, whole_ns)


def label(
    ps: PreparedStream, k: int, d: int, h: int, cfg: LabelConfig, *, exit_before_ns: int | None = None
) -> tuple[float, bool, int]:
    """Single label -> (y, valid, exit_available_ns).  y is NaN and exit_available -1 if bars are missing."""
    if any(isinstance(v, (bool, np.bool_)) for v in (k, d, h)):
        raise ValueError("label indices must be integers, not booleans")
    k, d, h = index(k), index(d), index(h)
    if d < 0 or h < 1:
        raise ValueError(f"need d >= 0 and h >= 1, got d={d}, h={h}")
    K = ps.logc.shape[0]
    ks, ke = k + d, k + d + h
    if k < 0 or ke >= K:
        return float("nan"), False, -1
    y = float(ps.logc[ke] - ps.logc[ks])
    exit_av = int(ps.available[ke])
    valid = 0 <= int(ps.close_time[ke]) - int(ps.close_time[k]) <= _span_limit_ns(cfg, d, h, ps.bar_seconds)
    if exit_before_ns is not None:
        valid = bool(valid) and exit_av < exit_before_ns
    return y, bool(valid), exit_av


def _exit_offsets(ks: np.ndarray, d: np.ndarray, h: np.ndarray, lengths) -> tuple[np.ndarray, np.ndarray]:
    """Safe exit offsets [Q] and reachability [B,Q], for d >= 0 and h >= 1."""
    fits_int64 = d <= np.iinfo(np.int64).max - h
    dh = np.where(fits_int64, d, 0) + np.where(fits_int64, h, 0)
    # Subtract in the stream's local coordinates before adding the offsets.
    # Even a valid int64 delay + horizon can overflow when added to an anchor.
    remaining = np.broadcast_to(lengths, ks.shape) - 1 - np.maximum(ks, 0)
    exists = (ks[:, None] >= 0) & fits_int64[None, :] & (dh[None, :] <= remaining[:, None])
    return dh, exists


def _index_vector(values, name, *, allow_scalar=False):
    # NumPy silently promotes a mixed Python bool/int sequence to integers.
    # Reject before conversion; typed integer arrays already carry the
    # caller's explicit representation and need no elementwise scan.
    if isinstance(values, (tuple, list)) and any(isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError(f"{name} must be integer indices, not booleans")
    a = np.asarray(values)
    if allow_scalar and a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer vector")
    if a.dtype.kind == "u" and (a > np.iinfo(np.int64).max).any():
        raise ValueError(f"{name} exceeds int64")
    return a.astype(np.int64, copy=False)


def labels_batch(
    ps: PreparedStream, ks: np.ndarray, d: np.ndarray, h: np.ndarray, cfg: LabelConfig,
    exit_before_ns: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised labels -> (y f32[B,Q], valid bool[B,Q]); y = 0 where invalid."""
    ks = _index_vector(ks, "ks")
    d = _index_vector(d, "d")
    h = _index_vector(h, "h")
    if d.shape != h.shape:
        raise ValueError("delay and horizon vectors must align")
    if (d < 0).any() or (h < 1).any():
        raise ValueError("need d >= 0 and h >= 1")
    K = ps.logc.shape[0]
    if K == 0:
        shape = (len(ks), len(d))
        return np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=bool)
    dh, exists = _exit_offsets(ks, d, h, K)
    k_c = np.where(exists, ks[:, None], 0)
    ke_c = k_c + np.where(exists, dh[None, :], 0)
    kn_c = k_c + np.where(exists, d[None, :], 0)
    y = ps.logc[ke_c] - ps.logc[kn_c]
    valid = exists & valid_label_spans(ps.close_time[ke_c], ps.close_time[k_c], dh[None, :],
                                       cfg, ps.bar_seconds)
    if exit_before_ns is not None:
        valid &= ps.available[ke_c] < exit_before_ns
    y = np.where(valid, y, 0.0).astype(np.float32)
    return y, valid


def valid_label_spans(exit_time, start_time, spans, cfg: LabelConfig, bar_seconds) -> np.ndarray:
    """The shared, overflow-safe wall-clock check for vector labels."""
    return ((exit_time >= start_time)
            & (elapsed_ns(exit_time, start_time) <= _span_limit_ns(cfg, 0, spans, bar_seconds)))


def mature_label_mask(ps: PreparedStream, ks: np.ndarray, spans: tuple[int, ...],
                      cfg: LabelConfig, exit_before_ns: int) -> np.ndarray:
    """Whether every requested exit span is present, admissible, and available before the cutoff."""
    keep = np.ones(len(ks), dtype=bool)
    for offset in spans:
        rows = np.flatnonzero(keep)
        if not len(rows):
            break
        _, valid = labels_batch(ps, ks[rows], [0], [offset], cfg, exit_before_ns)
        keep[rows] = valid[:, 0]
    return keep


# ---- execution label --------------------------------------------
@dataclass(frozen=True)
class ExecutionConfig:
    """``label.execution_latency_seconds`` / ``label.execution_price``: entry at the first bar that can be traded
    ``latency`` after the as-of time, at its open or close; exit ``h`` bars later at the close; ``fill_approx``."""
    latency_seconds: float = 60.0
    price: str = "open"

    def __post_init__(self):
        if (isinstance(self.latency_seconds, (bool, np.bool_)) or not isinstance(self.latency_seconds, Real)
                or not math.isfinite(self.latency_seconds) or self.latency_seconds < 0):
            raise ValueError(f"invalid label.execution_latency_seconds: {self.latency_seconds!r}")
        if self.price not in ("open", "close"):
            raise ValueError("label.execution_price must be 'open' or 'close'")

    @classmethod
    def from_config(cls, cfg: dict) -> "ExecutionConfig":
        lab = cfg["label"]
        return cls(float(lab.get("execution_latency_seconds", 60.0)), str(lab.get("execution_price", "open")))


def execution_labels_batch(ps: PreparedStream, asof_ns, h, cfg: LabelConfig, ex: ExecutionConfig, *,
                           log_open=None, exit_before_ns: int | None = None):
    """Vectorised execution labels -> (y f64[B,Q], valid bool[B,Q], entry_k i64[B]).

    Entry: the first bar ``j`` whose trade time is at or after ``asof + latency`` -- its opening time
    ``close_time[j] - bar_seconds`` for ``price="open"`` (needs ``log_open[j]`` and an OHLC bar), its close for
    ``price="close"``. Exit: bar ``j + h`` at its close. The span rule runs from the entry's trade time and the purge
    (``available[exit] < exit_before_ns``) is the label purge. ``log_open`` (f64[K]) comes from the bar table; it is
    required for ``price="open"`` (the prepared stream stores closes only).
    """
    asof = _index_vector(asof_ns, "asof_ns", allow_scalar=True)
    h = _index_vector(h, "h", allow_scalar=True)
    if (h < 1).any():
        raise ValueError("need h >= 1")
    K = ps.logc.shape[0]
    shape = (asof.size, h.size)
    if K == 0:
        return np.zeros(shape), np.zeros(shape, dtype=bool), np.full(asof.size, -1, dtype=np.int64)
    if ex.price == "open":
        if log_open is None:
            raise ValueError("execution_price='open' needs the bars' log open prices (log_open)")
        log_open = np.asarray(log_open, dtype=np.float64)
        if log_open.shape != (K,):
            raise ValueError("log_open must hold one value per prepared bar")
    # Search close times directly. Subtracting a bar from every close can
    # wrap the earliest open and invalidate the ordering for searchsorted.
    def delay_ns(seconds):
        ns = float(seconds) * 1e9
        return 2**64 if ns >= 2**64 else round(ns)

    bar_ns = delay_ns(ps.bar_seconds) if ex.price == "open" else 0
    offset = delay_ns(ex.latency_seconds) + bar_ns
    if offset >= 2**64:
        return np.zeros(shape), np.zeros(shape, dtype=bool), np.full(asof.size, -1, dtype=np.int64)
    # Unsigned addition also covers representable sums with offset > INT64_MAX.
    fits = asof <= np.iinfo(np.int64).max - offset
    earliest = (asof.view(np.uint64) + np.uint64(offset)).view(np.int64)
    j = np.searchsorted(ps.close_time, earliest, side="left").astype(np.int64)
    has = fits & (j < K)
    jc = np.where(has, j, 0)
    entry_px = (log_open[jc] if ex.price == "open" else ps.logc[jc])
    entry_ok = has & np.isfinite(entry_px)
    if ex.price == "open":
        entry_ok &= ps.ohlc_present[jc]
    reach = entry_ok[:, None] & (h[None, :] < (K - jc)[:, None])
    kec = jc[:, None] + np.where(reach, h[None, :], 0)
    y = ps.logc[kec] - entry_px[:, None]
    start = (np.asarray(ps.close_time[jc], dtype=np.int64).view(np.uint64) - np.uint64(bar_ns)).view(np.int64)
    valid = reach & valid_label_spans(ps.close_time[kec], start[:, None], h, cfg, ps.bar_seconds)
    if exit_before_ns is not None:
        valid &= ps.available[kec] < exit_before_ns
    return np.where(valid, y, 0.0), valid, np.where(entry_ok, j, -1)


def execution_label(ps: PreparedStream, asof_ns: int, h: int, cfg: LabelConfig, ex: ExecutionConfig, *,
                    log_open=None, exit_before_ns: int | None = None) -> dict:
    """One execution label: ``{"y", "valid", "entry_k", "exit_k", "fill_approx": True}``."""
    y, valid, entry = execution_labels_batch(ps, [asof_ns], [h], cfg, ex, log_open=log_open,
                                             exit_before_ns=exit_before_ns)
    ok = bool(valid[0, 0])
    return {"y": float(y[0, 0]) if ok else float("nan"), "valid": ok, "entry_k": int(entry[0]),
            "exit_k": int(entry[0]) + int(h) if entry[0] >= 0 else -1, "fill_approx": True}
