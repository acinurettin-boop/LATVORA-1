"""Serving health gate, latency budget and graceful degradation (opt-in wrapper around a predict callable).

- ``check_forecast``: pre-emit checks on one forecast payload (mapping of arrays): finite values, non-decreasing
  quantiles, positive scale, fresh inputs (``staleness_s`` <= ``max_staleness_s``), and the measured latency within
  budget. Returns the failed checks (empty = healthy).
- ``SLA``: p95/p99 latency budgets per bar size (1m/5m: 25/50 ms, 15m/1h: 100/200 ms, 4h/1d: 500/1000 ms).
- ``serve``: tries the ladder of predictors (full ensemble -> single seed -> HAR fallback) and returns the first
  healthy forecast within its budget, else ABSTAIN; every attempt is recorded (``/healthz`` style report).
- ``LatencyTracker``: rolling p50/p95/p99 of served calls.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable, Mapping, Sequence

import numpy as np

SLA = {60: (25.0, 50.0), 300: (25.0, 50.0), 900: (100.0, 200.0), 3600: (100.0, 200.0), 14400: (500.0, 1000.0),
       86400: (500.0, 1000.0)}


def sla_for(bar_seconds: float) -> tuple[float, float]:
    keys = sorted(SLA)
    k = min(keys, key=lambda b: abs(b - float(bar_seconds)))
    return SLA[k]


def check_forecast(fc: Mapping, *, latency_ms: float | None = None, max_latency_ms: float | None = None,
                   max_staleness_s: float | None = None) -> list[str]:
    bad = []
    for k, v in fc.items():
        a = np.asarray(v) if not isinstance(v, (str, bytes)) else None
        if a is not None and a.dtype.kind in "fc" and not np.isfinite(a).all():
            bad.append(f"non_finite:{k}")
    q = fc.get("quantiles")
    if q is not None and np.any(np.diff(np.asarray(q, dtype=np.float64), axis=-1) < 0):
        bad.append("quantiles_not_monotone")
    for k in ("sigma", "scale", "std"):
        if k in fc and np.any(np.asarray(fc[k], dtype=np.float64) <= 0):
            bad.append(f"non_positive:{k}")
    if max_staleness_s is not None and fc.get("staleness_s") is not None and float(fc["staleness_s"]) > max_staleness_s:
        bad.append("stale_inputs")
    if latency_ms is not None and max_latency_ms is not None and latency_ms > max_latency_ms:
        bad.append("latency_budget")
    return bad


class LatencyTracker:
    def __init__(self, n: int = 1000):
        self.ms: deque = deque(maxlen=n)

    def add(self, ms: float) -> None:
        self.ms.append(float(ms))

    def report(self) -> dict:
        if not self.ms:
            return {"n": 0}
        a = np.asarray(self.ms)
        return {"n": len(a), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                "p99": float(np.percentile(a, 99))}


def serve(ladder: Sequence[tuple[str, Callable[[], Mapping]]], *, bar_seconds: float = 3600.0,
          max_staleness_s: float | None = None, tracker: LatencyTracker | None = None) -> dict:
    _, p99 = sla_for(bar_seconds)
    attempts = []
    for name, fn in ladder:
        t0 = time.perf_counter()
        try:
            fc = fn()
            err = None
        except Exception as exc:                                  # noqa: BLE001 - the ladder must not fall over
            fc, err = None, f"{type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - t0) * 1000.0
        if tracker is not None:
            tracker.add(ms)
        if err is None and not isinstance(fc, Mapping):          # a predictor returning None / a non-mapping
            err = f"not_a_mapping:{type(fc).__name__}"
        bad = [err] if err else check_forecast(fc, latency_ms=ms, max_latency_ms=p99, max_staleness_s=max_staleness_s)
        attempts.append({"level": name, "latency_ms": ms, "failed": bad})
        if not bad:
            return {"status": "OK", "level": name, "forecast": fc, "attempts": attempts,
                    "latency": tracker.report() if tracker else None}
    return {"status": "ABSTAIN", "level": None, "forecast": None, "attempts": attempts,
            "latency": tracker.report() if tracker else None}
