"""Memory and latency budgets (AP-14).

``plan_chunks``: the largest row chunk whose measured bytes per row fit ``budget.max_vram_bytes`` with a safety factor.
``run_capacity_audit``: the ``budget.capacity_grid`` table (N contexts x L lookback) of a caller-supplied predictor;
each cell is ``measured`` (run here), with latency, peak memory and candidate recall when the predictor reports them,
and ``latency_pass`` = latency <= ``latency_bar_fraction * bar_seconds`` and <= ``label.execution_latency_seconds``.
"""
from __future__ import annotations

import time
import tracemalloc
from typing import Callable, Mapping


def plan_chunks(bytes_per_row: float, rows: int, max_vram_bytes: int, *, safety_factor: float = 1.25,
                fixed_bytes: float = 0.0) -> int:
    """Rows per chunk (>= 1) such that ``fixed + chunk * bytes_per_row`` times ``safety_factor`` fits the budget."""
    if bytes_per_row <= 0 or rows < 1 or max_vram_bytes < 1 or safety_factor < 1.0 or fixed_bytes < 0:
        raise ValueError("positive bytes_per_row, rows, max_vram_bytes and safety_factor >= 1 required")
    room = max_vram_bytes / safety_factor - fixed_bytes
    if room < bytes_per_row:
        raise MemoryError("BUDGET_EXCEEDED: one row does not fit budget.max_vram_bytes")
    return int(min(rows, room // bytes_per_row))


def latency_limit_seconds(cfg: Mapping, bar_seconds: float) -> float:
    b, lab = cfg["budget"], cfg["label"]
    # budget.latency_bar_fraction (default 0.1) is not in the v1 schema: read it when present
    return min(float(b.get("latency_bar_fraction", 0.1)) * float(bar_seconds), float(lab["execution_latency_seconds"]))


def run_capacity_audit(predict: Callable[[int, int], Mapping | None], cfg: Mapping, bar_seconds: float, *,
                       repeats: int = 3, device: str = "cpu") -> dict:
    """``predict(N, L)`` runs one all-target warm inference and may return ``{"peak_bytes", "recall"}``.

    Wall time is the median of ``repeats`` runs after one warm-up; CPU peak memory falls back to ``tracemalloc``."""
    grid = cfg["budget"]["capacity_grid"]
    limit = latency_limit_seconds(cfg, bar_seconds)
    rows = []
    for n in grid["N"]:
        for lb in grid["L"]:
            predict(int(n), int(lb))                                  # warm-up
            times, info = [], {}
            tracemalloc.start()
            for _ in range(max(1, int(repeats))):
                t0 = time.perf_counter()
                info = predict(int(n), int(lb)) or {}
                times.append(time.perf_counter() - t0)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            lat = sorted(times)[len(times) // 2]
            rows.append({"N": int(n), "L": int(lb), "status": "measured", "latency_s": lat,
                         "peak_bytes": int(info.get("peak_bytes", peak)), "recall": info.get("recall"),
                         "latency_pass": bool(lat <= limit)})
    return {"device": device, "bar_seconds": float(bar_seconds), "latency_limit_s": limit, "cells": rows,
            "latency_pass": all(r["latency_pass"] for r in rows)}
