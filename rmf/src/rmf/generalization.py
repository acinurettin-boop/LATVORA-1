"""Generalisation protocol to unseen assets and asset classes, and cold-start calibration shrinkage.

- ``leave_asset_out``: per asset class, hold out a deterministic ``frac`` of the streams (hash order): train on the
  rest, score zero-shot on the held-out streams (LAO).
- ``leave_class_out``: one fold per asset class: train on every other class, score on it (LACO).
- ``cold_start_scale``: an empirical-Bayes multiplier for a new stream with few matured rows: the log multiplier of the
  stream is shrunk to its pool's (asset class / volatility decile) by n / (n + n0), n0 = 100 * h by default.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Mapping


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def leave_asset_out(streams: Mapping[str, str], frac: float = 0.2) -> dict:
    """streams: sid -> asset class. Returns {"train": [...], "test": [...]}."""
    by = defaultdict(list)
    for sid, cls in streams.items():
        by[cls].append(sid)
    train, test = [], []
    for cls, sids in sorted(by.items()):
        sids = sorted(sids, key=_h)
        k = max(1, int(round(frac * len(sids)))) if len(sids) > 1 else 0
        test += sids[:k]
        train += sids[k:]
    return {"train": sorted(train), "test": sorted(test)}


def leave_class_out(streams: Mapping[str, str]) -> list[dict]:
    classes = sorted(set(streams.values()))
    return [{"held_out_class": c, "train": sorted(s for s, k in streams.items() if k != c),
             "test": sorted(s for s, k in streams.items() if k == c)} for c in classes if len(classes) > 1]


def cold_start_scale(stream_scale: float, n_rows: int, pool_scale: float, *, h: int = 1, n0: float | None = None
                     ) -> dict:
    n0 = 100.0 * h if n0 is None else float(n0)
    k = n_rows / (n_rows + n0)
    s = math.exp(k * math.log(stream_scale) + (1 - k) * math.log(pool_scale))
    return {"scale": s, "weight_own": k, "n_rows": int(n_rows), "n0": n0}


def pool_scales(scales: Mapping[str, float], groups: Mapping[str, str]) -> dict:
    """Geometric-mean multiplier per pool from the streams that have their own fit."""
    acc = defaultdict(list)
    for sid, s in scales.items():
        acc[groups.get(sid, "UNKNOWN")].append(math.log(s))
    return {g: math.exp(sum(v) / len(v)) for g, v in acc.items()}

