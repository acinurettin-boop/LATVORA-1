"""Continuous backtest scorecard: every candidate on the same fixed forward blocks, a promotion gate against the
champion. Rows are appended to a CSV / parquet ledger (one row per version x block x metric); nothing is overwritten.

- ``scorecard``: per-row metric arrays of a candidate and a reference on the same rows (with their as-of times) ->
  per metric the mean difference and a moving-block bootstrap interval (``block_days`` blocks).
- ``promotion_gate``: promote only if at least one primary metric improves significantly and none of the guard
  metrics worsens significantly (the pre-registered acceptance rule of the project).
- ``append``: write the scorecard rows to ``path`` (created if absent).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

DAY = 86_400_000_000_000
LOWER_IS_BETTER = {"scrps": True, "nll": True, "brier": True, "twcrps": True, "fz0": True, "cov_err": True,
                   "ic": False, "rank_ic": False, "net_sharpe": False, "tradable_share": False}


def _block_boot(diff, asof, block_days: int, n_boot: int, seed: int):
    blk = (np.asarray(asof, dtype=np.int64) // (block_days * DAY))
    ub, inv = np.unique(blk, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    boots = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1.0)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def scorecard(candidate: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray], asof, *,
              block_days: int = 21, n_boot: int = 2000, seed: int = 0) -> dict:
    times = np.asarray(asof)
    if times.ndim != 1 or times.dtype.kind not in "iu" or block_days < 1 or n_boot < 2:
        raise ValueError("expected integer times, positive block days and at least two bootstrap replicates")
    out = {}
    for k in candidate:
        if k not in reference:
            continue
        a, b = np.asarray(candidate[k], dtype=np.float64), np.asarray(reference[k], dtype=np.float64)
        if a.shape != times.shape or b.shape != times.shape:
            raise ValueError(f"{k}: scores must align with asof")
        d = a - b
        ok = np.isfinite(d)
        if not ok.all() or np.unique(times // (block_days * DAY)).size < 2:
            out[k] = {"delta": None, "ci": [None, None], "better": False, "worse": False,
                      "unavailable": "nonfinite_pair" if not ok.all() else "insufficient_blocks"}
            continue
        lo, hi = _block_boot(d, times, block_days, n_boot, seed)
        lower = LOWER_IS_BETTER.get(k, True)
        out[k] = {"delta": float(d[ok].mean()), "ci": [lo, hi],
                  "better": (hi < 0) if lower else (lo > 0), "worse": (lo > 0) if lower else (hi < 0)}
    return out


def promotion_gate(card: Mapping, primary: Sequence[str] = ("scrps", "nll", "brier", "ic"),
                   guard: Sequence[str] | None = None) -> dict:
    guard = list(card) if guard is None else list(guard)
    def usable(key):
        row = card.get(key)
        if not isinstance(row, Mapping) or row.get("unavailable"):
            return False
        try:
            lo, hi = row["ci"]
            return (bool(np.isfinite([lo, hi, row["delta"]]).all()) and lo <= hi
                    and type(row["better"]) is bool and type(row["worse"]) is bool)
        except (KeyError, ValueError, TypeError):
            return False

    missing = [k for k in guard if not usable(k)]
    gains = [k for k in primary if usable(k) and card[k]["better"]]
    regress = [k for k in guard if usable(k) and card[k]["worse"]]
    return {"promote": bool(gains) and not regress and not missing, "gains": gains, "regressions": regress,
            **({"unavailable": missing} if missing else {})}


def append(path, version: str, block: str, card: Mapping, reference: str = "champion") -> int:
    import pandas as pd
    rows = [{"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "version": version, "reference": reference,
             "block": block, "metric": k, "delta": v["delta"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1],
             "better": v["better"], "worse": v["worse"]} for k, v in card.items()]
    p = Path(path)
    df = pd.DataFrame(rows)
    if p.suffix == ".parquet":
        if p.exists():
            df = pd.concat([pd.read_parquet(p), df], ignore_index=True)
        df.to_parquet(p, index=False)
    else:
        df.to_csv(p, mode="a", header=not p.exists(), index=False)
    return len(rows)


def corp_summary(p_up=None, y_up=None, cdf=None, y=None, thresholds=None) -> dict:
    """CORP decomposition (Dimitriadis, Gneiting & Jordan 2021): Brier = MCB - DSC + UNC for P(up), and the CRPS
    analogue from CDF values on a threshold grid. MCB ~ 0 means calibration is not the bottleneck: work on DSC."""
    from .isotonic import corp_brier, corp_crps
    out = {}
    if p_up is not None:
        out["brier"] = corp_brier(p_up, y_up)
    if cdf is not None:
        out["crps"] = corp_crps(cdf, y, thresholds)
    return out
