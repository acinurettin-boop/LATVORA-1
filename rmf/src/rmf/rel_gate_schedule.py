"""Coverage-aware, label-blind forward-fold scheduling for frozen-base REL.

On sparse/new-market stores a fixed calendar split can place every fitting
fold before the first usable peer row. This opt-in scheduler locates a
minimum-support burn-in using ONLY observation timestamps, peer-availability
masks and market group identifiers; it never consults outcomes, labels,
forecast quality or withheld test observations.

The *existing* REL forward gate still scores genuine post-fit data, enforces
its paired sCRPS / directional checks, and rejects insufficient evidence.
An absence of time for independent blocks raises instead of manufacturing
a successful admission.
"""
from __future__ import annotations

import math

import numpy as np

DAY_NS = 86_400_000_000_000


class ScheduleError(ValueError):
    pass


def coverage_forward_edges(train_span: tuple[int, int], *, asof, eligible, group,
                           blocks: int, block_days: int, min_rows: int,
                           min_days: int = 0, support_buffer: float = 1.25,
                           warmup_fraction: float = 0.25) -> tuple[list[int], dict]:
    """Return [start, first_usable_fit_cut, ..., end] with disjoint score folds.

    The first fit cut is at or after the earliest supported market's k-th
    eligible observation and after 25% of the *actual visible peer span*.
    Labels must be purged and group support recomputed by the caller when
    fitting; this scheduling estimate never overrides the native support
    rules. Scoring folds must each span >= block_days calendar days.

    Memory: O(eligible rows) per market via np.partition (no huge time sort).
    """
    if (not isinstance(train_span, (tuple, list)) or len(train_span) != 2
            or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                   for x in train_span)):
        raise ScheduleError("train_span requires two integer UTC-ns endpoints")
    start, end = (int(x) for x in train_span)
    if not 0 <= start < end:
        raise ScheduleError("invalid forward train span")
    if (type(blocks) is not int or blocks < 3 or type(block_days) is not int or block_days < 1
            or type(min_rows) is not int or min_rows < 1 or type(min_days) is not int or min_days < 0):
        raise ScheduleError("coverage scheduling requires >=3 blocks, positive block_days / min_rows")
    if (not math.isfinite(float(support_buffer)) or not 1 <= support_buffer <= 4
            or not math.isfinite(float(warmup_fraction)) or not 0.1 <= warmup_fraction <= 0.5):
        raise ScheduleError("invalid support buffer or peer burn-in fraction")
    t = np.asarray(asof, dtype=np.int64)
    a = np.asarray(eligible)
    g = np.asarray(group)
    if t.ndim != 1 or a.shape != t.shape or g.shape != t.shape or a.dtype != np.bool_:
        raise ScheduleError("asof, eligible, group must be aligned 1D arrays")
    if not np.issubdtype(g.dtype, np.integer):
        raise ScheduleError("market codes must be integers")
    if len(t) == 0 or bool(((t < start) | (t >= end)).any()):
        raise ScheduleError("empty/out-of-train-span peer observations")

    live = a & (g > 0)
    if not bool(live.any()):
        raise ScheduleError("no live peer evidence in training span")
    first_live = int(t[live].min())
    kth = int(math.ceil(min_rows * support_buffer))
    ready_times = []
    support_counts = {}
    for market in np.unique(g[live]):
        ts = t[live & (g == market)]
        support_counts[str(int(market))] = int(ts.size)
        if ts.size < kth:
            continue
        ready = int(np.partition(ts, kth - 1)[kth - 1]) + 1  # strict asof < fit_end
        if min_days:
            days = np.unique(ts // DAY_NS)
            if len(days) < min_days:
                continue
            ready = max(ready, int(days[min_days - 1] + 1) * DAY_NS)
        ready_times.append((ready, int(market)))
    if not ready_times:
        raise ScheduleError("no market reaches buffered peer-row/day support before train_end")
    ready, market = min(ready_times)
    warmup = first_live + int(math.ceil((end - first_live) * warmup_fraction))
    fit_cut = max(ready, warmup)
    required = (blocks - 1) * block_days * DAY_NS
    if fit_cut + required > end:
        raise ScheduleError("insufficient post-support calendar time for independent forward blocks")
    tail = end - fit_cut
    edges = [start, fit_cut] + [fit_cut + (tail * j) // (blocks - 1)
                                for j in range(1, blocks - 1)] + [end]
    if len(edges) != blocks + 1 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ScheduleError("degenerate coverage-based forward boundaries")
    return edges, {"mode": "coverage", "first_peer_asof": first_live,
                   "first_supported_market": market, "min_rows": min_rows,
                   "buffered_min_rows": kth, "min_days": min_days,
                   "market_peer_rows": support_counts,
                   "fit_cut": fit_cut, "min_score_fold_days": block_days,
                   "warmup_fraction": warmup_fraction}
