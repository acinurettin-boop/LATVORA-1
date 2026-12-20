"""Opt-in causal directional recalibration of a continuous GMM.

The research candidate is not a trained replacement or default serving policy.
Use only same-market point-in-time peer streams and standardized return laws.
A bounded location translation preserves mixture weights and scales, with a
single coherent distribution for CDF, quantiles, moments, CRPS, NLL and Brier.
"""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr
from . import dist as D
from .adaptive_pool import _ints, _law, DAY_NS


def relative_last_return(prepared, sids, asof, *, peer_sids, bar_seconds):
    """Visible standardized last return minus the fresh leave-one-out peer mean.

    Explicit peer set must be a point-in-time same-market universe. At least
    two fresh observed peers are required. Both availability and actual bar
    closes must be recent, including the span of the return. Missing or stale
    inputs yield zero signal; a target with no visible bar is refused.
    """
    a = _ints(asof, "asof")
    sids = np.asarray(sids, dtype=str)
    if sids.shape != a.shape:
        raise ValueError("target rows must align with asof")
    peers = tuple(peer_sids)
    if len(peers) != len(set(peers)) or not set(sids).issubset(peers):
        raise ValueError("peer universe must contain every target once")
    sec = float(bar_seconds)
    if not np.isfinite(sec) or not 0 < sec <= 86400:
        raise ValueError("invalid bar seconds")
    ns = int(sec * 1e9)
    if ns < 1:
        raise ValueError("invalid bar duration")
    times, inv = np.unique(a, return_inverse=True)
    total = np.zeros(len(times))
    count = np.zeros(len(times), dtype=np.int64)
    own = np.zeros(len(a))
    own_ok = np.zeros(len(a), dtype=bool)
    for sid in peers:
        ps = prepared.streams[sid]
        ix = np.flatnonzero(sids == sid)
        if ps.bar_seconds != sec:
            raise ValueError("peer universe has a mismatched resolution")
        if len(ps.available) == 0:
            if len(ix):
                raise ValueError("target has no visible bar")
            continue
        if np.any(np.diff(ps.available) < 0):
            raise ValueError("unordered availability")
        k0 = np.searchsorted(ps.available, times, side="right") - 1
        k = np.maximum(k0, 0)
        j = np.maximum(k - 1, 0)
        vr = (ps.vol if ps.vol_ref is None else ps.vol_ref)[k].astype(float)
        close = ps.close_time[k]
        close_age = times - close
        return_span = close - ps.close_time[j]
        ok = ((k0 >= 1) & ps.obs[k] & ps.obs[j] & (ps.available[k] <= times)
              & (times - ps.available[k] <= 2 * ns)
              & (ps.available[k] - ps.available[j] <= 2 * ns)
              & (close_age >= 0) & (close_age <= 2 * ns)
              & (return_span > 0) & (return_span <= 2 * ns)
              & np.isfinite(vr) & (vr > 0.))
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.where(ok, ps.logc[k] - ps.logc[j], 0.)
            ret = np.clip(delta / np.where(ok, vr, 1.), -5., 5.)
        if not np.isfinite(ret).all():
            raise ValueError("nonfinite relative return")
        total += ret
        count += ok
        if len(ix):
            if np.any(k0[inv[ix]] < 0):
                raise ValueError("target has no visible bar")
            own[ix], own_ok[ix] = ret[inv[ix]], ok[inv[ix]]
    n = count[inv] - own_ok
    mean = (total[inv] - own) / np.maximum(n, 1)
    return np.clip(np.where(own_ok & (n >= 2), own - mean, 0.), -5., 5.)


def momentum_probability(relative_return, delay, horizon):
    """Fixed exploratory relative-momentum probability; no fitted outcomes."""
    r = np.asarray(relative_return, dtype=np.float64)
    d, h = _ints(delay, "delay"), _ints(horizon, "horizon")
    if r.shape != d.shape or r.shape != h.shape or (h < 1).any() or not np.isfinite(r).all():
        raise ValueError("invalid momentum query")
    amplitude = .15 / np.sqrt(h.astype(float) * (1. + d.astype(float)))
    return .5 + amplitude * np.tanh(np.clip(r, -5., 5.) / 2.)


def causal_climatology(query_asof, query_d, query_h, *, history_asof,
                       label_available, history_d, history_h, history_outcome,
                       half_life_days):
    """Discounted, issue-day-balanced sign prevalence from strictly mature history.

    Four neutral pseudo-days; at least 64 labels and three issued days.
    Returns probability and mature support, with 0.5 and zero support on cold rows.
    """
    qa, qd, qh = (_ints(v, k) for v, k in zip(
        (query_asof, query_d, query_h), ("query_asof", "query_d", "query_h")))
    ha, la, hd, hh = (_ints(v, k) for v, k in zip(
        (history_asof, label_available, history_d, history_h),
        ("history_asof", "label_available", "history_d", "history_h")))
    y = np.asarray(history_outcome, dtype=np.float64)
    if qa.shape != qd.shape or qa.shape != qh.shape or (qh < 1).any():
        raise ValueError("invalid query cells")
    if (ha.shape != la.shape or ha.shape != hd.shape or ha.shape != hh.shape
            or ha.shape != y.shape or (hh < 1).any() or (la <= ha).any()
            or not np.isfinite(y).all()):
        raise ValueError("invalid history")
    days = float(half_life_days)
    if not np.isfinite(days) or not 1 / 86400 <= days <= 36525:
        raise ValueError("invalid half life")
    window = int(days * 4 * DAY_NS)
    p = np.full(len(qa), .5)
    support = np.zeros(len(qa), dtype=np.int64)
    y = (y > 0.).astype(float)
    for d, h in sorted(set(zip(qd.tolist(), qh.tolist()))):
        qi = np.flatnonzero((qd == d) & (qh == h))
        hi = np.flatnonzero((hd == d) & (hh == h))
        hi = hi[np.argsort(la[hi], kind="stable")]
        maturity = la[hi]
        for t in np.unique(qa[qi]):
            q = qi[qa[qi] == t]
            i = np.searchsorted(maturity, max(0, int(t) - window), side="left")
            j = np.searchsorted(maturity, t, side="left")
            hist = hi[i:j]
            if len(hist) < 64:
                continue
            dates, inverse, counts = np.unique(ha[hist] // DAY_NS, return_inverse=True,
                                                return_counts=True)
            if len(dates) < 3:
                continue
            w = np.exp2((la[hist] - t) / (days * DAY_NS)) / counts[inverse]
            p[q] = (2. + np.dot(w, y[hist])) / (4. + w.sum())
            support[q] = len(hist)
    return p, support


def _bisect_shift(w, m, s, p, bound):
    lo, hi = np.full(len(p), -bound), np.full(len(p), bound)
    for _ in range(36):
        mid = .5 * lo + .5 * hi
        current = (w * ndtr((m + mid[:, None]) / s)).sum(-1)
        lo = np.where(current < p, mid, lo)
        hi = np.where(current < p, hi, mid)
    return .5 * lo + .5 * hi


def shift_direction_probability(logits, loc, scale, target, *, max_shift=.75, sign_consistent=False):
    """Translate the standardized GMM toward a target up-probability.

    A bounded shift may not reach the target; score the *actual* output law.
    An exact identity target keeps the original active locations bit-exact.
    ``sign_consistent`` (opt-in): the shifted law must satisfy sign(E) == sign(p_up - 1/2). Both E and
    p_up increase with the shift, so the inconsistent shifts form one interval between the mean-zero shift and the
    median-zero shift; a shift inside it is projected to the nearer end (where E = 0 or p_up = 1/2).
    """
    l, m, s = _law(logits, loc, scale)
    p = np.asarray(target, dtype=np.float64)
    bound = float(max_shift)
    if (p.shape != l.shape[:-1] or not np.isfinite(p).all() or
            np.any((p < 0.) | (p > 1.)) or not np.isfinite(bound) or bound < 0.):
        raise ValueError("invalid direction target or shift bound")
    w = D._np_softmax(l)
    base = D.gmm_prob_above_np(l, m, s, np.zeros(len(p)))
    if bound == 0. or np.array_equal(p, base):
        return l, m, s
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        shift = np.where(p == base, 0., _bisect_shift(w, m, s, p, bound))
        if sign_consistent:
            act = np.where(l != -np.inf, w, 0.)
            s_mean = -(act * np.where(l != -np.inf, m, 0.)).sum(-1)          # E(shift) = 0
            s_med = _bisect_shift(w, m, s, np.full(len(p), .5), max(bound, 50.))  # p_up(shift) = 1/2
            a, b = np.minimum(s_mean, s_med), np.maximum(s_mean, s_med)
            # Per-row identity must not depend on an unrelated row
            # requesting a translation in the same batch.
            inside = (p != base) & (shift > a) & (shift < b)
            near = np.where(np.abs(shift - a) <= np.abs(b - shift), a, b)
            shift = np.clip(np.where(inside, near, shift), -bound, bound)
        shifted = np.where(l != -np.inf, m + shift[:, None], 0.)
        shifted = np.where((p == base)[:, None], m, shifted)
    if not np.isfinite(shifted).all():
        raise ValueError("unrepresentable direction translation")
    return l, shifted, s
