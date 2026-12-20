"""Opt-in prequential pooling of standardized Gaussian-mixture forecasts.

Fit only on scores of previously issued forecasts with strictly matured labels.
This is a research component: callers must retain the forecast vintage, observed
label availability, cell identity and an independent chronological check before
enabling it in a deployed model. It does not modify a checkpoint or forecast API.
"""
from __future__ import annotations

import numpy as np
from . import dist as D
from .reflection_shrinkage import reflect_mixture

ARMS = ("raw", "reflect", "prior", "wide", "narrow")
DAY_NS = 86_400_000_000_000
REFLECT_ALPHA = .375
PRIOR_MASS = .5
TEMPERATURE = .05
PRIOR_COUNT = 64.
MIN_MATURE = 32
RAW_FLOOR = .25


def _law(logits, loc, scale):
    l, m, s = (np.asarray(a, dtype=np.float64) for a in (logits, loc, scale))
    if l.ndim != 2 or l.shape != m.shape or l.shape != s.shape or not l.shape[1]:
        raise ValueError("expected matching [rows, components] mixture arrays")
    active = l != -np.inf
    if np.any(active & ~np.isfinite(l)) or np.any(~active.any(axis=1)):
        raise ValueError("invalid mixture logits")
    if np.any(active & (~np.isfinite(m) | ~np.isfinite(s) | (s <= 0.))):
        raise ValueError("invalid active mixture parameters")
    return l, np.where(active, m, 0.), np.where(active, s, 1.)


def candidate_laws(logits, loc, scale):
    """Fixed candidate dictionary in protocol-standardized return (z) units."""
    l, m, s = _law(logits, loc, scale)
    raw = (l, m, s)
    ref = (np.zeros((len(l), 1)), np.zeros((len(l), 1)), np.ones((len(l), 1)))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        wide = _law(l, m * 1.25, s * 1.25)
        narrow = _law(l, m * .8, s * .8)
    return (raw, reflect_mixture(*raw, REFLECT_ALPHA),
            D.union([raw, ref], weights=[1. - PRIOR_MASS, PRIOR_MASS]), wide, narrow)


def score_candidates(laws, outcome):
    """Composite proper-score loss for archived predictions with mature labels."""
    y = np.asarray(outcome, dtype=np.float64)
    if len(laws) != len(ARMS) or y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("invalid candidate loss inputs")
    columns = []
    for law in laws:
        l, m, s = _law(*law)
        if len(l) != len(y):
            raise ValueError("candidate rows must match outcomes")
        v = D.gmm_crps_np(l, m, s, y) + .25 * D.gmm_nll_np(l, m, s, y)
        v += D.gmm_brier_up_np(l, m, s, y)
        columns.append(v)
    out = np.stack(columns, axis=1)
    if not np.isfinite(out).all():
        raise ValueError("non-finite candidate scores")
    return out


def _ints(values, name):
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if a.dtype.kind == "u" and np.any(a > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds int64")
    a = a.astype(np.int64, copy=False)
    if np.any(a < 0):
        raise ValueError(f"{name} must be nonnegative")
    return a


def causal_weights(query_asof, query_d, query_h, *, history_asof, label_available,
                   history_d, history_h, history_loss, half_life_days):
    """Row-specific proper-score weights; no query outcomes are accepted.

    Nanosecond UTC timestamps. A label is usable iff its availability is
    strictly earlier than the query timestamp. Scores from other (d,h) cells
    are never pooled. Same-time predictions all receive the same weights.
    History may be unsorted. A cold cell falls back to the unmodified model.
    """
    qa, qd, qh = (_ints(v, k) for v, k in zip(
        (query_asof, query_d, query_h), ("query_asof", "query_d", "query_h")))
    ha, la, hd, hh = (_ints(v, k) for v, k in zip(
        (history_asof, label_available, history_d, history_h),
        ("history_asof", "label_available", "history_d", "history_h")))
    loss = np.asarray(history_loss, dtype=np.float64)
    if qa.shape != qd.shape or qa.shape != qh.shape or np.any(qh < 1):
        raise ValueError("invalid query cells")
    if (ha.shape != la.shape or ha.shape != hd.shape or ha.shape != hh.shape
            or loss.shape != (len(ha), len(ARMS)) or np.any(la <= ha)
            or np.any(hh < 1) or not np.isfinite(loss).all()):
        raise ValueError("invalid mature history")
    days = float(half_life_days)
    if not np.isfinite(days) or not (1 / 86400 <= days <= 36525):
        raise ValueError("invalid half life")
    window = days * 4 * DAY_NS
    result = np.zeros((len(qa), len(ARMS)), dtype=np.float64)
    result[:, 0] = 1.
    for d, h in sorted(set(zip(qd.tolist(), qh.tolist()))):
        qi = np.flatnonzero((qd == d) & (qh == h))
        hi = np.flatnonzero((hd == d) & (hh == h))
        hi = hi[np.argsort(la[hi], kind="stable")]
        times = la[hi]
        # Sort query groups once, rather than rescan every query for
        # every distinct timestamp. Relative scores retain the original
        # stable maturity order and identical per-window summation.
        qo = qi[np.argsort(qa[qi], kind="stable")]
        qtimes = qa[qo]
        splits = np.flatnonzero(np.diff(qtimes)) + 1
        for q in np.split(qo, splits):
            when = qa[q[0]]
            k = np.searchsorted(times, when, side="left")
            # Convert only the duration to an integer. Do not subtract a
            # float from an epoch-nanosecond timestamp (loss of precision).
            j = np.searchsorted(times, max(0, int(when) - int(window)), side="left")
            hist = hi[j:k]
            if len(hist) < MIN_MATURE:
                continue
            decay = np.exp2((times[j:k] - when) / (days * DAY_NS))
            denom = decay.sum()
            with np.errstate(over="ignore", invalid="ignore"):
                diff = loss[hist] - loss[hist, :1]
                v = np.sum(decay[:, None] * diff, axis=0) / (denom + PRIOR_COUNT)
                z = -v / TEMPERATURE
            if not np.isfinite(z).all():
                raise ValueError("unrepresentable relative scores")
            z -= z.max()
            w = np.exp(z)
            w /= w.sum()
            amount = min(1. - RAW_FLOOR, denom / (denom + PRIOR_COUNT))
            result[q] = amount * w
            result[q, 0] += 1. - amount
    return result


def _pool_weights(weights, n):
    w = np.asarray(weights, dtype=np.float64)
    if (w.shape != (n, len(ARMS))
            or not np.isfinite(w).all() or np.any(w < 0.)
            or not np.allclose(w.sum(axis=1), 1., rtol=0., atol=1e-12)
            or np.any(w[:, 0] < RAW_FLOOR - 1e-12)):
        raise ValueError("invalid causal pool weights")
    return w


def pool_candidates(laws, weights):
    """Apply row-wise convex mixture weights without quantile/moment averaging."""
    if len(laws) != len(ARMS):
        raise ValueError("unexpected number of candidate laws")
    parts = [_law(*law) for law in laws]
    n = len(parts[0][0])
    if any(len(l) != n for l, _, _ in parts):
        raise ValueError("candidate row counts differ")
    w = _pool_weights(weights, n)
    logparts = []
    for j, (l, _, _) in enumerate(parts):
        logmass = np.full(n, -np.inf)
        np.log(w[:, j], out=logmass, where=w[:, j] > 0.)
        logparts.append(D._np_log_softmax(l) + logmass[:, None])
    return (np.concatenate(logparts, axis=1),
            np.concatenate([m for _, m, _ in parts], axis=1),
            np.concatenate([s for _, _, s in parts], axis=1))



def pool_forecast(logits, loc, scale, weights):
    """Exact compressed pool of the fixed five candidates.

    Raw components occur in raw, reflected and prior arms. Combine their
    masses first: K=4 requires 17 rather than 25 components. No pruning,
    approximation, quantile averaging or changed forecast law.
    """
    l, m, s = _law(logits, loc, scale)
    w = _pool_weights(weights, len(l))
    lw = D._np_log_softmax(l)
    masses = np.stack((w[:, 0] + (1. - REFLECT_ALPHA) * w[:, 1] +
                       (1. - PRIOR_MASS) * w[:, 2],
                       REFLECT_ALPHA * w[:, 1], w[:, 3], w[:, 4],
                       PRIOR_MASS * w[:, 2]), axis=1)
    logmass = np.full_like(masses, -np.inf)
    np.log(masses, out=logmass, where=masses > 0.)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # A zero-mass transform has no contribution to the law. Never
        # evaluate overflowing or underflowing operands for that arm.
        wide = w[:, 3, None] > 0.
        narrow = w[:, 4, None] > 0.
        _, mw, sw = _law(l, np.where(wide, m, 0.) * 1.25,
                          np.where(wide, s, 1.) * 1.25)
        _, mn, sn = _law(l, np.where(narrow, m, 0.) * .8,
                          np.where(narrow, s, 1.) * .8)
    lg = np.concatenate([lw + logmass[:, j, None] for j in range(4)] +
                        [logmass[:, 4, None]], axis=1)
    return (lg, np.concatenate((m, -m, mw, mn, np.zeros((len(l), 1))), axis=1),
            np.concatenate((s, s, sw, sn, np.ones((len(l), 1))), axis=1))