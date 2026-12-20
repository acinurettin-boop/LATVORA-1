"""Exact CRPS-optimal convex mixing for *previously matured* forecast scores.

The CRPS of (1-w)*F_SELF + w*F_HAR is quadratic in w. Its three
coefficients are recovered from component CRPS and the 50/50 pool, without
using future distributions or fitting models. This module deliberately does
not decide which labels are mature: callers MUST select a prior, completed
validation window with correct point-in-time label availability.

Research utility only; no automatic deployment or production-default change.
"""
from __future__ import annotations

import math
import numpy as np


def quadratic_terms(self_crps, har_crps, half_crps, *, tol: float = 1e-10):
    """Return (c0, linear, curvature), where CRPS(w)=c0+w*linear+w*w*curvature.

    The curvature is integral((F_self - F_har)^2) and cannot be negative
    except for numerical round-off.
    """
    s, h, m = [np.asarray(x, dtype=np.float64) for x in
               (self_crps, har_crps, half_crps)]
    if not (s.shape == h.shape == m.shape) or s.ndim != 1 or s.size == 0:
        raise ValueError("CRPS arrays must be nonempty aligned 1D vectors")
    if not all(np.isfinite(x).all() and np.all(x >= 0) for x in (s, h, m)):
        raise ValueError("nonfinite/negative CRPS input")
    d = 2 * (s + h) - 4 * m
    scale = np.maximum(1., s + h)
    if np.any(d < -tol * scale):
        raise ValueError("CRPS scores violate convex-mixture geometry")
    d = np.maximum(d, 0.)
    return s, h - s - d, d


def score_at_weight(terms, weight: float):
    """Evaluate the exact mixture CRPS at one weight without another GMM pass."""
    if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be finite in [0,1]")
    c0, b, d = terms
    return c0 + float(weight) * b + float(weight) ** 2 * d


def fit_crps_weight(self_crps, har_crps, half_crps, *,
                    shrink: float = 0.75, prior: float = 0.5,
                    bounds=(0.05, 0.95), min_rows: int = 100) -> dict:
    """Select and conservatively shrink one HAR weight from *prior* labels.

    Shrinkage does not claim empirical optimality; it limits the weight's
    distance from the default and helps mitigate finite-sample variance.
    """
    if (not math.isfinite(float(shrink)) or not 0 <= shrink <= 1
            or not math.isfinite(float(prior)) or not 0 <= prior <= 1):
        raise ValueError("shrink and prior must lie in [0,1]")
    lo, hi = bounds
    if not 0 <= lo <= prior <= hi <= 1 or lo >= hi:
        raise ValueError("invalid bounds or prior")
    terms = quadratic_terms(self_crps, har_crps, half_crps)
    n = len(terms[0])
    if n < min_rows:
        raise ValueError("not enough matured validation rows")
    b_mean, d_mean = (float(x.mean()) for x in terms[1:])
    if d_mean <= 1e-14:
        # Components are observationally indistinguishable: avoid arbitrary policy.
        raw = float(prior)
    else:
        raw = float(np.clip(-b_mean / (2 * d_mean), lo, hi))
    weight = float(prior + (1 - shrink) * (raw - prior))
    base = float(score_at_weight(terms, prior).mean())
    fitted = float(score_at_weight(terms, weight).mean())
    return {"weight": weight, "raw_weight": raw, "prior": float(prior),
            "shrink": float(shrink), "n": n, "validation_sCRPS": fitted,
            "prior_validation_sCRPS": base,
            "validation_gain_vs_prior": base - fitted,
            "mean_curvature": d_mean}
