"""Isotonic (PAVA) probability calibration, Venn-Abers intervals and CORP score decompositions.

Additive research helpers; nothing in the default fit, decision or serving path calls them.

- ``pava``: weighted pool-adjacent-violators, non-decreasing fit in input order.
- ``IsotonicProbability``: monotone map p -> P(y = 1 | p) with linear interpolation between knots.
- ``venn_abers``: inductive Venn-Abers pair (p0, p1) for each test score and the merged point
  p1 / (1 - p0 + p1) (Vovk & Petej 2014; generalised in arXiv:2502.05676).
- ``corp_brier``: CORP decomposition BS = MCB - DSC + UNC with the PAVA-recalibrated forecast
  (Dimitriadis, Gneiting & Jordan 2021).
- ``corp_crps``: the same decomposition integrated over a threshold grid, CRPS = int BS(F(t), 1{y <= t}) dt
  (Arnold et al., arXiv:2311.14122), so miscalibration and discrimination of a predictive law are reported apart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def pava(y, w=None) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64)
    if y.ndim != 1 or y.shape != w.shape or not np.isfinite(y).all():
        raise ValueError("PAVA needs aligned finite vectors")
    if not np.isfinite(w).all() or np.any(w < 0.):
        raise ValueError("PAVA weights must be finite and nonnegative")
    val, wt, cnt = [], [], []
    for yi, wi in zip(y, w):
        val.append(yi); wt.append(wi); cnt.append(1)
        while len(val) > 1 and val[-2] > val[-1]:
            v2, w2, c2 = val.pop(), wt.pop(), cnt.pop()
            tw = wt[-1] + w2
            val[-1] = (val[-1] * wt[-1] + v2 * w2) / tw if tw > 0 else 0.5 * (val[-1] + v2)
            wt[-1] = tw; cnt[-1] += c2
    return np.repeat(val, cnt)


def _iso_fit(p, y):
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    # Equal scores are one constraint, not an arbitrary sequence of outcomes.
    xs, groups, counts = np.unique(p, return_inverse=True, return_counts=True)
    means = np.bincount(groups, weights=y) / counts
    return xs, pava(means, counts)


@dataclass(frozen=True)
class IsotonicProbability:
    knots_p: np.ndarray
    knots_y: np.ndarray

    @classmethod
    def fit(cls, p, y) -> "IsotonicProbability":
        if len(p) == 0:
            raise ValueError("isotonic calibration needs outcomes")
        return cls(*_iso_fit(p, y))

    def apply(self, p):
        return np.interp(np.asarray(p, dtype=np.float64), self.knots_p, self.knots_y)


def venn_abers(p_cal, y_cal, p_test):
    """Inductive Venn-Abers: returns (p0, p1, merged) for every test score.

    The calibration scores are grouped once; each test score only adds its own outcome to one group (the same
    summation order as regrouping the extended sample), so the result equals refitting from scratch exactly.
    """
    p_cal, y_cal = np.asarray(p_cal, dtype=np.float64), np.asarray(y_cal, dtype=np.float64)
    p_test = np.atleast_1d(np.asarray(p_test, dtype=np.float64))
    p0, p1 = np.empty_like(p_test), np.empty_like(p_test)
    xs, groups, counts = np.unique(p_cal, return_inverse=True, return_counts=True)
    sums = np.bincount(groups, weights=y_cal, minlength=xs.size)
    for i, s in enumerate(p_test):
        k = int(np.searchsorted(xs, s))
        hit = k < xs.size and xs[k] == s
        for lab, dst in ((0.0, p0), (1.0, p1)):
            if hit:
                total, n = sums.copy(), counts.copy()
                total[k] += lab
                n[k] += 1
            else:
                total, n = np.insert(sums, k, lab), np.insert(counts, k, 1)
            dst[i] = pava(total / n, n)[k]
    return p0, p1, p1 / (1.0 - p0 + p1)


def corp_brier(p, y) -> dict:
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if p.ndim != 1 or p.shape != y.shape or not np.all((0 <= p) & (p <= 1)) or not np.all((0 <= y) & (y <= 1)):
        raise ValueError("corp_brier needs aligned probabilities and outcomes in [0, 1]")
    bs = float(np.mean((p - y) ** 2))
    rc = IsotonicProbability.fit(p, y).apply(p)
    bs_rc = float(np.mean((rc - y) ** 2))
    unc = float(np.mean((y.mean() - y) ** 2))
    return {"score": bs, "mcb": bs - bs_rc, "dsc": unc - bs_rc, "unc": unc}


def corp_crps(cdf, y, thresholds) -> dict:
    """``cdf[i, j] = F_i(t_j)`` on an increasing grid; trapezoid weights; returns score = MCB - DSC + UNC."""
    cdf, y, t = np.asarray(cdf, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(thresholds, dtype=np.float64)
    if (t.ndim != 1 or not t.size or y.ndim != 1 or not y.size or cdf.shape != (y.size, t.size)
            or not np.isfinite(y).all() or not np.all((0. <= cdf) & (cdf <= 1.))):
        raise ValueError("corp_crps needs one CDF probability per outcome and threshold")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("corp_crps: thresholds must be strictly increasing")
    if len(t) > 1:                          # trapezoid quadrature weights (np.gradient counted the two ends twice)
        dt = np.empty(len(t), dtype=np.float64)
        dt[0], dt[-1] = 0.5 * (t[1] - t[0]), 0.5 * (t[-1] - t[-2])
        dt[1:-1] = 0.5 * (t[2:] - t[:-2])
    else:
        dt = np.ones(1)
    out = {"score": 0.0, "mcb": 0.0, "dsc": 0.0, "unc": 0.0}
    for j in range(len(t)):
        d = corp_brier(cdf[:, j], (y <= t[j]).astype(np.float64))
        for k in out:
            out[k] += d[k] * dt[j]
    return out
