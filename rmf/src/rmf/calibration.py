"""Calibration and the evaluation balanced-weight table.

``sigma_scale``: for every (d, h) in ``data.eval_dh`` one scalar multiplier ``c`` on the z-space mixture sigmas,
fitted by 1-D NLL minimisation on the selection slice only, ``c`` in ``calibration.bounds``; between h knots the
multiplier is interpolated log-linearly (log c linear in log h) per d, outside the knots the nearest knot is used.
The same weight table (``protocol_weights.json``) is used for the selection metric, calibration reporting and HPO.
Fit options (all default to the earlier contract): ``calibration.fit_rows`` (trainer: the
thinned selection anchors, or ``"dense"`` = every observed target bar of the selection slice as a close anchor, labels
purged at the selection end -- the dense slice of ``rmf/scripts/dense_diagnostic.py``), ``calibration.fit_loss``
(``"nll"`` | ``"crps"``: the mean CRPS of the fit rows, the judged score, robust to the heavy z tails) and
``calibration.forward_gate`` (``rolling_origin_k3`` blocks of the fit span: per cell, fit on
blocks <= j with labels available before the block end, CRPS on block j+1; the multiplier fitted on all rows is kept only
if the pooled held-out CRPS improves, else the identity; decision and numbers in the knot's ``gate``).

``conformal_quantile``: per (d, h) a monotone PIT-recalibration map ``g: [0,1] -> [0,1]`` (the
empirical CDF of the selection-slice PITs of the base mixture, piecewise-linear on ``calibration.conformal_knots`` equispaced
knots, shrunk towards the identity by ``calibration.conformal_prior_count`` pseudo-observations so it is strictly increasing)
is applied to the predictive CDF: ``F' = g o F``. The check fits the base scale and ``g`` on labels available before the
later blocks begin. The map is refitted on all rows only when coverage error and CRPS improve without worsening sign
Brier, NLL or any configured coverage level on the later blocks. Otherwise the base calibration is retained.
Every derived
quantity (CDF, quantiles, P(up), E[r], E[exp r] - 1, CRPS, NLL) of a recalibrated mixture comes from ``F'``
(:class:`CalibratedMixture`); ``apply_calibration`` is the single entry used by evaluate and by the API.

``stack_loglinear`` (default off, never chosen unless configured): per (d, h) the whole mixture (component
means AND sigmas, so its standardised shape is unchanged) is multiplied by ``m = s' / s_net`` with

    log s' = a + b * log s_net + c . x_std,     i.e.  log m = clip(a + (b - 1) * log s_net + c . x_std, log bounds),

``s_net`` = the total standard deviation of the network's mixture in the evaluation units (z = y / (vol_ref * sqrt(h))),
``x_std`` = the linear-HAR reference inputs of ``dense_diagnostic.py --refs`` (``STACK_FEATURES`` [+ ``STACK_SEASON`` for an
intraday panel]) of the row's anchor bar k (the last target bar visible at the as-of), standardised by their mean / sd on the
cell's fit rows (a column constant there is dropped: coefficient 0).  ``a, b, c`` minimise the mean CRPS of the fit rows
(L-BFGS, float64) from the identity ``a = 0, b = 1, c = 0`` (m = 1 exactly; a fit that does not lower the fit CRPS keeps the
identity).  Fit rows: the selection-slice rows the trainer collects (the evaluation protocol: the calibration fit slice is the
fold's selection period), of them the last ``calibration.stack_window_days`` days.  The record also carries a forward
check (``rolling_origin_k3`` blocks: fit on blocks <= j with labels available before the block end,
score block j+1) -- a report, not a gate.  Applying it needs the per-row inputs (``stack_inputs``): a caller that cannot give
them (``evaluate.write_records``) is refused, never silently uncalibrated.
"""
from __future__ import annotations

from fractions import Fraction
from inspect import getattr_static
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy import special
from scipy.optimize import minimize_scalar

from . import dist as D
from ._pit_crps import PITCRPSNumericalError, mapped_crps
from .forecast import short_hash

MIN_ROWS_PER_CELL = 30
CONFORMAL = "conformal_quantile"
CONFORMAL_SHAPES = ("ecdf", "smooth_probit", "auto")
STACK = "stack_loglinear"
METHODS = ("none", "sigma_scale", CONFORMAL, STACK)
FIT_ROWS = ("anchors", "dense")     # calibration.fit_rows (trainer: which selection-slice rows the fit uses)
FIT_LOSSES = ("nll", "crps")        # calibration.fit_loss (sigma_scale)
# calibration.group_by (optional Mondrian calibration): per market calendar, per causal volatility regime
# (calm / transition / crisis from regime.regime_probs on the row's own trailing-vol percentile), or both
GROUP_BY = ("none", "calendar", "regime", "calendar_regime")
MONDRIAN_GROUPS = GROUP_BY[1:]
REGIME_LABELS = ("calm", "transition", "crisis")
REGIME_WINDOW = 500
FORWARD_BLOCKS = 3                  # calibration.forward_gate: rolling_origin_k3 (K = 3)
IDENTITY_TOL = 1e-12         # numerical guard: a stored PIT map within this of the identity is the identity
DEFAULT_INTEGRATION_POINTS = 1024
DEFAULT_INTEGRATION_SIGMAS = 8.0
DEFAULT_INTEGRATION_CELLS = 6_000_000
DAY_NS = 86_400 * 1_000_000_000
# stack_loglinear inputs: the linear_har reference list of rmf/scripts/dense_diagnostic.py (REF_FEATURES / REF_SEASON)
STACK_FEATURES = ("log_vol_over_vol_ref", "har_1d", "har_7d", "har_30d", "f9_vr_fast_mid", "f10_vr_mid_slow", "f11_gk_ratio",
                  "abs_f0_ret", "f1_range", "f4_relvol", "log_vol")
STACK_SEASON = ("sin_hour", "cos_hour", "sin_weekday", "cos_weekday")
STACK_CONST_TOL = 1e-12       # a fit-row column with sd <= this * max(|mean|, 1) is constant (dropped), as dense_diagnostic
STACK_LBFGS = dict(lr=1.0, max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-13)


class CalibrationError(ValueError):
    code = "LATVORA_CALIBRATION_INVALID"


def _fit_min_rows(value) -> int:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise CalibrationError("calibration min_rows must be a positive integer")
    return int(value)


class _EmptyCalibrationFold(CalibrationError):
    code = "LATVORA_CALIBRATION_EMPTY_FOLD"


class _NonFiniteCalibration(CalibrationError):
    code = "LATVORA_CALIBRATION_NONFINITE"


# --------------------------------------------------------------------------------------------------
# numpy float64 mixture helpers (z-space or any common space)
# --------------------------------------------------------------------------------------------------
def mixture_logpdf(weights: np.ndarray, mu: np.ndarray, sigma: np.ndarray, z: np.ndarray) -> np.ndarray:
    """log sum_k w_k N(z; mu_k, sigma_k^2); arrays [N,K], [N,K], [N,K], [N] -> [N]."""
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sg = np.asarray(sigma, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    # The calibrated CDF and CRPS normalize component masses. The density
    # must describe that same law, even for float32 softmax masses that
    # sum to 1 only approximately, or weights supplied in arbitrary units.
    return D.gmm_logpdf_np(D._np_log_weights(w), mu, sg, z)


def mixture_nll(weights, mu, sigma, z) -> np.ndarray:
    return -mixture_logpdf(weights, mu, sigma, z)


# --------------------------------------------------------------------------------------------------
# sigma_scale calibration
# --------------------------------------------------------------------------------------------------
def identity_calibration(eval_dh: Iterable, *, method: str = "none", weights_version: str = "protocol_weights_v1",
                         fit_span=None, data_version: str | None = None) -> dict:
    knots = [{"d": int(d), "h": int(h), "scale": 1.0, "n": 0, "nll_before": None, "nll_after": None} for d, h in eval_dh]
    return {"method": method, "knots": knots, "bounds": [1.0, 1.0], "weights_version": weights_version,
            "fit_span": fit_span, "data_version": data_version}


def _scale_loss_fn(weights, mu, sigma, z, loss: str):
    """``c -> mean loss of the mixture with sigmas * c`` (``loss`` = ``"nll"`` | ``"crps"``)."""
    try:
        logw = D._np_log_weights(weights)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CalibrationError("invalid mixture weights for scale calibration") from exc
    active = logw != -np.inf
    sigma = np.asarray(sigma)
    if sigma.shape != active.shape:
        raise CalibrationError("calibration component widths must match mixture weights")
    widths = sigma[active]
    if not widths.size:
        raise _EmptyCalibrationFold("scale calibration requires a non-empty mixture batch")
    if not np.isfinite(widths).all():
        raise _NonFiniteCalibration("active calibration component scales must be finite and positive")
    if (widths <= 0.).any():
        raise CalibrationError("active calibration component scales must be finite and positive")
    extremes = np.array([widths.min(), widths.max()], dtype=sigma.dtype)

    def scaled(c):
        # Overflow of one component can leave the total density finite.
        # Test the widths themselves before accepting that trial distribution.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            lo, hi = extremes * c
            if lo > 0. and np.isfinite(hi):
                return sigma * c
        return None

    if loss == "nll":
        mu64, z64 = np.asarray(mu, dtype=np.float64), np.asarray(z, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            delta = np.where(active, z64[..., None], 0.) - np.where(active, mu64, 0.)
        # A difference that overflowed may still give a finite z-score. Its
        # rescaled divisor depends on c, so keep the standard tail path there.
        wide = not np.isfinite(delta).all()
        lw = D._np_log_softmax(logw)

        def nll(c):
            # Preserve the precision of sigma*c used by the public scorer.
            sg = scaled(c)
            if sg is None:
                return math.inf
            if wide:
                return float(np.mean(D.gmm_nll_np(logw, mu64, sg, z64)))
            sg = np.asarray(sg, dtype=np.float64)
            divisor = np.where(active, sg, 1.)
            return float(np.mean(-D._gmm_logpdf_from_deltas_np(lw, active, delta, divisor, divisor)))

        return nll
    if loss == "crps":
        def crps(c):
            sg = scaled(c)
            return math.inf if sg is None else float(np.mean(D.gmm_crps_np(logw, mu, sg, z)))

        return crps
    raise CalibrationError(f"calibration.fit_loss must be one of {FIT_LOSSES}, got {loss!r}")


def _scale_grid_losses(f, grid, weights, mu, sigma, z, loss):
    """Evaluate the original grid, skipping only points above a chord lower bound.

    NLL(c) - log(c) is concave in t=-1/c² (negative log-sum-exp of
    affine functions). For CRPS, the observation term E|d+c*s*Z| has
    second derivative 2*s*r²*phi(r)/c with r=d/(c*s). Its maximum
    over r is 4*s*phi(sqrt(2))/c. The subtracted pair term is convex.
    Thus CRPS(c) - k*c*log(c) is concave in c with k given below.
    In either coordinate a chord plus the removed term bounds the loss
    from below. Never interpolate a returned score or change grid order.
    """
    def full():
        return np.array([f(c) for c in grid])

    w, m, s, y = map(np.asarray, (weights, mu, sigma, z))
    # Restrict pruning to well-scaled, ordinary dense float64 fits. In
    # particular sigma * float and sigma * np.float64 differ for float32.
    if (s.ndim != 2 or s.shape != w.shape or s.shape != m.shape or y.shape != (len(s),)
            or len(s) < 128 or s.shape[1] > 64 or not 16 <= len(grid) <= 256
            or any(a.dtype != np.float64 for a in (w, m, s, y, grid))
            or not (0.125 <= grid[0] < grid[-1] <= 8.)
            or not (w.min() >= 1e-100 and w.max() <= 1e100 and s.min() >= 1e-8 and s.max() <= 1e4
                    and np.abs(y).max() <= 1e4 and np.abs(m).max() <= 1e4)):
        return full()
    log_c = np.log(grid)
    if loss == "nll":
        residual = np.max(np.abs(m - y[:, None]) / s) / grid[0]
        if residual > 1024.:
            return full()
        t, removed = -1. / (grid * grid), log_c
        margin = 1e-10 * max(1., residual ** 2)
    else:
        p = D._np_softmax(D._np_log_weights(w))
        k = 4. / (math.e * math.sqrt(2. * math.pi)) * np.mean(np.sum(p * s, axis=1))
        t, removed = grid, k * grid * log_c
        margin = 1e-10 * max(1., np.abs(m).max(), np.abs(y).max(), s.max() * grid[-1])
    if not (np.diff(t) > 0.).all():
        return full()
    known = np.zeros(len(grid), dtype=bool)
    known[[0, np.searchsorted(grid, 1.), -1]] = True
    values = np.full(len(grid), np.inf)
    values[known] = [f(c) for c in grid[known]]
    while not known.all():
        if not np.isfinite(values[known]).all():
            return full()
        lower = np.interp(t, t[known], values[known] - removed[known]) + removed
        lower[known] = np.inf
        j = int(np.argmin(lower))
        # Evaluate ties, near ties and any unresolved comparison. Retain
        # the first minimum and its *original* two neighbours for refinement.
        if lower[j] > values.min() + margin:
            break
        values[j] = f(grid[j])
        known[j] = True
    return values


def _fit_scale(weights, mu, sigma, z, lo: float, hi: float, n_grid: int = 61,
               loss: str = "nll") -> tuple[float, float, float]:
    """Return (scale, loss_before, loss_after); never worse than scale == 1 (1 is always a candidate).  ``loss="nll"`` is the
    earlier contract (bit-identical); ``"crps"`` minimises the mean CRPS of the rows instead."""
    f = _scale_loss_fn(weights, mu, sigma, z, loss)

    grid = np.unique(np.concatenate([np.geomspace(lo, hi, n_grid), [1.0]]))
    vals = _scale_grid_losses(f, grid, weights, mu, sigma, z, loss)
    # The identity is always evaluated. A float32 array can change dtype
    # between a Python float and a NumPy scalar, so only reuse f64 trials.
    reuse = np.asarray(sigma).dtype == np.float64
    before = float(vals[np.searchsorted(grid, 1.)]) if reuse else f(1.0)
    if not math.isfinite(before):
        raise _NonFiniteCalibration("identity calibration loss is non-finite; cannot establish a valid fit")
    # np.argmin selects NaN as a minimum. An unrepresentable trial scale
    # is not a candidate for a calibrated distribution.
    i = int(np.argmin(np.where(np.isfinite(vals), vals, np.inf)))
    best_c, best_v = float(grid[i]), float(vals[i])
    a = float(grid[max(i - 1, 0)])
    b = float(grid[min(i + 1, len(grid) - 1)])
    if b > a:
        res = minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-6})
        if res.success and a <= res.x <= b and float(res.fun) < best_v:
            best_c, best_v = float(res.x), float(res.fun)
    clipped = min(max(best_c, lo), hi)
    after = best_v if reuse and clipped == best_c else f(clipped)
    best_c = clipped
    if not math.isfinite(after) or after > before:  # numerical safety: identity is always admissible
        best_c, after = 1.0, before
    return best_c, before, after


def independent_blocks(asof, label_available) -> int:
    """Largest number of rows whose windows ``[asof, label_available)`` are pairwise disjoint (earliest-end-first greedy,
    which is optimal for intervals).  Rows of different targets with the same window count once; so do zero-length
    windows (an outcome available at its decision) at one instant."""
    a = np.asarray(asof, dtype=np.int64)
    e = np.asarray(label_available, dtype=np.int64)
    n, last, last_point = 0, None, None
    for i in np.lexsort((a, e)):
        ai, ei = int(a[i]), int(e[i])
        if ai == ei and ai == last_point:
            continue
        if last is None or ai >= last:
            n += 1
            last = ei
            last_point = ai if ai == ei else None
    return n


def forward_block_edges(fit_span, n_blocks: int = FORWARD_BLOCKS) -> list[int]:
    """``rolling_origin_k3``: ``n_blocks + 1`` edges of equal chronological blocks of ``fit_span``."""
    if not isinstance(n_blocks, (int, np.integer)) or isinstance(n_blocks, bool) or n_blocks <= 0:
        raise _EmptyCalibrationFold("forward blocks need a positive integer block count")
    try:
        start, end = fit_span
        t0, t1 = int(start), int(end)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CalibrationError("forward blocks need two integer timestamps") from exc
    if not t1 > t0:
        raise _EmptyCalibrationFold(f"forward blocks need a non-empty fit span, got {fit_span}")
    return [t0 + (t1 - t0) * j // int(n_blocks) for j in range(int(n_blocks) + 1)]


def _mean_crps(weights, mu, sigma, z, c: float) -> np.ndarray:
    return D.gmm_crps_np(D._np_log_weights(weights), mu, sigma * c, z)


def _support_adjusted_scale(scale: float, blocks: int, prior: float, lo: float, hi: float) -> tuple[float, float]:
    weight = blocks / (blocks + prior)
    return min(hi, max(lo, math.exp(math.log(scale) * weight))), weight


def _mean_brier_up(weights, mu, sigma, z, c: float) -> np.ndarray:
    """Per-row Brier score of P(z > 0) under the mixture with sigma * c (sign of the realised z)."""
    return D.gmm_brier_up_np(D._np_log_weights(weights), mu, np.asarray(sigma) * c, z)


def _forward_gate_cell(weights, mu, sigma, z, asof, label_avail, edges, lo, hi, loss, min_rows,
                       *, support_shrink=0.0, brier=False) -> dict:
    """Forward check of one cell: for j = 1..K-1 fit the multiplier on the rows of blocks <= j whose label is available
    before the block end, score the CRPS of block j+1 (raw vs fitted); pooled over the score rows of all folds.
    With support shrinkage, score the multiplier that the same calibration rule would deploy at the fold boundary."""
    cb, ca, folds = [], [], []
    bb, ba = [], []
    for j in range(1, len(edges) - 1):
        end, nxt = edges[j], edges[j + 1]
        fit = (asof < end) & (label_avail < end)
        sc = (asof >= end) & (asof < nxt)
        fold = {"fit_end": int(end), "score_end": int(nxt), "n_fit": int(fit.sum()), "n_score": int(sc.sum()),
                "scale": None, "crps_before": None, "crps_after": None}
        if fold["n_fit"] >= min_rows and fold["n_score"] > 0:
            c, _, _ = _fit_scale(weights[fit], mu[fit], sigma[fit], z[fit], lo, hi, loss=loss)
            if support_shrink > 0:
                blocks = independent_blocks(asof[fit], label_avail[fit])
                c, weight = _support_adjusted_scale(c, blocks, support_shrink, lo, hi)
                fold.update(support_blocks=blocks, support_weight=weight)
            b = _mean_crps(weights[sc], mu[sc], sigma[sc], z[sc], 1.0)
            a = _mean_crps(weights[sc], mu[sc], sigma[sc], z[sc], c)
            cb.append(b)
            ca.append(a)
            fold.update(scale=float(c), crps_before=float(b.mean()), crps_after=float(a.mean()))
            if brier:
                bb.append(_mean_brier_up(weights[sc], mu[sc], sigma[sc], z[sc], 1.0))
                ba.append(_mean_brier_up(weights[sc], mu[sc], sigma[sc], z[sc], c))
        folds.append(fold)
    out = {"folds": folds, "n_check": int(sum(x.size for x in cb)), "holdout_crps_before": None, "holdout_crps_after": None}
    if cb:
        out["holdout_crps_before"] = float(np.concatenate(cb).mean())
        out["holdout_crps_after"] = float(np.concatenate(ca).mean())
    if brier:
        out["holdout_brier_before"] = float(np.concatenate(bb).mean()) if bb else None
        out["holdout_brier_after"] = float(np.concatenate(ba).mean()) if ba else None
    return out


def row_calendar_groups(prepared, sids, asof) -> np.ndarray:
    """Causal as-of market calendar name (``str[N]``) per ``(sid, asof)`` row from ``prepared.meta``."""
    from .ids import CATEGORY_FIELDS, split_stream_id

    sids_arr = np.asarray(sids, dtype=object).reshape(-1)
    asof_arr = np.asarray(asof, dtype=np.int64).reshape(-1)
    n = int(sids_arr.shape[0])
    out = np.full(n, "UNKNOWN", dtype=object)
    if n == 0:
        return out.astype(str)
    meta = getattr(prepared, "meta", None)
    if meta is None:
        return out.astype(str)
    cal_col = CATEGORY_FIELDS.index("calendar_id")
    cal_vocab = list(meta.vocab["calendar_id"])
    uniq, inv = np.unique(sids_arr, return_inverse=True)
    for j, sid in enumerate(uniq):
        idx = np.flatnonzero(inv == j)
        inst = split_stream_id(str(sid))[0]
        codes = meta.category_codes_grid([inst], asof_arr[idx])[:, 0, cal_col]
        for k_pos, code in zip(idx, codes.tolist()):
            if 1 <= int(code) <= len(cal_vocab):
                out[k_pos] = cal_vocab[int(code) - 1]
    return _calendar_groups(out)


def row_regime_groups(prepared, sids, asof, *, window: int = REGIME_WINDOW) -> np.ndarray:
    """Causal volatility regime (``str[N]``: calm / transition / crisis) per ``(sid, asof)`` row: the stream's own
    vol at its last bar AVAILABLE at the as-of, as a percentile of its trailing ``window`` vols up to that bar, mapped
    by ``regime.regime_probs`` (argmax). No bar after the as-of is read; a row without a vol is UNKNOWN."""
    from .regime import regime_probs

    sids_arr = np.asarray(sids, dtype=object).reshape(-1)
    asof_arr = np.asarray(asof, dtype=np.int64).reshape(-1)
    out = np.full(len(sids_arr), "UNKNOWN", dtype=object)
    streams = getattr(prepared, "streams", None) or {}
    for sid in np.unique(sids_arr):
        ps = streams.get(str(sid))
        if ps is None:
            continue
        idx = np.flatnonzero(sids_arr == sid)
        ks = np.searchsorted(np.asarray(ps.available, dtype=np.int64), asof_arr[idx], side="right") - 1
        vol = np.asarray(ps.vol, dtype=np.float64)
        for i, k in zip(idx, ks):
            if k < 0 or not np.isfinite(vol[k]):
                continue
            past = vol[max(0, k - window + 1):k + 1]
            past = past[np.isfinite(past)]
            pct = float((past <= vol[k]).mean())
            out[i] = REGIME_LABELS[int(np.argmax(regime_probs(np.array([pct]), np.array([0.0]))[0]))]
    return out.astype(str)


def row_groups(group_by: str, prepared, sids, asof) -> np.ndarray | None:
    """The Mondrian group label of every row for ``calibration.group_by`` (None for "none")."""
    if group_by in (None, "none"):
        return None
    if group_by == "calendar":
        return row_calendar_groups(prepared, sids, asof)
    if group_by == "regime":
        return row_regime_groups(prepared, sids, asof)
    if group_by == "calendar_regime":
        c = row_calendar_groups(prepared, sids, asof)
        r = row_regime_groups(prepared, sids, asof)
        return _calendar_groups(np.char.add(np.char.add(c.astype(str), "|"), r.astype(str)))
    raise CalibrationError(f"calibration.group_by must be one of {GROUP_BY}, got {group_by!r}")


def _calendar_groups(groups):
    arr = np.asarray(groups, dtype=str)
    # MetaTable's missing-value spelling is lower-case; callers also use UNKNOWN.
    missing = np.isin(np.char.lower(np.char.strip(arr)), ["", "unknown"])
    if np.any(np.char.find(arr, "|") >= 0):
        # Composite keys with a missing component have no supported stratum.
        for label in np.unique(arr):
            if "|" in label and any(s.strip().lower() in ("", "unknown") for s in label.split("|")):
                missing = missing | (arr == label)
    return np.where(missing, "UNKNOWN", arr)


def _fit_groups(group_by, groups, d):
    """Refuse an incomplete Mondrian fit instead of silently fitting pooled calibration."""
    if group_by not in GROUP_BY:
        raise CalibrationError(f"calibration.group_by must be one of {GROUP_BY}, got {group_by!r}")
    if group_by == "none":
        return None
    if groups is None:
        raise CalibrationError(f"calibration.group_by={group_by!r} requires per-row groups")
    arr = _calendar_groups(groups)
    if arr.shape != d.shape:
        raise CalibrationError("calibration groups must have the same shape as rows")
    return arr


def _pool_sparse_guarded_fit(pooled, group):
    """Only for new fits with no local guard decision. Never reinterpret old artifacts."""
    parents = {(k["d"], k["h"]): k for k in pooled["knots"]}
    for knot in group["knots"]:
        if (knot.get("fallback") != "too_few_rows" or knot.get("accepted")
                or knot.get("raw_base_guard", {}).get("decision") != "no_check"):
            continue
        parent = parents.get((knot["d"], knot["h"]))
        if not parent or not (parent["accepted"] or parent.get("raw_base_guard", {}).get("kept")):
            continue
        # A PIT map belongs to its checked base. Transfer both together, while
        # retaining the group's own support counts and absence of a local check.
        for field in ("scale", "loc_scale", "pit_u", "pit_g", "pit_shape", "accepted"):
            if field in parent:
                knot[field] = list(parent[field]) if field in ("pit_u", "pit_g") else parent[field]
        knot["fallback"] = "pooled_too_few_rows"
        knot["pooled_base_guard"] = dict(parent.get("raw_base_guard", {}))


def _group_with_pooled_fallback(pooled, group):
    """Use pooled sigma only when the group cannot estimate its scale.

    A failed predictive check is a deliberate rejection and keeps its group base;
    an insufficient PIT check likewise keeps the already fitted group scale and
    identity map. It must NOT replace a valid group base by the pooled distribution.
    """
    if group.get("method") != "sigma_scale":
        return group
    by = {(k["d"], k["h"]): k for k in pooled.get("knots", [])}
    knots = []
    for knot in group.get("knots", []):
        parent = by.get((knot["d"], knot["h"]))
        if knot.get("fallback") in ("too_few_rows", "single_block") and parent is not None:
            knot = {**parent, "fallback": "pooled_" + knot["fallback"], "group_fit": knot}
        knots.append(knot)
    return {**group, "knots": knots}


def _mixture_center(weights, mu):
    """Probability-weighted center in the same law as density and CRPS."""
    return D._mean_from_log_weights_np(D._np_log_softmax(D._np_log_weights(weights)),
                                       np.asarray(mu, dtype=np.float64), keepdims=True)


def _fit_loc_scale_slice(weights: np.ndarray, mu: np.ndarray, sigma_cal: np.ndarray, z: np.ndarray,
                         *, prior_rows: float = 500.0) -> float:
    """Empirical-Bayes predictive-mean shrinkage factor lambda in [0, 1] on a causal validation slice.

    Decomposes mu = mu_0 + zmean with E_w[mu_0] = 0 and evaluates mu(lambda) = mu_0 + lambda * zmean on
    lambda in {0.0, 0.1, ..., 1.0}. Minimizes ``(n Brier_lambda + n0 (0.25 + E[(p_lambda - p_0)^2])) / (n + n0)``
    subject to non-regression on validation CRPS relative to lambda = 0. The second term is an L2 shrink of
    ``p_lambda`` towards the centred law's ``p_0``, not the exact Brier risk under a fair-coin outcome: a skewed
    centred mixture has ``p_0 != 0.5``. A non-finite baseline score is refused rather than read as lambda = 0."""
    n = int(z.size)
    if n == 0:
        return 1.0
    zmean = _mixture_center(weights, mu)
    if float(np.max(np.abs(zmean))) <= 1e-12:
        return 1.0
    mu0 = mu - zmean
    lg = D._np_log_weights(weights)
    zeros = np.zeros(n, dtype=np.float64)
    # Compute the error from the probability of the opposite outcome.
    wrong_side = np.where(z > 0.0, -1.0, 1.0)[:, None]
    p0 = D.gmm_prob_above_np(lg, wrong_side * mu0, sigma_cal, zeros)
    brier0 = float(np.mean(p0 ** 2))
    crps0 = float(np.mean(D.gmm_crps_np(lg, mu0, sigma_cal, z)))
    if not (math.isfinite(brier0) and math.isfinite(crps0)):
        raise _NonFiniteCalibration("non-finite baseline score during location shrinkage")
    eb0 = (n * brier0 + prior_rows * 0.25) / (n + prior_rows)

    best_lam = 0.0
    best_key = (eb0, crps0, 0.0)
    for step in range(1, 11):
        lam = step / 10.0                      # exact tenths (0.3, not 0.30000000000000004)
        mu_l = mu0 + lam * zmean
        pl = D.gmm_prob_above_np(lg, wrong_side * mu_l, sigma_cal, zeros)
        brier_l = float(np.mean(pl ** 2))
        dp_sq = float(np.mean((pl - p0) ** 2))
        eb_l = (n * brier_l + prior_rows * (0.25 + dp_sq)) / (n + prior_rows)
        if not math.isfinite(eb_l) or eb_l > eb0 + 1e-12:
            continue
        crps_l = float(np.mean(D.gmm_crps_np(lg, mu_l, sigma_cal, z)))
        if not math.isfinite(crps_l) or crps_l > crps0 + 1e-12:
            continue
        cand_key = (eb_l, crps_l, lam)
        if cand_key < best_key:
            best_key = cand_key
            best_lam = lam
    return float(best_lam)


def _calibration_time_mask(asof, label_avail, fit_span, n: int):
    """One checked timestamp pair per row; no narrowing of invalid timestamps.

    At an explicit information cutoff the eligible data are decisions in
    [start, end) whose outcomes were available strictly before end.  A fit
    with no maturity column retains the caller's legacy upstream purge;
    when a column is given it must not be ignored by the final fit.
    """
    def checked(x, name):
        a = np.asarray(x)
        if (a.shape != (n,) or not np.issubdtype(a.dtype, np.integer) or
                (a.dtype.kind == "u" and (a > np.iinfo(np.int64).max).any())):
            raise CalibrationError(f"calibration {name} must contain one integer UTC ns timestamp per row")
        return a.astype(np.int64, copy=False)
    if asof is None and label_avail is not None:
        raise CalibrationError("calibration label availability needs decision timestamps")
    a = None if asof is None else checked(asof, "asof")
    m = None if label_avail is None else checked(label_avail, "label availability")
    if m is not None and (m < a).any():
        raise CalibrationError("calibration label availability precedes decision timestamp")
    eligible = np.ones(n, dtype=bool)
    if fit_span is not None:
        start, end = map(int, fit_span)
        if end <= start:
            raise CalibrationError("calibration fit span must be increasing")
        if a is not None:
            eligible &= (a >= start) & (a < end)
        if m is not None:
            eligible &= m < end
    return a, m, eligible


def fit_sigma_scale(weights, mu, sigma, z, d, h, eval_dh, *, bounds=(0.5, 2.0), weights_version="protocol_weights_v1",
                    fit_span=None, data_version=None, min_rows: int = MIN_ROWS_PER_CELL, loss: str = "nll",
                    forward_gate: bool = False, asof=None, label_avail=None, rows: str = "anchors",
                    gate_blocks: int = FORWARD_BLOCKS, group_by: str = "none", groups=None,
                    loc_shrink: bool = False, support_shrink: float = 0.0,
                    forward_gate_brier_tol: float | None = None) -> dict:
    """Fit one sigma multiplier per (d, h) in ``eval_dh`` on selection-slice rows.

    ``forward_gate_brier_tol`` (``calibration.forward_gate_brier`` / ``_tol``; None = off, the earlier record): with
    the forward gate, a cell also keeps its multiplier only if the pooled held-out Brier of P(z > 0) does not worsen by
    more than the tolerance (``forward_gate_brier_regression`` otherwise).

    ``support_shrink`` (``calibration.support_shrink`` = kappa >= 0; 0 = off, the earlier record): the fitted multiplier
    ``c`` of a cell becomes ``exp(log c * B / (B + kappa))``, ``B`` = the largest number of fit rows whose label windows
    ``[asof, label_avail)`` are pairwise disjoint (``independent_blocks``).  Overlapping long-horizon labels of one market
    carry few independent outcomes; the shrink keeps a multiplier fitted on a few of them near the network's own scale.
    Needs ``asof`` and ``label_avail``.

    weights/mu/sigma: [N,K] z-space mixture; z: [N] standardised realised value; d, h: [N] ints.

    ``loss`` (``calibration.fit_loss``): ``"nll"`` (the earlier contract) or ``"crps"``.  ``forward_gate``
    (``calibration.forward_gate``): ``rolling_origin_k3`` blocks of ``fit_span`` (needs ``asof``
    and ``label_avail`` [N], the availability of the label's exit bar): for j = 1..K-1 the multiplier is fitted on the
    rows of blocks <= j whose label is available before the block end and scored by CRPS on block j+1; the multiplier
    fitted on all rows is kept for the cell only if the pooled held-out CRPS of the fitted multipliers is strictly below
    that of the raw mixture, otherwise the cell gets the identity (flagged ``forward_gate_no_gain``; a cell whose check has
    no fold with ``min_rows`` fit rows gets the identity too, ``forward_gate_no_check``).  ``rows`` names the fit rows
    (``calibration.fit_rows``) in the record.  At the defaults (``nll``, no gate, ``anchors``) the record is exactly the
    earlier one; otherwise it carries ``fit`` and per-knot ``crps_before/crps_after`` (and the gate's numbers)."""
    min_rows = _fit_min_rows(min_rows)
    weights = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    d = np.asarray(d)
    h = np.asarray(h)
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (0 < lo <= 1.0 <= hi):
        raise ValueError(f"calibration.bounds must bracket 1: {bounds}")
    if loss not in FIT_LOSSES:
        raise CalibrationError(f"calibration.fit_loss must be one of {FIT_LOSSES}, got {loss!r}")
    if rows not in FIT_ROWS:
        raise CalibrationError(f"calibration.fit_rows must be one of {FIT_ROWS}, got {rows!r}")
    g_arr = _fit_groups(group_by, groups, d)
    eval_dh = tuple(eval_dh)
    support_shrink = float(support_shrink)
    if not (math.isfinite(support_shrink) and support_shrink >= 0):
        raise CalibrationError(f"calibration.support_shrink must be a finite number >= 0, got {support_shrink!r}")
    if support_shrink > 0 and (asof is None or label_avail is None):
        raise CalibrationError("calibration.support_shrink needs the rows' asof and label_avail")
    asof, label_avail, eligible = _calibration_time_mask(asof, label_avail, fit_span, len(z))
    legacy = (loss == "nll" and not forward_gate and rows == "anchors" and group_by == "none" and not loc_shrink
              and support_shrink == 0)
    edges = None
    if forward_gate:
        if asof is None or label_avail is None or fit_span is None:
            raise CalibrationError("calibration.forward_gate needs the rows' asof, label_avail and the fit span")
        if int(gate_blocks) < 2:
            raise CalibrationError("forward gate needs >= 2 blocks")
        edges = forward_block_edges(fit_span, gate_blocks)
    knots = []
    for dd, hh in eval_dh:
        m = eligible & (d == int(dd)) & (h == int(hh)) & np.isfinite(z)
        n = int(m.sum())
        if n < min_rows:
            knot = {"d": int(dd), "h": int(hh), "scale": 1.0, "n": n, "nll_before": None, "nll_after": None,
                    "fallback": "too_few_rows"}
            if not legacy:
                knot.update(crps_before=None, crps_after=None)
                if forward_gate:
                    knot.update(scale_fitted=1.0, gate=None)
            knots.append(knot)
            continue
        c, before, after = _fit_scale(weights[m], mu[m], sigma[m], z[m], lo, hi, loss=loss)
        if legacy:
            knots.append({"d": int(dd), "h": int(hh), "scale": float(c), "n": n, "nll_before": float(before),
                          "nll_after": float(after)})
            continue
        knot = {"d": int(dd), "h": int(hh), "scale": float(c), "n": n}
        if forward_gate:
            gate = _forward_gate_cell(weights[m], mu[m], sigma[m], z[m], asof[m], label_avail[m], edges, lo, hi, loss,
                                      min_rows, support_shrink=support_shrink, brier=forward_gate_brier_tol is not None)
            if gate["holdout_crps_before"] is None:
                gate.update(kept=False, decision="forward_gate_no_check")
            else:
                gate.update(kept=bool(gate["holdout_crps_after"] < gate["holdout_crps_before"]))
                gate["decision"] = "kept" if gate["kept"] else "forward_gate_no_gain"
                if gate["kept"] and forward_gate_brier_tol is not None and gate["holdout_brier_before"] is not None \
                        and gate["holdout_brier_after"] > gate["holdout_brier_before"] + float(forward_gate_brier_tol):
                    gate.update(kept=False, decision="forward_gate_brier_regression")
            knot.update(scale_fitted=float(c), gate=gate)
            if not gate["kept"]:
                knot["scale"] = 1.0
                knot["fallback"] = gate["decision"]
        if support_shrink > 0:
            blocks = independent_blocks(asof[m], label_avail[m])
            scale, weight = _support_adjusted_scale(float(knot["scale"]), blocks, support_shrink, lo, hi)
            knot.update(scale_unshrunk=float(knot["scale"]), support_blocks=int(blocks), support_weight=float(weight))
            knot["scale"] = float(scale)
        cf = float(knot["scale"])
        nll_f = _scale_loss_fn(weights[m], mu[m], sigma[m], z[m], "nll")
        crps_f = _scale_loss_fn(weights[m], mu[m], sigma[m], z[m], "crps")
        knot.update(nll_before=nll_f(1.0), nll_after=nll_f(cf), crps_before=crps_f(1.0), crps_after=crps_f(cf))
        knots.append(knot)
    if loc_shrink:
        scale_by_dh = {(k["d"], k["h"]): float(k["scale"]) for k in knots}
        delays_seen = sorted({int(dd) for dd, _ in eval_dh})
        loc_by_d: dict[int, float] = {}
        for dd in delays_seen:
            hs_d = [int(hh) for d_k, hh in eval_dh if int(d_k) == dd]
            md = eligible & (d == dd) & np.isin(h, hs_d) & np.isfinite(z)
            if int(md.sum()) < min_rows:
                loc_by_d[dd] = 1.0
            else:
                c_row = np.array([scale_by_dh.get((dd, int(hv)), 1.0) for hv in h[md]], dtype=np.float64)
                loc_by_d[dd] = _fit_loc_scale_slice(weights[md], mu[md], sigma[md] * c_row[:, None], z[md])
        for knot in knots:
            knot["loc_scale"] = float(loc_by_d.get(int(knot["d"]), 1.0))
            if knot["loc_scale"] != 1.0 and knot.get("nll_after") is not None:
                # nll_after / crps_after score the scaled law only; these score the deployed (scaled and shrunk) one
                m = eligible & (d == int(knot["d"])) & (h == int(knot["h"])) & np.isfinite(z)
                cf, lam = float(knot["scale"]), float(knot["loc_scale"])
                zc = _mixture_center(weights[m], mu[m])
                mu_l = (mu[m] - zc) + lam * zc
                knot["nll_after_loc"] = float(np.mean(mixture_nll(weights[m], mu_l, sigma[m] * cf, z[m])))
                knot["crps_after_loc"] = float(np.mean(D.gmm_crps_np(D._np_log_weights(weights[m]), mu_l,
                                                                     sigma[m] * cf, z[m])))
    rec = {"method": "sigma_scale", "knots": knots, "bounds": [lo, hi], "weights_version": weights_version,
           "fit_span": fit_span, "data_version": data_version}
    if not legacy:
        rec["fit"] = {"rows": rows, "loss": loss, "forward_gate": bool(forward_gate)}
        if loc_shrink:
            rec["fit"]["loc_shrink"] = True
        if support_shrink > 0:
            rec["fit"]["support_shrink"] = support_shrink
        if forward_gate:
            if forward_gate_brier_tol is not None:
                rec["fit"]["forward_gate_brier_tol"] = float(forward_gate_brier_tol)
            rec["fit"].update(gate_blocks=int(gate_blocks), gate_edges=[int(e) for e in edges],
                              gate_rule="rolling_origin_k3: fit blocks <= j (labels available before the block end), score "
                                        "block j+1 by CRPS; keep the full-fit multiplier only if the pooled held-out CRPS "
                                        "improves, else identity")
    if g_arr is not None:
        uniq_g = sorted({str(g) for g in g_arr[eligible] if str(g) and str(g) != "UNKNOWN"})
        group_cals = {}
        if len(uniq_g) >= 2:
            for g in uniq_g:
                mg = eligible & (g_arr == g)
                group_cals[g] = fit_sigma_scale(
                    weights[mg], mu[mg], sigma[mg], z[mg], d[mg], h[mg], eval_dh,
                    bounds=bounds, weights_version=weights_version, fit_span=fit_span, data_version=data_version,
                    min_rows=min_rows, loss=loss, forward_gate=forward_gate,
                    asof=None if asof is None else asof[mg],
                    label_avail=None if label_avail is None else label_avail[mg],
                    rows=rows, gate_blocks=gate_blocks, group_by="none", groups=None,
                    loc_shrink=loc_shrink, support_shrink=support_shrink, forward_gate_brier_tol=forward_gate_brier_tol)
                group_cals[g] = _group_with_pooled_fallback(rec, group_cals[g])
                if loc_shrink:
                    # a pooled-fallback knot carries the pooled scale, but its delay keeps the group's own location
                    # factor: one delay of one group never mixes the pooled and the group loc_scale
                    own = {int(k["d"]): k["loc_scale"] for k in group_cals[g]["knots"]
                           if "group_fit" not in k and "loc_scale" in k}
                    for k in group_cals[g]["knots"]:
                        if "group_fit" in k and int(k["d"]) in own:
                            k["loc_scale"] = own[int(k["d"])]
        rec["group_by"] = group_by
        rec["groups"] = group_cals
    return rec


def _knots_by_d(cal: Mapping) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by: dict[int, list] = {}
    for k in cal.get("knots", []):
        by.setdefault(int(k["d"]), []).append((int(k["h"]), float(k["scale"])))
    out = {}
    for d, lst in by.items():
        lst.sort()
        out[d] = (np.array([x[0] for x in lst], dtype=np.float64), np.array([x[1] for x in lst], dtype=np.float64))
    return out


def sigma_multiplier(cal: Mapping, d: int, h: int) -> float:
    """cal(d,h): exact knot, log-linear in h between knots, nearest knot outside; nearest d if d has no knots."""
    if cal.get("method", "none") == "none" or not cal.get("knots"):
        return 1.0
    by = _knots_by_d(cal)
    if int(d) in by:
        key = int(d)
    else:
        key = min(by, key=lambda x: (abs(x - int(d)), x))
    hs, cs = by[key]
    if len(hs) == 1:
        return float(cs[0])
    hq = float(h)
    if hq <= hs[0]:
        return float(cs[0])
    if hq >= hs[-1]:
        return float(cs[-1])
    return float(np.exp(np.interp(math.log(hq), np.log(hs), np.log(cs))))


def sigma_multiplier_array(cal: Mapping, d: np.ndarray, h: np.ndarray, *, groups=None) -> np.ndarray:
    d = np.asarray(d)
    h = np.asarray(h)
    out = np.ones(d.shape, dtype=np.float64)
    for dd in np.unique(d):
        for hh in np.unique(h[d == dd]):
            out[(d == dd) & (h == hh)] = sigma_multiplier(cal, int(dd), int(hh))
    if groups is not None and cal.get("group_by") in MONDRIAN_GROUPS and cal.get("groups"):
        g_arr = _calendar_groups(groups).reshape(-1)
        if g_arr.shape != d.shape:
            raise CalibrationError("sigma_multiplier_array groups must match row count")
        for g, sub in cal["groups"].items():
            mg = g_arr == str(g)
            if mg.any():
                out[mg] = sigma_multiplier_array(_group_with_pooled_fallback(cal, sub), d[mg], h[mg])
    return out


def _has_loc_scale(cal: Mapping) -> bool:
    if any("loc_scale" in k and float(k["loc_scale"]) != 1.0 for k in cal.get("knots", ())):
        return True
    for sub in (cal.get("groups") or {}).values():
        if _has_loc_scale(sub):
            return True
    return False


def _loc_knots_by_d(cal: Mapping) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by: dict[int, list] = {}
    for k in cal.get("knots", []):
        by.setdefault(int(k["d"]), []).append((int(k["h"]), float(k.get("loc_scale", 1.0))))
    out = {}
    for d, lst in by.items():
        lst.sort()
        out[d] = (np.array([x[0] for x in lst], dtype=np.float64), np.array([x[1] for x in lst], dtype=np.float64))
    return out


def loc_multiplier(cal: Mapping, d: int, h: int) -> float:
    """Predictive-mean shrinkage factor in [0, 1] at (d, h); 1.0 when location shrinkage is inactive."""
    if cal.get("method", "none") == "none" or not cal.get("knots") or not _has_loc_scale(cal):
        return 1.0
    by = _loc_knots_by_d(cal)
    key = int(d) if int(d) in by else min(by, key=lambda x: (abs(x - int(d)), x))
    hs, ls = by[key]
    if len(hs) == 1 or float(h) <= hs[0]:
        return float(ls[0])
    if float(h) >= hs[-1]:
        return float(ls[-1])
    return float(np.interp(math.log(float(h)), np.log(hs), ls))


def loc_multiplier_array(cal: Mapping, d: np.ndarray, h: np.ndarray, *, groups=None) -> np.ndarray:
    d = np.asarray(d)
    h = np.asarray(h)
    out = np.ones(d.shape, dtype=np.float64)
    if not _has_loc_scale(cal):
        return out
    for dd in np.unique(d):
        for hh in np.unique(h[d == dd]):
            out[(d == dd) & (h == hh)] = loc_multiplier(cal, int(dd), int(hh))
    if groups is not None and cal.get("group_by") in MONDRIAN_GROUPS and cal.get("groups"):
        g_arr = _calendar_groups(groups).reshape(-1)
        if g_arr.shape != d.shape:
            raise CalibrationError("loc_multiplier_array groups must match row count")
        for g, sub in cal["groups"].items():
            mg = g_arr == str(g)
            if mg.any():
                out[mg] = loc_multiplier_array(_group_with_pooled_fallback(cal, sub), d[mg], h[mg])
    return out


def apply_loc_scale_array(weights: np.ndarray, loc: np.ndarray, cal: Mapping, d: np.ndarray, h: np.ndarray,
                          *, groups=None) -> np.ndarray:
    """Scale only the predictive mixture mean while keeping the centered component shape unchanged."""
    if not _has_loc_scale(cal):
        return loc
    lm = loc_multiplier_array(cal, d, h, groups=groups)
    changed = lm != 1.0
    if not changed.any():
        return loc
    out = loc.copy()
    sub = loc[changed]
    zmean = _mixture_center(weights[changed], sub)
    out[changed] = (sub - zmean) + lm[changed, None] * zmean
    return out


def calibration_version(cal: Mapping) -> str:
    """Short hash of ONE calibration record (the selected one). ``alternatives`` are not hashed: call it per record
    (``select_calibration``), not on an artifact dict to version its alternatives. Existing versions are unchanged."""
    keys = (("method", "knots", "bounds", "weights_version") + (("conformal",) if "conformal" in cal else ())
            + (("stack",) if "stack" in cal else ()) + (("fit",) if "fit" in cal else ())
            + (("group_by", "groups") if "groups" in cal else ()))
    return short_hash({k: cal.get(k) for k in keys}, 12)


# --------------------------------------------------------------------------------------------------
# conformal_quantile: monotone PIT recalibration F' = g o F
# --------------------------------------------------------------------------------------------------
def select_calibration(cal: Mapping, method: str) -> Mapping:
    """The calibration dict of ``method``: the primary one, or one of ``cal["alternatives"]``."""
    if cal.get("method") == method:
        return cal
    alt = cal.get("alternatives") or {}
    if method in alt:
        return alt[method]
    raise CalibrationError(f"calibration method {method!r} is not carried (available: "
                           f"{[cal.get('method')] + sorted(alt)})")


def ks_uniform(u: np.ndarray, *, weights=None) -> float:
    """Kolmogorov-Smirnov distance of the empirical PIT CDF to U(0,1)."""
    u = np.asarray(u, dtype=np.float64)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if (u.ndim != 1 or w.shape != u.shape or not np.isfinite(w).all()
                or np.any(w < 0) or not np.any(w > 0)):
            raise ValueError("PIT weights must match the rows and have finite, nonnegative mass")
        keep = w > 0
        u, w = u[keep], w[keep]
        order = np.argsort(u, kind="stable")
        u = u[order]
        mass = np.cumsum(w[order] / w.max())
        right = mass / mass[-1]
        left = np.r_[0., right[:-1]]
        return float(max(np.max(right - u), np.max(u - left)))
    u = np.sort(u)
    n = u.size
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - u), np.max(u - (i - 1) / n)))


def coverage_of_pit(u: np.ndarray, levels) -> np.ndarray:
    """Central-interval coverage of a PIT sample: share of u in [(1-L)/2, 1-(1-L)/2] for every level L."""
    u = np.asarray(u, dtype=np.float64)
    return np.array([float(np.mean((u >= (1 - L) / 2) & (u <= 1 - (1 - L) / 2))) if u.size else float("nan")
                     for L in levels])


def _check_n_knots(n_knots) -> int:
    if isinstance(n_knots, bool) or int(n_knots) != n_knots or int(n_knots) < 2:
        raise CalibrationError(f"conformal n_knots must be an integer >= 2 (both ends of [0, 1]), got {n_knots!r}")
    return int(n_knots)


def pit_ecdf_map_zero_anchored(u: np.ndarray, n_knots: int, prior_count: float, *,
                               _uk: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``calibration.preserve_zero_prob``: the shrunk ECDF map fitted separately on each half, ``g(1/2) = 1/2``.

    Left half: the PITs below 1/2 (scaled to [0, 1]) give ``g`` on [0, 1/2]; right half likewise; each half keeps mass
    exactly 1/2.  A forecast whose P(y <= 0) = F(0) is 1/2 keeps it exactly; otherwise the shift of P(up) is at most
    |F(0) - 1/2| * max|g' - 1| near 1/2 (second order: the direction law is carried by F(0), the map recalibrates the
    two half-axes).  Needs a knot at 1/2 (odd ``n_knots``)."""
    if prior_count <= 0:
        raise CalibrationError("conformal prior_count must be > 0 (strictly increasing map)")
    _check_n_knots(n_knots)
    uk = np.linspace(0.0, 1.0, int(n_knots)) if _uk is None else _uk.copy()
    if _uk is None and uk.size % 2:
        uk[uk.size // 2] = .5
    mid = np.flatnonzero(uk == 0.5)
    if mid.size != 1:
        raise CalibrationError("calibration.preserve_zero_prob needs a knot at 1/2 (odd conformal_knots)")
    j = int(mid[0])
    us = np.asarray(u, dtype=np.float64)
    lo, hi = us[us < 0.5] * 2.0, (us[us >= 0.5] - 0.5) * 2.0
    _, gl = pit_ecdf_map(lo, j + 1, prior_count / 2.0, _uk=uk[: j + 1] * 2.0)
    _, gr = pit_ecdf_map(hi, uk.size - j, prior_count / 2.0, _uk=(uk[j:] - 0.5) * 2.0)
    g = np.concatenate([0.5 * gl, 0.5 + 0.5 * gr[1:]])
    g[0], g[j], g[-1] = 0.0, 0.5, 1.0
    return uk, g


def pit_ecdf_map(u: np.ndarray, n_knots: int, prior_count: float, *,
                 _uk: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF of the PITs on ``n_knots`` equispaced knots, shrunk towards the identity:
    ``g_j = (n * ECDF(u_j) + prior_count * u_j) / (n + prior_count)``, ``g_0 = 0``, ``g_last = 1``.  In exact arithmetic it
    is strictly increasing for ``prior_count > 0``.  Returns ``(knots u [P], g [P])``."""
    if prior_count <= 0:
        raise CalibrationError("conformal prior_count must be > 0 (strictly increasing map)")
    _check_n_knots(n_knots)
    uk = np.linspace(0.0, 1.0, int(n_knots)) if _uk is None else _uk.copy()
    us = np.sort(np.asarray(u, dtype=np.float64))
    n = us.size
    ecdf = np.searchsorted(us, uk, side="right") / max(n, 1)
    g = (n * ecdf + prior_count * uk) / (n + prior_count)
    g[0], g[-1] = 0.0, 1.0
    return uk, g


def _sterbenz_unit_knots(n_knots: int) -> np.ndarray:
    """Equispaced knots in [0, 1] satisfying exact IEEE-754 complement symmetry u[j] + u[-1-j] == 1."""
    k = int(n_knots)
    uk = np.linspace(0.0, 1.0, k)
    if k >= 2:
        half = k // 2
        hi = np.clip(uk[k - half:], 0.5, 1.0)
        hi[-1] = 1.0
        uk[k - half:] = hi
        uk[:half] = 1.0 - hi[::-1]
        if k % 2 == 1:
            uk[half] = 0.5
    return uk


def pit_probit_map(u: np.ndarray, n_knots: int, prior_count: float, *,
                   symmetric: bool = False, _uk: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Smooth parametric probit PIT recalibration map ``g(u) = Phi((Phi^{-1}(u) - m_z) / s_z)`` on ``n_knots``
    equispaced knots, shrunk towards the identity by ``prior_count``."""
    if prior_count <= 0:
        raise CalibrationError("conformal prior_count must be > 0 (strictly increasing map)")
    _check_n_knots(n_knots)
    from scipy.special import ndtr, ndtri

    uk = (_sterbenz_unit_knots(int(n_knots)) if symmetric else np.linspace(0.0, 1.0, int(n_knots))) if _uk is None else _uk.copy()
    us = np.clip(np.asarray(u, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = us.size
    if n == 0:
        return uk, uk.copy()
    zu = ndtri(us)
    mz_raw = 0.0 if symmetric else float(np.mean(zu))
    vz_raw = float(np.mean((zu - mz_raw) ** 2))
    mz = (n * mz_raw) / (n + prior_count)
    sz = math.sqrt(min(max((n * vz_raw + prior_count * 1.0) / (n + prior_count), 0.25), 4.0))
    g = np.empty_like(uk)
    g[0], g[-1] = 0.0, 1.0
    if uk.size > 2:
        zk = ndtri(uk[1:-1])
        g_raw = ndtr((zk - mz) / sz)
        g[1:-1] = (n * g_raw + prior_count * uk[1:-1]) / (n + prior_count)
        if symmetric:
            k = uk.size
            half = k // 2
            hi = np.clip(g[k - half:], 0.5, 1.0)
            hi[-1] = 1.0
            g[k - half:] = hi
            g[:half] = 1.0 - hi[::-1]
            if k % 2 == 1:
                g[half] = 0.5
    return uk, g


def time_blocks(asof: np.ndarray, n_blocks: int) -> tuple[np.ndarray, int]:
    """Block index of every row: contiguous time blocks that hold (nearly) equal numbers of ROWS; rows sharing an as-of time
    always share a block (a time stamp is never split).  A time stamp goes to block ``floor(n_blocks * (rows before it +
    half of its rows) / N)``; blocks that stay empty (clustered time stamps) are dropped and the rest renumbered 0..used-1.
    Returns ``(block [N], n_blocks_used)``."""
    a = np.asarray(asof)
    ua, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    if ua.size == 0:
        return np.zeros(0, dtype=np.int64), 0
    before = np.cumsum(cnt) - cnt
    raw = np.minimum((n_blocks * (before + 0.5 * cnt) / a.size).astype(np.int64), n_blocks - 1)
    _, blk_t = np.unique(raw, return_inverse=True)
    blk_t = blk_t.reshape(-1)
    return blk_t[inv.reshape(-1)], int(blk_t.max()) + 1


def _finite_score(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _holdout_pit_nll(before, after, outcomes: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """Score paired NLL changes directly from the map's slope, before adding base scores."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        base = before.nll(outcomes)
        nll_before = _finite_score(base.mean()) if np.isfinite(base).all() else None
        if nll_before is None:
            return None, None, None
        if not after.active_recal.any():
            return nll_before, nll_before, 0.0
        pit = before.pit(outcomes)
        if not np.isfinite(pit).all():
            return nll_before, None, None
        log_slope = after._log_map_slope(outcomes, pit)
        if not np.isfinite(log_slope).all():
            return nll_before, None, None
        delta = -log_slope
        mapped = base + delta
        nll_after = _finite_score(mapped.mean()) if np.isfinite(mapped).all() else None
        return nll_before, nll_after, _finite_score(delta.mean()) if nll_after is not None else None


def _peer_tilt(base, signal):
    """Reject a numerically unresolved tilt even if its knots are still increasing."""
    tilted = base - .1 * signal[:, None] * base * (1. - base)
    widths = np.diff(base, axis=1)
    changed = np.diff(tilted, axis=1)
    ok = ((changed > 0.) & (changed >= .899999999 * widths) & (changed <= 1.100000001 * widths)).all(axis=1)
    return np.where(ok[:, None], tilted, base)


def peer_reversal_signal(batch, stats, min_peers):
    """One score per anchor, using exactly the network's as-of (or placebo) peers."""
    if "ret" not in stats or "xs_stat" not in batch or "xs_n" not in batch:
        raise CalibrationError("peer reversal needs the REL return statistic and peer support")
    own = np.asarray(batch["tgt_x"][:, -1, 0], dtype=np.float64)
    market = np.asarray(batch["xs_stat"][:, stats.index("ret")], dtype=np.float64)
    valid = batch["tgt_mask"][:, -1] & (batch["xs_n"] >= min_peers)
    return np.tanh(np.where(valid, market, 0.) - np.where(valid, own, 0.))


def _direction_tilt(u, maps, p0, mode):
    """Tilt a PIT law at zero without replacing the distribution by a separate sign score."""
    hi = np.searchsorted(u, p0, side="right").clip(1, len(u) - 1)
    lo = hi - 1
    row = np.arange(len(p0))
    frac = ((p0 - u[lo]) / (u[hi] - u[lo])).clip(0., 1.)
    left, right = maps[row, lo], maps[row, hi]
    c = (1. - frac) * left + frac * right
    # Interpolate the quadratic at F(0), not the quadratic of the interpolation.
    q = (1. - frac) * left * (1. - left) + frac * right * (1. - right)
    if mode != "confidence":
        raise CalibrationError("unknown direction tilt")
    target = .10 * np.tanh(80. * (c - .5)) * c * (1. - c)
    # |a| <= .2 keeps every secant of g + a*g*(1-g) positive, even on a coarse map.
    a = np.divide(target, q, out=np.zeros_like(q), where=q > 1e-15).clip(-.2, .2)
    return maps + a[:, None] * maps * (1. - maps)


def _fix_zero_knots(u, maps, p0):
    """Keep the segment containing each forecast's F(0) on the identity line.
    Rescale both outer portions monotonically without moving the endpoints."""
    g = np.asarray(maps)
    lo = np.clip(np.searchsorted(u, p0, side="right") - 1, 0, len(u) - 2)
    hi = lo + 1
    rows = np.arange(len(g))
    left, right = u[lo, None], u[hi, None]
    gl, gr = g[rows, lo, None], g[rows, hi, None]
    left_map = left * np.divide(g, gl, out=np.zeros_like(g), where=gl > 0)
    right_map = 1. - (1. - right) * np.divide(1. - g, 1. - gr, out=np.zeros_like(g), where=gr < 1)
    fixed = np.where(u < left, left_map, np.where(u > right, right_map, u))
    # Identity rows must stay exactly identity (including the analytic GMM fast path).
    return np.where(np.all(g == u, axis=1)[:, None], g, fixed)


def _raw_base_check(weights, mu, sigma, y, scale, loc_scale, levels, *, preserve_zero=False):
    """Check one earlier-fitted base law against the raw law on later rows.

    Use paired differences of proper scores, not differences of independently
    rounded means. Coverage is checked at each level. The fitted parameters
    themselves are kept if admitted, never replaced with a refit on the check.
    """
    raw = CalibratedMixture(weights, mu, sigma)
    if loc_scale != 1.0:
        center = _mixture_center(weights, mu)
        loc = mu - center + loc_scale * center
    else:
        loc = mu
    candidate = CalibratedMixture(weights, mu * scale if preserve_zero else loc, sigma * scale)
    rec = {"candidate_scale": float(scale), "candidate_loc_scale": float(loc_scale),
           "n_check": int(len(y)), "kept": False}
    all_finite = True
    for name, fn in (("crps", "crps"), ("nll", "nll"), ("brier", "brier_up")):
        b, a = getattr(raw, fn)(y), getattr(candidate, fn)(y)
        delta = a - b
        ok = np.isfinite(b).all() and np.isfinite(a).all() and np.isfinite(delta).all()
        all_finite = all_finite and ok
        rec[name + "_before"] = _finite_score(float(np.mean(b))) if ok else None
        rec[name + "_candidate"] = _finite_score(float(np.mean(a))) if ok else None
        rec[name + "_delta"] = _finite_score(float(np.mean(delta))) if ok else None
    cb = coverage_of_pit(raw.cdf(y), levels)
    ca = coverage_of_pit(candidate.cdf(y), levels)
    rec["coverage_before"] = cb.tolist() if np.isfinite(cb).all() else None
    rec["coverage_candidate"] = ca.tolist() if np.isfinite(ca).all() else None
    all_finite = all_finite and np.isfinite(cb).all() and np.isfinite(ca).all()
    if not all_finite or any(rec[name + "_delta"] is None for name in ("crps", "nll", "brier")):
        reason = "base_nonfinite"
    elif rec["crps_delta"] >= 0:
        reason = "base_crps_no_gain"
    elif rec["nll_delta"] > 0:
        reason = "base_nll_regression"
    elif rec["brier_delta"] > 0:
        reason = "base_brier_regression"
    elif (np.abs(ca - levels) > np.abs(cb - levels) + 1e-12).any():
        reason = "base_level_coverage_regression"
    else:
        reason = "kept"
        rec["kept"] = True
    rec["decision"] = reason
    return rec


def _limit_pit_center(grid, mapped, limit):
    """Limit G(1/2) while retaining the calibrated tails whenever possible.

    Pin both knots bracketing each 10% and 90% crossing. A positive
    piecewise-linear change between the inner pins leaves the outer
    quantiles (including the 80% and 95% intervals) exactly unchanged.
    If no interior median knot fits, mix with the reflected CDF instead.
    """
    mid = float(np.interp(.5, grid, mapped))
    offset = abs(mid - .5)
    if not limit or offset <= limit or not math.isfinite(offset):
        return mapped
    target = np.clip(mid, .5 - limit, .5 + limit)
    left = mapped[np.searchsorted(mapped, .1)]
    right = mapped[np.searchsorted(mapped, .9) - 1]
    if len(grid) % 2 and left < min(mid, target) and max(mid, target) < right:
        return np.interp(mapped, [0., left, mid, right, 1.], [0., left, target, right, 1.])
    # On an equally spaced grid G and 1-G(1-u) have opposite median
    # offsets. A convex blend preserves strict order in exact arithmetic.
    symmetric = .5 * (mapped + 1. - mapped[::-1])
    return symmetric + (limit / offset) * (mapped - symmetric)


def fit_conformal_quantile(weights, mu, sigma, z, d, h, asof, eval_dh, *, base_cal: Mapping | None = None,
                           base: str = "sigma_scale", n_knots: int = 41, n_blocks: int = 10, fit_fraction: float = 0.8,
                           prior_count: float = 50.0, min_rows: int = 200, levels=(0.5, 0.8, 0.95),
                           bounds=(0.5, 2.0), integration_points: int = DEFAULT_INTEGRATION_POINTS,
                           integration_sigmas: float = DEFAULT_INTEGRATION_SIGMAS,
                           weights_version="protocol_weights_v1", fit_span=None, data_version=None,
                           label_avail=None, conformal_shape: str = "ecdf",
                           group_by: str = "none", groups=None, guard_raw: bool = False,
                           preserve_zero_prob: bool = False, pit_support: Mapping[int, float] | None = None,
                           pit_center_limit: float = 0.0) -> dict:
    """Fit one PIT-recalibration map per (d, h) in ``eval_dh`` on selection-slice rows.

    ``preserve_zero_prob`` (``calibration.preserve_zero_prob``, default off = the earlier record): only maps with
    ``g(1/2) = 1/2`` are candidates. New records also pin the map at each forecast's F(0)
    and dilate location and scale together, preserving its sign probability.

    ``pit_center_limit`` bounds |G(0.5) - 0.5|, not the correction at every quantile. Zero keeps the legacy
    fit. Separate scale and flat-return adjustments are outside this bound.

    weights/mu/sigma [N,K] (any common space), z [N] the realised value in that space, d/h/asof [N].  ``base`` is the
    mixture whose PIT is recalibrated: ``"raw"`` (as given) or ``"sigma_scale"`` (sigma multiplied by the base calibration's
    knot for that cell; ``base_cal`` must then be a sigma_scale calibration). Its check-slice scale is independently
    refitted before checking the PIT map. ``label_avail`` provides the outcome availability of each row. Omit it only
    for rows with outcomes already available at their timestamp. The fit slice is purged at the first check timestamp.
    Cells that fail the coverage, CRPS, sign Brier or NLL check keep the base distribution. Unlike ``fit_sigma_scale``
    and ``fit_stack_loglinear``, which drop rows outside ``fit_span``, this fit refuses them: pass exactly the slice.
    Every shape requires each coverage level to hold or improve. Multi-candidate modes record candidate refusals."""
    min_rows = _fit_min_rows(min_rows)
    if not math.isfinite(pit_center_limit) or not 0.0 <= pit_center_limit <= 1.0:
        raise CalibrationError("pit_center_limit must be finite and in [0, 1]")
    if pit_support and (label_avail is None or any(not math.isfinite(k) or k <= 0 for k in pit_support.values())):
        raise CalibrationError("pit_support needs label_avail and finite positive prior support")
    if base not in ("raw", "sigma_scale"):
        raise CalibrationError(f"conformal base must be 'raw' or 'sigma_scale', got {base!r}")
    _check_n_knots(n_knots)
    if conformal_shape not in CONFORMAL_SHAPES:
        raise CalibrationError(f"conformal_shape must be one of {CONFORMAL_SHAPES}, got {conformal_shape!r}")
    if base == "sigma_scale" and (base_cal is None or base_cal.get("method") != "sigma_scale"):
        raise CalibrationError("conformal base 'sigma_scale' needs the fitted sigma_scale calibration (base_cal)")
    weights = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    d, h, asof = np.asarray(d), np.asarray(h), np.asarray(asof)
    g_arr = _fit_groups(group_by, groups, d)
    maturity = asof if label_avail is None else np.asarray(label_avail)
    try:
        asof, maturity, eligible = _calibration_time_mask(asof, maturity, fit_span, len(z))
    except CalibrationError as exc:
        raise CalibrationError(f"conformal label_avail/asof: {exc}") from exc
    if fit_span is not None and not eligible.all():
        raise CalibrationError("conformal decisions must be in fit_span and labels must be available before fit_span ends")
    eval_dh = tuple(eval_dh)
    base_fit = (base_cal.get("fit") or {}) if base == "sigma_scale" else {}
    levels = [float(x) for x in levels]
    lg = D._np_log_weights(weights)
    knots = []
    for dd, hh in eval_dh:
        m = (d == int(dd)) & (h == int(hh)) & np.isfinite(z)
        n = int(m.sum())
        # The guarded law starts as the raw forecast. Insufficient evidence
        # cannot accidentally promote an untested full-window multiplier.
        c = float(sigma_multiplier(base_cal, int(dd), int(hh))) if base == "sigma_scale" and not guard_raw else 1.0
        use_loc_shrink = base == "sigma_scale" and not preserve_zero_prob and bool(base_fit.get("loc_shrink", False))
        c_loc = float(loc_multiplier(base_cal, int(dd), int(hh))) if use_loc_shrink and not guard_raw else 1.0
        uk = np.linspace(0.0, 1.0, int(n_knots)) if conformal_shape == "ecdf" else _sterbenz_unit_knots(int(n_knots))
        if preserve_zero_prob and uk.size % 2:
            # linspace can miss 0.5 by one ULP, e.g. with 99 knots.
            uk[uk.size // 2] = .5
        knot = {"d": int(dd), "h": int(hh), "scale": c, "n": n, "n_fit": 0, "n_check": 0, "accepted": False,
                "fallback": None, "pit_u": uk.tolist(), "pit_g": uk.tolist(), "levels": levels,
                "coverage_check_before": None, "coverage_check_after": None, "coverage_err_before": None,
                "coverage_err_after": None, "ks_before": None, "ks_after": None,
                "holdout_crps_before": None, "holdout_crps_after": None,
                "holdout_brier_before": None, "holdout_brier_after": None,
                "holdout_nll_before": None, "holdout_nll_after": None, "holdout_nll_delta": None,
                "check_start": None, "check_scale": None, "pit_shape": "identity"}
        if use_loc_shrink:
            knot["loc_scale"] = c_loc
        if guard_raw:
            knot["raw_base_guard"] = {"kept": False, "decision": "no_check"}
        if n < min_rows:
            knot["fallback"] = "too_few_rows"
            knots.append(knot)
            continue
        times = asof[m]
        blk, nb = time_blocks(times, n_blocks)
        if nb < 2:
            knot["fallback"] = "single_block"
            knots.append(knot)
            continue
        n_fit_blocks = int(max(1, min(nb - 1, round(fit_fraction * nb))))
        chk = blk >= n_fit_blocks
        check_start = int(times[chk].min())
        available = maturity[m]
        fit = (blk < n_fit_blocks) & (available < check_start)
        knot["check_start"] = check_start
        knot["n_fit"], knot["n_check"] = int(fit.sum()), int(chk.sum())
        if min(knot["n_fit"], knot["n_check"]) < min_rows:
            knot["fallback"] = "too_few_rows"
            knots.append(knot)
            continue
        wm, mm, sm, zm = weights[m], mu[m], sigma[m], z[m]
        check_scale = 1.0
        check_loc = 1.0
        if base == "sigma_scale":
            inner_span = [int(fit_span[0]) if fit_span is not None else int(times.min()), check_start]
            # The check-slice base repeats the base fit on the rows before check_start: with loc_shrink the delay's
            # location factor comes from all its evaluated horizons, as base_cal estimates it. The row threshold is
            # never stricter than this fit's (n_fit >= min_rows holds) nor looser than the base's default.
            cells = [(int(dd), int(hh))]
            if use_loc_shrink:
                hs_d = [int(h_k) for d_k, h_k in eval_dh if int(d_k) == int(dd)]
                cells = [(int(dd), h_k) for h_k in hs_d]
                pre = (eligible & (d == int(dd)) & np.isin(h, hs_d) & np.isfinite(z) & (asof < check_start)
                       & (maturity < check_start))
                inner = (weights[pre], mu[pre], sigma[pre], z[pre], d[pre], h[pre], asof[pre], maturity[pre])
            else:
                inner = (wm[fit], mm[fit], sm[fit], zm[fit], d[m][fit], h[m][fit], times[fit], available[fit])
            check_base = fit_sigma_scale(
                *inner[:6], cells, bounds=base_cal["bounds"], loss=base_fit.get("loss", "nll"),
                rows=base_fit.get("rows", "anchors"), forward_gate=base_fit.get("forward_gate", False),
                fit_span=inner_span, asof=inner[6], label_avail=inner[7], min_rows=min(min_rows, MIN_ROWS_PER_CELL),
                gate_blocks=len(base_fit["gate_edges"]) - 1 if "gate_edges" in base_fit else FORWARD_BLOCKS,
                loc_shrink=use_loc_shrink, support_shrink=float(base_fit.get("support_shrink", 0.0)),
                forward_gate_brier_tol=base_fit.get("forward_gate_brier_tol"))
            own = next(k for k in check_base["knots"] if (int(k["d"]), int(k["h"])) == (int(dd), int(hh)))
            check_scale = own["scale"]
            if use_loc_shrink:
                check_loc = float(own.get("loc_scale", 1.0))
        if guard_raw:
            if base == "sigma_scale":
                guard = _raw_base_check(wm[chk], mm[chk], sm[chk], zm[chk], check_scale, check_loc,
                                        np.asarray(levels, dtype=np.float64), preserve_zero=preserve_zero_prob)
                knot["raw_base_guard"] = guard
                if not guard["kept"]:
                    check_scale = check_loc = 1.0
            else:
                knot["raw_base_guard"] = {"kept": False, "decision": "raw_base"}
            c, c_loc = float(check_scale), float(check_loc)
            knot["scale"] = c
            if use_loc_shrink:
                knot["loc_scale"] = c_loc
        knot["check_scale"] = check_scale
        if use_loc_shrink:
            zmean_m = _mixture_center(wm, mm)
            mm0 = mm - zmean_m
            mm_chk_all = mm0 + check_loc * zmean_m
            mm_full = mm0 + c_loc * zmean_m
        else:
            mm_chk_all = mm
            mm_full = mm
        if preserve_zero_prob:
            mm_chk_all, mm_full = mm * check_scale, mm * c
        check_pit = D.gmm_cdf_np(lg[m], mm_chk_all, sm * check_scale, zm)
        u = D.gmm_cdf_np(lg[m], mm_full, sm * c, zm)
        zc = zm[chk]
        before = CalibratedMixture(wm[chk], mm_chk_all[chk], sm[chk] * check_scale)
        cov_b = coverage_of_pit(check_pit[chk], levels)
        err_b = float(np.abs(cov_b - levels).sum())
        legacy_ecdf = conformal_shape == "ecdf"
        crps_b_vec = None                    # per-row base scores, shared by every candidate
        brier_b_vec = None

        def _eval_pit_candidate(shape_name: str, builder):
            nonlocal crps_b_vec, brier_b_vec
            _, g_cand = builder(check_pit[fit], n_knots, prior_count)
            maps = np.tile(g_cand, (zc.size, 1))
            if preserve_zero_prob:
                maps = _fix_zero_knots(uk, maps, before.cdf(np.zeros_like(zc)))
            after_cand = CalibratedMixture(before.weights, before.loc, before.scale, uk, maps,
                                           n_grid=integration_points, n_sigmas=integration_sigmas)
            mapped_pit = after_cand.cdf(zc) if preserve_zero_prob else np.interp(check_pit[chk], uk, g_cand)
            cov_cand = coverage_of_pit(mapped_pit, levels)
            err_cand = float(np.abs(cov_cand - levels).sum())
            nll_b_c, nll_a_c, nll_d_c = _holdout_pit_nll(before, after_cand, zc)
            candidate = {"shape": shape_name, "builder": builder, "cov_a": cov_cand, "err_a": err_cand,
                         "nll_b": nll_b_c, "nll_a": nll_a_c, "nll_delta": nll_d_c,
                         "crps_b": None, "crps_a": None, "brier_b": None, "brier_a": None,
                         "ok": False, "fallback": None}
            if nll_b_c is None or nll_a_c is None or nll_d_c is None:
                candidate["fallback"] = "check_slice_nll_nonfinite"
                return candidate
            if crps_b_vec is None:
                crps_b_vec = before.crps(zc)
            crps_b_c = float(crps_b_vec.mean())
            if brier_b_vec is None:
                brier_b_vec = before.brier_up(zc)
            brier_b_c = float(brier_b_vec.mean())
            brier_a_vec = after_cand.brier_up(zc)
            brier_a_c = float(brier_a_vec.mean())
            # gains are decided on paired row differences (as _raw_base_check does), not on two rounded means
            brier_delta = float(np.mean(brier_a_vec - brier_b_vec))
            # These are necessary acceptance conditions. A map already refused
            # here cannot be rescued by its expensive CRPS integral. Refusal
            # diagnostics name the first proven cheap failure; uncomputed CRPS
            # is explicitly absent, rather than given an invented value. Keep the base
            # score for the complete after-with-rule report; do not invent the
            # uncomputed candidate score or compare partial cell sets silently.
            early_refusal = None
            if not all(map(math.isfinite, (err_b, err_cand, crps_b_c, brier_b_c, brier_a_c, brier_delta))):
                early_refusal = "check_slice_nonfinite_score"
            elif err_cand >= err_b:
                early_refusal = "check_slice_no_gain"
            elif bool((np.abs(cov_cand - np.asarray(levels, dtype=np.float64)) >
                       np.abs(cov_b - np.asarray(levels, dtype=np.float64)) + 1e-12).any()):
                early_refusal = "check_slice_level_coverage_regression"
            elif brier_delta > 0:
                early_refusal = "check_slice_brier_regression"
            elif nll_d_c > 0:
                early_refusal = "check_slice_nll_regression"
            if early_refusal is not None:
                candidate.update(crps_b=crps_b_c, brier_b=brier_b_c, brier_a=brier_a_c,
                                 fallback=early_refusal, crps_skipped=early_refusal)
                return candidate
            try:
                crps_a_vec = after_cand.crps(zc)
            except PITCRPSNumericalError:
                if legacy_ecdf and not guard_raw and "pit_support" not in knot:
                    raise
                candidate.update(crps_b=crps_b_c, brier_b=brier_b_c, brier_a=brier_a_c,
                                 fallback="check_slice_crps_unresolved")
                return candidate
            crps_a_c = float(crps_a_vec.mean())
            # every cheaper condition (coverage, level coverage for every shape, Brier, NLL) passed above:
            # only the CRPS can still refuse
            fb = None
            if not (math.isfinite(crps_a_c) and bool(np.isfinite(crps_a_vec - crps_b_vec).all())):
                fb = "check_slice_nonfinite_score"
            elif float(np.mean(crps_a_vec - crps_b_vec)) >= 0:
                fb = "check_slice_crps_no_gain"
            candidate.update(crps_b=crps_b_c, crps_a=crps_a_c, brier_b=brier_b_c, brier_a=brier_a_c,
                             ok=fb is None, fallback=fb)
            return candidate

        if preserve_zero_prob:
            cands = ([("zero_anchored", lambda u_, nk, pc: pit_ecdf_map_zero_anchored(u_, nk, pc, _uk=uk))]
                     if conformal_shape in ("ecdf", "auto") else [])
            if conformal_shape in ("smooth_probit", "auto"):
                cands.append(("smooth_probit_sym",
                              lambda u_, nk, pc: pit_probit_map(u_, nk, pc, symmetric=True, _uk=uk)))
        elif legacy_ecdf:
            cands = [("full", pit_ecdf_map)]
        elif conformal_shape == "smooth_probit":
            cands = [("smooth_probit_sym", lambda u_, nk, pc: pit_probit_map(u_, nk, pc, symmetric=True, _uk=uk)),
                     ("smooth_probit", lambda u_, nk, pc: pit_probit_map(u_, nk, pc, symmetric=False, _uk=uk))]
        else:
            cands = [("full", lambda u_, nk, pc: pit_ecdf_map(u_, nk, pc, _uk=uk)),
                     ("smooth_probit_sym", lambda u_, nk, pc: pit_probit_map(u_, nk, pc, symmetric=True, _uk=uk)),
                     ("smooth_probit", lambda u_, nk, pc: pit_probit_map(u_, nk, pc, symmetric=False, _uk=uk))]

        evaluated = [_eval_pit_candidate(sname, bfn) for sname, bfn in cands]
        passing = [ev for ev in evaluated if ev["ok"]]
        chosen = min(passing, key=lambda ev: (ev["err_a"], ev["crps_a"], ev["nll_a"])) if passing else evaluated[0]
        if chosen["ok"] and pit_support and int(hh) in pit_support:
            # Many targets can share just one realised path. Fix the weight
            # before seeing the check rows, including for a later refit.
            blocks = independent_blocks(times[fit], available[fit])
            prior = float(pit_support[int(hh)])
            alpha = blocks / (blocks + prior)
            original = chosen["builder"]
            symmetric = chosen["shape"] == "smooth_probit_sym"

            def supported(values, nk, pc):
                grid, mapped = original(values, nk, pc)
                if not (mapped[0] == 0 and mapped[-1] == 1 and np.all(np.diff(mapped) > 0)):
                    return grid, mapped
                result = grid + alpha * (mapped - grid)
                if symmetric:
                    half = len(grid) // 2
                    result[:half] = 1. - result[-half:][::-1]
                return grid, result

            knot["pit_support"] = {"blocks": blocks, "prior": prior, "weight": alpha}
            # Never rescue a previously rejected map or deploy an unchecked
            # interval. The second check also supplies the HPO diagnostics.
            chosen = _eval_pit_candidate(chosen["shape"], supported)
        if chosen["ok"] and pit_center_limit:
            # Apply the same rule to the purged check map and any later refit.
            # Never rescue a rejected candidate or score an unchanged map twice.
            original_builder = chosen["builder"]

            def bounded(values, nk, pc):
                grid, mapped = original_builder(values, nk, pc)
                return grid, _limit_pit_center(grid, mapped, pit_center_limit)

            grid, fitted = original_builder(check_pit[fit], n_knots, prior_count)
            if _limit_pit_center(grid, fitted, pit_center_limit) is not fitted:
                chosen = _eval_pit_candidate(chosen["shape"], bounded)
            else:
                chosen["builder"] = bounded
        if not legacy_ecdf:
            fallbacks = {ev["shape"]: ev["fallback"] for ev in evaluated if not ev["ok"]}
            if fallbacks:
                knot["pit_candidate_fallbacks"] = fallbacks

        cov_a, err_a = chosen["cov_a"], chosen["err_a"]
        nll_b, nll_a, nll_delta = chosen["nll_b"], chosen["nll_a"], chosen["nll_delta"]
        if chosen.get("crps_skipped") is not None:
            knot["holdout_crps_skipped"] = chosen["crps_skipped"]
        knot.update(coverage_check_before=cov_b.tolist() if np.isfinite(cov_b).all() else None,
                    coverage_check_after=cov_a.tolist() if np.isfinite(cov_a).all() else None,
                    coverage_err_before=_finite_score(err_b), coverage_err_after=_finite_score(err_a),
                    ks_before=_finite_score(ks_uniform(u)), holdout_nll_before=nll_b, holdout_nll_after=nll_a,
                    holdout_nll_delta=nll_delta)
        for field, score in (("holdout_crps_before", chosen["crps_b"]), ("holdout_crps_after", chosen["crps_a"]),
                             ("holdout_brier_before", chosen["brier_b"]), ("holdout_brier_after", chosen["brier_a"])):
            if score is not None:
                knot[field] = _finite_score(score)
        if not chosen["ok"]:
            knot["fallback"] = chosen["fallback"]
        else:
            # With the raw guard enabled the deployed map is exactly the map
            # whose scores passed on the chronological check. Refitting on
            # the check rows would invalidate that distribution-level test.
            _, g_all = chosen["builder"](check_pit[fit] if guard_raw else u, n_knots, prior_count)
            if not (np.isfinite(g_all).all() and g_all[0] == 0 and g_all[-1] == 1 and (np.diff(g_all) > 0).all()):
                knot["fallback"] = "pit_map_not_strict"
            else:
                knot["pit_g"] = g_all.tolist()
                knot["pit_shape"] = chosen["shape"]
                knot["accepted"] = True
                if preserve_zero_prob:
                    p0 = D.gmm_cdf_np(lg[m], mm_full, sm * c, np.zeros_like(zm))
                    fitted_map = _fix_zero_knots(uk, np.tile(g_all, (len(u), 1)), p0)
                    mapped = _g_apply(uk, fitted_map, u)
                else:
                    mapped = np.interp(u, uk, g_all)
                knot["ks_after"] = _finite_score(ks_uniform(mapped))
        if not knot["accepted"]:
            knot["ks_after"] = knot["ks_before"]
        knots.append(knot)
    conf_meta = {"base": base, "n_knots": int(n_knots), "n_blocks": int(n_blocks),
                 "fit_fraction": float(fit_fraction), "prior_count": float(prior_count),
                 "min_rows": int(min_rows), "levels": levels, "integration_points": int(integration_points),
                 "integration_sigmas": float(integration_sigmas)}
    if conformal_shape != "ecdf":
        conf_meta["conformal_shape"] = conformal_shape
    if pit_center_limit:
        conf_meta["pit_center_limit"] = float(pit_center_limit)
    if guard_raw:
        conf_meta.update(guard_raw=True, refit_on_check=False)
    if preserve_zero_prob:
        conf_meta["preserve_zero_prob"] = True
        conf_meta["zero_anchor"] = "forecast_cdf"
    rec = {"method": CONFORMAL, "knots": knots, "bounds": [float(bounds[0]), float(bounds[1])],
           "weights_version": weights_version, "fit_span": fit_span, "data_version": data_version,
           "conformal": conf_meta}
    if g_arr is not None:
        uniq_g = sorted({str(g) for g in g_arr if str(g) and str(g) != "UNKNOWN"})
        group_cals = {}
        if len(uniq_g) >= 2:
            base_groups = (base_cal.get("groups") or {}) if (base == "sigma_scale" and base_cal is not None) else {}
            for g in uniq_g:
                mg = g_arr == g
                bg = base_groups.get(g, base_cal) if base == "sigma_scale" else None
                if bg is not None:
                    bg = _group_with_pooled_fallback(base_cal, bg)
                group_cals[g] = fit_conformal_quantile(
                    weights[mg], mu[mg], sigma[mg], z[mg], d[mg], h[mg], asof[mg], eval_dh,
                    base_cal=bg, base=base, n_knots=n_knots, n_blocks=n_blocks, fit_fraction=fit_fraction,
                    prior_count=prior_count, min_rows=min_rows, levels=levels, bounds=bounds,
                    integration_points=integration_points, integration_sigmas=integration_sigmas,
                    weights_version=weights_version, fit_span=fit_span, data_version=data_version,
                    label_avail=None if label_avail is None else maturity[mg],
                    conformal_shape=conformal_shape, group_by="none", groups=None, guard_raw=guard_raw,
                    preserve_zero_prob=preserve_zero_prob, pit_support=pit_support, pit_center_limit=pit_center_limit)
                if guard_raw:
                    _pool_sparse_guarded_fit(rec, group_cals[g])
        rec["group_by"] = group_by
        rec["groups"] = group_cals
    return rec


def conformal_map(cal: Mapping, d: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """``(u [P], g [P])`` for a (d, h): exact knot, convex combination of the two neighbouring knots' maps with the weight
    linear in log h (monotone maps stay monotone), nearest knot outside; nearest d if d has no knots."""
    by: dict[int, list] = {}
    for k in cal.get("knots", []):
        by.setdefault(int(k["d"]), []).append((int(k["h"]), np.asarray(k["pit_u"], np.float64),
                                               np.asarray(k["pit_g"], np.float64)))
    if not by:
        raise CalibrationError("conformal calibration without knots")
    key = int(d) if int(d) in by else min(by, key=lambda x: (abs(x - int(d)), x))
    lst = sorted(by[key], key=lambda x: x[0])
    hs = np.array([x[0] for x in lst], dtype=np.float64)
    hq = float(h)
    if len(lst) == 1 or hq <= hs[0]:
        return lst[0][1], lst[0][2]
    if hq >= hs[-1]:
        return lst[-1][1], lst[-1][2]
    j = int(np.searchsorted(hs, hq, side="right") - 1)
    if hs[j] == hq:
        return lst[j][1], lst[j][2]
    a = (math.log(hq) - math.log(hs[j])) / (math.log(hs[j + 1]) - math.log(hs[j]))
    if not np.array_equal(lst[j][1], lst[j + 1][1]):
        raise CalibrationError("conformal knots of one calibration must share their abscissae")
    left, right = lst[j][2], lst[j + 1][2]
    if np.array_equal(left, right):
        return lst[j][1], left
    mixed = (1.0 - a) * left + a * right
    np.clip(mixed, np.minimum(left, right), np.maximum(left, right), out=mixed)
    if np.any(np.diff(mixed) <= 0):
        # The pointwise upper envelope is itself strictly increasing.
        # One representable step from the preceding value cannot exceed it.
        for i in range(1, len(mixed) - 1):
            if mixed[i] <= mixed[i - 1]:
                mixed[i] = np.nextafter(mixed[i - 1], 1.)
    half = len(mixed) // 2
    if half and all((len(v) % 2 == 0 or v[half] == .5)
                    and np.array_equal(v[:half], 1. - v[-half:][::-1]) for v in (left, right)):
        mixed[:half] = 1. - mixed[-half:][::-1]
    return lst[j][1], mixed


def conformal_maps_array(cal: Mapping, d: np.ndarray, h: np.ndarray, *, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """``(u [P], G [N,P])``: the (d, h) map of every row."""
    d, h = np.asarray(d), np.asarray(h)
    if d.size == 0:                          # an empty batch: no rows, the calibration's shared abscissae
        knots = cal.get("knots") or []
        if not knots:
            raise CalibrationError("conformal calibration without knots")
        uk = np.asarray(knots[0]["pit_u"], dtype=np.float64)
        return uk, np.empty((0, uk.size), dtype=np.float64)
    G, uk = None, None
    for dd in np.unique(d):
        for hh in np.unique(h[d == dd]):
            u1, g1 = conformal_map(cal, int(dd), int(hh))
            if G is None:
                uk, G = u1, np.empty((d.shape[0], g1.shape[0]))
            elif not np.array_equal(u1, uk):
                raise CalibrationError("conformal maps of different cells must share their abscissae")
            G[(d == dd) & (h == hh)] = g1
    if G is None:
        raise CalibrationError("no rows")
    if groups is not None and cal.get("group_by") in MONDRIAN_GROUPS and cal.get("groups"):
        g_arr = _calendar_groups(groups).reshape(-1)
        if g_arr.shape != d.shape:
            raise CalibrationError("conformal_maps_array groups must match row count")
        for g, sub in cal["groups"].items():
            mg = g_arr == str(g)
            if mg.any():
                ug, Gg = conformal_maps_array(_group_with_pooled_fallback(cal, sub), d[mg], h[mg])
                if not np.array_equal(ug, uk):
                    raise CalibrationError("group conformal maps must share abscissae with pooled knots")
                G[mg] = Gg
    return uk, G


def _g_apply(uk: np.ndarray, G: np.ndarray, u: np.ndarray, *, survival: np.ndarray | None = None) -> np.ndarray:
    """Row-wise piecewise-linear ``g(u)``: G [N,P] over shared knots uk [P], u [N] or [N,M].

    With the directly evaluated base survival, return ``1 - g(u)`` with upper-tail precision.
    """
    squeeze = u.ndim == 1
    uu = u[:, None] if squeeze else u
    uu = np.clip(uu, 0.0, 1.0)
    idx = np.clip(np.searchsorted(uk, uu, side="right") - 1, 0, uk.size - 2)
    g0 = np.take_along_axis(G, idx, axis=1)
    g1 = np.take_along_axis(G, idx + 1, axis=1)
    width = uk[idx + 1] - uk[idx]
    if survival is None:
        t = (uu - uk[idx]) / width
        out = g0 + t * (g1 - g0)
    else:
        sf = survival[:, None] if squeeze else survival
        # Interpolate from the upper knot using the Gaussian survival directly.
        # Subtracting the mapped CDF from one loses rare upper-tail probabilities.
        distance = np.where(uk[idx + 1] <= .5, uk[idx + 1] - uu, sf - (1.0 - uk[idx + 1]))
        t = np.clip(distance, 0.0, width) / width
        out = (1.0 - g1) + t * (g1 - g0)
    return out[:, 0] if squeeze else out


def _g_inverse(uk: np.ndarray, G: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Row-wise quantile inverse of a nondecreasing piecewise-linear map: G [N,P], p [N,M] -> u [N,M]."""
    n, m = p.shape
    out = np.empty((n, m))
    step = max(1, int(2_000_000 // max(G.shape[1] * m, 1)))
    for a in range(0, n, step):
        pg, Gg = p[a:a + step], G[a:a + step]
        # The first knot reaching p is the left edge when p equals a plateau.
        idx = np.clip((Gg[:, None, :] < pg[:, :, None]).sum(-1) - 1, 0, uk.size - 2)
        g0 = np.take_along_axis(Gg, idx, axis=1)
        g1 = np.take_along_axis(Gg, idx + 1, axis=1)
        t = (pg - g0) / (g1 - g0)
        out[a:a + step] = np.where(pg == g1, uk[idx + 1], uk[idx] + t * (uk[idx + 1] - uk[idx]))
    return out


def _shifted_gap_medians(loc, width, log_mass, positive):
    """For equal masses solve Phi(right z) - Phi(-left z) = 2 * PIT displacement."""
    def below(x):
        diff, sd = D._tail_difference_np(x[:, None], loc, width, True)
        with np.errstate(over="ignore", under="ignore"):
            left_tail, right_tail = special.log_ndtr(diff/sd * [-1., 1.]).T
            return np.where(positive, right_tail < np.logaddexp(left_tail, log_mass),
                            np.logaddexp(right_tail, log_mass) < left_tail)

    lo, hi = D._finish_quantile_bracket(loc[:, 0], loc[:, 1], below)
    return .5*lo + .5*hi


def _shifted_common_medians(member, rows, log_mass, positive):
    """Invert the weighted erf about the common center without forming 1/2 + delta."""
    active = member.weights[rows] > 0.
    widths = np.where(active, member.scale[rows], 1.)
    log_w = D._np_log_softmax(D._np_log_weights(member.weights[rows]))
    log_width = np.log(widths)
    def below(offset):
        with np.errstate(divide="ignore", under="ignore"):
            z = np.log(offset[:, None]) - log_width
            # erf(x/sqrt(2)) is sqrt(2/pi)*x to float64 precision here.
            log_erf = np.where(z < -20., z + .5*math.log(2./math.pi),
                               np.log(special.erf(np.exp(np.clip(z, -20., 4.))/math.sqrt(2.))))
            return special.logsumexp(log_w + log_erf, axis=1) < log_mass
    lo, hi = D._finish_quantile_bracket(np.zeros(len(rows)), np.max(np.where(active,widths,0.),axis=1), below)
    center = member.loc[rows, np.argmax(active, axis=1)]
    with np.errstate(over="ignore"):
        return center + np.where(positive, 1., -1.)*(lo + (hi-lo)*.5)


def _mapped_center_median(member):
    """Resolve a known base center under a PIT map, including sub-ulp displacements across a mode gap."""
    active = member.weights > 0.
    center = D._analytic_normal_median(member.weights, member.loc, member.scale, active, raw_weights=True)
    mapped = member.active_recal
    result = np.where(mapped, np.nan, center)
    rows = np.flatnonzero(mapped & np.isfinite(center))
    if not rows.size:
        return result
    u, g = member.recal_u, member.recal_g[rows]
    if (u.ndim != 1 or u.size < 2 or u[0] != 0. or u[-1] != 1.
            or not np.all(u[1:] > u[:-1]) or g.shape != (rows.size, u.size)):
        return result
    valid = (g[:, 0] == 0.) & (g[:, -1] == 1.) & (g[:, 1:] >= g[:, :-1]).all(axis=1)
    # The first crossing matters when the map has a plateau at 1/2.
    hi = np.clip(np.sum(g < .5, axis=1), 1, len(u)-1)
    ix = np.arange(rows.size)
    low, high = g[ix, hi-1], g[ix, hi]
    u0, u1 = u[hi-1], u[hi]
    fixed = ((high == .5) & (u1 == .5)) | ((low == u0) & (high == u1) & (u0 <= .5) & (.5 <= u1))
    result[rows[valid & fixed]] = center[rows[valid & fixed]]
    ix = np.flatnonzero(valid & ~fixed)
    approx = u0[ix] + (.5-low[ix])/(high[ix]-low[ix])*(u1[ix]-u0[ix])
    nearby = ix[np.abs(approx-.5) <= 16*np.finfo(float).eps]
    half = Fraction(1, 2)
    gap_rows, locations, widths, gap_masses, gap_signs = [], [], [], [], []
    common_rows, common_masses, common_signs = [], [], []
    for i in nearby:
        # Subtract 1/2 before rounding. A nearby inverse can round exactly onto
        # the median even when the correct quantile belongs to a different mode.
        start, end, a, b = map(Fraction, map(float, (u0[i], u1[i], low[i], high[i])))
        delta = start - half + (half-a)*(end-start)/(b-a)
        row = rows[i]
        if not delta:
            result[row] = center[row]
            continue
        cols = np.flatnonzero(active[row])
        mass = 2*abs(delta)
        log_mass = math.log(float(mass)) if float(mass) else math.log(mass.numerator)-math.log(mass.denominator)
        if np.all(member.loc[row, cols] == center[row]):
            common_rows.append(row)
            common_masses.append(log_mass)
            common_signs.append(delta > 0)
            continue
        if cols.size != 2 or member.weights[row, cols[0]] != member.weights[row, cols[1]]:
            continue
        left, right = cols[np.argsort(member.loc[row, cols])]
        loc = member.loc[row, [left, right]]
        width = member.scale[row, [left, right]]
        # In the gap a rounded central CDF discards both opposite tails.
        with np.errstate(over="ignore", under="ignore"):
            if loc[1]/16. - loc[0]/16. <= width[0]/2. + width[1]/2.:
                continue
        gap_rows.append(row)
        locations.append(loc)
        widths.append(width)
        gap_signs.append(delta > 0)
        gap_masses.append(log_mass)
    if common_rows:
        result[common_rows] = _shifted_common_medians(member, common_rows, np.asarray(common_masses),
                                                      np.asarray(common_signs))
    if gap_rows:
        result[gap_rows] = _shifted_gap_medians(np.asarray(locations), np.asarray(widths),
                                                np.asarray(gap_masses), np.asarray(gap_signs))
    return result


def _quantile_rows(logits, mu, sigma, u: np.ndarray) -> np.ndarray:
    """Mixture quantiles at row-specific levels ``u [N,M]`` (bracketed bisection in float64, as ``dist.gmm_quantile_np``)."""
    logits, mu, sigma = (np.asarray(a, dtype=np.float64) for a in (logits, mu, sigma))
    return D._gmm_quantile_levels_np(logits, mu, sigma, u)


_PIT_GMM_BASE = (D.gmm_cdf_np, D.gmm_prob_above_np)


def _pit_base_probability(logits, loc, scale, x, *, survival):
    """Keep the raw tail projection in the mapped law and honor public overrides."""
    evaluator = D.gmm_prob_above_np if survival else D.gmm_cdf_np
    if evaluator is _PIT_GMM_BASE[int(survival)]:
        return D._gmm_probability_np(logits, loc, scale, x, survival=survival, project=False)
    return evaluator(logits, loc, scale, x)


class CalibratedMixture:
    """A (calibrated) predictive distribution: a Gaussian mixture, optionally recalibrated by a monotone PIT map.

    ``weights/loc/scale [N,K]`` (log-return space, or z-space: the recalibration is invariant to a positive rescaling),
    ``recal_u [P]`` shared knots and ``recal_g [N,P]`` per-row maps (``None``: plain mixture; every method then delegates to
    the closed forms of :mod:`rmf.dist`).  With a map, ``F' = g o F`` and everything below is derived from ``F'``:
    ``quantile`` inverts the base law and PIT map. Mapped moments use checked truncated Gaussian integrals.
    CRPS uses the adaptive quadrature of the squared CDF and survival function. Identity-map rows use the
    Gaussian mixture closed forms. The retained ``n_grid`` and ``n_sigmas`` settings are legacy wire metadata
    and do not control these computations."""

    def __init__(self, weights, loc, scale, recal_u=None, recal_g=None, *, n_grid: int = DEFAULT_INTEGRATION_POINTS,
                 n_sigmas: float = DEFAULT_INTEGRATION_SIGMAS,
                 chunk_cells: int = DEFAULT_INTEGRATION_CELLS):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.loc = np.asarray(loc, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        if (recal_u is None) != (recal_g is None):
            raise CalibrationError("recal_u and recal_g go together")
        self.recal_u = None if recal_u is None else np.asarray(recal_u, dtype=np.float64)
        self.recal_g = None if recal_g is None else np.asarray(recal_g, dtype=np.float64)
        if self.recal_g is not None and self.recal_g.shape[0] != self.weights.shape[0]:
            raise CalibrationError("recal_g needs one map per row")
        self.n_grid, self.n_sigmas, self.chunk_cells = int(n_grid), float(n_sigmas), int(chunk_cells)
        self._ident = (np.ones(self.weights.shape[0], dtype=bool) if self.recal_g is None else
                       np.abs(self.recal_g - self.recal_u[None, :]).max(axis=1) <= IDENTITY_TOL)
        # For fine upper cells, forming 1 - SF first can discard most of
        # the interpolation coordinate, even before the CDF rounds to 1.
        self._upper_start = D.QUANTILE_UPPER_TAIL
        if self.has_recal and np.any((self.recal_u[1:] > .5) & (np.diff(self.recal_u) < 1e-6)):
            self._upper_start = .5

    # -- basics ---------------------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.weights.shape[0]

    @property
    def has_recal(self) -> bool:
        return self.recal_g is not None

    @property
    def active_recal(self) -> np.ndarray:
        """Rows whose CDF is changed by a PIT map."""
        return np.zeros(self.n, dtype=bool) if not self.has_recal else ~self._ident

    @property
    def logits(self) -> np.ndarray:
        return D._np_log_weights(self.weights)

    def _tri(self, x: np.ndarray):
        lg, mu, sg = self.logits, self.loc, self.scale
        return (lg, mu, sg) if x.ndim == 1 else (lg[:, None, :], mu[:, None, :], sg[:, None, :])

    def _base_cdf(self, x: np.ndarray) -> np.ndarray:
        return _pit_base_probability(*self._tri(x), x, survival=False)

    def _logcdf(self, x: np.ndarray) -> np.ndarray:
        """Lower-tail log mass at row-specific locations [N,P]."""
        return self._log_tail(x, survival=False)

    def _logsf(self, x: np.ndarray) -> np.ndarray:
        """Upper-tail log mass at row-specific locations [N,P]."""
        return self._log_tail(x, survival=True)

    def _log_tail(self, x: np.ndarray, *, survival: bool) -> np.ndarray:
        squeeze = x.ndim == 1
        x = x[:, None] if squeeze else x
        logits, loc, scale = self._tri(x)
        log_w = D._np_log_softmax(logits)
        sign = -1. if survival else 1.
        result = D._gmm_logcdf_np(log_w, sign * loc, scale, sign * x)
        active = self.active_recal[:, None]
        direct = active & (result <= -math.log(2.))
        reverse = active & ~direct
        if direct.any():
            result[direct] = self._map_log_tail(result[direct], np.nonzero(direct)[0],
                                                survival=survival, reflected=survival)
        if reverse.any():
            rows = np.nonzero(reverse)[0]
            points = np.broadcast_to(x, result.shape)[reverse]
            base = D._gmm_logcdf_np(log_w[rows, 0], -sign * self.loc[rows], self.scale[rows], -sign * points)
            result[reverse] = self._map_log_tail(base, rows, survival=survival, reflected=not survival)
        return result[:, 0] if squeeze else result

    def _map_log_tail(self, base, rows, *, survival, reflected):
        """Interpolate from the nearer base endpoint, independent of the requested tail."""
        u = self.recal_u if not reflected else 1. - self.recal_u[::-1]
        with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
            log_u = np.log(u)
            j = np.clip(np.searchsorted(log_u, base, side="right") - 1, 0, len(u) - 2)
            c0, c1 = (u.size - 1 - j, u.size - 2 - j) if reflected else (j, j + 1)
            g0, g1 = self.recal_g[rows, c0], self.recal_g[rows, c1]
            if survival == reflected:
                level = 1. - g0 if survival else g0
                # log(exp(base) - u[j]), using expm1 when the mass is near a knot.
                log_offset = base + np.log(-np.expm1(log_u[j] - base))
                log_offset = np.where(np.isneginf(base), -np.inf, log_offset)
            else:
                level = 1. - g1 if survival else g1
                log_offset = log_u[j + 1] + np.log(-np.expm1(base - log_u[j + 1]))
            log_fraction = np.minimum(log_offset - np.log(u[j + 1] - u[j]), 0.)
            return np.logaddexp(np.log(level), np.log(np.abs(g1 - g0)) + log_fraction)

    def _recover_tail(self, x, probability, rare, *, survival=False):
        """Project once, after the PIT map, where the base tail may underflow."""
        if rare.any():
            selected = self.take(np.nonzero(rare)[0])
            points = np.broadcast_to(x, probability.shape)[rare, None]
            with np.errstate(under="ignore"):
                probability[rare] = np.exp(selected._log_tail(points, survival=survival)[:, 0])
        return probability

    def _g(self, u: np.ndarray) -> np.ndarray:
        """Row-wise g(u); identity-map rows are returned untouched (exactly)."""
        if self._ident.all():
            return u
        out = np.array(u, dtype=np.float64, copy=True)
        nid = ~self._ident
        out[nid] = _g_apply(self.recal_u, self.recal_g[nid], u[nid])
        return out

    # -- distribution functions -----------------------------------------------------------------------------
    def _map_upper_end(self, sf, rows, *, survival):
        """Evaluate the right-end segments without rounding the base CDF to one."""
        u, g = self.recal_u, self.recal_g
        offset = np.searchsorted(1. - u[::-1], sf, side="right") - 1
        j = u.size - 2 - np.clip(offset, 0, u.size - 2)
        g0, g1 = g[rows, j], g[rows, j + 1]
        width = u[j + 1] - u[j]
        if survival:
            t = (sf - (1. - u[j + 1])) / width
            return (1. - g1) + np.clip(t, 0., 1.) * (g1 - g0)
        t = ((1. - u[j]) - sf) / width
        return g0 + np.clip(t, 0., 1.) * (g1 - g0)

    def _cdf_from_base(self, x, base, *, prepared=None, lower=True):
        result = self._g(base) if self.has_recal else base
        if self.has_recal:
            upper = base >= self._upper_start
            if upper.any():
                upper &= self.active_recal.reshape((-1,) + (1,) * (base.ndim - 1))
                rows = np.nonzero(upper)[0]
                if prepared is None:
                    points = np.broadcast_to(x, base.shape)[upper]
                    sf = _pit_base_probability(self.logits[rows], self.loc[rows], self.scale[rows], points, survival=True)
                else:
                    probabilities, z = prepared
                    sf = D._gmm_weighted_cdf_np(probabilities[rows, 0], -z[upper])
                result[upper] = self._map_upper_end(sf, rows, survival=False)
        return self._recover_tail(x, result, base < D.QUANTILE_LOG_TAIL) if lower else result

    def cdf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self._cdf_from_base(x, self._base_cdf(x))

    pit = cdf

    def prob_above(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        plain = _pit_base_probability(*self._tri(x), x, survival=True)
        rare = plain < D.QUANTILE_LOG_TAIL
        if self.has_recal and not self._ident.all():
            mapped = ~self._ident
            mask = mapped.reshape((-1,) + (1,) * (plain.ndim - 1))
            upper = (plain <= 1. - self._upper_start) & mask & ~rare
            stable = self._map_upper_end(plain[upper], np.nonzero(upper)[0], survival=True) if upper.any() else None
            base = self._base_cdf(x)[mapped]
            rare[mapped] |= base < D.QUANTILE_LOG_TAIL
            plain[mapped] = _g_apply(self.recal_u, self.recal_g[mapped], base, survival=plain[mapped])
            if stable is not None:
                plain[upper] = stable
        return self._recover_tail(x, plain, rare, survival=True)

    def brier_up(self, y) -> np.ndarray:
        """Brier score of the up event, using the opposite tail directly."""
        y = np.asarray(y, dtype=np.float64)
        zero = np.zeros_like(y)
        return np.where(y > 0., self.cdf(zero), self.prob_above(zero)) ** 2

    def quantile(self, p) -> np.ndarray:
        """Quantiles at levels ``p`` (1-D, strictly inside (0,1)) -> [N, len(p)].

        Tail quantiles invert log probability or survival probability, including when the base CDF would round to an endpoint.
        """
        pa = np.asarray(p, dtype=np.float64).reshape(-1)
        if not ((pa > 0) & (pa < 1)).all():
            raise ValueError("quantile levels must lie strictly inside (0, 1)")
        if not self.has_recal or self._ident.all():
            return D.gmm_quantile_np(self.logits, self.loc, self.scale, pa)
        extreme = (pa < D.QUANTILE_LOG_TAIL) | (pa >= D.QUANTILE_UPPER_TAIL)
        if extreme.any():
            from .forecast_distribution import PITPool
            result = np.empty((self.n, pa.size))
            if (~extreme).any():
                result[:, ~extreme] = self.quantile(pa[~extreme])
            levels = np.broadcast_to(pa[extreme], (self.n, int(extreme.sum())))
            result[:, extreme] = PITPool([self]).quantiles_rows(levels)
            return result
        lg = self.logits
        active = ~self._ident
        result = np.empty((self.n, pa.size))
        if self._ident.any():
            i = self._ident
            result[i] = D.gmm_quantile_np(lg[i], self.loc[i], self.scale[i], pa)
        pm = np.broadcast_to(pa, (int(active.sum()), pa.size))
        u = _g_inverse(self.recal_u, self.recal_g[active], pm)
        left = u < np.finfo(np.float64).tiny
        right = u >= self._upper_start
        unresolved = left | right
        u[unresolved] = .5
        solved = _quantile_rows(lg[active], self.loc[active], self.scale[active], u)
        if unresolved.any():
            from .forecast_distribution import PITPool
            active_rows = np.flatnonzero(active)
            for mask, survival in ((left, False), (right, True)):
                if mask.any():
                    rows = active_rows[np.nonzero(mask)[0]]
                    levels = pm[mask, None]
                    tail = PITPool([self.take(rows)])._quantiles_rows(
                        1. - levels if survival else levels, survival=survival)
                    solved[mask] = tail[:, 0]
        result[active] = solved
        if np.any(pa == .5):
            median = _mapped_center_median(self)
            use = active & np.isfinite(median)
            result[np.ix_(use, pa == .5)] = median[use, None]
        return result

    def _log_map_slope(self, y, pit):
        """Log PIT Jacobian on the segment containing the unrounded base probability."""
        u = self.recal_u
        idx = np.searchsorted(u, pit, side="right") - 1
        if u[1] < D.QUANTILE_LOG_TAIL:
            rows = np.flatnonzero(self.active_recal & (pit < D.QUANTILE_LOG_TAIL))
            if rows.size:
                log_w = D._np_log_softmax(D._np_log_weights(self.weights[rows]))
                mass = D._gmm_logcdf_np(log_w, self.loc[rows], self.scale[rows], y[rows])
                # u[0] is zero. Searching only positive knots also covers log mass -inf.
                idx[rows] = np.searchsorted(np.log(u[1:]), mass, side="right")
        if u[-2] >= self._upper_start:
            rows = np.flatnonzero(self.active_recal & (pit >= self._upper_start))
            if rows.size:
                sf = D.gmm_prob_above_np(self.logits[rows], self.loc[rows], self.scale[rows], y[rows])
                idx[rows] = u.size - 1 - np.searchsorted(1. - u[::-1], sf, side="left")
        idx = np.clip(idx, 0, u.size - 2)
        rows = np.arange(self.n)
        rise = self.recal_g[rows, idx + 1] - self.recal_g[rows, idx]
        width = u[idx + 1] - u[idx]
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            slope = rise / width
            log_slope = np.log(slope)
            extreme = (rise > 0.) & ((slope < np.finfo(np.float64).tiny) | ~np.isfinite(slope))
            log_slope[extreme] = np.log(rise[extreme]) - np.log(width[extreme])
        return np.where(self._ident, 0., log_slope)

    def logpdf(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if self.has_recal and (y.ndim == 0 or y.shape == (1,)):
            y = np.broadcast_to(y, (self.n,))
        base = D.gmm_logpdf_np(self.logits, self.loc, self.scale, y)
        if not self.has_recal:
            return base
        return base + self._log_map_slope(y, self._base_cdf(y))

    def nll(self, y) -> np.ndarray:
        return -self.logpdf(y)

    # -- support bounds and moments -------------------------------------------------------------------------
    def _positive_support_bounds(self, sigmas, sl=slice(None)):
        """Numerical bounds of components that contribute to the mixture."""
        return D._component_support_bounds_np(self.loc[sl], self.scale[sl], sigmas, self.weights[sl] > 0.)

    def _plain(self, idx) -> "CalibratedMixture":
        return CalibratedMixture(self.weights[idx], self.loc[idx], self.scale[idx])

    def _moment_member(self):
        from ._quantile_batch import Member
        return Member(self.weights, self.loc, self.scale, self.recal_u, self.recal_g, self.active_recal)

    def _moment_fields(self, *fields):
        from ._mapped_moments import moment_arrays
        return moment_arrays((self._moment_member(),), fields)

    def _subset_moments(self, indices, fields):
        from ._mapped_moments import PACKET_ROWS, UnresolvedMoment
        out = [np.empty(len(indices)) for _ in fields]
        for start in range(0, len(indices), PACKET_ROWS):
            rows = indices[start:start + PACKET_ROWS]
            try:
                projected = self.take(rows)._moment_fields(*fields)
            except UnresolvedMoment as exc:
                i = None if exc.row is None else int(rows[exc.row])
                raise UnresolvedMoment(exc.reason, row=i) from exc
            for column, values in zip(out, projected, strict=True):
                column[start:start + len(rows)] = values
        return tuple(out)

    def _moment_dispatch(self, plain, *fields):
        from ._mapped_moments import UnresolvedMoment
        active = self.active_recal
        if not active.any():
            return plain(self)
        if active.all():
            return self._moment_fields(*fields)
        indices = np.flatnonzero(active)
        identity = np.flatnonzero(~active)
        out = [np.empty(self.n) for _ in fields]
        try:
            for column, value in zip(out, plain(self._plain(identity)), strict=True):
                column[identity] = value
        except UnresolvedMoment as exc:
            i = None if exc.row is None else int(identity[exc.row])
            raise UnresolvedMoment(exc.reason, row=i) from exc
        for column, value in zip(out, self._subset_moments(indices, fields), strict=True):
            column[indices] = value
        return tuple(out)

    def _plain_arith_mean(self):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            values = D.gmm_arith_mean_np(self.logits, self.loc, self.scale)
        trouble = np.flatnonzero(~np.isfinite(values) | (values == 0.))
        if trouble.size:
            values[trouble] = self._subset_moments(trouble, ("arithmetic_mean",))[0]
        return (values,)

    def _plain_moments(self, arithmetic):
        if arithmetic:
            mean = self._plain_arith_mean()[0]
            variance = D.gmm_arith_var_np(self.logits, self.loc, self.scale)
            field = "arithmetic_variance"
        else:
            mean = D.gmm_mean_np(self.logits, self.loc, self.scale)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                variance = D.gmm_var_np(self.logits, self.loc, self.scale)
            field = "log_variance"
        trouble = np.flatnonzero(~np.isfinite(variance) | (variance <= 0.))
        if trouble.size:
            variance[trouble] = self._subset_moments(trouble, (field,))[0]
        return mean, variance

    def mean(self) -> np.ndarray:
        """E[r]."""
        return self._moment_dispatch(lambda m: (D.gmm_mean_np(m.logits, m.loc, m.scale),), "log_mean")[0]

    def arith_mean(self) -> np.ndarray:
        """E[exp(r)] - 1."""
        return self._moment_dispatch(CalibratedMixture._plain_arith_mean, "arithmetic_mean")[0]

    def arithmetic_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of expm1(log return)."""
        return self._moment_dispatch(lambda m: m._plain_moments(True), "arithmetic_mean", "arithmetic_variance")

    def log_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of log return."""
        return self._moment_dispatch(lambda m: m._plain_moments(False), "log_mean", "log_variance")

    def crps(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if not self.has_recal:
            return D.gmm_crps_np(self.logits, self.loc, self.scale, y)
        score = np.empty(self.n)
        plain = np.flatnonzero(self._ident)
        if plain.size:
            score[plain] = self._plain(plain).crps(y[plain])
        mapped = np.flatnonzero(~self._ident)
        if mapped.size:
            score[mapped] = mapped_crps((self,), (1.,), y[mapped], mapped)[0]
        return score

    def crps_and_mean(self, y) -> tuple[np.ndarray, np.ndarray]:
        """Return CRPS and E[r] in the mixture's units."""
        return self.crps(y), self.mean()

    def metrics(self, y) -> dict:
        """The record-level metrics of the scorer: crps, nll, pit, p_up, mean."""
        y = np.asarray(y, dtype=np.float64)
        crps, mean = self.crps_and_mean(y)
        return {"crps": crps, "nll": self.nll(y), "pit": self.cdf(y), "p_up": self.prob_above(np.zeros(self.n)), "mean": mean}

    def take(self, idx) -> "CalibratedMixture":
        return CalibratedMixture(self.weights[idx], self.loc[idx], self.scale[idx], self.recal_u,
                                 None if self.recal_g is None else self.recal_g[idx], n_grid=self.n_grid,
                                 n_sigmas=self.n_sigmas, chunk_cells=self.chunk_cells)


_QUANTILE_CDF_MEMBERS = tuple((name, getattr_static(CalibratedMixture, name)) for name in
                              ("__getattribute__", "cdf", "_base_cdf", "_tri", "_g", "logits", "has_recal",
                               "_positive_support_bounds", "_cdf_from_base", "_map_upper_end", "active_recal",
                               "_recover_tail", "_log_tail", "_map_log_tail", "_logcdf", "_logsf", "take"))
_QUANTILE_CDF_HELPERS = tuple((name, getattr_static(D, name)) for name in
                              ("gmm_cdf_np", "gmm_prob_above_np", "_gmm_probability_np", "_f64", "_np_log_weights",
                               "_np_softmax", "_np_log_softmax", "_tail_difference_np", "_tail_erfc_np",
                               "_gmm_logcdf_np", "_gmm_weighted_cdf_np", "_SQRT2", "QUANTILE_LOG_TAIL",
                               "QUANTILE_UPPER_TAIL"))
_QUANTILE_SPECIAL = getattr_static(D, "_sp")
_QUANTILE_SPECIAL_HELPERS = tuple((name, getattr_static(_QUANTILE_SPECIAL, name)) for name in
                                  ("erfc", "logsumexp", "log_softmax", "log_ndtr"))
_QUANTILE_MEMBER_DATA = {"weights", "loc", "scale", "recal_u", "recal_g", "_ident"}
_QUANTILE_MAP = _g_apply
_QUANTILE_PIT_BASE = _pit_base_probability
_QUANTILE_PIT_GMM_BASE = _PIT_GMM_BASE
# Limits keep the original midpoint sum, subtraction, width product and division in binary64 range.
_QUANTILE_GEOMETRY_LIMIT = 2.0 ** 500
_QUANTILE_SCALE_FLOOR = 2.0 ** -500


def _native_quantile_member(member):
    return (type(member) is CalibratedMixture and _QUANTILE_MEMBER_DATA.isdisjoint(CalibratedMixture.__dict__)
            and _g_apply is _QUANTILE_MAP
            and _pit_base_probability is _QUANTILE_PIT_BASE and _PIT_GMM_BASE is _QUANTILE_PIT_GMM_BASE
            and all(getattr_static(D, name, None) is original for name, original in _QUANTILE_CDF_HELPERS)
            and getattr_static(D, "_sp", None) is _QUANTILE_SPECIAL
            and all(getattr_static(_QUANTILE_SPECIAL, name, None) is original
                    for name, original in _QUANTILE_SPECIAL_HELPERS)
            and all(getattr_static(CalibratedMixture, name, None) is original and name not in member.__dict__
                    for name, original in _QUANTILE_CDF_MEMBERS)
            and _QUANTILE_MEMBER_DATA <= member.__dict__.keys())


def _quantile_member_cdf(member, projected_floor):
    """Build a native CDF whose component normalisation lasts one quantile call."""
    if not _native_quantile_member(member):
        return None
    weights, loc, scale = member.weights, member.loc, member.scale
    arrays = (weights, loc, scale)
    if (any(type(a) is not np.ndarray or a.dtype != np.float64 or a.ndim != 2 for a in arrays)
            or weights.shape != loc.shape or weights.shape != scale.shape
            or not all(np.isfinite(a).all() for a in arrays)
            or (weights < 0.0).any() or not (weights > 0.0).any(axis=-1).all()
            or (np.abs(loc) > _QUANTILE_GEOMETRY_LIMIT).any()
            or ((scale < _QUANTILE_SCALE_FLOOR) | (scale > _QUANTILE_GEOMETRY_LIMIT)).any()):
        return None

    u, g, identity = member.recal_u, member.recal_g, member._ident
    if type(identity) is not np.ndarray or identity.dtype != np.bool_ or identity.shape != (weights.shape[0],):
        return None
    if u is not None or g is not None:
        if (type(u) is not np.ndarray or type(g) is not np.ndarray or u.dtype != np.float64 or g.dtype != np.float64
                or u.ndim != 1 or u.size < 2 or g.shape != (weights.shape[0], u.size)
                or not np.isfinite(u).all() or not np.isfinite(g).all()
                or u[0] != 0.0 or u[-1] != 1.0 or (u < 0.0).any() or (u > 1.0).any() or (np.diff(u) <= 0.0).any()
                or (g[:, 0] != 0.0).any() or (g[:, -1] != 1.0).any()
                or (g < 0.0).any() or (g > 1.0).any() or (np.diff(g, axis=-1) < 0.0).any()):
            return None

    # Below this floor even the combined effects of base-tail recovery
    # cannot change a midpoint decision at the requested probability scale.
    # Before the first knot the map magnifies mass by at most 1 / u[1].
    first_knot = 1. if u is None or identity.all() else u[1]
    recover_lower = D.QUANTILE_LOG_TAIL > first_knot * projected_floor
    probabilities = None

    def cdf(x):
        nonlocal probabilities
        logits = member.logits[:, None, :] if probabilities is None else None
        z = (x[..., None] - loc[:, None, :]) / (scale[:, None, :] * D._SQRT2)
        if logits is not None:
            probabilities = D._np_softmax(logits)
        base = D._gmm_weighted_cdf_np(probabilities, z)
        np.minimum(base, 1., out=base)
        return member._cdf_from_base(x, base, prepared=(probabilities, z), lower=recover_lower)

    return cdf


# --------------------------------------------------------------------------------------------------
# stack_loglinear: per-cell log-linear rescaling of the whole mixture (module docstring)
# --------------------------------------------------------------------------------------------------
def stack_feature_names(season: bool) -> list[str]:
    return list(STACK_FEATURES) + (list(STACK_SEASON) if season else [])


def stack_season_for(bar_seconds: float) -> bool:
    """Season inputs (UTC hour / weekday) are used for an intraday panel (bar < 1 day), as in ``dense_diagnostic --refs``."""
    return float(bar_seconds) < 86400.0


def _calibration_indices(values, name: str) -> np.ndarray:
    from .labels import _index_vector

    try:
        return _index_vector(values, name)
    except ValueError as exc:
        raise CalibrationError(f"calibration {exc}") from exc


def _anchor_bars(prepared, sids, asof) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validated decision times and the last target bar visible at each decision."""
    asof = _calibration_indices(asof, "asof")
    streams = np.asarray(sids, dtype=object)
    if streams.shape != asof.shape:
        raise CalibrationError("calibration streams must align with decision timestamps")
    uniq, inv = np.unique(streams, return_inverse=True)
    k = np.empty(asof.shape[0], dtype=np.int64)
    for j, sid in enumerate(uniq):
        idx = np.flatnonzero(inv == j)
        k[idx] = np.searchsorted(prepared.streams[sid].available, asof[idx], side="right") - 1
    if (k < 0).any():
        raise CalibrationError("stack inputs: a row has no visible target bar at its as-of")
    return asof, uniq, inv, k


def stack_feature_matrix(prepared, sids, asof, season: bool) -> np.ndarray:
    """Raw ``stack_loglinear`` inputs [N, F] (``stack_feature_names(season)``) of rows (target stream, as-of): values of the
    anchor bar k (causal state of bars <= k) and, with ``season``, of the as-of time; NaN / inf -> 0.  The same construction as
    ``dense_diagnostic.ref_feature_matrix`` (the har_* columns are 0 when the prepared data has no ``feature.calendar_har``
    state, f9-f11 are 0 without ``feature.extra_scale_features``: such columns are constant and get no coefficient)."""
    from .features import season_scalars

    asof, uniq, inv, ks = _anchor_bars(prepared, sids, asof)
    n = asof.shape[0]
    out = np.zeros((n, len(stack_feature_names(season))))
    if n == 0:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, sid in enumerate(uniq):
            idx = np.flatnonzero(inv == j)
            ps = prepared.streams[sid]
            k = ks[idx]
            v = ps.vol[k].astype(np.float64)
            vr = ps.vol_ref[k].astype(np.float64) if ps.vol_ref is not None else v
            x = ps.X[k].astype(np.float64)
            out[idx, 0] = np.where((v > 0) & (vr > 0), np.log(v / vr), 0.0)
            if getattr(ps, "har_state", None) is not None:
                out[idx, 1:4] = ps.har_state[k].astype(np.float64)
            if x.shape[1] >= 12:
                out[idx, 4:7] = x[:, 9:12]
            out[idx, 7] = np.abs(x[:, 0])
            out[idx, 8] = x[:, 1]
            out[idx, 9] = x[:, 4]
            out[idx, 10] = np.where(v > 0, np.log(v), 0.0)
    if season:
        out[:, len(STACK_FEATURES):] = season_scalars(asof)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def stack_label_available(prepared, sids, asof, d, h) -> np.ndarray:
    """``available`` of the label's exit bar ``k + d + h`` of every row (int64 max when that bar is not in the data)."""
    d, h = _calibration_indices(d, "delay"), _calibration_indices(h, "horizon")
    _, uniq, inv, ks = _anchor_bars(prepared, sids, asof)
    if d.shape != ks.shape or h.shape != ks.shape or (d < 0).any() or (h < 1).any():
        raise CalibrationError("label availability needs one nonnegative delay and positive horizon per row")
    out = np.full(ks.shape[0], np.iinfo(np.int64).max, dtype=np.int64)
    limit = np.iinfo(np.int64).max
    fits = d <= limit - h
    dh = np.where(fits, d, 0) + np.where(fits, h, 0)
    for j, sid in enumerate(uniq):
        idx = np.flatnonzero(inv == j)
        av = prepared.streams[sid].available
        # Same local-coordinate reachability rule as labels._exit_offsets,
        # but per-row d/h rather than the Cartesian product of query slots.
        ok = fits[idx] & (dh[idx] <= av.shape[0] - 1 - ks[idx])
        at = idx[ok]
        out[at] = av[ks[at] + dh[at]]
    return out


def stack_inputs(prepared, sids, asof, d, h, season: bool) -> dict:
    """The per-row inputs a ``stack_loglinear`` fit needs besides the mixture: ``stack_x`` (raw inputs), ``label_avail`` (the
    exit bar's availability, for the forward check's purge) and ``stack_season``."""
    return {"stack_x": stack_feature_matrix(prepared, sids, asof, season),
            "label_avail": stack_label_available(prepared, sids, asof, d, h), "stack_season": bool(season)}


def mixture_log_std(weights, mu, sigma) -> np.ndarray:
    """log of the total standard deviation of every row's mixture: 0.5 log sum_k w_k ((mu_k - m)^2 + sigma_k^2)."""
    w, mu, sg = (np.asarray(a, dtype=np.float64) for a in (weights, mu, sigma))
    lw = D._np_log_softmax(D._np_log_weights(w))
    w = np.exp(lw)
    active = np.isfinite(lw)
    mu = np.where(active, mu, 0.)
    sg = np.where(active, sg, 1.)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        m1 = (w * mu).sum(-1, keepdims=True)
        var = (w * ((mu - m1) ** 2 + sg ** 2)).sum(-1)
        out = 0.5 * np.log(var)
        safe = np.isfinite(var) & (var >= np.finfo(np.float64).tiny)
        safe &= ~((w < np.finfo(np.float64).tiny) & active).any(axis=-1)
        if not np.all(safe):
            out = np.array(out, copy=True)
            out[~safe] = 0.5 * D._centered_log_variance(lw[~safe], mu[~safe], sg[~safe])
    return out


def _stack_identity_knot(d: int, h: int, n: int, n_window: int, n_feat: int, fallback: str | None) -> dict:
    return {"d": int(d), "h": int(h), "n": int(n), "n_window": int(n_window), "a": 0.0, "b": 1.0, "coef": [0.0] * n_feat,
            "x_mean": [0.0] * n_feat, "x_sd": [1.0] * n_feat, "features_used": [False] * n_feat, "crps_before": None,
            "crps_after": None, "fallback": fallback}


def _stack_log_mult(knot: Mapping, lsn: np.ndarray, x: np.ndarray, bounds) -> np.ndarray:
    """``log m`` per row. Only the features with a nonzero coefficient enter: a dropped (constant) column or its stored
    mean/sd that is not finite cannot poison the row (``NaN * 0 = NaN``). The unused columns are zeroed in place, so
    the product over the full vector -- and with it every finite result -- is unchanged."""
    coef = np.asarray(knot["coef"], dtype=np.float64)
    used = coef != 0.0
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        xs = (np.asarray(x, dtype=np.float64) - np.asarray(knot["x_mean"], dtype=np.float64)) / np.asarray(
            knot["x_sd"], dtype=np.float64)
    if not used.all():
        xs = np.where(used, xs, 0.0)
    lm = float(knot["a"]) + xs @ coef
    if float(knot["b"]) != 1.0:                    # b == 1: s_net does not enter (the identity stays exact for every row)
        lm = lm + (float(knot["b"]) - 1.0) * lsn
        # a non-finite s_net gives a non-finite multiplier (no fallback): +-inf must not be clipped to a bound
        lm = np.where(np.isfinite(lsn), lm, np.nan)
    return np.clip(lm, math.log(bounds[0]), math.log(bounds[1]))


def _fit_stack_cell(weights, mu, sigma, z, lsn, x, bounds) -> dict:
    """One cell: standardise x on these rows, then L-BFGS on the mean CRPS from the identity; returns the knot's numbers."""
    import torch

    n_feat = x.shape[1]
    mean, sd = x.mean(0), x.std(0)
    keep = sd > STACK_CONST_TOL * np.maximum(np.abs(mean), 1.0)
    sd_safe = np.where(keep, sd, 1.0)
    xs = (x - mean) / sd_safe
    lg = torch.as_tensor(D._np_log_weights(weights))
    mt, st = torch.as_tensor(mu), torch.as_tensor(sigma)
    zt, lt, xt = torch.as_tensor(z), torch.as_tensor(lsn), torch.as_tensor(xs[:, keep])
    lo, hi = math.log(bounds[0]), math.log(bounds[1])
    a = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.ones(1, dtype=torch.float64, requires_grad=True)
    c = torch.zeros(int(keep.sum()), dtype=torch.float64, requires_grad=True)

    def loss_of():
        m = torch.exp(torch.clamp(a + (b - 1.0) * lt + xt @ c, lo, hi)).unsqueeze(-1)
        return D.gmm_crps(lg, mt * m, st * m, zt).mean()

    with torch.no_grad():
        before = float(loss_of())
    from .training_runtime import fit_optimizer
    opt = fit_optimizer(torch.optim.LBFGS)([a, b, c], **STACK_LBFGS)

    def closure():
        opt.zero_grad()
        loss = loss_of()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        after = float(loss_of())
    coef = np.zeros(n_feat)
    coef[keep] = c.detach().numpy()
    out = {"a": float(a.detach()[0]), "b": float(b.detach()[0]), "coef": coef.tolist(), "x_mean": mean.tolist(),
           "x_sd": sd_safe.tolist(), "features_used": keep.tolist(), "crps_before": before, "crps_after": after,
           "fallback": None}
    if not (math.isfinite(after) and after <= before and math.isfinite(out["a"])
            and math.isfinite(out["b"]) and bool(np.isfinite(coef).all())):   # the identity is always admissible
        out.update(a=0.0, b=1.0, coef=[0.0] * n_feat, x_mean=[0.0] * n_feat, x_sd=[1.0] * n_feat, crps_after=before,
                   fallback="no_fit_gain")
    return out


def _stack_window(asof: np.ndarray, window_days: float) -> np.ndarray:
    """Rows of the last ``window_days`` days (measured back from the latest as-of of the rows)."""
    if asof.size == 0:
        return np.zeros(0, dtype=bool)
    return asof >= int(asof.max()) - int(round(float(window_days) * DAY_NS))


def _stack_cell(weights, mu, sigma, z, lsn, x, asof, d, h, n_feat, *, window_days, min_rows, bounds) -> dict:
    n = int(z.shape[0])
    win = _stack_window(asof, window_days)
    nw = int(win.sum())
    if nw < min_rows:
        return _stack_identity_knot(d, h, n, nw, n_feat, "too_few_rows")
    knot = {"d": int(d), "h": int(h), "n": n, "n_window": nw}
    knot.update(_fit_stack_cell(weights[win], mu[win], sigma[win], z[win], lsn[win], x[win], bounds))
    return knot


def _stack_crps(weights, mu, sigma, z, lsn, x, knot, bounds) -> np.ndarray:
    m = np.exp(_stack_log_mult(knot, lsn, x, bounds))[:, None]
    return D.gmm_crps_np(D._np_log_weights(weights), mu * m, sigma * m, z)


def fit_stack_loglinear(weights, mu, sigma, z, d, h, asof, x, label_avail, eval_dh, *, season: bool,
                        window_days: float = 365.0, min_rows: int = 200, bounds=(0.25, 4.0), check_blocks: int = 3,
                        fit_span=None, weights_version="protocol_weights_v1", data_version=None) -> dict:
    """Fit one ``stack_loglinear`` knot per (d, h) in ``eval_dh`` on the given (selection-slice) rows.

    weights/mu/sigma [N,K]: the network mixture in the evaluation z units; z [N] the realised z; d/h/asof [N]; x [N,F] the
    raw inputs (``stack_feature_matrix``); label_avail [N] the exit bar's availability (``stack_label_available``).  Final
    knots: the last ``window_days`` days of the rows (a cell with fewer than ``min_rows`` such rows keeps the identity,
    flagged).  ``check_blocks`` (>= 2): the forward check of the module docstring over ``fit_span`` (default: the rows'
    as-of range) -- per cell ``holdout_crps_before`` (network) / ``holdout_crps_after`` (stacked) on the score blocks."""
    min_rows = _fit_min_rows(min_rows)
    weights, mu, sigma, z = (np.asarray(a, dtype=np.float64) for a in (weights, mu, sigma, z))
    d, h = np.asarray(d), np.asarray(h)
    x = np.asarray(x, dtype=np.float64)
    asof, label_avail, eligible = _calibration_time_mask(asof, label_avail, fit_span, len(z))
    if asof is None or label_avail is None:
        raise CalibrationError("stack calibration requires decision timestamps and label availability")
    names = stack_feature_names(season)
    if x.ndim != 2 or x.shape[1] != len(names) or x.shape[0] != z.shape[0]:
        raise CalibrationError(f"stack inputs: x must be [N, {len(names)}] ({names}), got {x.shape}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (0 < lo <= 1.0 <= hi):
        raise CalibrationError(f"calibration.stack_mult_bounds must bracket 1: {bounds}")
    if int(check_blocks) < 2:
        raise CalibrationError("calibration.stack_check_blocks must be >= 2")
    window_days = float(window_days)
    if not (math.isfinite(window_days) and window_days > 0):
        raise CalibrationError(f"calibration.stack_window_days must be finite and > 0, got {window_days!r}")
    lsn = mixture_log_std(weights, mu, sigma)
    x_ok = np.isfinite(x).all(axis=1)              # one non-finite input would poison the cell's standardisation
    kw = dict(window_days=window_days, min_rows=min_rows, bounds=(lo, hi))
    t0, t1 = (int(fit_span[0]), int(fit_span[1])) if fit_span is not None else (
        (int(asof.min()), int(asof.max()) + 1) if asof.size else (0, 1))
    edges = [t0 + (t1 - t0) * j // int(check_blocks) for j in range(int(check_blocks) + 1)]
    knots = []
    for dd, hh in eval_dh:
        m = eligible & (d == int(dd)) & (h == int(hh)) & np.isfinite(z) & np.isfinite(lsn) & x_ok
        idx = np.flatnonzero(m)
        arr = (weights[idx], mu[idx], sigma[idx], z[idx], lsn[idx], x[idx])
        knot = _stack_cell(*arr, asof[idx], dd, hh, len(names), **kw)
        # forward check: fit on blocks <= j (labels available before the block end), score block j + 1
        cb, ca, folds = [], [], []
        for j in range(1, int(check_blocks)):
            end, nxt = edges[j], edges[j + 1]
            fit = (asof[idx] < end) & (label_avail[idx] < end)
            sc = (asof[idx] >= end) & (asof[idx] < nxt)
            if not sc.any():
                continue
            kf = _stack_cell(*(a[fit] for a in arr), asof[idx][fit], dd, hh, len(names), **kw)
            # a fold too small to fit is the identity by construction: scoring it would only pull the pooled
            # before/after difference towards zero, so it is listed but not scored
            scored = kf.get("fallback") != "too_few_rows"
            if scored:
                ws, ms, ss, zs, ls, xs_ = (a[sc] for a in arr)
                cb.append(D.gmm_crps_np(D._np_log_weights(ws), ms, ss, zs))
                ca.append(_stack_crps(ws, ms, ss, zs, ls, xs_, kf, (lo, hi)))
            folds.append({"fit_end": int(end), "score_end": int(nxt), "n_fit": int(fit.sum()), "n_score": int(sc.sum()),
                          "fallback": kf.get("fallback"), "scored": scored})
        knot["check_folds"] = folds
        knot["n_check"] = int(sum(f["n_score"] for f in folds if f["scored"]))
        knot["holdout_crps_before"] = float(np.concatenate(cb).mean()) if cb else None
        knot["holdout_crps_after"] = float(np.concatenate(ca).mean()) if ca else None
        knots.append(knot)
    return {"method": STACK, "knots": knots, "bounds": [lo, hi], "weights_version": weights_version, "fit_span": fit_span,
            "data_version": data_version,
            "stack": {"features": names, "season": bool(season), "window_days": float(window_days), "min_rows": int(min_rows),
                      "check_blocks": int(check_blocks), "space": "protocol_z", "applies_to": "loc_and_scale",
                      "form": "log m = clip(a + (b - 1) log s_net + coef . (x - x_mean) / x_sd, log bounds)"}}


def stack_multiplier_array(cal: Mapping, d, h, x, log_snet) -> np.ndarray:
    """Per-row multiplier ``m`` of a ``stack_loglinear`` calibration (exact (d, h) knots only; another cell is refused)."""
    d, h = np.asarray(d), np.asarray(h)
    x = np.asarray(x, dtype=np.float64)
    lsn = np.asarray(log_snet, dtype=np.float64)
    if d.ndim != 1 or h.shape != d.shape or lsn.shape != d.shape:
        raise CalibrationError(f"stack inputs: d, h and log s_net must be [N] alike, got {d.shape}, {h.shape}, {lsn.shape}")
    names = cal["stack"]["features"]
    if x.ndim != 2 or x.shape != (d.shape[0], len(names)):
        raise CalibrationError(f"stack inputs: x must be [N, {len(names)}] ({names}), got {x.shape}")
    by = {(int(k["d"]), int(k["h"])): k for k in cal["knots"]}
    bounds = cal["bounds"]
    out = np.ones(d.shape[0], dtype=np.float64)
    for dd, hh in {(int(a), int(b)) for a, b in zip(d, h)}:
        if (dd, hh) not in by:
            raise CalibrationError(f"stack_loglinear has no knot for (d, h) = ({dd}, {hh})")
        r = (d == dd) & (h == hh)
        out[r] = np.exp(_stack_log_mult(by[(dd, hh)], lsn[r], x[r], bounds))
    return out


def sparse_interval_scales(conformal, base, horizons):
    """Predictive-width factors for exact cells with an unfitted PIT map and a supported scale estimate."""
    if not horizons or not base:
        return []
    prior = base.get("fit", {}).get("support_shrink", 0.)
    if prior <= 0.:
        return []
    support = {(k["d"], k["h"]): k.get("support_blocks", 0) for k in base["knots"] if not k.get("fallback")}
    records = []
    for knot in conformal["knots"]:
        d, h = knot["d"], knot["h"]
        blocks = support.get((d, h), 0)
        if h in horizons and blocks > 0 and knot.get("fallback") == "too_few_rows" and not knot["accepted"]:
            factor = float(special.stdtrit(blocks + prior, .9) / special.ndtri(.9))
            if not math.isfinite(factor) or factor <= 0.:
                raise CalibrationError("non-finite predictive interval factor")
            # "center": "mean": widen about the mixture mean (E[r] and a loc_shrink are kept). Records without it (earlier
            # documents) dilate the whole law, loc included, exactly as before.
            records.append({"d": d, "h": h, "blocks": blocks, "prior_blocks": prior, "factor": factor, "center": "mean"})
    return records


def _sparse_interval_factors(cal: Mapping, d: np.ndarray, h: np.ndarray, groups,
                             centered: np.ndarray | None = None) -> np.ndarray | None:
    """Per-row width factors of ``conformal.sparse_interval_scales`` (None when no row has one). With calendar groups a
    row takes the records of its own group's calibration (a group's accepted PIT map is never widened by the pooled
    record); rows outside every fitted group take the pooled records."""
    def records_of(c):
        return (c.get("conformal") or {}).get("sparse_interval_scales") or []

    def fill(out, rows, recs):
        for cell in recs:
            factor = float(cell["factor"])
            if not math.isfinite(factor) or factor <= 0.:
                raise CalibrationError("predictive interval factor must be finite and positive")
            sel = rows & (d == cell["d"]) & (h == cell["h"])
            out[sel] = factor
            if centered is not None:
                centered[sel] = cell.get("center") == "mean"

    grouped = groups is not None and cal.get("group_by") in MONDRIAN_GROUPS and cal.get("groups")
    if not records_of(cal) and not (grouped and any(records_of(s) for s in cal["groups"].values())):
        return None
    factors = np.ones(d.shape, dtype=np.float64)
    pooled_rows = np.ones(d.shape, dtype=bool)
    if grouped:
        g_arr = _calendar_groups(groups).reshape(-1)
        if g_arr.shape != d.shape:
            raise CalibrationError("sparse interval groups must match row count")
        for g, sub_cal in cal["groups"].items():
            mg = g_arr == str(g)
            if mg.any():
                pooled_rows &= ~mg
                fill(factors, mg, records_of(sub_cal))
    fill(factors, pooled_rows, records_of(cal))
    return factors


def apply_calibration(dist_params: Mapping, method: str, params: Mapping) -> CalibratedMixture:
    """Apply a calibration to raw mixtures: the single entry used by ``evaluate`` and by the API path.

    ``dist_params``: ``weights [N,K]`` (probabilities), ``loc [N,K]``, ``scale [N,K]`` (any common space) and ``d``, ``h``
    ``[N]``.  ``method``: ``none`` | ``sigma_scale`` | ``conformal_quantile`` | ``stack_loglinear``; ``params``: the artifact's
    calibration dict (the primary one, or a dict carrying ``method`` in its ``alternatives``).  sigma_scale multiplies the
    scales by the (d, h) multiplier (the conformal base multiplier is applied the same way); conformal additionally attaches
    the per-row PIT map, so the returned object's CDF is ``g o F``.  stack_loglinear multiplies loc AND scale by the per-row
    multiplier and needs ``dist_params["stack_x"] [N,F]`` (``stack_feature_matrix``) and, when the given mixture is not in
    the evaluation z units, ``dist_params["stack_log_snet"] [N]`` (log total std of the mixture in those units; default:
    computed from the given mixture); without ``stack_x`` it is refused."""
    if method not in METHODS:
        raise CalibrationError(f"unknown calibration method {method!r} (known: {METHODS})")
    w, loc, scale = (np.asarray(dist_params[k], dtype=np.float64) for k in ("weights", "loc", "scale"))
    if method == "none":
        return CalibratedMixture(w, loc, scale)
    cal = select_calibration(params, method)
    d, h = np.asarray(dist_params["d"]), np.asarray(dist_params["h"])
    if method == STACK:
        if dist_params.get("stack_x") is None:
            raise CalibrationError("stack_loglinear needs the per-row stack inputs (dist_params['stack_x'], "
                                   "calibration.stack_feature_matrix); this caller does not provide them")
        lsn = dist_params.get("stack_log_snet")
        lsn = mixture_log_std(w, loc, scale) if lsn is None else np.asarray(lsn, dtype=np.float64)
        m = stack_multiplier_array(cal, d, h, dist_params["stack_x"], lsn)[:, None]
        return CalibratedMixture(w, loc * m, scale * m)
    groups = dist_params.get("groups")
    if cal.get("group_by") in MONDRIAN_GROUPS and cal.get("groups") and groups is None:
        # fail closed like the stack and flat-return inputs: never serve the pooled law in place of a group's own
        raise CalibrationError("calendar-grouped calibration requires the per-row groups (dist_params['groups'], "
                               "calibration.row_calendar_groups)")
    mult = sigma_multiplier_array(cal, d, h, groups=groups)
    preserve = method == CONFORMAL and cal["conformal"].get("zero_anchor") == "forecast_cdf"
    loc = loc * mult[:, None] if preserve else apply_loc_scale_array(w, loc, cal, d, h, groups=groups)
    scale = scale * mult[:, None]
    if method == "sigma_scale":
        return CalibratedMixture(w, loc, scale)
    uk, G = conformal_maps_array(cal, d, h, groups=groups)
    cs = cal["conformal"]
    centered = np.zeros(d.shape, dtype=bool)
    factors = _sparse_interval_factors(cal, d, h, groups, centered)
    if factors is not None:
        # A positive dilation of the entire return law keeps its probability
        # of either sign. Do not interpolate a support count to unseen queries.
        # It multiplies loc too: at few support blocks (df = B + kappa) E[r] grows with the factor (1.47 at df 2),
        # which also undoes part of a loc_shrink on those cells.
        # Records fitted with "center": "mean" widen about the mixture mean instead, so E[r] is unchanged.
        with np.errstate(over="ignore", invalid="ignore"):
            if centered.any() and not preserve:
                zmean = _mixture_center(w, loc)
                f = factors[:, None]
                loc = np.where(centered[:, None], zmean + (loc - zmean) * f, loc * f)
            else:
                loc = loc * factors[:, None]
            scale = scale * factors[:, None]
        if np.any((factors[:, None] != 1.) & (w > 0.) & (~np.isfinite(loc) | ~np.isfinite(scale))):
            raise CalibrationError("scaled predictive interval is outside the representable range")
    local = (cs.get("flat_return_span") or {}).get("local") and not preserve
    delayed = (cs.get("flat_return_span") or {}).get("delayed") and not preserve
    if local or delayed:
        original = G
        continuous = bool(cs["flat_return_span"].get("continuous"))
    if cs.get("flat_return_span"):
        from .flat_return import adjusted_map
        if "flat_rates" not in dist_params:
            raise CalibrationError("one-bar flat-return calibration requires the as-of flat rates")
        rates = dist_params["flat_rates"]
        if cs["flat_return_span"].get("immediate_only"):
            rates = np.where(d == 0, rates, 0.)
        if cs["flat_return_span"].get("residual"):
            from .flat_return import residual_flat_map
            idx = np.flatnonzero(h == 1)
            if idx.size:
                rates = np.asarray(rates)
                if rates.shape != h.shape:
                    raise CalibrationError("flat rates must align with forecast queries")
                p0 = _pit_base_probability(D._np_log_weights(w[idx]), loc[idx], scale[idx],
                                           np.zeros(len(idx)), survival=False)
                G = G.copy()
                G[idx] = residual_flat_map(uk, G[idx], p0, rates[idx])
        else:
            G = adjusted_map(G, rates, h)
    if preserve:
        p0 = _pit_base_probability(D._np_log_weights(w), loc, scale, np.zeros(len(w)), survival=False)
        G = _fix_zero_knots(uk, G, p0)
    tilt = cs.get("direction_tilt")
    if tilt or local:
        idx = np.flatnonzero((d == 0) & (h == 1))
        if idx.size:
            p0 = _pit_base_probability(D._np_log_weights(w[idx]), loc[idx], scale[idx], np.zeros(len(idx)), survival=False)
            G = G.copy()
            if tilt:
                G[idx] = _direction_tilt(uk, G[idx], p0, tilt)
            if local:
                from .flat_return import local_map
                G[idx] = local_map(uk, original[idx], p0, np.asarray(rates)[idx],
                                   directional=G[idx] if tilt else None, continuous=continuous)
    if delayed:
        # Change only the density around zero. Anchor the CDF at zero to the
        # previous calibrated law so delayed sign probabilities are preserved.
        idx = np.flatnonzero((d == 1) & (h == 1) & (np.asarray(rates) > 0.))
        if idx.size:
            from .flat_return import local_map
            p0 = _pit_base_probability(D._np_log_weights(w[idx]), loc[idx], scale[idx], np.zeros(len(idx)), survival=False)
            if G is original:
                G = G.copy()
            G[idx] = local_map(uk, original[idx], p0, np.asarray(rates)[idx], directional=G[idx],
                               continuous=continuous)
    if cs.get("peer_reversal") and not preserve:
        idx = np.flatnonzero((d == 0) & (h == 1))
        if idx.size:
            signal = np.asarray(dist_params.get("peer_reversal"), dtype=np.float64)
            if signal.shape != d.shape or not np.isfinite(signal[idx]).all() or np.any(np.abs(signal[idx]) > 1.):
                raise CalibrationError("peer reversal requires an aligned as-of signal in [-1,1]")
            # Tilt the final law, including the flat-return adjustment. Secant
            # slopes scale by 1 - .1*x*(1-G_i-G_j), hence stay within 10%.
            G = G.copy()
            G[idx] = _peer_tilt(G[idx], signal[idx])
    if cs.get("recent_interval"):
        idx = np.flatnonzero((d == 0) & (h == 1))
        if idx.size:
            from .recent_interval import recent_map
            current = CalibratedMixture(w[idx], loc[idx], scale[idx], uk, G[idx])
            G = G.copy()
            G[idx] = recent_map(current, idx, len(d), dist_params.get("recent_interval"))
    return CalibratedMixture(w, loc, scale, uk, G, n_grid=cs["integration_points"], n_sigmas=cs["integration_sigmas"])


# --------------------------------------------------------------------------------------------------
# the evaluation weight table
# --------------------------------------------------------------------------------------------------
def _parse_cell_key(k: str) -> tuple[int, int]:
    s = str(k).lower().replace("d", "").replace("h", " ").replace("_", " ").replace(",", " ").replace("/", " ")
    parts = s.split()
    if len(parts) != 2:
        raise ValueError(f"cannot parse (d,h) cell key {k!r}")
    return int(parts[0]), int(parts[1])


class ProtocolWeights:
    """Weights ``w[(panel, d, h)]``.  The balanced score renormalises over the cells actually present."""

    def __init__(self, table: Mapping[tuple[str, int, int], float], version: str = "protocol_weights_v1"):
        self.table = {(str(p), int(d), int(h)): float(w) for (p, d, h), w in table.items()}
        self.version = version
        if any(not math.isfinite(w) or w < 0 for w in self.table.values()):
            raise ValueError("nonfinite or negative protocol weight")

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def load(cls, path_or_obj) -> "ProtocolWeights":
        if isinstance(path_or_obj, (str, Path)):
            if str(path_or_obj) == EQUAL_EVAL_DH and not Path(path_or_obj).exists():
                return EqualEvalWeights()
            if str(path_or_obj) == EQUAL_EVAL_DH_D0H1 and not Path(path_or_obj).exists():
                return EqualEvalWeightsD0H1()
            if str(path_or_obj) == EQUAL_ALL_DH and not Path(path_or_obj).exists():
                return EqualAllWeights()        # the name of the built-in rule table instead of a file (scripts' --weights)
            obj = json.loads(Path(path_or_obj).read_text(encoding="utf-8"))
        else:
            obj = path_or_obj
        return cls.from_obj(obj)

    @classmethod
    def from_obj(cls, obj: Mapping) -> "ProtocolWeights":
        version = str(obj.get("version", obj.get("weights_version", "protocol_weights_v1")))
        table: dict = {}

        def add(panel, d, h, w):
            table[(str(panel), int(d), int(h))] = table.get((str(panel), int(d), int(h)), 0.0) + float(w)

        if isinstance(obj.get("effective_weights"), Mapping):
            # configs/protocol_weights.json (P0): "panel|d|h" -> effective weight (panel weight x cell weight)
            for key, w in obj["effective_weights"].items():
                panel, d, h = str(key).split("|")
                add(panel, int(d), int(h), w)
        elif isinstance(obj.get("primary_cells"), Mapping) and isinstance(obj.get("panel_weights"), Mapping):
            # the evaluation protocol rule: panels equal, primary cells equal within a panel
            for panel, cells in obj["primary_cells"].items():
                pw = float(obj["panel_weights"].get(panel, 0.0))
                for c in cells:
                    add(panel, c[0], c[1], pw / len(cells))
        elif isinstance(obj.get("weights"), list):
            for e in obj["weights"]:
                add(e["panel"], e["d"], e["h"], e.get("w", e.get("weight")))
        elif isinstance(obj.get("cells"), Mapping):
            for panel, cells in obj["cells"].items():
                if isinstance(cells, Mapping):
                    for key, w in cells.items():
                        d, h = _parse_cell_key(key)
                        add(panel, d, h, w)
                else:  # list of {d,h,w}
                    for e in cells:
                        add(panel, e["d"], e["h"], e.get("w", e.get("weight")))
        elif isinstance(obj.get("panels"), Mapping):
            pw = obj.get("panel_weights", {})
            for panel, spec in obj["panels"].items():
                pweight = float(spec.get("weight", pw.get(panel, 1.0))) if isinstance(spec, Mapping) else 1.0
                cells = spec.get("cells", spec) if isinstance(spec, Mapping) else spec
                if isinstance(cells, Mapping):
                    for key, w in cells.items():
                        if key == "weight":
                            continue
                        d, h = _parse_cell_key(key)
                        add(panel, d, h, pweight * float(w))
                else:
                    for e in cells:
                        if isinstance(e, Mapping):
                            add(panel, e["d"], e["h"], pweight * float(e.get("w", e.get("weight", 1.0))))
                        else:
                            add(panel, e[0], e[1], pweight * (float(e[2]) if len(e) > 2 else 1.0))
        else:
            # {panel: {"d,h": w}}
            for panel, cells in obj.items():
                if isinstance(cells, Mapping) and panel not in ("version", "weights_version", "schema_version"):
                    for key, w in cells.items():
                        d, h = _parse_cell_key(key)
                        add(panel, d, h, w)
        if not table:
            raise ValueError("protocol weights table is empty / unrecognised format")
        return cls(table, version)

    # -- use ------------------------------------------------------------------------------------
    def weight(self, panel: str, d: int, h: int) -> float:
        return self.table.get((str(panel), int(d), int(h)), 0.0)

    def cells(self, panel: str) -> list[tuple[int, int]]:
        return sorted((d, h) for (p, d, h), w in self.table.items() if p == str(panel) and w > 0)

    def balanced(self, per_cell: Mapping[tuple[str, int, int], float]) -> float:
        """sum w*value / sum w over cells with w>0 present in ``per_cell`` (finite values only)."""
        num = den = 0.0
        for key, v in per_cell.items():
            w = self.weight(key[0], key[1], key[2])
            if w > 0 and v is not None and np.isfinite(v):
                num += w * float(v)
                den += w
        if den <= 0:
            return float("nan")
        return num / den

    def balanced_single_panel(self, panel: str, per_dh: Mapping[tuple[int, int], float]) -> float:
        return self.balanced({(panel, d, h): v for (d, h), v in per_dh.items()})


EQUAL_EVAL_DH = "equal_eval_dh"      # calibration.weights_version of the built-in rule table (no file)
EQUAL_EVAL_DH_D0H1 = "equal_eval_dh_d0h1"   # the same rule with the (0, 1) cell weighted too (opt-in)
EQUAL_ALL_DH = "equal_all_supported_dh"     # every cell of the evaluation grid at weight 1 (opt-in)
PRIMARY_DELAY = 1                    # the evaluation protocol: the primary cells of every panel are its d = 1 cells


def equal_eval_dh_cells(eval_dh) -> list[tuple[int, int]]:
    """The primary cells of an evaluation grid under the rule of ``equal_eval_dh``: its ``d = 1`` cells (sorted, distinct)."""
    return sorted({(int(d), int(h)) for d, h in eval_dh if int(d) == PRIMARY_DELAY})


class EqualEvalWeights(ProtocolWeights):
    """The built-in evaluation table ``calibration.weights_version = "equal_eval_dh"``: for ANY
    panel name, equal weights over the ``d = 1`` cells of the run's evaluation grid ``data.eval_dh`` and weight 0 on every
    other cell (still reported).  That is the structure of the three hand-written tables -- ``protocol_weights.json``
    (P-GLOBAL: d = 1, h in {1, 5, 21}; P-C1h: d = 1, h in {1, 4, 24}) and ``protocol_weights_m15.json`` (P-C15m: d = 1,
    h in {4, 16, 96}): "panels equal, primary cells equal, the primary cells are the d = 1 cells of the grid" -- so on
    those panels' grids the balanced score is the files' score (the scorer renormalises over the cells present; test), and
    a new bar size / panel name / grid needs no file.  The weight depends on ``d`` alone (1.0 for ``d = 1``, else 0.0), so
    it is defined for every panel and every horizon.  ``bind(panel, eval_dh)`` records a panel's grid (``table`` then lists
    its cells, ``cells(panel)`` its primary cells -- empty when the grid has no ``d = 1`` cell, which the trainer refuses
    before the first step); for a panel that was not bound ``cells`` returns the marker ``[(1, 0)]`` ("every d = 1 cell":
    the rule covers it, its grid is not known here).  ``ProtocolWeights.load("equal_eval_dh")`` returns this table, so a
    script that takes a weight FILE (``score.py --weights``) takes the rule by its name.  Existing weight files and
    versions are not touched."""

    def __init__(self):
        super().__init__({}, EQUAL_EVAL_DH)
        self._bound: set = set()

    def bind(self, panel: str, eval_dh) -> "EqualEvalWeights":
        panel = str(panel)
        for key in [k for k in self.table if k[0] == panel]:
            del self.table[key]
        for d, h in eval_dh:
            self.table[(panel, int(d), int(h))] = self.weight(panel, d, h)
        self._bound.add(panel)
        return self

    def weight(self, panel: str, d: int, h: int) -> float:
        return 1.0 if int(d) == PRIMARY_DELAY else 0.0

    def balanced(self, per_cell: Mapping[tuple[str, int, int], float]) -> float:
        """Panels equal, primary cells equal: the mean over panels of each panel's mean over its finite ``d = 1`` cells.
        A per-cell weight of 1 alone would weight a panel by its number of primary cells (or of finite ones). One panel
        reads exactly as before (the inherited renormalised sum)."""
        by_panel: dict[str, dict] = {}
        for key, v in per_cell.items():
            by_panel.setdefault(str(key[0]), {})[key] = v
        if len(by_panel) <= 1:
            return super().balanced(per_cell)
        means = [super(EqualEvalWeights, self).balanced(cells) for cells in by_panel.values()]
        means = [m for m in means if math.isfinite(m)]
        if not means:
            return float("nan")
        return sum(means) / len(means)

    def cells(self, panel: str) -> list[tuple[int, int]]:
        if str(panel) not in self._bound:
            return [(PRIMARY_DELAY, 0)]
        return super().cells(panel)
class EqualAllWeights(EqualEvalWeights):
    """``calibration.weights_version = "equal_all_supported_dh"`` (opt-in): every (d, h) cell of the run's evaluation
    grid at the same weight -- the d = 0 cells beyond (0, 1) included, so no standard cell is invisible to checkpoint
    selection. The legacy tables stay the historical benchmark."""

    def __init__(self):
        super().__init__()
        self.version = EQUAL_ALL_DH
        self.incomplete: dict = {}
        self.unknown: list = []

    def bind(self, panel: str, eval_dh) -> "EqualAllWeights":
        """Record a panel's exact grid at weight 1 (atomic; a repeated bind of the same grid is a no-op, a new grid
        replaces the old one). Empty grids, d < 0, h < 1, fractional or duplicate cells are refused (V4-B08)."""
        panel = str(panel)
        cells = []
        for d, h in eval_dh:
            if (isinstance(d, bool) or isinstance(h, bool) or int(d) != d or int(h) != h or int(d) < 0
                    or int(h) < 1):
                raise ValueError(f"invalid grid cell ({d}, {h}): integer d >= 0, h >= 1 required")
            cells.append((int(d), int(h)))
        if not cells or len(set(cells)) != len(cells):
            raise ValueError("an evaluation grid must be nonempty without duplicate cells")
        for key in [k for k in self.table if k[0] == panel]:
            del self.table[key]
        for d, h in cells:
            self.table[(panel, d, h)] = 1.0
        self._bound.add(panel)
        return self

    def weight(self, panel: str, d: int, h: int) -> float:
        """1 on every cell of a bound panel's grid; 0 off the grid and on unbound panels (diagnostics only)."""
        return 1.0 if (str(panel), int(d), int(h)) in self.table else 0.0

    def balanced(self, per_cell: Mapping[tuple[str, int, int], float]) -> float:
        """Fail-closed: panels equal, every grid cell equal. A bound panel missing a grid cell (absent or non-finite)
        makes the score NaN and is listed in ``self.incomplete`` -- no silent renormalisation over the cells that
        happen to be present; cells off the grid are ignored."""
        return self._balanced(per_cell, self._bound)

    def balanced_single_panel(self, panel: str, per_dh: Mapping[tuple[int, int], float]) -> float:
        """Require the entire requested grid, independently of other bound panels."""
        panel = str(panel)
        return self._balanced({(panel, d, h): v for (d, h), v in per_dh.items()}, self._bound & {panel})

    def _balanced(self, per_cell, panels):
        self.incomplete = {}
        self.unknown = sorted({str(k[0]) for k in per_cell} - panels)
        if not panels:
            self.incomplete = {"*": "no panel bound to its evaluation grid"}
            return float("nan")
        by_panel: dict[str, list] = {}
        for key, v in per_cell.items():
            if v is not None and self.weight(key[0], key[1], key[2]) > 0:
                by_panel.setdefault(str(key[0]), []).append((tuple(key), float(v)))
        for panel in panels:
            want = {k for k in self.table if k[0] == panel}
            have = {k for k, v in by_panel.get(panel, []) if math.isfinite(v)}
            if want - have:
                self.incomplete[panel] = sorted(want - have)
        if self.incomplete or not by_panel:
            return float("nan")
        means = [sum(v for _, v in cells) / len(cells) for cells in by_panel.values()]
        return sum(means) / len(means)

    def cells(self, panel: str) -> list[tuple[int, int]]:
        if str(panel) not in self._bound:
            raise ValueError(f"equal_all_supported_dh needs panel {panel!r} bound to its evaluation grid")
        return super().cells(panel)


def panel_selection_weights(panel, eval_dh, version, *, legacy=False):
    """Resolve the same named selection rules for the facade and integrations.

    Legacy panel tables keep their normalized weights (part of checkpoint
    identity). The two explicit grid rules need the trainer's actual classes,
    including strict missing-cell handling for equal_all_supported_dh.
    """
    if not legacy:
        if version == EQUAL_EVAL_DH_D0H1:
            return EqualEvalWeightsD0H1().bind(panel, eval_dh)
        if version == EQUAL_ALL_DH:
            return EqualAllWeights().bind(panel, eval_dh)
    cells = [(int(d), int(h)) for d, h in eval_dh]
    primary = [c for c in cells if c[0] == PRIMARY_DELAY] or cells
    return ProtocolWeights({(panel, d, h): 1.0 / len(primary) for d, h in primary}, version=version)


class EqualEvalWeightsD0H1(EqualEvalWeights):
    """``calibration.weights_version = "equal_eval_dh_d0h1"`` (opt-in): the ``equal_eval_dh`` rule plus the trained
    immediate cell ``(d, h) = (0, 1)`` at the same weight. Under the legacy rule that cell is trained but weighs 0 in
    checkpoint selection (an objective / selection mismatch); this table scores what is trained."""

    def __init__(self):
        super().__init__()
        self.version = EQUAL_EVAL_DH_D0H1

    def weight(self, panel: str, d: int, h: int) -> float:
        return 1.0 if int(d) == PRIMARY_DELAY or (int(d), int(h)) == (0, 1) else 0.0


