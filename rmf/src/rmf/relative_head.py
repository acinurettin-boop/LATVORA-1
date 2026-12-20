"""Relative location head: a learned, post-calibration shift of each row's whole return law from its series' recent
market-adjusted move relative to the cohort issued at the same time (short-horizon cross-sectional reversal/momentum).

Inputs (:func:`relative_innovations`, as of each bar close, from close prices only):
- the leave-one-out market change of every series (mean of the other series' log changes, >= ``min_peers`` peers);
- a shrunk market beta and the own / market volatilities from rolling ``window``-bar sums lagged ``lag`` bars;
- for spans 1, 3 and 6 bars: ``tanh((own change - beta * market change) / (sqrt(span) * own vol))``;
- centred over the series that are usable at the same bar (>= ``min_count``; otherwise the row's input is zero).

The head (:func:`fit_relative_head`) has one coefficient per span, ``theta`` (bps per unit input). It shifts the row's
law by ``delta = log1p(x @ theta / 1e4)`` in log-return space: every component location moves by ``delta`` (z-space:
``delta / scale``), weights, scales and the PIT map are unchanged, so the CDF, quantiles, moments, probabilities and
NLL stay one coherent law. ``theta`` minimises a smoothed pinball loss of the simple-return quantiles of the given
(calibrated) law at ``levels`` against the realised simple return, equal weight per decision time, ridge 1e-4.

Admission guard: ``theta`` is first fitted on the earlier ``1 - holdout`` of the decision times and kept only if it
lowers the exact pinball loss on the later ``holdout`` share; the admitted head is then refitted on every row. A
refused head has ``theta = 0`` (identity). Evidence: ````.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .quantile_calibration import CalibrationError

RELATIVE_HEAD_SCHEMA = "latvora-relative-head/v1"
SPANS = (1, 3, 6)
DEFAULT_LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
MIN_HEAD_ROWS = 500
RIDGE = 1e-4
SMOOTH_BPS = 0.02
BOUND_BPS = 100.0


def _rolling(x: np.ndarray, window: int, lag: int) -> np.ndarray:
    """Trailing ``window``-row sums, shifted down by ``lag`` rows; NaN until a full window exists."""
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), x]), axis=0)
    out = np.full(x.shape, np.nan)
    if x.shape[0] >= window:
        out[window - 1:] = c[window:] - c[:-window]
    if lag:
        out = np.vstack([np.full((lag,) + x.shape[1:], np.nan), out[:-lag]])
    return out


def _span_sum(x: np.ndarray, span: int) -> np.ndarray:
    """Trailing ``span``-row sums (NaN propagates)."""
    out = x.copy()
    for k in range(1, span):
        out[k:] = out[k:] + x[:-k]
        out[:k] = np.nan
    return out


def relative_innovations(log_close, *, window: int = 252, lag: int = 6, min_peers: int = 8,
                         min_count: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """``log_close [T, N]`` (bar-aligned, NaN when a bar is missing) -> ``(x [T, N, 3], valid [T, N])``.

    Row t uses closes up to and including bar t only. ``x`` is centred over the valid series of bar t and is zero where
    ``valid`` is false."""
    lc = np.asarray(log_close, dtype=np.float64)
    if lc.ndim != 2 or lc.shape[1] < 2:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "log_close must be a [bars, series] matrix")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (window, min_peers, min_count)) \
            or isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "window, lag and counts must be positive integers")
    target = np.vstack([np.full((1, lc.shape[1]), np.nan), np.diff(lc, axis=0)])
    known = np.isfinite(target)
    peers = known.sum(axis=1, keepdims=True) - known
    total = np.nansum(target, axis=1, keepdims=True) - np.where(known, target, 0.)
    market = np.divide(total, peers, out=np.full_like(total, np.nan), where=peers >= min_peers)
    within = known & np.isfinite(market)
    tw, mw = np.where(within, target, 0.), np.where(within, market, 0.)
    n = _rolling(within.astype(float), window, lag)
    q = _rolling(mw ** 2, window, lag)
    cross = _rolling(tw * mw, window, lag)
    pen = 24.0 * q / np.maximum(n, 1.)
    beta = np.divide(cross + pen, q + pen, out=np.ones_like(q), where=q > 0)
    up = _rolling((within & (market > 0.)).astype(float), window, lag)
    down = _rolling((within & (market < 0.)).astype(float), window, lag)
    own_vol = np.sqrt(_rolling(tw ** 2, window, lag) / np.maximum(n, 1.))
    mkt_vol = np.sqrt(q / np.maximum(n, 1.))
    recent = _span_sum(within.astype(float), max(SPANS)) == max(SPANS)
    ok = recent & (n >= min(180, window)) & (up >= min(40, window)) & (down >= min(40, window)) \
        & (own_vol > 0.) & (mkt_vol > 0.)
    cols = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for span in SPANS:
            cols.append(np.tanh((_span_sum(target, span) - beta * _span_sum(market, span)) / (math.sqrt(span) * own_vol)))
    x = np.stack(cols, axis=-1)
    ok &= np.isfinite(x).all(-1)
    x = np.where(ok[..., None], x, 0.)
    count = ok.sum(axis=1, keepdims=True)
    valid = ok & (count >= min_count)
    mean = x.sum(axis=1, keepdims=True) / np.maximum(count, 1)[..., None]
    return np.where(valid[..., None], x - mean, 0.), valid


def _canonical(document: Mapping) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _loss(theta, x, gross, residual, weight, levels):
    error = residual - gross * (x @ theta)[:, None]
    smooth = np.hypot(error, SMOOTH_BPS)
    score = (levels - .5) * error + .5 * smooth
    derivative = (levels - .5) + .5 * error / smooth
    gradient = -x.T @ (weight * np.mean(derivative * gross, axis=1))
    return weight @ score.mean(axis=1) + RIDGE * (theta @ theta), gradient + 2 * RIDGE * theta


def _fit_theta(x, quantiles, y, times, levels) -> np.ndarray:
    from scipy.optimize import minimize
    gross = np.exp(quantiles)
    residual = 1e4 * (np.expm1(y)[:, None] - np.expm1(quantiles))
    _, group, size = np.unique(times, return_inverse=True, return_counts=True)
    args = x, gross, residual, 1.0 / (len(size) * size[group]), levels
    zero = np.zeros(x.shape[1])
    opt = minimize(_loss, zero, args=args, jac=True, method="L-BFGS-B", bounds=[(-BOUND_BPS, BOUND_BPS)] * len(zero),
                   options=dict(ftol=1e-15, gtol=1e-9, maxiter=500, maxls=60))
    projected = opt.x - np.clip(opt.x - opt.jac, -BOUND_BPS, BOUND_BPS)
    if not np.isfinite(opt.fun) or np.max(np.abs(projected)) > 1e-6:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", f"relative head fit did not converge: {opt.message}")
    return opt.x


def _pinball_rows(levels, quantiles, delta, y) -> np.ndarray:
    e = 1e4 * (np.expm1(y)[:, None] - np.expm1(quantiles + delta[:, None]))
    return np.maximum(levels * e, (levels - 1.0) * e).mean(1)


@dataclass(frozen=True)
class RelativeLocationHead:
    """A fitted head. ``theta`` (bps per unit input, one per span), ``admitted`` (``False``: identity), the rows and
    decision times it was fitted on and the held-out check (exact pinball, bps). ``revision`` = SHA-256 of the body."""
    theta: tuple[float, ...]
    levels: tuple[float, ...]
    admitted: bool
    rows: int
    times: int
    check_pinball_none_bps: float
    check_pinball_head_bps: float
    revision: str = field(init=False)

    def __post_init__(self) -> None:
        if (len(self.theta) != len(SPANS) or any(not math.isfinite(float(v)) or abs(float(v)) > BOUND_BPS
                                                for v in self.theta)
                or not isinstance(self.admitted, bool) or (not self.admitted and any(self.theta))
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (self.rows, self.times))
                or not self.levels or any(not 0.0 < float(v) < 1.0 for v in self.levels)
                or any(not math.isfinite(float(v)) for v in (self.check_pinball_none_bps, self.check_pinball_head_bps))):
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "relative head is malformed")
        object.__setattr__(self, "revision", _canonical(self._body()))

    def _body(self) -> dict:
        return {"schema_version": RELATIVE_HEAD_SCHEMA, "spans": list(SPANS), "theta": list(self.theta),
                "levels": list(self.levels), "admitted": self.admitted, "rows": self.rows, "times": self.times,
                "check_pinball_none_bps": self.check_pinball_none_bps,
                "check_pinball_head_bps": self.check_pinball_head_bps}

    def as_document(self) -> dict:
        return {**self._body(), "revision": self.revision}

    @classmethod
    def from_document(cls, document) -> "RelativeLocationHead":
        if not isinstance(document, Mapping) or document.get("schema_version") != RELATIVE_HEAD_SCHEMA:
            raise CalibrationError("CALIBRATION_METHOD_UNSUPPORTED", "not a relative head document")
        body = {k: v for k, v in document.items() if k != "revision"}
        try:
            if _canonical(body) != document.get("revision"):
                raise CalibrationError("CALIBRATION_HASH_MISMATCH", "relative head content was altered")
            if list(document["spans"]) != list(SPANS) or not isinstance(document["admitted"], bool):
                raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "relative head is malformed")
            head = cls(theta=tuple(float(v) for v in document["theta"]),
                       levels=tuple(float(v) for v in document["levels"]), admitted=document["admitted"],
                       rows=document["rows"], times=document["times"],
                       check_pinball_none_bps=float(document["check_pinball_none_bps"]),
                       check_pinball_head_bps=float(document["check_pinball_head_bps"]))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            if isinstance(exc, CalibrationError):
                raise
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "relative head is malformed") from exc
        if head.revision != document["revision"]:
            raise CalibrationError("CALIBRATION_HASH_MISMATCH", "relative head content was altered")
        return head

    def shift(self, x) -> np.ndarray:
        """``x [n, 3]`` -> log-return shift ``[n]`` (zero for a refused head or a zero input)."""
        xa = np.asarray(x, dtype=np.float64)
        if xa.ndim != 2 or xa.shape[1] != len(SPANS) or not np.isfinite(xa).all():
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "x must be finite [rows, 3]")
        return np.log1p(xa @ np.asarray(self.theta) / 1e4)

    def apply(self, law, x, scale=1.0):
        """Shift a ``CalibratedMixture`` or a ``PITPool`` of them. ``scale`` [n] (or scalar): log return per unit of the
        law (1 for a log-return law; the row's z standardiser for a z-space law)."""
        from .calibration import CalibratedMixture
        from .forecast_distribution import PITPool
        delta = self.shift(x)
        s = np.broadcast_to(np.asarray(scale, dtype=np.float64), delta.shape)
        if not np.isfinite(s).all() or (s <= 0).any():
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "scale must be positive and finite")
        dz = delta / s

        def one(m):
            if not isinstance(m, CalibratedMixture) or m.n != len(dz):
                raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "expected a CalibratedMixture with one row per x")
            return CalibratedMixture(m.weights, m.loc + dz[:, None], m.scale, m.recal_u, m.recal_g, n_grid=m.n_grid,
                                     n_sigmas=m.n_sigmas, chunk_cells=m.chunk_cells)

        if isinstance(law, PITPool):
            return PITPool([one(m) for m in law.members], law.weights)
        return one(law)


def fit_relative_head(x, quantiles, realised, asof, *, levels: Sequence[float] = DEFAULT_LEVELS,
                      holdout: float = 1.0 / 3.0, minimum_rows: int = MIN_HEAD_ROWS) -> tuple[RelativeLocationHead, dict]:
    """Fit on calibration rows: ``x [n, 3]`` (:func:`relative_innovations`), ``quantiles [n, L]`` the LOG-return
    quantiles of the calibrated law at ``levels``, ``realised [n]`` log returns, ``asof [n]`` decision times (int ns).
    Only rows whose outcome is known before the head is used belong here. Returns ``(head, report)``."""
    lv = np.asarray(levels, dtype=np.float64)
    xa, qa = np.asarray(x, dtype=np.float64), np.asarray(quantiles, dtype=np.float64)
    ya, ta = np.asarray(realised, dtype=np.float64), np.asarray(asof)
    n = len(ya)
    if (lv.ndim != 1 or not len(lv) or ((lv <= 0) | (lv >= 1)).any() or np.any(np.diff(lv) <= 0)
            or xa.shape != (n, len(SPANS)) or qa.shape != (n, len(lv)) or ta.shape != (n,)
            or not np.issubdtype(ta.dtype, np.integer) or not (np.isfinite(xa).all() and np.isfinite(qa).all()
                                                               and np.isfinite(ya).all())
            or not 0.0 < float(holdout) < 1.0):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "relative head inputs are malformed")
    if isinstance(minimum_rows, bool) or not isinstance(minimum_rows, int) or minimum_rows < 1:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "minimum_rows must be a positive integer")
    times = np.unique(ta)
    report = {"rows": n, "times": int(len(times)), "levels": lv.tolist()}
    if n < minimum_rows or len(times) < 3:
        head = RelativeLocationHead(theta=(0.0,) * len(SPANS), levels=tuple(lv.tolist()), admitted=False,
                                    rows=max(n, 1), times=max(len(times), 1), check_pinball_none_bps=0.0,
                                    check_pinball_head_bps=0.0)
        return head, {**report, "status": "TOO_FEW_ROWS", "theta_check": None}
    cut = times[int(math.floor(len(times) * (1.0 - holdout)))]
    early, late = ta < cut, ta >= cut
    theta_check = _fit_theta(xa[early], qa[early], ya[early], ta[early], lv)
    none = float(_pinball_rows(lv, qa[late], np.zeros(late.sum()), ya[late]).mean())
    with_head = float(_pinball_rows(lv, qa[late], np.log1p(xa[late] @ theta_check / 1e4), ya[late]).mean())
    admitted = with_head < none
    theta = _fit_theta(xa, qa, ya, ta, lv) if admitted else np.zeros(len(SPANS))
    head = RelativeLocationHead(theta=tuple(float(v) for v in theta), levels=tuple(lv.tolist()), admitted=bool(admitted),
                                rows=n, times=int(len(times)), check_pinball_none_bps=none,
                                check_pinball_head_bps=with_head)
    return head, {**report, "status": "ADMITTED" if admitted else "REFUSED_HELD_OUT_WORSE",
                  "theta_check": theta_check.tolist(), "check_pinball_none_bps": none,
                  "check_pinball_head_bps": with_head, "theta": list(head.theta)}


__all__ = ["RELATIVE_HEAD_SCHEMA", "SPANS", "DEFAULT_LEVELS", "MIN_HEAD_ROWS", "relative_innovations",
           "RelativeLocationHead", "fit_relative_head"]
