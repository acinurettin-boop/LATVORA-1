"""Per-level quantile-offset recalibration of issued return quantiles (the output calibration of a quantile forecaster).

    cal = fit_offsets(levels, issued_bps, realised_bps)          # fit on realised returns vs the issued quantiles
    adjusted = cal.apply(levels, values_bps)                      # issued quantiles + offsets, sorted
    doc = cal.as_document(); QuantileOffsets.from_document(doc)   # serialise / read back (content hash verified)
    outcome = recalibration_outcome(levels, fit=(issued, realised), held_out=(issued, realised), parent=None)

What it is
----------
The calibrator for quantile forecasters:
one additive offset per quantile level, in basis points, fitted as the empirical ``level``-quantile of the residuals
``realised - issued`` on the calibration rows (``numpy.quantile(..., method="linear")``); applying it adds the offsets and
sorts each row. ``apply_with_repair`` reports whether sorting repaired a crossing. Newly fitted documents measure
``coverage_after`` on the sorted quantiles that will be served. The document has the schema
(``quantile-calibration/v1``, method ``PER_LEVEL_RESIDUAL_QUANTILE_OFFSET.v1``, ``revision`` = SHA-256 of the canonical
JSON body), so a reader of that schema reads it.

It never touches a weight of the model: a recalibrated LATVORA payload is the parent's artifact bytes plus this document
(an integrating application's recalibrated payload).  The offsets apply to the QUANTILES only; the
mixture-derived numbers of ``latvora-forecast/v1`` (expected / median return, p_up, std, interval) stay the model's and
say so.

Rows: fit on the RAW issued quantiles (the model's own, before any offset: ``raw_quantiles_bps`` of
``latvora-forecast/v1``) of a period AFTER the parent's training, against the realised gross simple return of the same
``(d, h)`` in basis points.  Floors: at least ``HARD_MINIMUM_ROWS`` (50) rows to fit at all, ``MIN_CALIBRATION_ROWS``
(100) before the result is called sufficient (a thin set is a warning, not a refusal).

Standard library + numpy.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Mapping, Sequence

import numpy as np

QUANTILE_CALIBRATION_SCHEMA = "quantile-calibration/v1"           # schema name
CALIBRATION_METHOD = "PER_LEVEL_RESIDUAL_QUANTILE_OFFSET.v1"         # method name of the document
RECALIBRATION_METHOD = "QUANTILE_OFFSET_SHIFT"                       # recalibration method
MIN_CALIBRATION_ROWS = 100                                           # at least five observations in each 0.05 tail
HARD_MINIMUM_ROWS = 50                                               # below this a fit is invalid
WARN_THIN = "RECALIBRATION_THIN_CALIBRATION_SET"
WARN_HELD_OUT_NOT_IMPROVED = "RECALIBRATION_HELD_OUT_NOT_IMPROVED"
WARN_NO_CHANGE = "RECALIBRATION_NO_CALIBRATION_CHANGE"
_FLOAT64_MAX = float(np.finfo(np.float64).max)
_FLOAT64_TINY = float(np.finfo(np.float64).tiny)


class CalibrationError(ValueError):
    """A calibration request that cannot be served; ``code`` is stable."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def _levels(values: Sequence[float]) -> tuple[float, ...]:
    try:
        lv = tuple(float(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "levels must be numbers representable in float64") from None
    if not lv or any(not 0.0 < q < 1.0 for q in lv) or list(lv) != sorted(set(lv)):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "levels must be unique, increasing and in (0,1)")
    return lv


def _matrix(levels, forecasts, realised) -> tuple[np.ndarray, np.ndarray]:
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            m = np.asarray(forecasts, dtype=np.float64)
            y = np.asarray(realised, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID",
                               "forecasts and realised returns must be numeric float64") from None
    if m.ndim != 2 or y.ndim != 1 or m.shape != (y.size, len(levels)) or not np.isfinite(m).all() \
            or not np.isfinite(y).all():
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "forecasts (rows x levels) and realised returns (rows) "
                                                               "must be finite and of matching shapes")
    return m, y


def _canonical(document: Mapping) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def quantile_coverage(levels, forecasts, realised) -> tuple[float, ...]:
    """Share of realised values at or below each forecast level (nominal = the level)."""
    lv = _levels(levels)
    m, y = _matrix(lv, forecasts, realised)
    if not y.size:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "coverage needs at least one row")
    return tuple(float(np.mean(y <= m[:, j])) for j in range(len(lv)))


def _float64_result(value: Fraction, detail: str) -> float:
    if abs(value) > _FLOAT64_MAX:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", detail)
    return float(value)


def _residual_offset(realised, forecast, level, shrink=1.0) -> float:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        residuals = realised - forecast
        offset = float(np.quantile(residuals, level, method="linear"))
    if abs(offset) < _FLOAT64_MAX and np.isfinite(residuals).all():
        return shrink * offset

    # Residual subtraction or the distance between the two order statistics
    # can overflow. Keep their exact binary values through interpolation and
    # shrinkage so close cancellation can retain a small representable offset.
    ordered = sorted(Fraction(float(y)) - Fraction(float(q)) for y, q in zip(realised, forecast))
    rank = (len(ordered) - 1) * level
    lower = math.floor(rank)
    upper = math.ceil(rank)
    weight = Fraction(rank - lower)
    offset = ordered[lower] + weight * (ordered[upper] - ordered[lower])
    return _float64_result(offset * Fraction(shrink), "residual quantile offset exceeds float64 range")


def _shift_quantiles(forecasts, offsets) -> np.ndarray:
    offsets = np.asarray(offsets)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        shifted = forecasts + offsets
    if not np.isfinite(shifted).all():
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "adjusted forecast quantiles must be finite")
    # A sum just past the largest finite number can round back to that number.
    edge = np.abs(shifted) == _FLOAT64_MAX
    if edge.any():
        for raw, offset in zip(forecasts[edge], np.broadcast_to(offsets, shifted.shape)[edge]):
            _float64_result(Fraction(float(raw)) + Fraction(float(offset)),
                            "adjusted forecast quantile exceeds float64 range")
    return shifted


def mean_pinball_loss(levels, forecasts, realised) -> float:
    """Mean pinball loss in the forecasts' unit over rows and levels (a proper score for quantiles)."""
    lv = np.asarray(_levels(levels))
    m, y = _matrix(tuple(lv), forecasts, realised)
    if not y.size:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "pinball loss needs at least one row")
    with np.errstate(over="ignore", under="ignore"):
        err = y[:, None] - m
        score = np.mean(np.maximum(lv * err, (lv - 1.0) * err))
    if score < _FLOAT64_MAX:
        return float(score)
    # Both the residual and the sum can exceed float64 even when the mean fits.
    exact_levels = [Fraction(float(level)) for level in lv]
    total = Fraction()
    for row, observed in zip(m, y):
        actual = Fraction(float(observed))
        for level, prediction in zip(exact_levels, row):
            error = actual - Fraction(float(prediction))
            total += level * error if error >= 0 else (level - 1) * error
    return _float64_result(total / m.size, "mean pinball loss exceeds float64 range")


@dataclass(frozen=True)
class QuantileOffsets:
    """Per-level additive offsets (bps) fitted on calibration rows.  ``revision`` = SHA-256 of the canonical body."""
    levels: tuple[float, ...]
    offsets_bps: tuple[float, ...]
    rows: int
    coverage_before: tuple[float, ...]
    coverage_after: tuple[float, ...]
    revision: str = field(init=False)

    def __post_init__(self) -> None:
        lv = _levels(self.levels)
        if (len(self.offsets_bps) != len(lv) or len(self.coverage_before) != len(lv) or len(self.coverage_after) != len(lv)
                or isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows < 1
                or any(not math.isfinite(float(v)) for v in self.offsets_bps)
                or any(not 0.0 <= float(v) <= 1.0 for seq in (self.coverage_before, self.coverage_after) for v in seq)):
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "calibration is malformed")
        object.__setattr__(self, "revision", _canonical(self._body()))

    def _body(self) -> dict:
        return {"schema_version": QUANTILE_CALIBRATION_SCHEMA, "method": CALIBRATION_METHOD, "levels": list(self.levels),
                "offsets_bps": list(self.offsets_bps), "rows": self.rows, "coverage_before": list(self.coverage_before),
                "coverage_after": list(self.coverage_after)}

    def as_document(self) -> dict:
        return {**self._body(), "revision": self.revision}

    @classmethod
    def from_document(cls, document) -> "QuantileOffsets":
        if not isinstance(document, Mapping):
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "calibration is not an object")
        if (not isinstance(document.get("schema_version"), str) or not isinstance(document.get("method"), str)
                or document["schema_version"] != QUANTILE_CALIBRATION_SCHEMA or document["method"] != CALIBRATION_METHOD):
            raise CalibrationError("CALIBRATION_METHOD_UNSUPPORTED", str(document.get("method")))
        if not all(k in document for k in ("levels", "offsets_bps", "rows", "coverage_before", "coverage_after")):
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "missing calibration document fields")
        try:
            # Check the original JSON fields before float/int conversion, which
            # would otherwise equate true with 1.0 or "100" with 100.
            body = {k: v for k, v in document.items() if k != "revision"}
            if _canonical(body) != document.get("revision"):
                raise CalibrationError("CALIBRATION_HASH_MISMATCH", "calibration content was altered")
            cal = cls(levels=tuple(float(v) for v in document["levels"]),
                      offsets_bps=tuple(float(v) for v in document["offsets_bps"]), rows=int(document["rows"]),
                      coverage_before=tuple(float(v) for v in document["coverage_before"]),
                      coverage_after=tuple(float(v) for v in document["coverage_after"]))
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            if isinstance(exc, CalibrationError):
                raise
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "calibration is malformed") from exc
        if cal.revision != document.get("revision"):
            raise CalibrationError("CALIBRATION_HASH_MISMATCH", "calibration content was altered")
        return cal

    def apply_with_repair(self, levels, values) -> tuple[np.ndarray, bool]:
        """``values`` (one row of quantiles, or rows x levels) + offsets, sorted per row; ``True`` when sorting changed the
        order (a crossing was repaired)."""
        if tuple(float(v) for v in levels) != self.levels:
            raise CalibrationError("CALIBRATION_LEVELS_MISMATCH", "forecast grid differs from the calibrated grid")
        try:
            row_values = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "forecast quantiles must be numeric") from exc
        if row_values.ndim not in (1, 2) or row_values.shape[-1] != len(self.levels):
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "expected one forecast value per quantile level")
        shifted = _shift_quantiles(row_values, self.offsets_bps)
        repaired = bool(np.any(shifted[..., 1:] < shifted[..., :-1]))
        return np.sort(shifted, axis=-1), repaired

    def apply(self, levels, values) -> np.ndarray:
        return self.apply_with_repair(levels, values)[0]


def fit_offsets(levels, forecasts, realised, *, minimum_rows: int = MIN_CALIBRATION_ROWS) -> QuantileOffsets:
    """Fit the offsets from calibration-role forecasts (rows x levels, bps) and realised gross returns (bps)."""
    lv = _levels(levels)
    m, y = _matrix(lv, forecasts, realised)
    if y.size < int(minimum_rows):
        raise CalibrationError("CALIBRATION_EVIDENCE_INSUFFICIENT",
                               f"{y.size} calibration rows; at least {int(minimum_rows)} are required")
    offsets = tuple(_residual_offset(y, m[:, j], q) for j, q in enumerate(lv))
    shifted = np.sort(_shift_quantiles(m, offsets), axis=-1)
    return QuantileOffsets(levels=lv, offsets_bps=offsets, rows=int(y.size), coverage_before=quantile_coverage(lv, m, y),
                           coverage_after=quantile_coverage(lv, shifted, y))


def _role_metrics(levels, forecasts, realised) -> dict:
    cov = quantile_coverage(levels, forecasts, realised)
    return {"rows": int(np.asarray(realised).size), "mean_pinball_loss_bps": mean_pinball_loss(levels, forecasts, realised),
            "mean_absolute_coverage_error": float(np.mean(np.abs(np.asarray(cov) - np.asarray(levels)))),
            "level_coverage": dict(zip((str(q) for q in levels), cov))}


def row_check(rows: int, *, hard_minimum: int = HARD_MINIMUM_ROWS, recommended_minimum: int = MIN_CALIBRATION_ROWS) -> dict:
    """The row-check document: below ``hard_minimum`` the fit is refused, below the recommended count it
    is valid but thin (a warning)."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < hard_minimum:
        raise CalibrationError("RECALIBRATE_ROWS_INSUFFICIENT",
                               f"{rows} calibration rows; at least {hard_minimum} are needed for a valid fit")
    rec = max(int(recommended_minimum), int(hard_minimum))
    warns = [WARN_THIN] if rows < rec else []
    return {"rows": int(rows), "hard_minimum_rows": int(hard_minimum), "recommended_minimum_rows": rec,
            "status": "THIN" if warns else "SUFFICIENT", "warnings": warns}


def recalibration_outcome(levels, *, fit: tuple, held_out: tuple | None = None, parent: QuantileOffsets | None = None,
                          hard_minimum: int = HARD_MINIMUM_ROWS, recommended_minimum: int = MIN_CALIBRATION_ROWS,
                          extra_parameters: Mapping | None = None,
                          held_out_parent_available: bool = True) -> tuple[QuantileOffsets, dict]:
    """Fit new offsets on ``fit = (raw issued quantiles, realised)`` and measure them the way a quantile recalibration hook does:
    ``before`` = the parent's offsets (zero offsets for an uncalibrated parent) on the fit rows, ``after`` = the new
    offsets on the same rows (in sample by construction), ``held_out_*`` the same on ``held_out`` rows the fit never saw.
    Returns ``(calibration, outcome document)``; the document has the fields of a ``RecalibrationOutcome``
    (``domain/ml/recalibration.py``)."""
    lv = _levels(levels)
    m, y = _matrix(lv, *fit)
    check = row_check(int(y.size), hard_minimum=hard_minimum, recommended_minimum=recommended_minimum)
    cal = fit_offsets(lv, m, y, minimum_rows=hard_minimum)
    if parent is not None and parent.levels != lv:
        raise CalibrationError("CALIBRATION_LEVELS_MISMATCH", "the parent's calibration has another level grid")
    old = np.zeros(len(lv)) if parent is None else np.asarray(parent.offsets_bps)
    new = np.asarray(cal.offsets_bps)
    before = _role_metrics(lv, np.sort(_shift_quantiles(m, old), axis=1), y)
    after = _role_metrics(lv, np.sort(_shift_quantiles(m, new), axis=1), y)
    hb = ha = None
    n_eval = 0
    if held_out is not None:
        me, ye = _matrix(lv, *held_out)
        n_eval = int(ye.size)
        if n_eval:
            if held_out_parent_available:
                hb = _role_metrics(lv, np.sort(_shift_quantiles(me, old), axis=1), ye)
            ha = _role_metrics(lv, np.sort(_shift_quantiles(me, new), axis=1), ye)
    warns = list(check["warnings"])
    if hb is not None and ha is not None and ha["mean_pinball_loss_bps"] > hb["mean_pinball_loss_bps"] + 1e-9:
        warns.append(WARN_HELD_OUT_NOT_IMPROVED)
    with np.errstate(over="ignore", under="ignore"):
        unchanged = np.allclose(new, old, atol=1e-9, rtol=0.0)
    if unchanged:
        warns.append(WARN_NO_CHANGE)
    outcome = {"method": RECALIBRATION_METHOD, "calibration_rows": int(y.size), "evaluation_rows": n_eval,
               "before": before, "after": after, "held_out_before": hb, "held_out_after": ha,
               "parameters": {"levels": list(lv), "offsets_before_bps": [float(x) for x in old],
                              "offsets_after_bps": list(cal.offsets_bps), "calibration": cal.as_document(),
                              **dict(extra_parameters or {}),
                              "held_out_status": "NO_HOLDOUT" if held_out is None else ("AVAILABLE" if n_eval else "EMPTY")},
               "warnings": list(dict.fromkeys(warns)), "row_check": check}
    return cal, outcome


GUARD_METHOD = "COVERAGE_CONDITIONAL_HOLDOUT_OFFSET.v1"                # fit_offsets_guarded
GUARD_DAY_NS = 86_400_000_000_000


def _cluster_z(hit: np.ndarray, level: float, blocks: np.ndarray) -> float:
    """z statistic of the coverage error ``mean(hit) - level`` with block-clustered variance (overlapping labels and
    simultaneous rows of one block are not independent)."""
    e = hit.astype(np.float64) - level
    _, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=e)
    with np.errstate(under="ignore"):
        var = float((sums * sums).sum()) / (e.size ** 2)
        if var >= _FLOAT64_TINY:
            return float(e.mean() / math.sqrt(var))
    peak = float(np.max(np.abs(sums)))
    if not peak:
        return 0.0
    scaled = [float(value) / peak for value in sums]
    return math.fsum(scaled) / math.hypot(*scaled)


def _guard_pass(lv, m, y, blocks, z_crit, shrink):
    """Offsets on rows ``m, y``: the residual level-quantile on levels whose coverage error is significant (|z| >=
    ``z_crit``), shrunk by ``B / (B + shrink)`` with ``B`` the number of blocks; 0 on the other levels."""
    nb = len(np.unique(blocks))
    f = nb / (nb + float(shrink)) if shrink > 0 else 1.0
    z = [_cluster_z(y <= m[:, j], q, blocks) for j, q in enumerate(lv)]
    off = [_residual_offset(y, m[:, j], q, f) if abs(z[j]) >= z_crit else 0.0
           for j, q in enumerate(lv)]
    return np.asarray(off), z


def fit_offsets_guarded(levels, forecasts, realised, asof, *, holdout: float = 1.0 / 3.0, z_crit: float = 1.96,
                        shrink: float = 8.0, block_ns: int = GUARD_DAY_NS,
                        minimum_rows: int = MIN_CALIBRATION_ROWS, label_available=None) -> tuple[QuantileOffsets, dict]:
    """Per-level offsets applied only where the calibration rows show a coverage error that survives out of time.

    The plain fit (:func:`fit_offsets`) shifts every level by its in-sample residual quantile; when the calibration
    period's coverage error does not persist, the offsets make a later period worse (a calmer or trending calibration
    window). Here, with the rows in time order (``asof`` in ns, ``block_ns`` = the dependence block, one day):

    1. split whole issue times chronologically; when label publication times are supplied, purge any fit
       outcome that was still unavailable at the first check time;
    2. on the fit rows, a level gets its residual quantile only if its coverage error is significant (block-clustered
       z, ``|z| >= z_crit``), shrunk by ``B / (B + shrink)`` (``B`` = blocks); other levels get 0;
    3. the offsets are ADMITTED only if they lower the mean pinball loss of the later rows against no offsets;
    4. serve the exact checked offsets if admitted, or zero offsets if refused.

    Returns ``(QuantileOffsets, report)``; the calibration keeps the schema and method name, and
    the report records every level's z, the held-out pinball losses and the decision."""
    lv = _levels(levels)
    m, y = _matrix(lv, forecasts, realised)
    a = np.asarray(asof)
    if (a.shape != y.shape or a.dtype.kind not in "iu"
            or (a.dtype.kind == "u" and (a > np.iinfo(np.int64).max).any())):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "asof must contain aligned int64 nanoseconds")
    a = a.astype(np.int64, copy=False)
    if np.any(a == np.iinfo(np.int64).min):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "asof contains a missing issue time")
    if y.size < int(minimum_rows):
        raise CalibrationError("CALIBRATION_EVIDENCE_INSUFFICIENT",
                               f"{y.size} calibration rows; at least {int(minimum_rows)} are required")
    if not 0.0 < float(holdout) < 1.0 or int(block_ns) < 1:
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "holdout must lie in (0, 1) and block_ns be positive")
    if not all(math.isfinite(v) and v >= 0 for v in (z_crit, shrink)):
        raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "z_crit and shrink must be finite and nonnegative")
    o = np.argsort(a, kind="stable")
    m, y, a = m[o], y[o], a[o]
    blocks = a // int(block_ns)
    # Simultaneous forecasts from different assets are one decision cohort.
    # Choose the nearest genuine time boundary, including for extreme fractions.
    boundaries = np.flatnonzero(a[1:] != a[:-1]) + 1
    if not boundaries.size:
        raise CalibrationError("CALIBRATION_EVIDENCE_INSUFFICIENT", "holdout requires two distinct decision times")
    k = int(boundaries[np.argmin(np.abs(boundaries - y.size * (1.0 - float(holdout))))])
    fit = np.arange(k)
    if label_available is not None:
        avail = np.asarray(label_available)
        if (avail.shape != a.shape or avail.dtype.kind not in "iu"
                or (avail.dtype.kind == "u" and (avail > np.iinfo(np.int64).max).any())):
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "label_available must contain aligned int64 nanoseconds")
        avail = avail.astype(np.int64, copy=False)[o]
        if (avail < a).any():
            raise CalibrationError("CALIBRATION_EVIDENCE_INVALID", "label availability precedes issue time")
        fit = fit[avail[:k] < a[k]]
        if not fit.size:
            raise CalibrationError("CALIBRATION_EVIDENCE_INSUFFICIENT", "no mature fit labels before the holdout")
    off_fit, z_fit = _guard_pass(lv, m[fit], y[fit], blocks[fit], z_crit, shrink)
    # Applying zero offsets also sorts each row. Compare exactly the two
    # forecasts that apply() can serve, including when raw levels cross.
    p_none = mean_pinball_loss(lv, np.sort(m[k:], axis=1), y[k:])
    p_off = mean_pinball_loss(lv, np.sort(_shift_quantiles(m[k:], off_fit), axis=1), y[k:])
    admitted = bool(np.any(off_fit != 0.0)) and p_off < p_none
    off = off_fit if admitted else np.zeros(len(lv))
    z_all = [_cluster_z(y <= m[:, j], q, blocks) for j, q in enumerate(lv)]
    shifted = np.sort(_shift_quantiles(m, off), axis=-1)
    cal = QuantileOffsets(levels=lv, offsets_bps=tuple(float(v) for v in off), rows=int(y.size),
                          coverage_before=quantile_coverage(lv, m, y), coverage_after=quantile_coverage(lv, shifted, y))
    report = {"method": GUARD_METHOD, "rows": int(y.size), "fit_rows": int(fit.size), "check_rows": int(y.size - k),
              "purged_rows": k - int(fit.size), "checked_from_asof": int(a[k]), "refit_on_check": False,
              "blocks": int(len(np.unique(blocks))), "z_crit": float(z_crit), "shrink": float(shrink),
              "fit_level_z": [float(v) for v in z_fit], "all_level_z": [float(v) for v in z_all],
              "check_offsets_bps": [float(v) for v in off_fit], "check_pinball_none_bps": float(p_none),
              "check_pinball_offsets_bps": float(p_off), "admitted": admitted,
              "offsets_bps": [float(v) for v in off]}
    return cal, report


__all__ = ["QUANTILE_CALIBRATION_SCHEMA", "CALIBRATION_METHOD", "RECALIBRATION_METHOD", "MIN_CALIBRATION_ROWS",
           "HARD_MINIMUM_ROWS", "CalibrationError", "QuantileOffsets", "fit_offsets", "quantile_coverage",
           "mean_pinball_loss", "row_check", "recalibration_outcome", "GUARD_METHOD", "fit_offsets_guarded"]
