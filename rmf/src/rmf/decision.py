"""Cost-aware decision surface of a return forecast (``latvora-decision/v1``).

A quantile band (BUY when the long-net lower quartile ``q0.25 - c`` is positive) asks for a 75 % chance of clearing the
round-trip cost ``c``; at a 12-hour crypto horizon no forecast reaches it, so it never trades whatever the forecast knows.
This module reads the numbers a trading rule actually needs off the forecast law of the log return ``r`` of one
``(d, h)`` cell, for a round-trip cost ``c`` in basis points:

    p_long  = P(expm1(r) >  c)  = P(r > log1p(c))          probability that a long clears the cost
    p_short = P(expm1(r) < -c)  = P(r < log1p(-c))         probability that a short clears the cost
    excess  = E[expm1(r)] - E[expm1(r - m)]                the expected return the forecast's LOCATION m adds (bps)
    e_long  =  excess - c                                  expected net return of a long (bps)
    e_short = -excess - c                                  expected net return of a short (bps)

``m`` is the mean log return of the law. ``E[expm1(r - m)]`` is the convexity of a law with no location: with a zero
mean log return a volatile asset has ``E[expm1(r)] ~ sigma^2 / 2 > 0`` without any information (12 h crypto at 10 %
volatility: +50 bps), and a rule on ``E[expm1(r)] - c`` buys the most volatile assets for that reason alone. The decision
reads the location's contribution only, the expected return under a price that is a martingale without the forecast's
information. The plain ``mean_bps`` stays in the surface.

(:func:`surface_from_mixture` for a Gaussian mixture of the log return, :func:`surface_from_pool` for a PIT pool;
both closed form or the pool's own moments, nothing read off a quantile grid.)

The model's probabilities are not automatically calibrated for this event. :class:`NetProbabilityCalibration` maps them
to calibrated probabilities with matured CALIBRATION rows only (outcome ``R > c`` resp. ``R < -c``):

* candidates: ``identity`` (the model's probability), ``platt`` (``sigmoid(a + b * logit p)``, two parameters, a ridge
  pull towards the identity) and ``climatology`` (the calibration rows' base rate: no direction information);
* admission keeps issue times together. When archived maturity times are available, the internal fit excludes
  labels published at or after the first check time. The best held-out Brier method is refitted on matured rows admitted
  to mapping; the document keeps every held-out score, so a consumer sees whether the forecast's direction information
  survived out of time.

The location's expected return is calibrated the same way (:class:`ExpectedReturnCalibration` of ``excess`` against the
realised return: ``identity``, a shrunk linear map ``a + b * excess`` and the zero-information mean), scored by held-out
squared error.

:func:`decide` turns a calibrated surface into a side: BUY when the calibrated ``p_long >= p_min`` and the calibrated
long net return is positive (SELL symmetric; if both qualify, the larger expected net return), otherwise HOLD. A
climatology calibration carries no row-specific information, so it never trades unless the base rate alone clears
``p_min`` and the cost. ``p_min`` defaults to 0.5: the trade must clear the cost more often than not.

The final CALIBRATION partition is held out from the entire mapping fit. Actual candidate actions on it are scored
after costs by side, with all rows in each seven-day UTC block resampled together. Serving requires positive
lower confidence bounds with sufficient support. Missing evidence results in HOLD.

Pure numpy and the package's mixture helpers. No weight of the model changes; the surface is an output adapter.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal, localcontext
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import numpy as np

from . import dist as D
from ._mapped_moments import UnresolvedMoment

DECISION_SCHEMA = "latvora-decision/v1"
PROBABILITY_SCHEMA = "latvora-net-probability-calibration/v1"
EXPECTED_SCHEMA = "latvora-net-expected-calibration/v1"
DECISION_CALIBRATION_SCHEMA = "latvora-decision-calibration/v1"

WEEK_NS = 7 * 86_400_000_000_000
BOOTSTRAP_DRAWS = 2_000
MIN_ACTIVE_BLOCKS = 10
Sides = Literal["LONG_ONLY", "BOTH"]
PROBABILITY_METHODS = ("identity", "platt", "climatology")
# opt-in (fit(..., methods=...)): isotonic PAVA and inductive Venn-Abers (merged point), both stored as the fitted
# map on a fixed 65-point grid of p (rmf.isotonic); never part of the default selection set
OPT_IN_PROBABILITY_METHODS = ("isotonic", "venn_abers")
ALL_PROBABILITY_METHODS = PROBABILITY_METHODS + OPT_IN_PROBABILITY_METHODS
GRID_N = 65
_GRID_KEYS = tuple(f"y{j}" for j in range(GRID_N))
# venn_abers (since 1.24.0): the lower / upper Venn-Abers probabilities p0 / p1 on the same grid are stored too (older
# documents with the merged map only still load; their interval is unavailable)
_VA_LO_KEYS = tuple(f"lo{j}" for j in range(GRID_N))
_VA_HI_KEYS = tuple(f"hi{j}" for j in range(GRID_N))
EXPECTED_METHODS = ("identity", "linear", "climatology")
# opt-in (``expected_methods=``): "linear_zero" = a = 0 and a slope through the origin: no calibration-period drift
# is carried forward as an intercept (a negative F1 drift would otherwise push every F2 row short), and the slope
# cannot flip the forecast's sign. 1.26.0: the OLS slope b = sum e y / sum e^2 is shrunk by its heteroskedasticity-
# robust t statistic (positive-part James-Stein at the one-sided 5 % critical value): b_EB = clip(b max(0, 1 -
# 1.645^2 / t^2), 0, 1.5). 1.25.x used a fixed 1 + 100 / n ridge factor, which left b at its upper bound 2 when the
# forecast's spread was small.
LINEAR_ZERO_T = 1.645
LINEAR_ZERO_MAX = 1.5
# "linear_zero_soft" (opt-in): the same through-origin slope with the smooth shrinkage b_EB = clip(b t^2 / (t^2 +
# 1.645^2), 0, 1.5) -- the normal posterior mean with the empirical-Bayes prior variance b^2 / 1.645^2 (prior and
# sampling variances equal at |t| = 1.645); no hard zero below that: a weak slope keeps a proportionally small effect
OPT_IN_EXPECTED_METHODS = ("linear_zero", "linear_zero_soft")
ALL_EXPECTED_METHODS = EXPECTED_METHODS + OPT_IN_EXPECTED_METHODS
# the through-origin slope joins the default CANDIDATES; the held-out choice still decides per artifact, so
# it is served only where it beats identity / linear / climatology on the held-out third (no drift intercept carried
# into the forward period: the -149.8 -> -31.3 bps short-loss evidence, 1d). Pass expected_methods=EXPECTED_METHODS
# for the pre-1.36.1 candidate set.
DEFAULT_EXPECTED_CANDIDATES = EXPECTED_METHODS + ("linear_zero",)
DEFAULT_HOLDOUT = 1.0 / 3.0
MIN_FIT_ROWS = 100                   # per side, before any fitted candidate is admitted
PLATT_RIDGE = 1.0                    # ridge pull of (a, b) towards (0, 1): ~ridge pseudo-days of independent evidence
DAY_NS = 86_400_000_000_000          # dependence cluster of the Platt prior (rows issued on one UTC day)
PLATT_SLOPE_MAX = 12.0               # box on the Platt slope (narrow raw spreads cannot blow it up)
PLATT_MAX_ITER = 100
P_CLIP = 1e-6

_PROFITABILITY_FIELDS = frozenset({
    "status", "rows", "mean_net_bps", "ci95_bps", "active_blocks", "reason",
})
# Concentration diagnostics (1.34.0; reports written before them load unchanged): the participation ratio of
# traded rows over weekly blocks and the largest single week's share. A side enabled by one turbulent week shows
# effective_blocks near 1 and max_block_row_share near 1.
_PROFITABILITY_DIAGNOSTICS = frozenset({"effective_blocks", "max_block_row_share"})
_BOOTSTRAP_CHUNK_CELLS = 1_000_000   # ~8 MB upper bound per vectorized bootstrap chunk


class DecisionError(ValueError):
    """Invalid decision-surface input (typed: ``code``)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code


# ----------------------------------------------------------------------------------------------- scalar & schema helpers
def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_real_int(value) -> bool:
    return not isinstance(value, (bool, np.bool_, np.timedelta64)) and isinstance(value, (int, np.integer))


def _is_real_number(value) -> bool:
    return (
        not isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64))
        and isinstance(value, (int, float, np.integer, np.floating))
    )


def _cost(cost_bps) -> float:
    if _is_bool(cost_bps):
        raise DecisionError("DECISION_COST_INVALID", "round-trip cost must be numeric")
    try:
        c = float(cost_bps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError("DECISION_COST_INVALID", "round-trip cost must be numeric") from exc
    if not math.isfinite(c) or not 0.0 <= c < 1e4:
        raise DecisionError(
            "DECISION_COST_INVALID",
            f"round-trip cost must be finite and in [0, 10000) bps, got {cost_bps!r}",
        )
    return c


def _threshold(p_min: float) -> float:
    if _is_bool(p_min):
        raise DecisionError("DECISION_THRESHOLD_INVALID", "p_min must be numeric")
    try:
        p = float(p_min)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError("DECISION_THRESHOLD_INVALID", "p_min must be numeric") from exc
    if not 0.0 < p < 1.0:
        raise DecisionError("DECISION_THRESHOLD_INVALID", f"p_min must lie in (0, 1), got {p_min!r}")
    return p


def _sides(sides: Sides) -> Sides:
    if sides not in ("LONG_ONLY", "BOTH"):
        raise DecisionError("DECISION_SIDES_INVALID", f"expected LONG_ONLY or BOTH, got {sides!r}")
    return sides


def _positive_int(value, name: str) -> int:
    if not _is_real_int(value) or value < 1:
        raise DecisionError("DECISION_CALIBRATION_INVALID", f"{name} must be a positive integer")
    return int(value)


def _non_negative_int(value, name: str) -> int:
    if not _is_real_int(value) or value < 0:
        raise DecisionError("DECISION_CALIBRATION_INVALID", f"{name} must be a non-negative integer")
    return int(value)


def _fit_min_rows(value) -> int:
    return _positive_int(value, "min_rows")


def _canonical(body: Mapping, *, allow_nan: bool = False) -> str:
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=allow_nan).encode("utf-8")
    ).hexdigest()


def _verify_document_revision(doc: Mapping, detail: str, *, required: Sequence[str]) -> None:
    """Check the stored JSON body before interpreting any field."""
    if not isinstance(doc, Mapping) or not all(key in doc for key in required):
        raise DecisionError("DECISION_CALIBRATION_INVALID", "missing calibration document fields")
    try:
        body = {key: value for key, value in doc.items() if key != "revision"}
        revision = doc.get("revision")
        if isinstance(revision, str) and _canonical(body, allow_nan=False) == revision:
            return
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise DecisionError("DECISION_CALIBRATION_INVALID", "expected a finite JSON calibration document") from exc
    raise DecisionError("DECISION_CALIBRATION_HASH_MISMATCH", detail)


def _frozen_numbers(
    values,
    required: Sequence[str] = (),
    *,
    exact_keys: bool = False,
    allowed_keys: Sequence[str] | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
) -> Mapping:
    if not isinstance(values, Mapping) or not all(key in values for key in required):
        raise DecisionError("DECISION_CALIBRATION_INVALID", "missing fitted calibration fields")
    if exact_keys and set(values) != set(required):
        raise DecisionError("DECISION_CALIBRATION_INVALID", "unexpected fitted calibration fields")
    if allowed_keys is not None and not set(values).issubset(allowed_keys):
        raise DecisionError("DECISION_CALIBRATION_INVALID", "unknown calibration metric keys")
    numbers: dict[str, float] = {}
    for k, v in values.items():
        if not isinstance(k, str) or not _is_real_number(v):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "expected finite numeric calibration fields")
        try:
            fv = float(v)
        except OverflowError as exc:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "expected finite numeric calibration fields") from exc
        if not math.isfinite(fv):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "expected finite numeric calibration fields")
        if min_value is not None and fv < min_value:
            raise DecisionError("DECISION_CALIBRATION_INVALID", f"calibration field {k!r} below minimum")
        if max_value is not None and fv > max_value:
            raise DecisionError("DECISION_CALIBRATION_INVALID", f"calibration field {k!r} above maximum")
        numbers[k] = fv
    return MappingProxyType(numbers)


def _parse_json_mapping(raw: str | bytes | bytearray) -> Mapping:
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed JSON calibration document") from exc
    if not isinstance(parsed, Mapping):
        raise DecisionError("DECISION_CALIBRATION_INVALID", "expected a JSON object calibration document")
    return parsed


# ----------------------------------------------------------------------------------------------- decision surface
def surface(p_long, p_short, mean_bps, cost_bps, baseline_mean_bps=None) -> dict:
    """The surface from the forecast's own ``P(R > c)``, ``P(R < -c)``, ``E[R]`` and the no-location mean
    ``E[expm1(r - m)]`` (bps arrays; ``baseline_mean_bps=None`` = 0, the expected return is read as given)."""
    return _surface(p_long, p_short, mean_bps, cost_bps, baseline_mean_bps, None)


# Ridge of the linear expected-return map in rows: slope = cov / (var * (1 + EXPECTED_RIDGE_ROWS / N)). The former
# denominator var + max(var, floor) halved every slope whatever N was (a perfectly calibrated forecast fitted b = 0.5
# on 100k rows); this shrink is half at N = 30 and vanishes as N grows. Stored documents keep their fitted a, b.
EXPECTED_RIDGE_ROWS = 30.0
# Largest share of a side's trades whose label matures beyond the weekly bootstrap block and is dropped from the
# profitability evidence instead of disabling the side.
LABEL_SPAN_MAX_FRACTION = 0.01


def _numeric(value, *, allow_bool: bool = False) -> np.ndarray:
    """float64 array of a numeric input. A boolean array is refused (a flag passed for a number) except for binary
    event outcomes (``allow_bool``), whose natural form is a boolean vector."""
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError("DECISION_VALUE_INVALID", "decision surface inputs must be numeric") from exc
    if arr.dtype.kind == "b" and not allow_bool:
        raise DecisionError("DECISION_VALUE_INVALID", "decision surface inputs must be numeric, not boolean")
    try:
        return np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError("DECISION_VALUE_INVALID", "decision surface inputs must be numeric") from exc


def _surface_vectors(p_long, p_short, amount) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pl, ps, m = map(_numeric, (p_long, p_short, amount))
    if not (pl.shape == ps.shape == m.shape) or pl.ndim != 1:
        raise DecisionError("DECISION_SHAPE_INVALID", "probabilities and returns must be aligned vectors")
    if not (np.isfinite(pl).all() and np.isfinite(ps).all() and np.isfinite(m).all()):
        raise DecisionError("DECISION_VALUE_INVALID", "non-finite forecast numbers")
    if ((pl < 0.0) | (pl > 1.0) | (ps < 0.0) | (ps > 1.0) | (pl + ps > 1.0 + 1e-9)).any():
        raise DecisionError("DECISION_VALUE_INVALID", "probabilities must lie in [0, 1] with p_long + p_short <= 1")
    return pl, ps, m


def _native_vectors(surf: Mapping) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(surf, Mapping) or not {"p_long", "p_short", "excess_bps", "cost_bps"}.issubset(surf):
        raise DecisionError("DECISION_SHAPE_INVALID", "incomplete decision surface")
    return _surface_vectors(surf["p_long"], surf["p_short"], surf["excess_bps"])


def _net_returns(excess_bps: np.ndarray, cost_bps: float, *, error_code: str) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        e_long = excess_bps - cost_bps
        e_short = -excess_bps - cost_bps
    if not (np.isfinite(e_long).all() and np.isfinite(e_short).all()):
        raise DecisionError(error_code, "unrepresentable net expected return")
    return e_long, e_short


def _surface(p_long, p_short, mean_bps, cost_bps, baseline_mean_bps, log_location) -> dict:
    c = _cost(cost_bps)
    pl, ps, m = _surface_vectors(p_long, p_short, mean_bps)
    b = np.zeros_like(m) if baseline_mean_bps is None else _numeric(baseline_mean_bps)
    if b.shape != m.shape:
        raise DecisionError("DECISION_SHAPE_INVALID", "baseline must align with the forecast")
    if not np.isfinite(b).all():
        raise DecisionError("DECISION_VALUE_INVALID", "non-finite baseline")
    if log_location is None:
        with np.errstate(over="ignore", invalid="ignore"):
            x = m - b
    else:
        loc = _numeric(log_location)
        if loc.shape != m.shape:
            raise DecisionError("DECISION_SHAPE_INVALID", "log location must align with the forecast")
        if not np.isfinite(loc).all():
            raise DecisionError("DECISION_VALUE_INVALID", "non-finite log location")
        # Both gross moments differ by the factor exp(location). Subtracting two
        # rounded arithmetic means can erase a small, representable direction.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            negative = loc < 0.0
            x = np.empty_like(m)
            x[negative] = (1e4 + b[negative]) * np.expm1(loc[negative])
            x[~negative] = -(1e4 + m[~negative]) * np.expm1(-loc[~negative])
    if not np.isfinite(x).all():
        raise DecisionError("DECISION_VALUE_INVALID", "unrepresentable location excess")
    e_long, e_short = _net_returns(x, c, error_code="DECISION_VALUE_INVALID")
    return {
        "schema_version": DECISION_SCHEMA,
        "cost_bps": c,
        "p_long": pl,
        "p_short": ps,
        "mean_bps": m,
        "baseline_mean_bps": b,
        "excess_bps": x,
        "e_long_bps": e_long,
        "e_short_bps": e_short,
    }


@np.errstate(all="ignore")
def surface_from_mixture(log_weights, loc, scale, cost_bps) -> dict:
    """Surface of Gaussian mixtures of the LOG return: ``log_weights / loc / scale [N, K]`` (log-return units)."""
    c = _cost(cost_bps)
    try:
        lw, mu, sg = (_numeric(a) for a in (log_weights, loc, scale))
    except DecisionError as exc:
        raise DecisionError("DECISION_VALUE_INVALID", "mixture parameters must be numeric") from exc
    if lw.ndim != 2 or lw.shape != mu.shape or lw.shape != sg.shape or not lw.shape[1]:
        raise DecisionError("DECISION_SHAPE_INVALID", "mixtures must be [N, K] arrays of equal shape")
    active = lw != -np.inf
    if (
        not active.any(axis=1).all()
        or not np.isfinite(lw[active]).all()
        or not np.isfinite(mu[active]).all()
        or not np.isfinite(sg[active]).all()
    ):
        raise DecisionError("DECISION_VALUE_INVALID", "each row needs finite active mixture parameters")
    if (sg[active] <= 0.0).any():
        raise DecisionError("DECISION_SCALE_INVALID", "active component scales must be positive")
    mu = np.where(active, mu, 0.0)
    sg = np.where(active, sg, 1.0)
    n = lw.shape[0]
    p_long = D.gmm_prob_above_np(lw, mu, sg, np.full(n, math.log1p(c / 1e4)))
    p_short = D.gmm_cdf_np(lw, mu, sg, np.full(n, math.log1p(-c / 1e4)))
    mean = 1e4 * D.gmm_arith_mean_np(lw, mu, sg)
    location = D.gmm_mean_np(lw, mu, sg)
    centred = mu - location[:, None]
    base = 1e4 * D.gmm_arith_mean_np(lw, centred, sg)
    return _surface(p_long, p_short, mean, c, base, location)


def surface_from_pool(pool, cost_bps) -> dict:
    """Surface of a :class:`rmf.forecast_distribution.PITPool` of the LOG return (its own CDF and arithmetic mean)."""
    c = _cost(cost_bps)
    try:
        with np.errstate(all="ignore"):
            return _pool_surface(pool, c)
    except UnresolvedMoment as exc:
        raise DecisionError("DECISION_VALUE_INVALID", str(exc)) from exc


def _pool_surface(pool, c: float) -> dict:
    n = pool.n
    p_long = pool.prob_above(np.full(n, math.log1p(c / 1e4)))
    p_short = pool.cdf(np.full(n, math.log1p(-c / 1e4)))

    absolute = False
    try:
        try:
            arith = np.asarray(pool.arithmetic_moments()[0], dtype=np.float64)
        except UnresolvedMoment as exc:
            if exc.reason != "ARITHMETIC_VARIANCE_NOT_REPRESENTED" or not hasattr(pool, "centered_arithmetic_mean"):
                raise
            # A decision needs only the first moment, which can exist in float64
            # even when the variance of the simple return does not fit.
            arith = np.asarray(pool.centered_arithmetic_mean(np.zeros(n)), dtype=np.float64)
        log_mean = np.asarray(pool.log_moments()[0], dtype=np.float64)
    except UnresolvedMoment:
        if not hasattr(pool, "decision_means"):
            raise
        # The checked moments also certify variances and read a mean to a relative bound.  A decision needs the
        # first moments only, in absolute units: a calibrated mean near zero (or a centered mean that cancels by
        # construction) is resolved by the stable first-moment path with an absolute floor.
        arith, log_mean = (np.asarray(v, dtype=np.float64) for v in pool.decision_means())
        absolute = True
    if not (np.isfinite(arith).all() and np.isfinite(log_mean).all()) or np.any(arith < -1.0):
        raise DecisionError("DECISION_VALUE_INVALID", "invalid pooled return moments")
    # The same law shifted by -m: E[expm1(r - m)] = (1 + E[expm1 r]) exp(-m) - 1.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_gross = np.log1p(arith)
    centered_log_gross = log_gross - log_mean
    # For near-total losses, reconstructing the gross moment from a rounded
    # simple return loses its significant digits. Large shifts can also erase
    # a small centered log moment in the subtraction above.
    sensitive = (arith < -0.5) | (
        (log_mean != 0.0)
        & (np.abs(centered_log_gross) <= np.sqrt(np.finfo(float).eps) * np.abs(log_mean))
    )
    recompute = sensitive if hasattr(pool, "centered_arithmetic_mean") else np.zeros(n, dtype=bool)
    if np.any(~recompute & ~np.isfinite(log_gross)):
        raise DecisionError("DECISION_VALUE_INVALID", "pool cannot resolve its centered gross moment")
    base = np.empty_like(arith)
    base[~recompute] = np.expm1(centered_log_gross[~recompute])
    if recompute.any():
        idx = np.flatnonzero(recompute)
        sub = pool.take(idx)
        base[idx] = np.asarray(sub.centered_arithmetic_mean(log_mean[idx], absolute_mean=True) if absolute
                               else sub.centered_arithmetic_mean(log_mean[idx]), dtype=np.float64)
    return _surface(p_long, p_short, 1e4 * arith, c, 1e4 * base, log_mean)


def surface_diagnostics(surf: Mapping, *, p_min: float = 0.5, sides: Sides = "BOTH") -> dict:
    """Return lightweight summary metrics for a native or calibrated decision surface."""
    p_min = _threshold(p_min)
    sides = _sides(sides)
    pl, ps, excess = _native_vectors(surf)
    c = _cost(surf["cost_bps"])
    actions = _candidate_actions(surf, p_min, sides)
    n = int(pl.size)
    long_cand = int(np.count_nonzero(actions > 0))
    short_cand = int(np.count_nonzero(actions < 0))
    hold_cand = n - long_cand - short_cand
    e_long = _numeric(surf["e_long_bps"])
    e_short = _numeric(surf["e_short_bps"]) if "e_short_bps" in surf else -excess - c
    return {
        "rows": n,
        "cost_bps": c,
        "calibrated": _calibrated_marker(surf),
        "p_min": p_min,
        "sides": sides,
        "candidate_long": long_cand,
        "candidate_short": short_cand,
        "candidate_hold": hold_cand,
        "candidate_trade_rate": (long_cand + short_cand) / n if n else 0.0,
        "mean_p_long": float(pl.mean()) if n else None,
        "mean_p_short": float(ps.mean()) if n else None,
        "mean_excess_bps": float(excess.mean()) if n else None,
        "mean_e_long_bps": float(e_long.mean()) if n else None,
        "mean_e_short_bps": float(e_short.mean()) if n else None,
        "positive_e_long_rate": float(np.mean(e_long > 0.0)) if n else 0.0,
        "positive_e_short_rate": float(np.mean(e_short > 0.0)) if n else 0.0,
    }


# ----------------------------------------------------------------------------------------------- probability calibration
def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), P_CLIP, 1.0 - P_CLIP)
    return np.log(p) - np.log1p(-p)


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(under="ignore"):
        odds = np.exp(-np.abs(x))
    small = odds / (1.0 + odds)
    return np.where(x < 0.0, small, 1.0 - small)


def _design_effect(times) -> float:
    """Rows per issued UTC day: a cross-section of coins and overlapping labels issued on one day move together, so
    they carry about one day of evidence about the Platt slope, not one row each (1.0 without clocks)."""
    if times is None or len(times) == 0:
        return 1.0
    return float(len(times)) / float(np.unique(np.asarray(times, dtype=np.int64) // DAY_NS).size)


def _fit_platt(p, y, ridge: float, deff: float = 1.0) -> tuple[float, float]:
    """``argmin`` of the logistic loss of ``sigmoid(a + b logit p)`` plus ``ridge a^2 + ridge var(logit p) (b - 1)^2``.

    The prior is worth about ``ridge`` rows whatever the sample size, and the slope penalty is measured in the
    spread of the input logits, so a narrow but informative raw spread can open its slope as N grows (the former
    ``ridge * N / 100`` penalty pinned the slope near 1). ``deff`` (rows per independent cluster,
    :func:`_design_effect`) counts the prior in clusters, not rows: many correlated rows from few days no longer
    let a noisy slope run away from the identity. Newton with a box ``0 <= b <= PLATT_SLOPE_MAX``.
    """
    if not math.isfinite(ridge) or ridge < 0.0:
        raise DecisionError("DECISION_CALIBRATION_INVALID", "Platt ridge penalty must be finite and non-negative")
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0:
        return 0.0, 1.0
    x = _logit(p)
    sign = 1.0 - 2.0 * y
    a, b = 0.0, 1.0
    # Only the slope prior is counted in clusters: the level is well identified by the pooled base rate, and pinning
    # it would make the slope absorb the shift.
    lam_a = ridge
    lam_b = ridge * deff * max(float(np.var(x)), 1e-4)

    def loss(intercept: float, slope: float) -> float:
        # Signed margin avoids cancellation when the correct logit is large.
        margin = sign * (intercept + slope * x)
        return float(np.logaddexp(0.0, margin).sum() + lam_a * intercept * intercept + lam_b * (slope - 1.0) ** 2)

    value = loss(a, b)
    for _ in range(PLATT_MAX_ITER):
        logits = a + b * x
        # Evaluate the error on the observed side even when the other side rounds to one.
        r = sign * _sigmoid(sign * logits)
        # No absolute gradient stop: with a tiny ridge the optimum sits where the data gradient is far below any
        # fixed threshold (separable symmetric rows); the step-size and no-improvement stops end the iteration.
        g = np.array([float(r.sum()) + 2.0 * lam_a * a, float((r * x).sum()) + 2.0 * lam_b * (b - 1.0)])
        tail = _sigmoid(-np.abs(logits))
        w = tail * (1.0 - tail)
        h00 = float(w.sum()) + 2.0 * lam_a
        h01 = float((w * x).sum())
        h11 = float((w * x * x).sum()) + 2.0 * lam_b
        hmat = np.array([[h00, h01], [h01, h11]], dtype=np.float64)
        try:
            step = np.linalg.solve(hmat, g)
        except np.linalg.LinAlgError as exc:
            raise DecisionError("DECISION_CALIBRATION_SINGULAR", "Platt curvature is singular") from exc
        if not np.isfinite(step).all():
            raise DecisionError("DECISION_CALIBRATION_NONFINITE", "non-finite Platt update")
        directional_gain = float(g @ step)
        if directional_gain <= 0.0:
            # Guard against extreme numerical ill-conditioning turning a Newton step uphill.
            damp = max(1e-12, 1e-6 * max(h00, h11, 1.0))
            try:
                step = np.linalg.solve(hmat + damp * np.eye(2), g)
            except np.linalg.LinAlgError as exc:
                raise DecisionError("DECISION_CALIBRATION_SINGULAR", "Platt curvature is singular") from exc
            directional_gain = float(g @ step)
            if not np.isfinite(step).all() or directional_gain <= 0.0:
                break
        if float(np.abs(step).max()) < 1e-10:
            break
        # Extreme input logits can give a small Hessian and an overshooting Newton step.
        step_size = 1.0
        accepted = False
        for _ in range(48):
            na = a - step_size * float(step[0])
            nb = min(PLATT_SLOPE_MAX, max(0.0, b - step_size * float(step[1])))
            if na == a and nb == b:
                break
            candidate = loss(na, nb)
            if math.isfinite(candidate) and candidate < value and (
                    candidate <= value - 1e-4 * step_size * directional_gain or nb in (0.0, PLATT_SLOPE_MAX)):
                a, b, value = na, nb, candidate
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            break  # No representable improvement over the best iterate.
    return float(a), float(b)


def _platt_affine(a: float, b: float, p):
    p_arr = np.asarray(p, dtype=np.float64)
    logit = _logit(p_arr)
    affine = a + b * logit
    scale = max(abs(a), abs(b))
    if scale < 2.0 ** 40:
        return affine

    # Work at a common scale to find cancellation even if b*logit overflows.
    # The guard allows for rounding across the clipped logit range and the
    # entire interval where either sigmoid tail can remain representable.
    close = np.abs(a / scale + (b / scale) * logit) <= 64.0 * np.finfo(np.float64).eps + 800.0 / scale
    if np.any(close):
        scalar_input = p_arr.ndim == 0
        p_view = np.atleast_1d(p_arr)
        close_view = np.atleast_1d(close)
        clipped = np.clip(p_view[close_view], P_CLIP, 1.0 - P_CLIP)
        values, index = np.unique(clipped, return_inverse=True)
        with localcontext(Context(prec=450)):
            da, db = Decimal.from_float(float(a)), Decimal.from_float(float(b))
            logits = []
            for value in values:
                q = Decimal.from_float(float(value))
                logits.append(float(da + db * (q / (1 - q)).ln()))
        updated = np.array(np.atleast_1d(affine), copy=True)
        updated[close_view] = np.asarray(logits, dtype=np.float64)[index]
        return updated[0] if scalar_input else updated.reshape(p_arr.shape)
    return affine


def _apply_prob(method: str, params: Mapping, p):
    p = np.asarray(p, dtype=np.float64)
    if method == "identity":
        return p.copy()
    if method == "platt":
        # A finite fitted slope can put the affine logit outside float64.
        # Its overflow sign still gives the correct saturated probability.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return _sigmoid(_platt_affine(params["a"], params["b"], p))
    if method == "climatology":
        return np.full(p.shape, float(params["rate"]), dtype=np.float64)
    if method in OPT_IN_PROBABILITY_METHODS:
        return np.interp(p, np.linspace(0.0, 1.0, GRID_N), [params[k] for k in _GRID_KEYS])
    raise DecisionError("DECISION_METHOD_UNSUPPORTED", method)


def _fit_prob(method: str, p, y, times=None) -> dict:
    if method == "identity":
        return {}
    if method == "platt":
        a, b = _fit_platt(p, y, PLATT_RIDGE, _design_effect(times))
        return {"a": a, "b": b}
    if len(y) == 0:
        raise DecisionError("DECISION_CALIBRATION_INVALID", f"cannot fit {method} on empty outcomes")
    if method in OPT_IN_PROBABILITY_METHODS:
        from .isotonic import IsotonicProbability, venn_abers
        grid = np.linspace(0.0, 1.0, GRID_N)
        p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if method == "isotonic":
            vals = IsotonicProbability.fit(p, y).apply(grid)
            return {k: float(min(max(v, 0.0), 1.0)) for k, v in zip(_GRID_KEYS, vals)}
        lo, hi, vals = venn_abers(p, y, grid)
        out = {k: float(min(max(v, 0.0), 1.0)) for k, v in zip(_GRID_KEYS, vals)}
        out.update({k: float(min(max(v, 0.0), 1.0)) for k, v in zip(_VA_LO_KEYS, lo)})
        out.update({k: float(min(max(v, 0.0), 1.0)) for k, v in zip(_VA_HI_KEYS, hi)})
        return out
    return {"rate": float(np.mean(y))}


def _times(values, n: int) -> np.ndarray:
    try:
        timestamps = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError("DECISION_SHAPE_INVALID", "expected aligned integer timestamps") from exc
    if timestamps.shape != (n,) or (
        n
        and (
            timestamps.dtype.kind not in "iu"
            or (timestamps.dtype.kind == "u" and np.any(timestamps > np.iinfo(np.int64).max))
        )
    ):
        raise DecisionError("DECISION_SHAPE_INVALID", "expected aligned integer timestamps in UTC nanoseconds")
    timestamps = timestamps.astype(np.int64, copy=False)
    if np.any(timestamps == np.iinfo(np.int64).min):
        raise DecisionError("DECISION_VALUE_INVALID", "missing UTC timestamp (NaT)")
    return timestamps


def _label_times(values, n: int) -> np.ndarray:
    available = _times(values, n)
    # stack_label_available uses INT64_MAX when the exit bar is missing.
    if np.any(available == np.iinfo(np.int64).max):
        raise DecisionError("DECISION_VALUE_INVALID", "missing label availability (unknown exit bar)")
    return available


def _calibration_split(asof, n: int, holdout: float, label_available):
    """Keep complete issue cohorts on one side and purge late fit outcomes when their times are known."""
    if _is_bool(holdout):
        raise DecisionError("DECISION_HOLDOUT_INVALID", "holdout must be a fraction in (0, 1)")
    try:
        holdout = float(holdout)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DecisionError("DECISION_HOLDOUT_INVALID", "holdout must be a fraction in (0, 1)") from exc
    if not 0.0 < holdout < 1.0:
        raise DecisionError("DECISION_HOLDOUT_INVALID", f"holdout must lie in (0, 1), got {holdout!r}")

    issue = _times(asof, n)
    order = np.argsort(issue, kind="stable")
    sorted_issue = issue[order]
    available = None if label_available is None else _label_times(label_available, n)
    if available is not None and np.any(available < issue):
        raise DecisionError("DECISION_VALUE_INVALID", "label availability precedes issue time")
    breaks = np.flatnonzero(sorted_issue[1:] != sorted_issue[:-1]) + 1
    if not breaks.size:
        return order[:0], order[:0], order
    k = int(breaks[np.argmin(np.abs(breaks - n * (1.0 - holdout)))])
    train = order[:k]
    if available is not None:
        train = train[available[train] < sorted_issue[k]]
    return train, order[k:], order


@dataclass(frozen=True)
class NetProbabilityCalibration:
    """Calibration of one side's ``P(net > 0)``: the admitted method and its parameters (refitted on every row)."""

    side: str
    cost_bps: float
    method: str
    params: Mapping
    rows: int
    held_out_brier: Mapping
    revision: str = field(init=False)

    def __post_init__(self):
        if self.side not in ("long", "short") or self.method not in ALL_PROBABILITY_METHODS:
            raise DecisionError("DECISION_CALIBRATION_INVALID", f"{self.side}/{self.method}")
        cost = _cost(self.cost_bps)
        rows = _non_negative_int(self.rows, "rows")
        va_bounds = self.method == "venn_abers" and any(str(k).startswith("lo") for k in self.params)
        required = {"identity": (), "platt": ("a", "b"), "climatology": ("rate",),
                    "isotonic": _GRID_KEYS,
                    "venn_abers": _GRID_KEYS + (_VA_LO_KEYS + _VA_HI_KEYS if va_bounds else ())}[self.method]
        params = _frozen_numbers(self.params, required, exact_keys=True)
        if self.method in OPT_IN_PROBABILITY_METHODS and not all(0.0 <= params[k] <= 1.0 for k in _GRID_KEYS):
            raise DecisionError("DECISION_CALIBRATION_INVALID", f"{self.method} map must lie in [0, 1]")
        if self.method == "climatology" and not 0.0 <= params["rate"] <= 1.0:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "climatology must lie in [0, 1]")
        held_out = _frozen_numbers(
            self.held_out_brier,
            allowed_keys=ALL_PROBABILITY_METHODS,
            min_value=0.0,
            max_value=1.0,
        )
        object.__setattr__(self, "cost_bps", cost)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "held_out_brier", held_out)
        object.__setattr__(self, "revision", _canonical(self._body(), allow_nan=False))

    def _body(self) -> dict:
        return {
            "schema_version": PROBABILITY_SCHEMA,
            "side": self.side,
            "cost_bps": self.cost_bps,
            "method": self.method,
            "params": dict(self.params),
            "rows": self.rows,
            "held_out_brier": dict(self.held_out_brier),
        }

    def as_document(self) -> dict:
        return {**self._body(), "revision": self.revision}

    def to_json(self) -> str:
        return json.dumps(self.as_document(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def skill_score(self) -> float | None:
        """Held-out Brier Skill Score relative to climatology, or ``None`` when unavailable."""
        base = self.held_out_brier.get("climatology")
        selected = self.held_out_brier.get(self.method)
        if base is None or selected is None or base == 0.0:
            return None
        return float(1.0 - selected / base)

    def __reduce__(self):
        return (
            type(self),
            (self.side, self.cost_bps, self.method, dict(self.params), self.rows, dict(self.held_out_brier)),
        )

    @classmethod
    def from_document(cls, doc: Mapping) -> "NetProbabilityCalibration":
        schema = doc.get("schema_version") if isinstance(doc, Mapping) else None
        if not isinstance(schema, str) or schema != PROBABILITY_SCHEMA:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "unknown schema")
        _verify_document_revision(
            doc,
            "calibration content was altered",
            required=("side", "cost_bps", "method", "params", "rows", "held_out_brier"),
        )
        if not _is_real_number(doc["cost_bps"]) or type(doc["rows"]) is not int:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed probability document")
        try:
            cal = cls(
                doc["side"],
                float(doc["cost_bps"]),
                doc["method"],
                doc["params"],
                doc["rows"],
                doc["held_out_brier"],
            )
        except DecisionError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed probability document") from exc
        if cal.revision != doc.get("revision") or cal.as_document() != doc:
            raise DecisionError("DECISION_CALIBRATION_HASH_MISMATCH", "calibration content was altered")
        return cal

    @classmethod
    def from_json(cls, raw: str | bytes | bytearray) -> "NetProbabilityCalibration":
        return cls.from_document(_parse_json_mapping(raw))

    def apply(self, p):
        p = _numeric(p)
        if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
            raise DecisionError("DECISION_VALUE_INVALID", "probabilities must lie in [0, 1]")
        return _apply_prob(self.method, self.params, p)

    def interval(self, p):
        """Venn-Abers ``(p0, p1)`` at the raw probabilities ``p`` (method venn_abers with stored bounds), else None."""
        if self.method != "venn_abers" or "lo0" not in self.params:
            return None
        p = _numeric(p)
        if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
            raise DecisionError("DECISION_VALUE_INVALID", "probabilities must lie in [0, 1]")
        g = np.linspace(0.0, 1.0, GRID_N)
        return (np.interp(p, g, [self.params[k] for k in _VA_LO_KEYS]),
                np.interp(p, g, [self.params[k] for k in _VA_HI_KEYS]))

    def gate(self, p, *, p_min: float = 0.5, max_width: float = 0.2):
        """``decision_sizing.venn_abers_gate`` on the stored interval (None without one)."""
        iv = self.interval(p)
        if iv is None:
            return None
        from .decision_sizing import venn_abers_gate
        return venn_abers_gate(iv[0], iv[1], p_min=p_min, max_width=max_width)

    @classmethod
    def fit(
        cls,
        side: str,
        p,
        outcome,
        asof,
        *,
        cost_bps,
        holdout: float = DEFAULT_HOLDOUT,
        min_rows: int = MIN_FIT_ROWS,
        label_available=None,
        methods: Sequence[str] = PROBABILITY_METHODS,
    ) -> "NetProbabilityCalibration":
        """Fit a side's cost event. Supply publication clocks to purge immature labels in method selection.
        ``methods``: the candidate set (default: the three v1 methods; add ``"isotonic"`` / ``"venn_abers"`` to opt in)."""
        outcome = _numeric(outcome, allow_bool=True)
        split = _calibration_split(asof, outcome.size, holdout, label_available)
        return cls._fit_rows(side, p, outcome, cost_bps, min_rows, split, methods=methods,
                             times=_times(asof, outcome.size))

    @classmethod
    def _fit_rows(cls, side, p, outcome, cost_bps, min_rows, split,
                  methods: Sequence[str] = PROBABILITY_METHODS, times=None) -> "NetProbabilityCalibration":
        methods = tuple(methods)
        if not methods or not set(methods) <= set(ALL_PROBABILITY_METHODS):
            raise DecisionError("DECISION_METHOD_UNSUPPORTED", f"methods must be drawn from {ALL_PROBABILITY_METHODS}")
        min_rows = _fit_min_rows(min_rows)
        c = _cost(cost_bps)
        p, y = _numeric(p), _numeric(outcome, allow_bool=True)
        if p.shape != y.shape or p.ndim != 1:
            raise DecisionError("DECISION_SHAPE_INVALID", "p, outcome and asof must be aligned vectors")
        if not np.isin(y, (0.0, 1.0)).all():
            raise DecisionError("DECISION_VALUE_INVALID", "outcome must be 0 or 1")
        if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
            raise DecisionError("DECISION_VALUE_INVALID", "probabilities must lie in [0, 1]")
        fit, check, order = split
        scores = {}
        if len(fit) >= min_rows and len(check):
            for m in methods:
                prm = _fit_prob(m, p[fit], y[fit], None if times is None else times[fit])
                scores[m] = float(np.mean((_apply_prob(m, prm, p[check]) - y[check]) ** 2))
            best = min(methods, key=lambda m: (scores[m], methods.index(m)))
        else:
            best = "identity"
        params = _fit_prob(best, p[order], y[order], None if times is None else times[order])
        if best == "platt" and params["b"] == 0.0 and "climatology" in methods:
            # A Platt map at the zero-slope bound is the base rate: store it as the climatology it is.
            best, params = "climatology", _fit_prob("climatology", p[order], y[order])
        return cls(side, c, best, params, int(len(y)), scores)


# ----------------------------------------------------------------------------------------------- expected-return calibration
@dataclass(frozen=True)
class ExpectedReturnCalibration:
    """Calibration of the expected gross return (bps): ``identity``, ``linear`` (shrunk ``a + b E``) or the mean."""

    cost_bps: float
    method: str
    params: Mapping
    rows: int
    held_out_mse: Mapping
    revision: str = field(init=False)

    def __post_init__(self):
        if self.method not in ALL_EXPECTED_METHODS:
            raise DecisionError("DECISION_CALIBRATION_INVALID", self.method)
        cost = _cost(self.cost_bps)
        rows = _non_negative_int(self.rows, "rows")
        required = {"identity": (), "linear": ("a", "b"), "climatology": ("mean",),
                    "linear_zero": ("b",), "linear_zero_soft": ("b",)}[self.method]
        params = _frozen_numbers(self.params, required, exact_keys=True)
        held_out = _frozen_numbers(
            self.held_out_mse,
            allowed_keys=ALL_EXPECTED_METHODS,
            min_value=0.0,
        )
        object.__setattr__(self, "cost_bps", cost)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "held_out_mse", held_out)
        object.__setattr__(self, "revision", _canonical(self._body(), allow_nan=False))

    def _body(self) -> dict:
        return {
            "schema_version": EXPECTED_SCHEMA,
            "cost_bps": self.cost_bps,
            "method": self.method,
            "params": dict(self.params),
            "rows": self.rows,
            "held_out_mse": dict(self.held_out_mse),
        }

    def as_document(self) -> dict:
        return {**self._body(), "revision": self.revision}

    def to_json(self) -> str:
        return json.dumps(self.as_document(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def skill_score(self) -> float | None:
        """Held-out MSE skill score (1 - MSE / MSE_climatology), or ``None`` when unavailable."""
        base = self.held_out_mse.get("climatology")
        selected = self.held_out_mse.get(self.method)
        if base is None or selected is None or base == 0.0:
            return None
        return float(1.0 - selected / base)

    def __reduce__(self):
        return (
            type(self),
            (self.cost_bps, self.method, dict(self.params), self.rows, dict(self.held_out_mse)),
        )

    @classmethod
    def from_document(cls, doc: Mapping) -> "ExpectedReturnCalibration":
        schema = doc.get("schema_version") if isinstance(doc, Mapping) else None
        if not isinstance(schema, str) or schema != EXPECTED_SCHEMA:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "unknown schema")
        _verify_document_revision(
            doc,
            "expected-return document was altered",
            required=("cost_bps", "method", "params", "rows", "held_out_mse"),
        )
        if not _is_real_number(doc["cost_bps"]) or type(doc["rows"]) is not int:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed expected-return document")
        try:
            cal = cls(
                float(doc["cost_bps"]),
                doc["method"],
                doc["params"],
                doc["rows"],
                doc["held_out_mse"],
            )
        except DecisionError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed expected-return document") from exc
        if cal.revision != doc.get("revision") or cal.as_document() != doc:
            raise DecisionError("DECISION_CALIBRATION_HASH_MISMATCH", "expected-return document was altered")
        return cal

    @classmethod
    def from_json(cls, raw: str | bytes | bytearray) -> "ExpectedReturnCalibration":
        return cls.from_document(_parse_json_mapping(raw))

    @staticmethod
    def _fit(method: str, e: np.ndarray, y: np.ndarray) -> dict:
        if method == "identity":
            return {}
        if len(y) == 0:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "cannot fit expected return on empty outcomes")
        if method in ("linear_zero", "linear_zero_soft"):
            # power-of-two scaling (as the linear branch) keeps the sums finite; t is scale invariant
            if float(np.abs(e).max()) == 0.0 or float(np.abs(y).max()) == 0.0:
                return {"b": 0.0}
            _, ey = math.frexp(float(np.abs(y).max()))
            _, ex = math.frexp(float(np.abs(e).max()))
            xx, yy = np.ldexp(e, -ex), np.ldexp(y, -ey)
            sxx = float(np.sum(xx * xx))
            bs = float(np.sum(xx * yy)) / sxx
            uu = yy - bs * xx
            se = math.sqrt(float(np.sum(xx * xx * uu * uu))) / sxx
            try:
                t2 = (bs / se) ** 2 if se > 0.0 else math.inf
            except OverflowError:
                t2 = math.inf
            if method == "linear_zero_soft":
                shrink = 1.0 if math.isinf(t2) else t2 / (t2 + LINEAR_ZERO_T ** 2)
            else:
                shrink = max(0.0, 1.0 - LINEAR_ZERO_T ** 2 / (t2 + 1e-12))
            try:
                b = math.ldexp(bs * shrink, ey - ex)
            except OverflowError:
                b = LINEAR_ZERO_MAX if bs > 0 else 0.0
            return {"b": float(np.clip(b, 0.0, LINEAR_ZERO_MAX)) if math.isfinite(b) else 0.0}
        with np.errstate(over="ignore", invalid="ignore"):
            mean_y = float(y.mean())
            if method == "climatology" and math.isfinite(mean_y):
                return {"mean": mean_y}
            if method == "linear" and math.isfinite(mean_y):
                # Constant forecast carries zero directional variance; avoid rounding noise in e - mean(e).
                if float(np.ptp(e)) == 0.0:
                    return {"a": mean_y, "b": 0.0}
                mean_e = float(e.mean())
                ec = e - mean_e
                var_e = float(np.mean(ec * ec))
                den = var_e * (1.0 + EXPECTED_RIDGE_ROWS / len(y)) + 1e-12 / len(y)
                cov = float(np.mean(ec * (y - mean_y)))
                if math.isfinite(den) and den > 0.0 and math.isfinite(cov):
                    b = cov / den
                    a = mean_y - b * mean_e
                    if math.isfinite(a) and math.isfinite(b):
                        return {"a": a, "b": b}

        # Power-of-two scaling preserves the original regression and variance
        # floor when only an intermediate product or sum exceeds float64.
        _, ey = math.frexp(float(np.abs(y).max()))
        yy = np.ldexp(y, -ey)
        my = float(np.clip(yy.mean(), yy.min(), yy.max()))
        if method == "climatology":
            return {"mean": math.ldexp(my, ey)}
        _, ex = math.frexp(max(1e-6, float(np.abs(e).max())))
        xx = np.ldexp(e, -ex)
        mx = float(np.clip(xx.mean(), xx.min(), xx.max()))
        xc = xx - mx
        var = float(np.mean(xc * xc))
        den = var * (1.0 + EXPECTED_RIDGE_ROWS / len(y)) + math.ldexp(1e-6, -ex) ** 2 / len(y)
        slope = float(np.mean(xc * (yy - my))) / den if den and np.ptp(xx) else 0.0
        try:
            return {"a": math.ldexp(my - slope * mx, ey), "b": math.ldexp(slope, ey - ex)}
        except OverflowError as exc:
            raise DecisionError("DECISION_CALIBRATION_NONFINITE", "unrepresentable linear calibration") from exc

    @staticmethod
    def _apply(method: str, params: Mapping, e: np.ndarray) -> np.ndarray:
        e = np.asarray(e, dtype=np.float64)
        if method == "identity":
            return e.copy()
        if method == "climatology":
            return np.full(e.shape, float(params["mean"]), dtype=np.float64)
        if method in ("linear_zero", "linear_zero_soft"):
            return params["b"] * e
        return params["a"] + params["b"] * e

    def apply(self, mean_bps):
        e = _numeric(mean_bps)
        if not np.isfinite(e).all():
            raise DecisionError("DECISION_VALUE_INVALID", "expected returns must be finite")
        with np.errstate(over="ignore", invalid="ignore"):
            value = self._apply(self.method, self.params, e)
        if not np.isfinite(value).all():
            raise DecisionError("DECISION_CALIBRATION_NONFINITE", "unrepresentable calibrated return")
        return value

    @classmethod
    def fit(
        cls,
        mean_bps,
        realised_bps,
        asof,
        *,
        cost_bps,
        holdout: float = DEFAULT_HOLDOUT,
        min_rows: int = MIN_FIT_ROWS,
        label_available=None,
        methods=DEFAULT_EXPECTED_CANDIDATES,
    ) -> "ExpectedReturnCalibration":
        """Fit gross returns. Supply publication clocks to purge immature labels in method selection."""
        realised_bps = _numeric(realised_bps)
        split = _calibration_split(asof, realised_bps.size, holdout, label_available)
        return cls._fit_rows(mean_bps, realised_bps, cost_bps, min_rows, split, methods=methods)

    @classmethod
    def _fit_rows(cls, mean_bps, realised_bps, cost_bps, min_rows, split, *,
                  methods=DEFAULT_EXPECTED_CANDIDATES) -> "ExpectedReturnCalibration":
        methods = tuple(methods)
        if not methods or any(m not in ALL_EXPECTED_METHODS for m in methods):
            raise DecisionError("DECISION_CALIBRATION_INVALID", f"expected methods must be among {ALL_EXPECTED_METHODS}")
        min_rows = _fit_min_rows(min_rows)
        c = _cost(cost_bps)
        e, y = _numeric(mean_bps), _numeric(realised_bps)
        if e.shape != y.shape or e.ndim != 1:
            raise DecisionError("DECISION_SHAPE_INVALID", "mean, realised and asof must be aligned vectors")
        if not (np.isfinite(e).all() and np.isfinite(y).all()):
            raise DecisionError("DECISION_VALUE_INVALID", "expected and realised returns must be finite")
        fit, check, order = split
        scores = {}
        if len(fit) >= min_rows and len(check):
            for m in methods:
                prm = cls._fit(m, e[fit], y[fit])
                with np.errstate(over="ignore", invalid="ignore"):
                    residual = cls._apply(m, prm, e[check]) - y[check]
                    mse = float(np.mean(residual ** 2))
                    if not math.isfinite(mse):
                        peak = float(np.max(np.abs(residual)))
                        if math.isfinite(peak) and peak > 0.0:
                            mse = peak * (peak * float(np.mean((residual / peak) ** 2)))
                if not math.isfinite(mse):
                    raise DecisionError("DECISION_CALIBRATION_NONFINITE", "unrepresentable held-out squared error")
                scores[m] = mse
            best = min(methods, key=lambda m: (scores[m], methods.index(m)))
        else:
            best = "identity" if "identity" in methods else methods[0]
        return cls(c, best, cls._fit(best, e[order], y[order]), int(len(y)), scores)


# ----------------------------------------------------------------------------------------------- policy & profitability
def _calibrated_marker(surf: Mapping) -> bool:
    calibrated = surf.get("calibrated")
    if calibrated is not None and not isinstance(calibrated, (bool, np.bool_)):
        raise DecisionError("DECISION_CALIBRATION_INVALID", "calibrated surface marker must be boolean")
    return bool(calibrated)


def _validate_net_consistency(surf: Mapping, excess: np.ndarray, cost_bps: float, *, sides: Sides = "BOTH") -> None:
    """Verify that supplied ``e_long_bps`` / ``e_short_bps`` match ``excess_bps`` and ``cost_bps``."""
    long_net, short_net = _net_returns(excess, cost_bps, error_code="DECISION_VALUE_INVALID")
    pairs = (("e_long_bps", long_net),) if sides == "LONG_ONLY" else (("e_long_bps", long_net), ("e_short_bps", short_net))
    for field_name, derived in pairs:
        if field_name in surf:
            supplied = _numeric(surf[field_name])
            if supplied.shape != excess.shape:
                raise DecisionError("DECISION_SHAPE_INVALID", "calibrated net amounts must align")
            if not np.array_equal(supplied, derived):
                raise DecisionError("DECISION_VALUE_INVALID", "calibrated net amounts do not match excess and cost")


def _candidate_actions(surf: Mapping, p_min: float, sides: Sides) -> np.ndarray:
    try:
        p_long = _numeric(surf["p_long"])
        p_short = surf["p_short"] if sides == "BOTH" else surf.get("p_short", np.zeros_like(p_long))
        pl, ps, long_net = _surface_vectors(p_long, p_short, surf["e_long_bps"])
        long_ok = (pl >= p_min) & (long_net > 0.0)
        if sides == "LONG_ONLY":
            return long_ok.astype(np.int8)
        short_net = _numeric(surf["e_short_bps"])
    except KeyError as exc:
        raise DecisionError("DECISION_SHAPE_INVALID", f"missing decision field {exc}") from exc
    if short_net.shape != pl.shape:
        raise DecisionError("DECISION_SHAPE_INVALID", "short net returns must align with the probabilities")
    if not np.isfinite(short_net).all():
        raise DecisionError("DECISION_VALUE_INVALID", "non-finite short net return")
    short_ok = (ps >= p_min) & (short_net > 0.0)
    prefer_short = short_ok & (~long_ok | (short_net > long_net))
    return np.where(prefer_short, -1, long_ok).astype(np.int8)


def _profitability(
    issue: np.ndarray,
    available: np.ndarray | None,
    actions: np.ndarray,
    realised_bps: np.ndarray,
    cost_bps: float,
    side: int,
    min_trade_rows: int,
    mapping_tested: bool,
) -> dict:
    traded = actions == side
    if available is not None and traded.any() and not np.any(available[traded] < issue[traded]):
        # A label that matures more than a week after issue breaks the weekly block bootstrap. A rare such trade
        # (an outage or a long holiday; at most LABEL_SPAN_MAX_FRACTION of the side) leaves the evidence; more of
        # them still disable the side (LABEL_SPAN_EXCEEDS_BLOCK below).
        long_span = traded & (available > issue.clip(max=np.iinfo(np.int64).max - WEEK_NS) + WEEK_NS)
        n_long = int(long_span.sum())
        if n_long and n_long <= LABEL_SPAN_MAX_FRACTION * int(traded.sum()):
            traded = traded & ~long_span
    rows = int(traded.sum())
    with np.errstate(over="ignore", invalid="ignore"):
        net = side * realised_bps[traded] - cost_bps
    if not np.isfinite(net).all():
        raise DecisionError("DECISION_CALIBRATION_NONFINITE", "unrepresentable net profitability outcome")
    _, blocks = np.unique(issue // WEEK_NS, return_inverse=True)
    counts = (
        np.bincount(blocks[traded], minlength=int(blocks.max()) + 1)
        if blocks.size
        else np.zeros(0, dtype=np.int64)
    )
    shift = 0
    if rows:
        peak = float(np.abs(net).max())
        # A bootstrap draw can repeat its most populated block in every slot.
        terms = max(2, rows, counts.size * int(counts.max()))
        if peak >= np.finfo(np.float64).max / terms:
            # Leave room for the worst draw with the smallest power-of-two shift
            # implied by the exponents. Modest contributions need not be erased.
            shift = math.frexp(peak)[1] + (terms - 1).bit_length() - 1023
            with np.errstate(under="ignore"):
                net = np.ldexp(net, -shift)
    if shift:
        low, high = float(net.min()), float(net.max())

    def restore(value) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise DecisionError("DECISION_CALIBRATION_NONFINITE", "unrepresentable profitability statistic")
        if shift:
            # An average or percentile lies inside the range of the selected
            # outcomes. Clamp summation roundoff before restoring their scale.
            value = math.ldexp(min(high, max(low, value)), shift)
        return value

    evidence = {
        "status": "DISABLED",
        "rows": rows,
        "mean_net_bps": restore(net.mean()) if rows else None,
        "ci95_bps": None,
        "active_blocks": int(np.count_nonzero(counts)),
        "reason": None,
        "effective_blocks": float(rows * rows / float((counts.astype(np.float64) ** 2).sum())) if rows else 0.0,
        "max_block_row_share": float(counts.max() / rows) if rows else 0.0,
    }
    if available is None:
        evidence["reason"] = "MATURITY_UNAVAILABLE"
    elif np.any(available[traded] < issue[traded]):
        raise DecisionError("DECISION_VALUE_INVALID", "label availability precedes issue time")
    elif not mapping_tested:
        evidence["reason"] = "CALIBRATION_MAPPING_UNVERIFIED"
    elif rows < min_trade_rows:
        evidence["reason"] = "INSUFFICIENT_ROWS"
    elif np.any(available[traded] > issue[traded].clip(max=np.iinfo(np.int64).max - WEEK_NS) + WEEK_NS):
        evidence["reason"] = "LABEL_SPAN_EXCEEDS_BLOCK"
    elif evidence["active_blocks"] < MIN_ACTIVE_BLOCKS:
        evidence["reason"] = "INSUFFICIENT_ACTIVE_BLOCKS"
    else:
        sums = np.bincount(blocks[traded], weights=net, minlength=counts.size)
        n_blocks = counts.size
        rng = np.random.default_rng(0)
        means = np.empty(BOOTSTRAP_DRAWS, dtype=np.float64)
        # Chunked vectorization preserves the exact RNG draw stream while bounding peak memory.
        chunk = max(1, min(BOOTSTRAP_DRAWS, _BOOTSTRAP_CHUNK_CELLS // max(1, n_blocks)))
        for start in range(0, BOOTSTRAP_DRAWS, chunk):
            stop = min(start + chunk, BOOTSTRAP_DRAWS)
            sample = rng.integers(n_blocks, size=(stop - start, n_blocks))
            sizes = counts[sample].sum(axis=1)
            if np.any(sizes == 0):
                evidence["reason"] = "BOOTSTRAP_EMPTY_SAMPLE"
                return evidence
            means[start:stop] = sums[sample].sum(axis=1) / sizes
        lo, hi = map(restore, np.quantile(means, [0.025, 0.975]))
        evidence["ci95_bps"] = [lo, hi]
        evidence["status"] = "ENABLED" if lo > 0.0 else "DISABLED"
        evidence["reason"] = None if lo > 0.0 else "NON_POSITIVE_LOWER_BOUND"
    return evidence


@dataclass(frozen=True)
class DecisionCalibration:
    """Decision mapping and held-out profitability evidence for a fixed policy."""

    long: NetProbabilityCalibration
    short: NetProbabilityCalibration | None
    expected: ExpectedReturnCalibration
    sides: Sides = "BOTH"
    p_min: float = 0.5
    min_trade_rows: int = MIN_FIT_ROWS
    profitability: Mapping = field(default_factory=dict)
    available_from_ns: int | None = None
    revision: str = field(init=False)

    def __post_init__(self):
        _sides(self.sides)
        if not isinstance(self.long, NetProbabilityCalibration) or not isinstance(
            self.expected, ExpectedReturnCalibration
        ):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid component calibration objects")
        if self.short is not None and not isinstance(self.short, NetProbabilityCalibration):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "expected a short probability calibration")
        if self.long.side != "long" or (self.short is None) != (self.sides == "LONG_ONLY"):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "calibrated sides do not match the decision policy")
        costs = {self.long.cost_bps, self.expected.cost_bps}
        if self.short is not None:
            if self.short.side != "short":
                raise DecisionError("DECISION_CALIBRATION_INVALID", "expected a short probability calibration")
            costs.add(self.short.cost_bps)
        if len(costs) != 1:
            raise DecisionError("DECISION_COST_MISMATCH", "inconsistent calibration costs")
        object.__setattr__(self, "p_min", _threshold(self.p_min))
        min_trade_rows = _positive_int(self.min_trade_rows, "min_trade_rows")
        object.__setattr__(self, "min_trade_rows", min_trade_rows)
        cutoff = self.available_from_ns
        if cutoff is not None:
            if not _is_real_int(cutoff) or not np.iinfo(np.int64).min < cutoff < np.iinfo(np.int64).max:
                raise DecisionError("DECISION_CALIBRATION_INVALID", "expected a usable integer availability cutoff")
            cutoff = int(cutoff)
        object.__setattr__(self, "available_from_ns", cutoff)

        if not isinstance(self.profitability, Mapping):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "profitability must be a mapping")
        expected_sides = {"long"} if self.short is None else {"long", "short"}
        if self.profitability and set(self.profitability) != expected_sides:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "profitability sides do not match the decision policy")
        evidence = {}
        for side, report in self.profitability.items():
            if (not isinstance(report, Mapping)
                    or set(report) not in (_PROFITABILITY_FIELDS, _PROFITABILITY_FIELDS | _PROFITABILITY_DIAGNOSTICS)):
                raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability report structure")
            entry = dict(report)
            for key in _PROFITABILITY_DIAGNOSTICS & set(report):
                if not _is_real_number(report[key]) or not math.isfinite(float(report[key])) or float(report[key]) < 0.0:
                    raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability diagnostics")
                entry[key] = float(report[key])
            rows = entry["rows"]
            blocks = entry["active_blocks"]
            mean = entry["mean_net_bps"]
            ci = entry["ci95_bps"]
            reason = entry["reason"]
            if (
                not _is_real_int(rows)
                or rows < 0
                or not _is_real_int(blocks)
                or not 0 <= blocks <= rows
            ):
                raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability counts")
            rows, blocks = int(rows), int(blocks)
            if (mean is None) != (rows == 0):
                raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability mean")
            if mean is not None:
                if not _is_real_number(mean):
                    raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability mean")
                mean = float(mean)
                if not math.isfinite(mean):
                    raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability mean")
            if ci is not None:
                if isinstance(ci, (str, bytes, bytearray)) or not isinstance(ci, Sequence) or len(ci) != 2:
                    raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability confidence interval")
                if not (_is_real_number(ci[0]) and _is_real_number(ci[1])):
                    raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability confidence interval")
                ci_pair = (float(ci[0]), float(ci[1]))
                if not (math.isfinite(ci_pair[0]) and math.isfinite(ci_pair[1])) or ci_pair[0] > ci_pair[1]:
                    raise DecisionError("DECISION_CALIBRATION_INVALID", "invalid profitability confidence interval")
            else:
                ci_pair = None
            enabled = (
                ci_pair is not None
                and ci_pair[0] > 0.0
                and rows >= min_trade_rows
                and blocks >= MIN_ACTIVE_BLOCKS
            )
            if (
                entry["status"] != ("ENABLED" if enabled else "DISABLED")
                or (reason is None) != enabled
                or (reason is not None and (not isinstance(reason, str) or not reason))
                or (enabled and cutoff is None)
            ):
                raise DecisionError("DECISION_CALIBRATION_INVALID", "profitability status contradicts the evidence")
            entry["rows"] = rows
            entry["active_blocks"] = blocks
            entry["mean_net_bps"] = mean
            entry["ci95_bps"] = ci_pair
            evidence[side] = MappingProxyType(entry)
        object.__setattr__(self, "profitability", MappingProxyType(evidence))
        object.__setattr__(self, "revision", _canonical(self._body(), allow_nan=False))

    def _body(self) -> dict:
        profitability = {}
        for side, evidence in self.profitability.items():
            ci = evidence["ci95_bps"]
            profitability[side] = {**evidence, "ci95_bps": None if ci is None else list(ci)}
        body = {
            "schema_version": DECISION_CALIBRATION_SCHEMA,
            "sides": self.sides,
            "p_min": self.p_min,
            "profitability": profitability,
            "min_trade_rows": self.min_trade_rows,
            "available_from_ns": self.available_from_ns,
            "block_days": 7,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "min_active_blocks": MIN_ACTIVE_BLOCKS,
            "long": self.long.as_document(),
            "expected": self.expected.as_document(),
        }
        if self.short is not None:
            body["short"] = self.short.as_document()
        return body

    def __reduce__(self):
        plain_prof = {
            side: {**evidence, "ci95_bps": None if evidence["ci95_bps"] is None else list(evidence["ci95_bps"])}
            for side, evidence in self.profitability.items()
        }
        return (
            type(self),
            (
                self.long,
                self.short,
                self.expected,
                self.sides,
                self.p_min,
                self.min_trade_rows,
                plain_prof,
                self.available_from_ns,
            ),
        )

    def is_side_enabled(self, side: Literal["long", "short"]) -> bool:
        """Return whether held-out profitability evidence currently authorizes trading ``side``."""
        if side not in ("long", "short"):
            raise DecisionError("DECISION_SIDES_INVALID", f"expected 'long' or 'short', got {side!r}")
        return self.profitability.get(side, {}).get("status") == "ENABLED"

    def is_serving_at(self, asof_ns: int) -> bool:
        """Return whether ``asof_ns`` strictly follows the matured calibration cutoff and at least one side is enabled."""
        if not _is_real_int(asof_ns):
            raise DecisionError("DECISION_VALUE_INVALID", "asof_ns must be an integer UTC nanosecond timestamp")
        if self.available_from_ns is None or int(asof_ns) <= self.available_from_ns:
            return False
        return self.is_side_enabled("long") or (self.sides == "BOTH" and self.is_side_enabled("short"))

    def summary(self) -> dict:
        """Compact, JSON-serializable operational overview of the calibration and profitability gate."""
        sides_summary = {}
        for side_name, mapping in (("long", self.long), ("short", self.short)):
            if mapping is None:
                continue
            prof = self.profitability.get(side_name)
            sides_summary[side_name] = {
                "method": mapping.method,
                "fit_rows": mapping.rows,
                "brier_skill": mapping.skill_score(),
                "status": prof["status"] if prof is not None else "DISABLED",
                "reason": prof["reason"] if prof is not None else "NO_PROFITABILITY_EVIDENCE",
                "gate_rows": prof["rows"] if prof is not None else 0,
                "active_blocks": prof["active_blocks"] if prof is not None else 0,
                "mean_net_bps": prof["mean_net_bps"] if prof is not None else None,
                "ci95_bps": list(prof["ci95_bps"]) if (prof is not None and prof["ci95_bps"] is not None) else None,
            }
        return {
            "revision": self.revision,
            "cost_bps": self.long.cost_bps,
            "sides": self.sides,
            "p_min": self.p_min,
            "min_trade_rows": self.min_trade_rows,
            "available_from_ns": self.available_from_ns,
            "expected_method": self.expected.method,
            "expected_fit_rows": self.expected.rows,
            "expected_skill": self.expected.skill_score(),
            "side_reports": sides_summary,
        }

    @classmethod
    def fit(
        cls,
        surf: Mapping,
        realised_bps,
        asof,
        *,
        holdout: float = DEFAULT_HOLDOUT,
        min_rows: int = MIN_FIT_ROWS,
        label_available=None,
        sides: Sides = "BOTH",
        p_min: float = 0.5,
        min_trade_rows: int = MIN_FIT_ROWS,
        expected_methods=DEFAULT_EXPECTED_CANDIDATES,
        probability_methods=PROBABILITY_METHODS,
    ) -> "DecisionCalibration":
        """Fit on CALIBRATION rows. Issue and outcome availability clocks are UTC nanoseconds. ``expected_methods``
        restricts the expected-return calibration's held-out method choice (e.g. ``("identity", "linear_zero")``);
        ``probability_methods`` the net-probability choice of both sides (opt-in ``"isotonic"``, ``"venn_abers"``)."""
        return cls._fit_with_maturity(
            surf,
            realised_bps,
            asof,
            label_available,
            holdout=holdout,
            min_rows=min_rows,
            sides=sides,
            p_min=p_min,
            min_trade_rows=min_trade_rows,
            expected_methods=expected_methods,
            probability_methods=probability_methods,
        )

    @classmethod
    def _fit_with_maturity(
        cls,
        surf: Mapping,
        realised_bps,
        asof,
        label_available,
        *,
        holdout: float = DEFAULT_HOLDOUT,
        min_rows: int = MIN_FIT_ROWS,
        sides: Sides = "BOTH",
        p_min: float = 0.5,
        min_trade_rows: int = MIN_FIT_ROWS,
        expected_methods=DEFAULT_EXPECTED_CANDIDATES,
        probability_methods=PROBABILITY_METHODS,
    ) -> "DecisionCalibration":
        sides = _sides(sides)
        p_min = _threshold(p_min)
        min_rows = _fit_min_rows(min_rows)
        min_trade_rows = _positive_int(min_trade_rows, "min_trade_rows")
        pl, ps, excess = _native_vectors(surf)
        c = _cost(surf["cost_bps"])
        y = _numeric(realised_bps)
        if y.shape != pl.shape or not np.isfinite(y).all():
            raise DecisionError("DECISION_SHAPE_INVALID", "realised returns must align with the surface")
        issue = _times(asof, y.size)
        available = None if label_available is None else _label_times(label_available, y.size)
        prefix, gate, _ = _calibration_split(issue, y.size, holdout, available)

        # The final partition is outside method selection and refitting.
        prefix_available = None if available is None else available[prefix]
        split = _calibration_split(issue[prefix], prefix.size, holdout, prefix_available)
        long = NetProbabilityCalibration._fit_rows(
            "long", pl[prefix], (y[prefix] > c).astype(float), c, min_rows, split, methods=probability_methods,
            times=issue[prefix],
        )
        short = None
        if sides == "BOTH":
            short = NetProbabilityCalibration._fit_rows(
                "short", ps[prefix], (y[prefix] < -c).astype(float), c, min_rows, split, methods=probability_methods,
                times=issue[prefix],
            )
        expected = ExpectedReturnCalibration._fit_rows(excess[prefix], y[prefix], c, min_rows, split,
                                                       methods=expected_methods)
        cal = cls(long, short, expected, sides, p_min, min_trade_rows)
        gate_surface = {"cost_bps": c, "p_long": pl[gate], "p_short": ps[gate], "excess_bps": excess[gate]}
        actions = _candidate_actions(cal.apply(gate_surface), cal.p_min, sides)
        settled = None if available is None else available[gate]
        directions = (("long", 1, long),) if short is None else (("long", 1, long), ("short", -1, short))
        # Every realised gate outcome used in this document contributes to the serving cutoff.
        cutoff = None if settled is None or not settled.size else int(settled.max())
        return replace(
            cal,
            available_from_ns=cutoff,
            profitability={
                name: _profitability(
                    issue[gate],
                    settled,
                    actions,
                    y[gate],
                    c,
                    sign,
                    min_trade_rows,
                    mapping_tested=bool(mapping.held_out_brier and expected.held_out_mse),
                )
                for name, sign, mapping in directions
            },
        )

    def evaluate_profitability(self, surf: Mapping, realised_bps, asof, *, label_available) -> dict:
        """Measure the frozen policy on a later, disjoint, fully matured set.

        Accept a native surface or the surface already served by this calibration.
        """
        calibrated = self.apply(surf)
        y = _numeric(realised_bps)
        if y.shape != calibrated["p_long"].shape or not np.isfinite(y).all():
            raise DecisionError("DECISION_SHAPE_INVALID", "realised returns must align with the surface")
        issue = _times(asof, y.size)
        available = _label_times(label_available, y.size)
        if (
            self.available_from_ns is None
            or np.any(available < issue)
            or np.any(issue <= self.available_from_ns)
        ):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "evaluation must follow the matured calibration")
        actions = decide(calibrated, sides=self.sides, p_min=self.p_min, asof=issue)
        directions = (("long", 1),) if self.short is None else (("long", 1), ("short", -1))
        return {
            "calibration_revision": self.revision,
            "available_from_ns": int(available.max()) if available.size else None,
            "profitability": {
                name: _profitability(
                    issue,
                    available,
                    actions,
                    y,
                    self.long.cost_bps,
                    sign,
                    self.min_trade_rows,
                    mapping_tested=self.profitability.get(name, {}).get("status") == "ENABLED",
                )
                for name, sign in directions
            },
        }

    def apply(self, surf: Mapping) -> dict:
        """Calibrate a native surface or verify one already served by this revision."""
        pl, ps, x = _native_vectors(surf)
        c = _cost(surf["cost_bps"])
        if c != self.long.cost_bps:
            raise DecisionError("DECISION_COST_MISMATCH", "the surface and its calibration use different costs")
        calibrated = _calibrated_marker(surf)
        producer_doc = surf.get("calibration")
        if calibrated != (producer_doc is not None):
            raise DecisionError("DECISION_CALIBRATION_INVALID", "incomplete calibrated surface provenance")
        doc = self.as_document()
        if calibrated:
            producer = self.from_document(producer_doc)
            if producer.revision != self.revision:
                raise DecisionError("DECISION_CALIBRATION_INVALID", "surface was served by a different decision revision")
        else:
            x = self.expected.apply(x)
            pl = self.long.apply(pl)
            if self.short is None:
                ps = np.minimum(ps, 1.0 - pl)
            else:
                ps = self.short.apply(ps)
                # Project onto the disjoint-event simplex.
                overlap = 0.5 * np.maximum(pl + ps - 1.0, 0.0)
                pl = np.clip(pl - overlap, 0.0, 1.0)
                ps = np.clip(ps - overlap, 0.0, 1.0)
        long_net, short_net = _net_returns(x, c, error_code="DECISION_CALIBRATION_NONFINITE")
        if calibrated:
            _validate_net_consistency(surf, x, c, sides="BOTH")
        return {
            **surf,
            "p_long": pl,
            "p_short": ps,
            "excess_bps": x,
            "e_long_bps": long_net,
            "e_short_bps": short_net,
            "calibrated": True,
            "calibration": doc,
        }

    def as_document(self) -> dict:
        return {**self._body(), "revision": self.revision}

    def to_json(self) -> str:
        return json.dumps(self.as_document(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_document(cls, doc: Mapping) -> "DecisionCalibration":
        """Read a decision document. Legacy documents carry no authority to trade."""
        try:
            if not isinstance(doc, Mapping):
                raise DecisionError("DECISION_CALIBRATION_INVALID", "expected a decision document")
            legacy = set(doc) == {"long", "short", "expected"}
            if not legacy:
                _verify_document_revision(
                    doc,
                    "decision document was altered",
                    required=(
                        "long", "expected", "sides", "p_min", "min_trade_rows", "profitability", "available_from_ns",
                    ),
                )
            expected = ExpectedReturnCalibration.from_document(doc["expected"])
            long = NetProbabilityCalibration.from_document(doc["long"])
            short = NetProbabilityCalibration.from_document(doc["short"]) if "short" in doc else None
            if legacy:
                return cls(long, short, expected)
            if not _is_real_number(doc["p_min"]) or type(doc["min_trade_rows"]) is not int:
                raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed decision document")
            if doc["available_from_ns"] is not None and type(doc["available_from_ns"]) is not int:
                raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed decision document")
            cal = cls(
                long,
                short,
                expected,
                doc["sides"],
                float(doc["p_min"]),
                doc["min_trade_rows"],
                doc["profitability"],
                doc["available_from_ns"],
            )
            if cal.revision != doc.get("revision") or cal.as_document() != doc:
                raise DecisionError("DECISION_CALIBRATION_HASH_MISMATCH", "decision document was altered")
            return cal
        except DecisionError:
            raise
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as error:
            raise DecisionError("DECISION_CALIBRATION_INVALID", "malformed decision document") from error

    @classmethod
    def from_json(cls, raw: str | bytes | bytearray) -> "DecisionCalibration":
        return cls.from_document(_parse_json_mapping(raw))


def _decide_core(
    surf: Mapping,
    *,
    p_min: float = 0.5,
    sides: Sides = "BOTH",
    asof=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute final actions, candidate actions and per-row audit reasons."""
    p_min = _threshold(p_min)
    sides = _sides(sides)
    if not isinstance(surf, Mapping) or "p_long" not in surf:
        raise DecisionError("DECISION_SHAPE_INVALID", "missing decision probability vector")
    p_long = _numeric(surf["p_long"])
    if p_long.ndim != 1:
        raise DecisionError("DECISION_SHAPE_INVALID", "expected a decision probability vector")
    n = p_long.shape[0]
    default = np.zeros(n, dtype=np.int8)
    if not _calibrated_marker(surf):
        return default, default.copy(), np.full(n, "UNCALIBRATED", dtype=object)
    document = surf.get("calibration")
    if document is None:
        return default, default.copy(), np.full(n, "UNCALIBRATED", dtype=object)
    cal = DecisionCalibration.from_document(document)
    surf_cost = _cost(surf.get("cost_bps"))
    if (
        asof is None
        or cal.available_from_ns is None
        or not cal.profitability
        or surf_cost != cal.long.cost_bps
        or p_min != cal.p_min
        or sides != cal.sides
    ):
        reason = "MISSING_ASOF" if asof is None else "POLICY_OR_EVIDENCE_MISMATCH"
        return default, default.copy(), np.full(n, reason, dtype=object)
    issue = _times(asof, n)
    if "excess_bps" in surf:
        excess = _numeric(surf["excess_bps"])
        if excess.shape != p_long.shape or not np.isfinite(excess).all():
            raise DecisionError("DECISION_VALUE_INVALID", "non-finite calibrated excess return")
        _validate_net_consistency(surf, excess, surf_cost, sides=sides)
    candidates = _candidate_actions(surf, p_min, sides)
    long_enabled = cal.profitability["long"]["status"] == "ENABLED"
    short = cal.profitability.get("short")
    short_enabled = sides == "BOTH" and short is not None and short["status"] == "ENABLED"
    permitted = ((candidates > 0) & long_enabled) | ((candidates < 0) & short_enabled)
    after_cutoff = issue > cal.available_from_ns
    final_actions = np.where(permitted & after_cutoff, candidates, default)

    reasons = np.full(n, "THRESHOLD_NOT_MET", dtype=object)
    has_candidate = candidates != 0
    reasons[has_candidate & ~permitted] = "SIDE_DISABLED"
    reasons[has_candidate & permitted & ~after_cutoff] = "BEFORE_CUTOFF"
    reasons[final_actions != 0] = "ACCEPTED"
    return final_actions, candidates, reasons


def decide(surf: Mapping, *, p_min: float = 0.5, sides: Sides = "BOTH", asof=None) -> np.ndarray:
    """Return +1 BUY, -1 SELL or 0 HOLD. Pass the decision times in UTC nanoseconds.

    The input is the result of applying a trusted calibration to a native surface.
    With no matching held-out evidence available at the decision, return HOLD.
    """
    actions, _, _ = _decide_core(surf, p_min=p_min, sides=sides, asof=asof)
    return actions


def decide_with_details(surf: Mapping, *, p_min: float = 0.5, sides: Sides = "BOTH", asof=None) -> dict:
    """Auditable counterpart of :func:`decide` returning actions, pre-gate candidates and per-row reasons."""
    actions, candidates, reasons = _decide_core(surf, p_min=p_min, sides=sides, asof=asof)
    unique_reasons, reason_counts = np.unique(reasons, return_counts=True) if reasons.size else ([], [])
    return {
        "actions": actions,
        "candidate_actions": candidates,
        "reasons": reasons,
        "reason_counts": {str(r): int(cnt) for r, cnt in zip(unique_reasons, reason_counts)},
    }


__all__ = [
    "DECISION_SCHEMA",
    "PROBABILITY_SCHEMA",
    "EXPECTED_SCHEMA",
    "DECISION_CALIBRATION_SCHEMA",
    "DecisionError",
    "surface",
    "surface_from_mixture",
    "surface_from_pool",
    "surface_diagnostics",
    "NetProbabilityCalibration",
    "ExpectedReturnCalibration",
    "DecisionCalibration",
    "decide",
    "decide_with_details",
]


def regime_tail_diagnostics(p_long, p_short, realised_bps, *, p_min: float = 0.5, past_ret_bps=None, vol_regime=None,
                            market_bps=None, top_frac: float = 0.10) -> dict:
    """Break the high-probability rows down by context (validation reporting; no effect on decisions).

    For each side, the rows with p >= ``p_min`` AND in the top ``top_frac`` of that side's probability are split by the
    sign of ``past_ret_bps`` (e.g. the last 1 / 3 / 6 bar return), ``vol_regime`` labels (e.g. calm / transition /
    crisis) and the sign of ``market_bps`` (peer mean); each cell reports rows, mean realised bps (sign-adjusted: a
    short earns -r), hit rate and the share of rows whose realised sign opposes the side (sign flip).
    Returns a JSON-compatible dict."""
    y = _numeric(realised_bps)
    out = {}
    for side, p, sgn in (("long", _numeric(p_long), 1.0), ("short", _numeric(p_short), -1.0)):
        if p.shape != y.shape:
            raise DecisionError("DECISION_SHAPE_INVALID", "probabilities and outcomes must align")
        cut = float(np.quantile(p, 1.0 - float(top_frac))) if p.size else 1.0
        sel = (p >= float(p_min)) & (p >= cut)
        keys = {"all": np.zeros(y.shape, dtype=object)}
        if past_ret_bps is not None:
            keys["past"] = np.where(_numeric(past_ret_bps) >= 0.0, "past_up", "past_down").astype(object)
        if vol_regime is not None:
            keys["vol"] = np.asarray(vol_regime, dtype=object)
        if market_bps is not None:
            keys["market"] = np.where(_numeric(market_bps) >= 0.0, "market_up", "market_down").astype(object)
        cells = {}
        for name, lab in keys.items():
            for v in sorted(set(lab[sel].tolist()), key=str):
                m = sel & (lab == v)
                g = sgn * y[m]
                cells[f"{name}={v}"] = {"rows": int(m.sum()), "mean_bps": float(g.mean()),
                                        "hit_rate": float((g > 0).mean()), "sign_flip": float((g < 0).mean())}
        out[side] = cells
    return out
