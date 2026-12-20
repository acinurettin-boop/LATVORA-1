"""Opt-in, delayed-feedback width correction for daily forecasts at delay 1.

Validated horizons are 5 and 21 bars (``VALIDATED_HORIZONS``).
``daily_width_for`` applies that policy and leaves every other horizon unchanged.
History must belong to the same frozen model, panel, delay and horizon as the forecast.
The caller supplies issue/maturity times in UTC nanoseconds. Ratios are dimensionless.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import lcm
from numbers import Integral

import numpy as np

from .calibration import CalibratedMixture
from .forecast_distribution import PITPool

_DAY_NS = 86_400_000_000_000
VALIDATED_HORIZONS = (5, 21)


@dataclass(frozen=True)
class DailyWidth:
    scale: float
    support_days: int


def interval_ratios(outcome, lower80, upper80):
    """Compute y / its same-side endpoint; exclude intervals that do not cross zero."""
    y, lo, hi = (np.asarray(a, dtype=np.float64) for a in (outcome, lower80, upper80))
    if y.ndim != 1 or y.shape != lo.shape or y.shape != hi.shape:
        raise ValueError("outcomes and bounds must be aligned vectors")
    use = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi) & (lo < 0) & (hi > 0)
    result = np.full(y.shape, np.nan)
    with np.errstate(over="ignore"):
        np.divide(y, np.where(y < 0, lo, hi), out=result, where=use)
    return result


def daily_width_at(asof_ns, issue_ns, maturity_ns, ratios):
    """Estimate one multiplier, using strictly earlier releases and equal weight per issue day."""
    if isinstance(asof_ns, bool) or not isinstance(asof_ns, Integral):
        raise ValueError("asof_ns must be an integer timestamp")
    asof = int(asof_ns)
    limits = np.iinfo(np.int64)
    if not limits.min <= asof <= limits.max:
        raise ValueError("asof_ns exceeds the signed nanosecond range")
    issued, mature = np.asarray(issue_ns), np.asarray(maturity_ns)
    values = np.asarray(ratios)
    if issued.ndim != 1 or mature.shape != issued.shape or values.shape != issued.shape:
        raise ValueError("history columns must be aligned vectors")
    if not len(issued):
        return DailyWidth(1., 0)
    if issued.dtype.kind != "i" or mature.dtype.kind != "i":
        raise ValueError("history timestamps require signed integer nanoseconds")
    eligible = (mature < asof) & (mature > issued) & (issued >= max(limits.min, asof-126*_DAY_NS))
    values = np.asarray(values[eligible], dtype=np.float64)
    days = issued[eligible] // _DAY_NS
    valid = np.isfinite(values) & (values >= 0)
    values, days = values[valid], days[valid]
    unique, idx, counts = np.unique(days, return_inverse=True, return_counts=True)
    n = len(unique)
    if n < 14:
        return DailyWidth(1., n)
    order = np.argsort(values, kind="stable")
    # Use integer mass so replicating each row leaves exact percentile ties intact.
    day_mass = lcm(*map(int, counts))
    total_mass = n * day_mass
    dtype = np.int64 if total_mass <= np.iinfo(np.int64).max else object
    row_mass = np.array([day_mass // int(count) for count in counts], dtype=dtype)
    cumulative = np.cumsum(row_mass[idx[order]])
    cutoff = np.searchsorted(cumulative, (4 * total_mass + 4) // 5)
    empirical = np.clip(values[order[cutoff]], 0.75, 1.6)
    return DailyWidth(float(np.exp((n / (n + 42.)) * np.log(empirical))), n)


def daily_width_for(horizon, asof_ns, issue_ns, maturity_ns, ratios):
    """Validated policy: horizons 5 and 21 use their own matured history; other horizons keep scale 1.

    The history columns must contain only forecasts of this ``horizon`` (and the same model, panel and delay).
    """
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("horizon must be a positive integer number of bars")
    if int(horizon) not in VALIDATED_HORIZONS:
        return DailyWidth(1., 0)
    return daily_width_at(asof_ns, issue_ns, maturity_ns, ratios)


def apply_daily_width(pool: PITPool, scale) -> PITPool:
    """Return the law of scale * X, retaining each member's PIT map and outer mass."""
    factor = np.asarray(scale, dtype=np.float64)
    if factor.ndim == 0:
        factor = np.full(pool.n, float(factor))
    if factor.shape != (pool.n,) or not np.all(np.isfinite(factor) & (factor >= .75) & (factor <= 1.6)):
        raise ValueError("one width multiplier in [0.75, 1.6] per row required")
    if np.all(factor == 1.):
        return pool
    members = []
    for member in pool.members:
        with np.errstate(over="ignore", under="ignore"):
            loc = member.loc * factor[:, None]
            sigma = member.scale * factor[:, None]
        if not (np.isfinite(loc).all() and np.isfinite(sigma).all() and (sigma > 0).all()):
            raise ValueError("rescaled Gaussian components exceed the representable range")
        members.append(CalibratedMixture(member.weights, loc, sigma, member.recal_u, member.recal_g,
                                         n_grid=member.n_grid, n_sigmas=member.n_sigmas, chunk_cells=member.chunk_cells))
    result = PITPool(members, pool.weights)
    result.weights = pool.weights
    return result


def apply_ledger_daily_width(pool: PITPool, *, horizon, delay, asof_ns, outcome, lower80, upper80, issue_ns,
                             label_available_ns, recorded_ns=None):
    """Ledger wiring of the validated policy: ``(scaled pool, DailyWidth)``.

    The history columns are the caller's matured ledger rows of the SAME model, panel, delay and horizon (original
    80 % bounds as issued). A row is known once its label is available AND recorded, so a late write cannot leak into
    an earlier forecast. Delays other than 1 and horizons outside ``VALIDATED_HORIZONS`` return the pool unchanged.
    """
    if isinstance(delay, bool) or not isinstance(delay, Integral) or int(delay) != 1:
        return pool, DailyWidth(1., 0)
    known = np.asarray(label_available_ns, dtype=np.int64)
    if recorded_ns is not None:
        known = np.maximum(known, np.asarray(recorded_ns, dtype=np.int64))
    width = daily_width_for(horizon, asof_ns, issue_ns, known, interval_ratios(outcome, lower80, upper80))
    return apply_daily_width(pool, width.scale), width


def apply_regime_width(pool: PITPool, fit: dict, regime_p, *, lo: float = .75, hi: float = 1.6):
    """Causal regime width (opt-in): ``regime.fit_regime_scales`` fitted on matured standardised errors ``z`` with their
    issue-time (calm, transition, crisis) probabilities, applied to new rows' probabilities ``regime_p``
    (``regime.regime_probs`` of volatility term-slope / ``bocpd`` inputs). It needs no h-bar maturity of the row itself, so
    it reacts within the regime estimate's own delay. The multiplier is clipped to the daily-width box and re-centres
    the law around 0 like ``apply_daily_width`` (scale of X); it returns ``(pool, multipliers)``."""
    from .regime import apply_regime_scale
    if not (.75 <= float(lo) <= float(hi) <= 1.6):
        raise ValueError("apply_regime_width: lo / hi must lie in the daily-width box [0.75, 1.6] with lo <= hi")
    m = np.clip(apply_regime_scale(fit, regime_p) / float(fit["global"]), float(lo), float(hi))
    return apply_daily_width(pool, m), m
