"""Causal one-bar direction adjustment for continuous, calibrated return forecasts."""
import numpy as np

from .labels import LabelConfig, valid_label_spans

FLAT_RETURN_LOOKBACK = 128
FLAT_RETURN_HISTORY_BARS = FLAT_RETURN_LOOKBACK + 1


def flat_rates(prepared, sids, asof, horizons, span, *, support=None):
    """Estimate unchanged-close frequency using at most 128 returns published before issue."""
    sids, asof, horizons = map(np.asarray, (sids, asof, horizons))
    if sids.ndim != 1 or asof.shape != sids.shape or horizons.shape != sids.shape:
        raise ValueError("flat-rate inputs must contain one value per forecast")
    if asof.dtype.kind not in "iu" or horizons.dtype.kind not in "iu" or (horizons < 1).any():
        raise ValueError("flat-rate queries require integer issue times and positive bar horizons")
    rates = np.zeros(len(sids), dtype=np.float64)
    if support is not None:
        support.fill(0)
    one = np.flatnonzero(horizons == 1)
    config = LabelConfig(span["max_span_factor"], span["span_slack_seconds"])
    # Group once instead of rescanning every forecast for each stream.
    names, groups, counts = np.unique(sids[one], return_inverse=True, return_counts=True)
    ordered = one[np.argsort(groups, kind="stable")]
    start_row = 0
    for sid, stop_row in zip(names, np.cumsum(counts)):
        rows = ordered[start_row:stop_row]
        start_row = stop_row
        stream = prepared.streams.get(sid)
        if stream is None or len(stream.logc) < 2:
            continue
        # Multiple delays often use the same target and issue time.
        times, inverse = np.unique(asof[rows], return_inverse=True)
        ends = np.searchsorted(stream.available, times, side="left") - 1
        estimate = np.empty(len(times))
        counts = np.empty(len(times), dtype=np.int64)
        for start in range(0, len(times), 512):
            block = slice(start, start + 512)
            last = ends[block, None] - np.arange(FLAT_RETURN_LOOKBACK)
            j = np.maximum(1, last)
            valid = ((last >= 1) & stream.obs[j - 1] & np.isfinite(stream.logc[j])
                     & np.isfinite(stream.logc[j - 1]))
            valid &= valid_label_spans(stream.close_time[j], stream.close_time[j - 1], 1, config, stream.bar_seconds)
            ties = valid & (stream.logc[j] == stream.logc[j - 1])
            counts[block] = valid.sum(axis=1)
            estimate[block] = ties.sum(axis=1) / (counts[block] + 32)
        if support is not None:
            support[rows] = counts[inverse]
        rates[rows] = estimate[inverse]
    return rates


def adjusted_map(grid, rates, horizons):
    """Tilt only central PIT ordinates. Positive slopes preserve a valid predictive law."""
    rates = np.asarray(rates, dtype=np.float64)
    horizons = np.asarray(horizons)
    if rates.shape != (len(grid),) or horizons.shape != rates.shape:
        raise ValueError("flat-rate data must align with the PIT grid")
    if not np.isfinite(rates).all() or ((rates < 0.) | (rates > 1.)).any():
        raise ValueError("flat rates must be finite probabilities")
    amplitude = np.where(horizons == 1, np.minimum(.12, .3125 * rates), 0.)
    if not np.any(amplitude):
        return grid
    bump = np.maximum(0., np.minimum((grid - .1) / .5, (.9 - grid) / .3))
    return grid + amplitude[:, None] * bump


def residual_flat_map(u, original, p0, rates):
    """Charge only the part of the one-bar sign correction not already fitted by PIT."""
    from .calibration import _g_apply
    proposed = adjusted_map(original, rates, np.ones(len(original), dtype=int))
    fitted = _g_apply(u, original, p0)
    rise = _g_apply(u, proposed, p0) - fitted
    offset = np.maximum(0., fitted - p0)
    weight = np.divide(offset, rise, out=np.zeros_like(rise), where=rise > 0.).clip(0., 1.)
    # One coefficient per row, hence a convex combination of two valid CDFs.
    return np.where(weight[:, None] == 1., original, proposed + weight[:, None] * (original - proposed))


def local_map(u, original, p0, rates, *, directional=None, continuous=True):
    """Concentrate mass in the zero-return cell of a continuous PIT map.

    With a directional map, preserve its interpolated CDF at zero. Otherwise
    assign half the shrunken tie frequency to the non-positive side. The
    history and sign convention are the same as in adjusted_map.
    """
    hi = np.searchsorted(u, p0, side="right").clip(1, len(u) - 1)
    lo = hi - 1
    row = np.arange(len(hi))
    frac = ((p0 - u[lo]) / (u[hi] - u[lo])).clip(0., 1.)
    left, right = original[row, lo], original[row, hi]
    valid = (left > .1) & (right < .9) & (right > left)
    if directional is None:
        amount = np.minimum(rates, .65 * np.maximum(.9 - right, 0.))
        dl = .5 * amount * (1. - frac)
        dr = dl + .5 * amount
        wl, wr = .10 + amount, .10 + 1.6 * amount
        fallback = original
    else:
        # Added mass cancels in (1-f)*dl + f*dr, regardless of knot spacing.
        extra = .5 * rates
        dl = directional[row, lo] - left - frac * extra
        dr = directional[row, hi] - right + (1. - frac) * extra
        wl, wr = .10 + 1.6 * np.abs(dl), .10 + 1.6 * np.abs(dr)
        fallback = directional
    wl = np.minimum(wl, left - .1).clip(1e-12)
    wr = np.minimum(wr, .9 - right).clip(1e-12)
    # Both shoulders retain at least 35% of the original slope. Fall back
    # to the previous law when the central interval cannot hold the shift.
    valid &= (dl >= -.65 * wl) & (dr <= .65 * wr)
    rise = dl[:, None] * (1. - (left[:, None] - original) / wl[:, None]).clip(0., 1.)
    fall = dr[:, None] * (1. - (original - right[:, None]) / wr[:, None]).clip(0., 1.)
    delta = np.where(np.arange(len(u)) < hi[:, None], rise, fall)
    adjusted = np.where((original > .1) & (original < .9), original + delta, original)
    candidate = np.where(valid[:, None], adjusted, fallback)
    if not continuous:  # exact replay of previously fitted maps
        return candidate
    # The containing cell changes at a knot. Fade the local density
    # redistribution to a common law on both sides of every boundary.
    if directional is None:
        shoulder = np.maximum(0., np.minimum(original - .1, .9 - original))
        anchor = original + np.minimum(.5 * rates[:, None], .65 * shoulder)
    else:
        anchor = directional
    blend = np.minimum(1., 8. * np.minimum(frac, 1. - frac))[:, None]
    return np.where(blend == 1., candidate, anchor + blend * (candidate - anchor))


def attach_flat_rates(params, prepared, sids, asof, span, cache, *, support_cache=None):
    key = (span["max_span_factor"], span["span_slack_seconds"])
    if key not in cache:
        support = None if support_cache is None else np.empty(len(sids), dtype=np.int64)
        cache[key] = flat_rates(prepared, sids, asof, params["h"], span, support=support)
        if support_cache is not None:
            support_cache[key] = support
    params["flat_rates"] = cache[key]
