"""Causal correction of the central interval of the immediate one-bar law."""
from __future__ import annotations

import numpy as np

HISTORY_BARS = 64


def shoulder_map(u, g, f0, strength):
    """Keep the cells containing the zero return and the outer 7.5% on both sides fixed.

    Each ramp has slope at most one in absolute value. For three equal
    members F_pool <= .025 requires every F_i <= .075 (analogous upper tail).
    """
    beta = np.broadcast_to(np.asarray(strength, dtype=float), (len(g),))
    if np.any(np.abs(beta) > .3) or not np.all(np.isfinite(beta)):
        raise ValueError("invalid recent interval strength")
    k = np.searchsorted(u, f0, side="right").clip(1, len(u) - 1)
    row = np.arange(len(g))

    def wing(p, stop, inside):
        a = np.min(np.where(inside, p, 1.), axis=1)
        end = np.minimum(stop, .4)
        height = np.minimum(.125 - a, (end - a) / 2).clip(0.)
        rise = p - a[:, None]
        fall = np.divide(height, end - a - height, out=np.zeros_like(a), where=height > 0.)
        return np.maximum(0., np.minimum(rise, fall[:, None] * (end[:, None] - p)))

    delta = wing(g, g[row, k-1], g >= .075) - wing(1.-g, 1.-g[row, k], g <= .925)
    adjusted = g + beta[:, None] * delta
    # Nearly coincident knots can violate the analytic slope bound after rounding.
    widths = np.diff(g, axis=1)
    slope = np.diff(adjusted, axis=1)
    ok = np.all((slope >= .699999999 * widths) & (slope <= 1.300000001 * widths) & (slope > 0.), axis=1)
    return np.where(ok[:, None], adjusted, g)


def recent_map(law, idx, n, context):
    """Use no information published later than each forecast. Work in target feature units.

    Protocol rows use vol_ref. Inference rows use vol times the learned
    multiplier. The history is shared across queries and never stored in a payload.
    """
    from .calibration import CalibrationError

    if context is None or context[0] is None:
        raise CalibrationError("recent interval correction requires prepared target history")
    prep, sid, ts, multiplier = context
    sid, ts = np.asarray(sid), np.asarray(ts)
    if sid.shape != (n,) or ts.shape != (n,) or (multiplier is not None and np.shape(multiplier) != (n,)):
        raise CalibrationError("unaligned recent interval inputs")
    sid, ts = sid[idx], ts[idx]
    if multiplier is not None:
        multiplier = np.asarray(multiplier)[idx]
    bounds = law.quantile([.1, .9])
    x = np.zeros(len(idx))
    order = np.argsort(sid, kind="stable")
    for rows in np.split(order, np.flatnonzero(sid[order[1:]] != sid[order[:-1]]) + 1):
        ps = prep.streams[sid[rows[0]]]
        for start in range(0, len(rows), 4096):
            ii = rows[start:start+4096]
            k = np.searchsorted(ps.available, ts[ii], side="right") - 1
            visible = k >= 31
            if not visible.any():
                continue
            ii, k = ii[visible], k[visible]
            j = k[:, None] - np.arange(HISTORY_BARS)
            jj = np.maximum(j, 0)
            # Converting elapsed ns to seconds may leave roundoff even on an exact bar grid.
            ok = (j >= 0) & ps.obs[jj] & (np.abs(ps.X[jj, 7]) <= 4. * np.finfo(float).eps)
            obs = ps.X[jj, 0]
            if multiplier is not None:
                scale = multiplier[ii]
            elif ps.vol_ref is None:
                scale = np.ones(len(ii))
            else:
                # out=float64 alone still divides two float32 operands in float32.
                scale = np.divide(ps.vol_ref[k], ps.vol[k], dtype=np.float64,
                                  out=np.zeros(len(ii)), where=ps.vol[k] > 0.)
            lo, hi = (bounds[ii] * scale[:, None]).T
            hits = ok & (obs >= lo[:, None]) & (obs <= hi[:, None])
            count = ok.sum(axis=1)
            rate = hits.sum(axis=1) / np.maximum(count, 1)
            valid = (count >= 32) & np.isfinite(scale) & (scale > 0.)
            x[ii] = np.where(valid, np.clip((.8 - rate) / .15, -1., 1.), 0.)
    return shoulder_map(law.recal_u, law.recal_g, law._base_cdf(np.zeros(len(idx))), .3 * x)
