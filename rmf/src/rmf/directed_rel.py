"""Opt-in directed, causally as-of lagged peer messages for the EXISTING LATVORA XS REL block.

Each edge peer j -> target i is estimated from PAIRS (peer_j[u], target_i[u+lag])
with lag in {1,2}, whose source and already-observed response bars were
published before the request's as-of. A partial
Pearson coefficient removes the target's own preceding return; ridge shrinkage
and sparse top-K discourage invented edges on independent random markets.
It is an observational/Granger-style predictive association, not a proven
economic or intervention-causal effect.

Only existing Prepared feature f0 (standardized observed return) is read.
No ml_targets_next_day labels, no future marks, no new network.
"""
from __future__ import annotations

import bisect
from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Sequence
import numpy as np
from ._timestamps import within_ns
from .features import Prepared
from .ids import split_stream_id

N_HISTORY = 32
MIN_PAIRS = 24  # stability needs two independent chronological halves
HALF_MIN_PAIRS = 10
RIDGE = 2.0
EDGE_ABS_MIN = 0.20
HALF_ABS_MIN = 0.30  # shrinkage-adjusted half-window confidence
MAX_EDGES = 3
SHRINK_N = 12.0
BASE_STATS = ("lead1", "lead1_strength", "lead1_coverage",
              "lead2", "lead2_strength", "lead2_coverage")
# Opt-in scale-free variants: ridge = RIDGE_FRAC * max(xx, yy) instead of the constant RIDGE, so a
# genuine low-volatility lead-lag edge is not shrunk to zero; ``lead1_sf`` etc. read the same pairs and gates.
SF_SUFFIX = "_sf"
RIDGE_FRAC = 0.1
SF_STATS = tuple(n.replace("lead1", "lead1" + SF_SUFFIX).replace("lead2", "lead2" + SF_SUFFIX) for n in BASE_STATS)
STATS = BASE_STATS + SF_STATS
_PAR_THRESHOLD = 1e-6  # refine any candidate within 1e-6 of half threshold using scalar _partial_coefficient


def _group(meta, sid: str, timestamp: int, field: str):
    info = meta.as_of(split_stream_id(sid)[0], int(timestamp))
    return None if info is None else getattr(info, field)


def _build_group_timelines(meta, sids: Sequence[str], field: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build exact as-of integer group timelines ``(bps i64[B], codes i32[B+1])`` per stream id (``0 == None``)."""
    val_to_code: dict[object, int] = {}
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    by_inst_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows_map = getattr(meta, "_by_inst", None)
    for sid in sids:
        inst = split_stream_id(sid)[0]
        cached = by_inst_cache.get(inst)
        if cached is None:
            rows = rows_map.get(inst, ()) if rows_map is not None else ()
            if not rows:
                cached = (np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int32))
            else:
                bps = np.array(sorted(
                    {int(m.effective_from_ns) for m in rows}
                    | {int(m.effective_to_ns) for m in rows if m.effective_to_ns is not None}
                    | {int(m.available_at_ns) for m in rows}
                ), dtype=np.int64)
                codes = np.zeros(len(bps) + 1, dtype=np.int32)
                for i, bp in enumerate(bps.tolist()):
                    info = meta.as_of(inst, bp)
                    if info is not None:
                        val = getattr(info, field)
                        if val is not None:
                            code = val_to_code.get(val)
                            if code is None:
                                code = len(val_to_code) + 1
                                val_to_code[val] = code
                            codes[i + 1] = code
                cached = (bps, codes)
            by_inst_cache[inst] = cached
        out[sid] = cached
    return out


def _lookup_group_codes(tl: tuple[np.ndarray, np.ndarray], times: np.ndarray) -> np.ndarray:
    """Lookup integer group codes matching ``_group(meta, sid, t, field)`` for every ``t`` in ``times``."""
    bps, codes = tl
    if bps.size == 0:
        return np.zeros(times.shape, dtype=np.int32)
    if bps.size == 1 and times.size and int(times.min()) >= int(bps[0]):
        return np.full(times.shape, codes[1], dtype=np.int32)
    idx = np.searchsorted(bps, times, side="right")
    return codes[idx]


def _ridge(xx, yy, ridge_frac: float):
    """Constant RIDGE (default) or the scale-free ``ridge_frac * max(xx, yy)``."""
    if not ridge_frac:
        return RIDGE
    return ridge_frac * np.maximum(xx, yy)


def _partial_coefficient(own: np.ndarray, peer: np.ndarray, future: np.ndarray, ridge_frac: float = 0.0) -> float:
    """Shrink partial corr(peer[u], target[u+1] | target[u]); bounded [-1,1]."""
    x = peer.astype(np.float64).copy()
    a = own.astype(np.float64).copy()
    y = future.astype(np.float64).copy()
    x -= x.mean()
    a -= a.mean()
    y -= y.mean()
    aa = float(a @ a)
    if aa > 1e-12:
        # Do not ridge the own-return projection: it would leave a shared
        # own-return shortcut in both residuals and invent a false edge.
        x -= a * float(a @ x) / aa
        y -= a * float(a @ y) / aa
    xx, yy = float(x @ x), float(y @ y)
    if xx < 1e-12 or yy < 1e-12:
        return 0.0
    # Ridge on residual variances shrinks ill-conditioned / redundant peers.
    rg = float(_ridge(xx, yy, ridge_frac))
    corr = float((x @ y) / math.sqrt((xx + rg) * (yy + rg)))
    return max(-1.0, min(1.0, corr)) if math.isfinite(corr) else 0.0


def _edge_history(prepared: Prepared, target: str, peer: str, k: int,
                  cutoff: int, freshness: int, lag: int, group_field: str,
                  current_group) -> tuple[float, int]:
    """All responses target[u+1] are published before cutoff, never future."""
    ps_t, ps_p = prepared.streams[target], prepared.streams[peer]
    own, px, future = [], [], []
    for u in range(max(0, k - N_HISTORY - lag + 1), k - lag + 1):
        if not (bool(ps_t.obs[u]) and bool(ps_t.obs[u + lag])):
            continue
        t = int(ps_t.available[u])
        # Do not learn apparent historical edges across a change of calendar
        # or market group: relationship identity is as-of-time dependent.
        if (_group(prepared.meta, target, t, group_field) != current_group or
                _group(prepared.meta, peer, t, group_field) != current_group):
            continue
        if int(ps_t.available[u + lag]) > cutoff:
            continue
        j = bisect.bisect_right(ps_p.available, t) - 1
        if j < 0 or not bool(ps_p.obs[j]) or t - int(ps_p.close_time[j]) > freshness:
            continue
        if int(ps_p.available[j]) > t:
            raise AssertionError("Peer history reads a future-published observation")
        own.append(float(ps_t.X[u, 0]))
        px.append(float(ps_p.X[j, 0]))
        future.append(float(ps_t.X[u + lag, 0]))
    n = len(own)
    if n < MIN_PAIRS:
        return 0.0, n
    a, x, y = np.asarray(own), np.asarray(px), np.asarray(future)
    half = n // 2
    if min(half, n - half) < HALF_MIN_PAIRS:
        return 0.0, n
    # A random edge with one lucky full-window correlation must not alter
    # live forecasts. Require sign stability and separately useful signal
    # on TWO non-overlapping, strictly historical halves.
    left = _partial_coefficient(a[:half], x[:half], y[:half]) * (half / (half + SHRINK_N))
    right = _partial_coefficient(a[half:], x[half:], y[half:]) * (
        (n - half) / (n - half + SHRINK_N))
    if (left * right <= 0.0 or abs(left) < HALF_ABS_MIN or abs(right) < HALF_ABS_MIN):
        return 0.0, n
    r = _partial_coefficient(a, x, y)
    return float(r * (n / (n + SHRINK_N))), n


def lead_edges(prepared: Prepared, target: str, asof: int, *,
               peer_sids: Sequence[str], group_field: str = "calendar_id",
               rel_fresh_bars: float = 1.5, peer_keep=None,
               peer_asof: int | None = None, lag: int = 1) -> list[dict]:
    """Inspect top 3 signed, past-only lagged associations into target."""
    if lag not in (1, 2):
        raise ValueError("directed relation lag must be 1 or 2 observed bars")
    ps_t = prepared.streams[target]
    asof = int(asof)
    cutoff = asof if peer_asof is None else int(peer_asof)
    if cutoff > asof:
        raise ValueError("peer_asof must not exceed actual asof")
    k = bisect.bisect_right(ps_t.available, cutoff) - 1
    if k < MIN_PAIRS + lag - 1 or not bool(ps_t.obs[k]):
        return []
    meta = prepared.meta
    grp_t = _group(meta, target, asof, group_field)
    if grp_t is None:
        return []
    if not (math.isfinite(rel_fresh_bars) and rel_fresh_bars > 0):
        raise ValueError("rel_fresh_bars must be positive and finite")
    fresh = int(round(float(ps_t.bar_seconds) * 1e9) * rel_fresh_bars)
    universe = sorted(set(peer_sids))
    if peer_keep is not None and len(peer_keep) != len(universe):
        raise ValueError("peer_keep must match the sorted universe")
    econ_target = meta.economic_id(split_stream_id(target)[0])
    found = []
    for j, sid in enumerate(universe):
        if peer_keep is not None and not bool(peer_keep[j]):
            continue
        ps = prepared.streams[sid]
        if (sid == target or abs(float(ps.bar_seconds) - float(ps_t.bar_seconds)) > 1e-9
                or meta.economic_id(split_stream_id(sid)[0]) == econ_target
                or _group(meta, sid, cutoff, group_field) != grp_t):
            continue
        idx = bisect.bisect_right(ps.available, cutoff) - 1
        if (idx < 0 or not bool(ps.obs[idx])
                or cutoff - int(ps.close_time[idx]) > fresh):
            continue
        beta, n = _edge_history(prepared, target, sid, k, cutoff, fresh,
                                lag, group_field, grp_t)
        if abs(beta) < EDGE_ABS_MIN:
            continue
        found.append({"source": sid, "target": target,
                      "beta": beta, "observations": n,
                      "source_return": float(ps.X[idx, 0]),
                      "effective_asof": cutoff, "lag_bars": lag})
    found.sort(key=lambda x: (-abs(x["beta"]), x["source"]))
    return found[:MAX_EDGES]


def _partial_coef_vec(mask: np.ndarray, a: np.ndarray, x: np.ndarray, y: np.ndarray, ridge_frac: float = 0.0) -> np.ndarray:
    """Vectorized float64 partial corr(x, y | a) over masked axis -1 (shape ``[N, L] -> [N]``)."""
    c = mask.sum(axis=-1, keepdims=True).astype(np.float64)
    inv_c = np.where(c > 0.0, 1.0 / np.maximum(c, 1.0), 0.0)
    am = np.where(mask, a, 0.0)
    xm = np.where(mask, x, 0.0)
    ym = np.where(mask, y, 0.0)
    da = np.where(mask, am - am.sum(axis=-1, keepdims=True) * inv_c, 0.0)
    dx = np.where(mask, xm - xm.sum(axis=-1, keepdims=True) * inv_c, 0.0)
    dy = np.where(mask, ym - ym.sum(axis=-1, keepdims=True) * inv_c, 0.0)
    aa = np.einsum("ij,ij->i", da, da)
    inv_aa = np.where(aa > 1e-12, 1.0 / np.maximum(aa, 1e-12), 0.0)
    ax = np.einsum("ij,ij->i", da, dx) * inv_aa
    ay = np.einsum("ij,ij->i", da, dy) * inv_aa
    rx = np.where(mask, dx - da * ax[:, None], 0.0)
    ry = np.where(mask, dy - da * ay[:, None], 0.0)
    xx = np.einsum("ij,ij->i", rx, rx)
    yy = np.einsum("ij,ij->i", ry, ry)
    xy = np.einsum("ij,ij->i", rx, ry)
    rg = _ridge(xx, yy, ridge_frac)
    denom = np.sqrt((xx + rg) * (yy + rg))
    ok = (c[:, 0] > 0.0) & (xx >= 1e-12) & (yy >= 1e-12) & (denom > 0.0)
    out = np.zeros(mask.shape[0], dtype=np.float64)
    out[ok] = xy[ok] / denom[ok]
    out = np.where(np.isfinite(out), np.clip(out, -1.0, 1.0), 0.0)
    return out


def _partial_coef_sums(
    n: np.ndarray,
    sa: np.ndarray, sx: np.ndarray, sy: np.ndarray,
    saa: np.ndarray, sax: np.ndarray, say: np.ndarray,
    sxx: np.ndarray, syy: np.ndarray, sxy: np.ndarray, ridge_frac: float = 0.0,
    *, prefix_energy=None,
) -> np.ndarray:
    """Screen partial correlation. NaN marks cancellation requiring centered refinement."""
    inv_n = 1.0 / np.maximum(n.astype(np.float64), 1.0)
    ma = sa * inv_n
    mx = sx * inv_n
    my = sy * inv_n
    aa = saa - ma * sa
    ax = sax - ma * sx
    ay = say - ma * sy
    inv_aa = np.where(aa > 1e-12, 1.0 / np.maximum(aa, 1e-12), 0.0)
    bx = ax * inv_aa
    by = ay * inv_aa
    xx = (sxx - mx * sx) - bx * ax
    yy = (syy - my * sy) - by * ay
    xy = (sxy - mx * sy) - bx * ay
    rg = _ridge(np.maximum(xx, 0.0), np.maximum(yy, 0.0), ridge_frac)
    denom = np.sqrt(np.maximum(xx + rg, 0.0) * np.maximum(yy + rg, 0.0))
    ok = (n > 0) & (xx >= 1e-12) & (yy >= 1e-12) & (denom > 0.0)
    out = np.zeros(n.shape, dtype=np.float64)
    out[ok] = xy[ok] / denom[ok]
    out = np.where(np.isfinite(out), np.clip(out, -1.0, 1.0), 0.0)
    if prefix_energy is not None:
        # PS[hi]-PS[lo] and the projection both subtract similar numbers.
        # A rejected candidate close to the variance floor may be a false
        # negative. Defer the decision to the centered scalar computation.
        floor = np.maximum(2e-12, 1e-8 * prefix_energy)
        uncertain = (np.minimum(np.minimum(xx, yy), aa) <= floor) & (prefix_energy > 0.)
        out[uncertain] = np.nan
    return out


def _compute_target_rows_prefix(
    prepared: Prepared,
    target: str,
    row_indices: np.ndarray,
    asofs: np.ndarray,
    cutoffs: np.ndarray,
    counts: np.ndarray,
    universe: list[str],
    timelines: dict[str, tuple[np.ndarray, np.ndarray]],
    stream_meta: dict[str, tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    lags: list[int],
    wanted: list[str],
    keep: np.ndarray | None,
    rel_fresh_bars: float,
    output: np.ndarray,
    ridge_frac: float = 0.0,
) -> None:
    """O(T * P_c) prefix-sum sliding-window directed lag computation with exact scalar refinement."""
    ps_t = prepared.streams[target]
    avail_t = ps_t.available
    if avail_t.shape[0] == 0:
        return
    obs_t = ps_t.obs
    x_t = ps_t.X[:, 0].astype(np.float64)
    fresh = int(round(float(ps_t.bar_seconds) * 1e9) * rel_fresh_bars)
    econ_target = stream_meta[target][0]
    t_bar_s = float(ps_t.bar_seconds)

    cand_idx = []
    for j, sid in enumerate(universe):
        if sid == target:
            continue
        ps = prepared.streams[sid]
        if ps.available.shape[0] == 0:
            continue
        if abs(float(ps.bar_seconds) - t_bar_s) > 1e-9:
            continue
        if stream_meta[sid][0] == econ_target:
            continue
        cand_idx.append(j)
    if not cand_idx:
        return
    cand_sids = [universe[j] for j in cand_idx]
    P_c = len(cand_sids)
    cand_idx_arr = np.asarray(cand_idx, dtype=np.int64)

    ks = np.searchsorted(avail_t, cutoffs, side="right") - 1
    grp_t_rows = _lookup_group_codes(timelines[target], asofs)
    wanted_index = {name: idx for idx, name in enumerate(wanted)}
    max_lag = max(lags)
    slab_max = 2048

    # Group by (grp_t) and sort by k so prefix arrays cover compact monotone bar slabs.
    row_elig_global = (grp_t_rows != 0) & (ks >= MIN_PAIRS) & obs_t[np.maximum(ks, 0)]
    if not bool(row_elig_global.any()):
        return

    elig_pos = np.flatnonzero(row_elig_global)
    order = elig_pos[np.lexsort((ks[elig_pos], grp_t_rows[elig_pos]))]

    # Split sorted positions into contiguous segments of identical grp_t and bounded k span.
    grp_sorted = grp_t_rows[order]
    k_sorted = ks[order]
    n_ord = order.size
    seg_start = 0
    while seg_start < n_ord:
        g_code = int(grp_sorted[seg_start])
        k_base = int(k_sorted[seg_start])
        seg_end = seg_start + 1
        while seg_end < n_ord and int(grp_sorted[seg_end]) == g_code and (int(k_sorted[seg_end]) - k_base) < slab_max:
            seg_end += 1

        sel = order[seg_start:seg_end]
        seg_start = seg_end

        r_idx = row_indices[sel]
        r_k = ks[sel]
        r_cutoff = cutoffs[sel]
        r_keep = None if keep is None else keep[r_idx][:, cand_idx_arr]

        lo_u = max(0, int(r_k.min()) - N_HISTORY - max_lag + 1)
        hi_u = max(0, int(r_k.max()))
        if hi_u <= lo_u:
            continue
        M_u = hi_u - lo_u
        t_u = avail_t[lo_u:hi_u]
        t_grp_u = _lookup_group_codes(timelines[target], t_u) == g_code

        # Cutoff-time peer eligibility + values across the slab's u range (once per peer).
        p_cutoff_ok = np.zeros((sel.size, P_c), dtype=bool)
        p_cutoff_ret = np.zeros((sel.size, P_c), dtype=np.float64)
        p_ok_u = np.zeros((P_c, M_u), dtype=bool)
        p_x_u = np.zeros((P_c, M_u), dtype=np.float64)

        for p_i, psid in enumerate(cand_sids):
            _, p_avail, p_close, p_obs, p_x0 = stream_meta[psid]
            p_tl = timelines[psid]
            p_idx = np.searchsorted(p_avail, r_cutoff, side="right") - 1
            p_idx_pos = np.maximum(p_idx, 0)
            p_g_cut = _lookup_group_codes(p_tl, r_cutoff)
            ok_c = ((p_idx >= 0) & p_obs[p_idx_pos]
                    & within_ns(r_cutoff, p_close[p_idx_pos], fresh)
                    & (p_g_cut == g_code))
            if r_keep is not None:
                ok_c &= r_keep[:, p_i]
            p_cutoff_ok[:, p_i] = ok_c
            if bool(ok_c.any()):
                p_cutoff_ret[ok_c, p_i] = p_x0[p_idx[ok_c]]
                ju = np.searchsorted(p_avail, t_u, side="right") - 1
                ju_pos = np.maximum(ju, 0)
                if bool((ju >= 0).any()) and bool((p_avail[ju_pos[ju >= 0]] > t_u[ju >= 0]).any()):
                    raise AssertionError("Peer history reads a future-published observation")
                p_grp_ok = _lookup_group_codes(p_tl, t_u) == g_code
                oku = (ju >= 0) & p_obs[ju_pos] & within_ns(t_u, p_close[ju_pos], fresh) & p_grp_ok
                p_ok_u[p_i] = oku
                p_x_u[p_i, oku] = p_x0[ju_pos[oku]]

        if not bool(p_cutoff_ok.any()):
            continue

        a_u = x_t[lo_u:hi_u]
        px2 = p_x_u * p_x_u

        for lag in lags:
            r_valid = np.flatnonzero(r_k >= MIN_PAIRS + lag - 1)
            if r_valid.size == 0:
                continue
            valid_u_len = M_u if (hi_u + lag <= avail_t.shape[0]) else (avail_t.shape[0] - lag - lo_u)
            if valid_u_len <= 0:
                continue

            u_idx_range = np.arange(lo_u, lo_u + valid_u_len)
            t_pair_ok = t_grp_u[:valid_u_len] & obs_t[u_idx_range] & obs_t[u_idx_range + lag]
            valid_pu = p_ok_u[:, :valid_u_len] & t_pair_ok[None, :]  # [P_c, V_u]

            # Build cumulative counts C [P_c, V_u + 1] and inverse map inv_idx [P_c, V_u + 1].
            V_u = valid_u_len
            C = np.zeros((P_c, V_u + 1), dtype=np.int32)
            np.cumsum(valid_pu, axis=1, out=C[:, 1:])
            p_nz, u_nz = np.nonzero(valid_pu)
            if p_nz.size == 0:
                continue
            inv_idx = np.zeros((P_c, V_u + 1), dtype=np.int32)
            inv_idx[p_nz, C[p_nz, u_nz + 1]] = u_nz + 1

            # Prefix arrays for the 9 moments: a, x, y, aa, ax, ay, xx, yy, xy -> [9, P_c, V_u + 1].
            au = a_u[:V_u]
            yu = x_t[lo_u + lag:lo_u + V_u + lag]
            xu = p_x_u[:, :V_u]
            mf = valid_pu.astype(np.float64)
            am = mf * au
            ym = mf * yu
            xm = mf * xu  # already zero where not valid_pu, kept explicit
            terms = np.empty((9, P_c, V_u), dtype=np.float64)
            terms[0] = am
            terms[1] = xm
            terms[2] = ym
            terms[3] = am * au
            terms[4] = am * xu
            terms[5] = am * yu
            terms[6] = mf * px2[:, :V_u]
            terms[7] = ym * yu
            terms[8] = xm * yu
            PS = np.zeros((9, P_c, V_u + 1), dtype=np.float64)
            np.cumsum(terms, axis=2, out=PS[:, :, 1:])

            k_sub = r_k[r_valid]
            hi_l = np.minimum(k_sub - lag + 1 - lo_u, V_u)
            lo_l = np.maximum(0, k_sub - N_HISTORY - lag + 1 - lo_u)
            valid_win = hi_l > lo_l
            if not bool(valid_win.any()):
                continue
            if not bool(valid_win.all()):
                r_valid = r_valid[valid_win]
                k_sub = k_sub[valid_win]
                hi_l = hi_l[valid_win]
                lo_l = lo_l[valid_win]

            n_rp = C[:, hi_l].T - C[:, lo_l].T  # [R_s, P_c]
            half_rp = n_rp // 2
            cand_mask = (
                p_cutoff_ok[r_valid]
                & (n_rp >= MIN_PAIRS)
                & (np.minimum(half_rp, n_rp - half_rp) >= HALF_MIN_PAIRS)
            )
            rr, pp = np.nonzero(cand_mask)
            if rr.size == 0:
                continue

            i_lo = lo_l[rr]
            i_hi = hi_l[rr]
            n_val = n_rp[rr, pp]
            h_val = half_rp[rr, pp]
            i_mid = inv_idx[pp, C[pp, i_lo] + h_val]

            left_s = PS[:, pp, i_mid] - PS[:, pp, i_lo]
            right_s = PS[:, pp, i_hi] - PS[:, pp, i_mid]
            energy = np.maximum.reduce([PS[q, pp, i_hi] for q in (3, 6, 7)])
            left_r = _partial_coef_sums(h_val, *left_s, ridge_frac=ridge_frac, prefix_energy=energy)
            right_r = _partial_coef_sums(n_val - h_val, *right_s, ridge_frac=ridge_frac, prefix_energy=energy)
            left_r *= h_val / (h_val + SHRINK_N)
            right_r *= (n_val - h_val) / (n_val - h_val + SHRINK_N)

            # Recompute ambiguous halves on centered samples in bounded
            # blocks. A constant zero series has no edge and needs no replay.
            ambiguous = np.flatnonzero(~np.isfinite(left_r + right_r)
                                       & (PS[6, pp, i_hi] > 0.) & (PS[7, pp, i_hi] > 0.))
            for start_at in range(0, len(ambiguous), 1024):
                ix = ambiguous[start_at:start_at + 1024]
                pos = i_lo[ix, None] + np.arange(N_HISTORY)
                inside = pos < i_hi[ix, None]
                pos = np.minimum(pos, V_u - 1)
                peer = pp[ix, None]
                good = inside & valid_pu[peer, pos]
                left_half = good.cumsum(1) <= h_val[ix, None]
                args = au[pos], xu[peer, pos], yu[pos], ridge_frac
                left_r[ix] = _partial_coef_vec(good & left_half, *args) * (h_val[ix] / (h_val[ix] + SHRINK_N))
                nr = n_val[ix] - h_val[ix]
                right_r[ix] = _partial_coef_vec(good & ~left_half, *args) * (nr / (nr + SHRINK_N))

            keep_approx = (
                (np.abs(left_r) >= HALF_ABS_MIN - _PAR_THRESHOLD)
                & (np.abs(right_r) >= HALF_ABS_MIN - _PAR_THRESHOLD)
                & ((left_r * right_r) > -_PAR_THRESHOLD)
            )
            surv = np.flatnonzero(keep_approx)
            if surv.size == 0:
                continue

            edges_by_row: dict[int, list[tuple[float, str, float]]] = {}
            for idx_s in surv.tolist():
                ri_loc = int(r_valid[rr[idx_s]])
                row_abs = int(r_idx[ri_loc])
                pi = int(pp[idx_s])
                ul = int(i_lo[idx_s])
                uh = int(i_hi[idx_s])
                mm = valid_pu[pi, ul:uh]
                u_pos = lo_u + ul + np.flatnonzero(mm)
                a1 = x_t[u_pos]
                y1 = x_t[u_pos + lag]
                x1 = p_x_u[pi, ul:uh][mm]
                nn = int(u_pos.size)
                hh = nn // 2
                lv = _partial_coefficient(a1[:hh], x1[:hh], y1[:hh], ridge_frac) * (hh / (hh + SHRINK_N))
                rv = _partial_coefficient(a1[hh:], x1[hh:], y1[hh:], ridge_frac) * ((nn - hh) / (nn - hh + SHRINK_N))
                if lv * rv <= 0.0 or abs(lv) < HALF_ABS_MIN or abs(rv) < HALF_ABS_MIN:
                    continue
                beta = _partial_coefficient(a1, x1, y1, ridge_frac) * (nn / (nn + SHRINK_N))
                if abs(beta) < EDGE_ABS_MIN:
                    continue
                edges_by_row.setdefault(row_abs, []).append((beta, cand_sids[pi], float(p_cutoff_ret[ri_loc, pi])))

            prefix = f"lead{lag}"
            col_main = wanted_index.get(prefix)
            col_str = wanted_index.get(prefix + "_strength")
            col_cov = wanted_index.get(prefix + "_coverage")
            for row_abs, elist in edges_by_row.items():
                elist.sort(key=lambda item: (-abs(item[0]), item[1]))
                top = elist[:MAX_EDGES]
                k_edges = len(top)
                if col_main is not None:
                    output[row_abs, col_main] = float(sum(b * sr for b, _, sr in top) / k_edges)
                if col_str is not None:
                    output[row_abs, col_str] = float(sum(abs(b) for b, _, _ in top) / k_edges)
                if col_cov is not None:
                    output[row_abs, col_cov] = float(k_edges / max(int(counts[row_abs]), 1))


def _compute_target_rows(
    prepared: Prepared,
    target: str,
    row_indices: np.ndarray,
    asofs: np.ndarray,
    cutoffs: np.ndarray,
    counts: np.ndarray,
    universe: list[str],
    timelines: dict[str, tuple[np.ndarray, np.ndarray]],
    stream_meta: dict[str, tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    lags: list[int],
    wanted: list[str],
    keep: np.ndarray | None,
    rel_fresh_bars: float,
    output: np.ndarray,
    ridge_frac: float = 0.0,
) -> None:
    """Compute all directed lag columns for one target stream into ``output[row_indices]``."""
    ps_t = prepared.streams[target]
    avail_t = ps_t.available
    if avail_t.shape[0] == 0:
        return
    obs_t = ps_t.obs
    x_t = ps_t.X[:, 0].astype(np.float64)
    fresh = int(round(float(ps_t.bar_seconds) * 1e9) * rel_fresh_bars)
    econ_target, _, _, _, _ = stream_meta[target]
    t_bar_s = float(ps_t.bar_seconds)

    # Candidate peers that can EVER match bar size and economic exclusion for this target.
    cand_idx = []
    for j, sid in enumerate(universe):
        if sid == target:
            continue
        ps = prepared.streams[sid]
        if ps.available.shape[0] == 0:
            continue
        if abs(float(ps.bar_seconds) - t_bar_s) > 1e-9:
            continue
        if stream_meta[sid][0] == econ_target:
            continue
        cand_idx.append(j)
    if not cand_idx:
        return
    cand_sids = [universe[j] for j in cand_idx]
    P_c = len(cand_sids)
    cand_idx_arr = np.asarray(cand_idx, dtype=np.int64)

    n_rows = len(row_indices)
    ks = np.searchsorted(avail_t, cutoffs, side="right") - 1
    grp_t_rows = _lookup_group_codes(timelines[target], asofs)

    # Process sorted by k so nearby rows share a compact historical bar block (small L2-resident arrays).
    order = np.argsort(ks, kind="mergesort")
    chunk_rows = 64
    max_lag = max(lags)
    wanted_index = {name: idx for idx, name in enumerate(wanted)}

    for start in range(0, n_rows, chunk_rows):
        sel = order[start:start + chunk_rows]
        r_idx = row_indices[sel]
        r_k = ks[sel]
        r_cutoff = cutoffs[sel]
        r_grp_t = grp_t_rows[sel]
        r_keep = None if keep is None else keep[r_idx][:, cand_idx_arr]

        row_eligible = (r_grp_t != 0) & (r_k >= MIN_PAIRS) & obs_t[np.maximum(r_k, 0)]
        if not bool(row_eligible.any()):
            continue

        # Target history indices covered by this chunk's rows across requested lags.
        lo_u = max(0, int(r_k[row_eligible].min()) - N_HISTORY - max_lag + 1)
        hi_u = max(0, int(r_k[row_eligible].max()))  # exclusive upper bound for u (u <= k - lag)
        if hi_u <= lo_u:
            continue
        M_u = hi_u - lo_u
        t_u = avail_t[lo_u:hi_u]
        grp_t_u = _lookup_group_codes(timelines[target], t_u)  # [M_u]

        # Precompute peer status & returns across the chunk's u range (once across all rows & lags).
        p_ok_u = np.zeros((P_c, M_u), dtype=bool)
        p_x_u = np.zeros((P_c, M_u), dtype=np.float64)
        p_grp_u = np.zeros((P_c, M_u), dtype=np.int32)
        p_cutoff_ok = np.zeros((len(sel), P_c), dtype=bool)
        p_cutoff_ret = np.zeros((len(sel), P_c), dtype=np.float64)

        for p_i, psid in enumerate(cand_sids):
            _, p_avail, p_close, p_obs, p_x0 = stream_meta[psid]
            p_tl = timelines[psid]
            # Row cutoff filter
            p_idx = np.searchsorted(p_avail, r_cutoff, side="right") - 1
            p_g_cut = _lookup_group_codes(p_tl, r_cutoff)
            ok_c = ((p_idx >= 0) & p_obs[np.maximum(p_idx, 0)]
                    & within_ns(r_cutoff, p_close[np.maximum(p_idx, 0)], fresh)
                    & (p_g_cut == r_grp_t))
            if r_keep is not None:
                ok_c &= r_keep[:, p_i]
            p_cutoff_ok[:, p_i] = ok_c
            if bool(ok_c.any()):
                p_cutoff_ret[ok_c, p_i] = p_x0[p_idx[ok_c]]

            if bool(ok_c.any()):
                ju = np.searchsorted(p_avail, t_u, side="right") - 1
                ju_pos = np.maximum(ju, 0)
                if bool((ju >= 0).any()):
                    # Exact monotonicity guard matching _edge_history assertion.
                    if bool((p_avail[ju_pos[ju >= 0]] > t_u[ju >= 0]).any()):
                        raise AssertionError("Peer history reads a future-published observation")
                oku = (ju >= 0) & p_obs[ju_pos] & within_ns(t_u, p_close[ju_pos], fresh)
                p_ok_u[p_i] = oku
                p_x_u[p_i, oku] = p_x0[ju_pos[oku]]
                p_grp_u[p_i] = _lookup_group_codes(p_tl, t_u)

        offsets = np.arange(-N_HISTORY, 0, dtype=np.int64)[None, :]  # [1, 32]

        for lag in lags:
            valid_row = row_eligible & (r_k >= MIN_PAIRS + lag - 1) & p_cutoff_ok.any(axis=1)
            if not bool(valid_row.any()):
                continue
            r_sub = np.flatnonzero(valid_row)
            k_sub = r_k[r_sub]
            end_u = k_sub - lag + 1  # [R_s]
            u_raw = end_u[:, None] + offsets  # [R_s, 32]
            in_win = (u_raw >= lo_u) & (u_raw < hi_u)
            # u >= max(0, k - N_HISTORY - lag + 1) is satisfied since lo_u >= 0 and N_HISTORY == 32.
            u_clamp = np.clip(u_raw, lo_u, hi_u - 1)
            u_local = u_clamp - lo_u  # [R_s, 32]

            t_win_ok = (
                in_win
                & obs_t[u_clamp]
                & obs_t[u_clamp + lag]
                & (avail_t[u_clamp + lag] <= r_cutoff[r_sub, None])
                & (grp_t_u[u_local] == r_grp_t[r_sub, None])
            )  # [R_s, 32]

            # Build [R_s, P_c, 32] mask of valid joint observations.
            grp_match = (p_grp_u[:, u_local].transpose(1, 0, 2) == r_grp_t[r_sub, None, None])
            peer_u_mask = p_ok_u[:, u_local].transpose(1, 0, 2)
            joint = p_cutoff_ok[r_sub, :, None] & t_win_ok[:, None, :] & peer_u_mask & grp_match  # [R_s, P_c, 32]

            pair_n = joint.sum(axis=-1)  # [R_s, P_c]
            half_n = pair_n // 2
            cand_mask = (pair_n >= MIN_PAIRS) & (np.minimum(half_n, pair_n - half_n) >= HALF_MIN_PAIRS)
            rr, pp = np.nonzero(cand_mask)
            if rr.size == 0:
                continue

            m_pairs = joint[rr, pp]  # [K, 32]
            n_pairs = pair_n[rr, pp]  # [K]
            h_pairs = half_n[rr, pp]
            rank = np.cumsum(m_pairs, axis=-1)
            left_m = m_pairs & (rank <= h_pairs[:, None])
            right_m = m_pairs & (rank > h_pairs[:, None])

            a_pairs = x_t[u_clamp[rr]]  # [K, 32]
            y_pairs = x_t[u_clamp[rr] + lag]  # [K, 32]
            x_pairs = p_x_u[pp[:, None], u_local[rr]]  # [K, 32]

            left_r = _partial_coef_vec(left_m, a_pairs, x_pairs, y_pairs, ridge_frac) * (h_pairs / (h_pairs + SHRINK_N))
            right_r = _partial_coef_vec(right_m, a_pairs, x_pairs, y_pairs, ridge_frac) * ((n_pairs - h_pairs) / (n_pairs - h_pairs + SHRINK_N))

            keep_approx = (
                (np.abs(left_r) >= HALF_ABS_MIN - _PAR_THRESHOLD)
                & (np.abs(right_r) >= HALF_ABS_MIN - _PAR_THRESHOLD)
                & ((left_r * right_r) > -_PAR_THRESHOLD)
            )
            surv = np.flatnonzero(keep_approx)
            if surv.size == 0:
                continue

            # Exact scalar refinement on only the surviving candidate pairs for 100% bitwise parity.
            edges_by_row: dict[int, list[tuple[float, str, float]]] = {}
            for idx_s in surv.tolist():
                ri = int(r_sub[rr[idx_s]])
                pi = int(pp[idx_s])
                row_abs = int(r_idx[ri])
                mm = m_pairs[idx_s]
                a1 = a_pairs[idx_s, mm]
                x1 = x_pairs[idx_s, mm]
                y1 = y_pairs[idx_s, mm]
                nn = int(n_pairs[idx_s])
                hh = nn // 2
                lv = _partial_coefficient(a1[:hh], x1[:hh], y1[:hh], ridge_frac) * (hh / (hh + SHRINK_N))
                rv = _partial_coefficient(a1[hh:], x1[hh:], y1[hh:], ridge_frac) * ((nn - hh) / (nn - hh + SHRINK_N))
                if lv * rv <= 0.0 or abs(lv) < HALF_ABS_MIN or abs(rv) < HALF_ABS_MIN:
                    continue
                beta = _partial_coefficient(a1, x1, y1, ridge_frac) * (nn / (nn + SHRINK_N))
                if abs(beta) < EDGE_ABS_MIN:
                    continue
                edges_by_row.setdefault(row_abs, []).append((beta, cand_sids[pi], float(p_cutoff_ret[ri, pi])))

            prefix = f"lead{lag}"
            col_main = wanted_index.get(prefix)
            col_str = wanted_index.get(prefix + "_strength")
            col_cov = wanted_index.get(prefix + "_coverage")
            for row_abs, elist in edges_by_row.items():
                elist.sort(key=lambda item: (-abs(item[0]), item[1]))
                top = elist[:MAX_EDGES]
                k_edges = len(top)
                if col_main is not None:
                    output[row_abs, col_main] = float(sum(b * sr for b, _, sr in top) / k_edges)
                if col_str is not None:
                    output[row_abs, col_str] = float(sum(abs(b) for b, _, _ in top) / k_edges)
                if col_cov is not None:
                    output[row_abs, col_cov] = float(k_edges / max(int(counts[row_abs]), 1))


def directed_columns(prepared: Prepared, items, *, peer_sids,
                     stats, counts, min_peers: int,
                     group_field="calendar_id", rel_fresh_bars=1.5,
                     peer_keep=None, peer_asof=None) -> np.ndarray:
    """Rows in requested native XS statistics order; strict existing support gate."""
    wanted_all = [s for s in stats if s in STATS]
    n_items = len(items)
    if any(SF_SUFFIX in s for s in wanted_all):
        out_all = np.zeros((n_items, len(wanted_all)), dtype=np.float32)
        for frac, names in ((0.0, [s for s in wanted_all if SF_SUFFIX not in s]),
                            (RIDGE_FRAC, [s for s in wanted_all if SF_SUFFIX in s])):
            if not names:
                continue
            base = [s.replace(SF_SUFFIX, "") for s in names]
            cols = _directed_columns(prepared, items, peer_sids=peer_sids, wanted=base, counts=counts,
                                     min_peers=min_peers, group_field=group_field, rel_fresh_bars=rel_fresh_bars,
                                     peer_keep=peer_keep, peer_asof=peer_asof, ridge_frac=frac)
            for j, name in enumerate(names):
                out_all[:, wanted_all.index(name)] = cols[:, j]
        return out_all
    return _directed_columns(prepared, items, peer_sids=peer_sids, wanted=wanted_all, counts=counts,
                             min_peers=min_peers, group_field=group_field, rel_fresh_bars=rel_fresh_bars,
                             peer_keep=peer_keep, peer_asof=peer_asof, ridge_frac=0.0)


def _directed_columns(prepared: Prepared, items, *, peer_sids, wanted, counts, min_peers: int,
                      group_field, rel_fresh_bars, peer_keep, peer_asof, ridge_frac: float) -> np.ndarray:
    n_items = len(items)
    output = np.zeros((n_items, len(wanted)), dtype=np.float32)
    if not wanted or n_items == 0:
        return output
    universe = sorted(set(peer_sids))
    if peer_keep is not None:
        keep = np.asarray(peer_keep, dtype=bool)
        if keep.shape != (n_items, len(universe)):
            raise ValueError("peer_keep dimensions incompatible with directed features")
    else:
        keep = None
    if peer_asof is not None:
        shift = np.asarray(peer_asof, dtype=np.int64)
        if shift.shape != (n_items,):
            raise ValueError("peer_asof must have one cutoff per item")
    else:
        shift = None

    counts_arr = np.asarray(counts, dtype=np.int64)
    active = np.flatnonzero(counts_arr >= int(min_peers))
    if active.size == 0:
        return output

    lags = sorted({1 if name.startswith("lead1") else 2 for name in wanted})
    if not (math.isfinite(rel_fresh_bars) and rel_fresh_bars > 0):
        raise ValueError("rel_fresh_bars must be positive and finite")

    # Validate peer_asof <= asof on active rows matching original lead_edges ordering/semantics.
    asof_arr = np.fromiter((int(items[i][2]) for i in active), dtype=np.int64, count=active.size)
    cutoff_arr = asof_arr if shift is None else shift[active]
    if bool((cutoff_arr > asof_arr).any()):
        raise ValueError("peer_asof must not exceed actual asof")

    # Precompute stream arrays and exact as-of group timelines once per call.
    target_sids_active = [str(items[i][0]) for i in active]
    all_sids = sorted(set(universe) | set(target_sids_active))
    timelines = _build_group_timelines(prepared.meta, all_sids, group_field)
    stream_meta: dict[str, tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    meta_econ = prepared.meta.economic_id
    for sid in all_sids:
        ps = prepared.streams[sid]
        stream_meta[sid] = (
            meta_econ(split_stream_id(sid)[0]),
            ps.available,
            ps.close_time,
            ps.obs,
            ps.X[:, 0].astype(np.float64),
        )

    by_target: dict[str, list[int]] = {}
    for pos, sid in enumerate(target_sids_active):
        by_target.setdefault(sid, []).append(pos)

    def _run_target(sid: str, pos_list: list[int]) -> None:
        p_idx = np.asarray(pos_list, dtype=np.int64)
        avail_t = prepared.streams[sid].available
        monotone = avail_t.shape[0] <= 1 or bool((avail_t[1:] >= avail_t[:-1]).all())
        fn = _compute_target_rows_prefix if monotone else _compute_target_rows
        fn(
            prepared, sid, active[p_idx], asof_arr[p_idx], cutoff_arr[p_idx], counts_arr,
            universe, timelines, stream_meta, lags, wanted, keep, float(rel_fresh_bars), output,
            ridge_frac=ridge_frac,
        )

    env_w = os.environ.get("LATROVA_XS_THREADS", "").strip()
    max_w = int(env_w) if env_w.isdigit() and int(env_w) >= 1 else min(16, max(1, (os.cpu_count() or 1) // 2))
    n_workers = min(max_w, len(by_target))
    if n_workers >= 2 and active.size >= 512:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_target, sid, pos_list) for sid, pos_list in by_target.items()]
            for fut in futs:
                fut.result()
    else:
        for sid, pos_list in by_target.items():
            _run_target(sid, pos_list)
    return output
