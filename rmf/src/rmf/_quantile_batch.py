"""Bounded batched PIT quantile inversion with a checked scalar fallback."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtr, ndtri

from . import _quantile_inversion as reference


MAX_NEWTON_STEPS = 12
MAX_ROOTS_PER_TILE = 2048
MAX_COMPONENT_CELLS = 65_536
MAX_PACKET_ROWS = 256
MAX_PACKET_LEVELS = 128
INITIAL_SIGMAS = 12.0
MIN_FAST_PROBABILITY = 1e-8
MAX_FAST_WIDTH_IN_MIN_SIGMAS = 1e6
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
MAX_FINITE_ULP = math.ulp(reference.FLOAT_MAX)

Member = reference.Member
UnresolvedQuantile = reference.UnresolvedQuantile


@dataclass(frozen=True)
class BatchInversion(reference.Inversion):
    fast_roots: int
    local_exact_roots: int
    full_fallback_roots: int


@dataclass(frozen=True)
class QuantileEnclosures:
    value: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class _Packed:
    member: Member
    norm: np.ndarray
    slopes: np.ndarray | None
    survival_knots: np.ndarray | None


def _midpoint(lo, hi):
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where((lo < 0.) & (hi > 0.), .5 * lo + .5 * hi, lo + .5 * (hi - lo))


def _ulp(x):
    with np.errstate(over="ignore", invalid="ignore"):
        absolute = np.abs(x)
        spacing = np.spacing(absolute)
        # The largest float has no finite successor. Its finite predecessor
        # step matches math.ulp, as used in the checked phase-one solver.
        return np.where(absolute == reference.FLOAT_MAX, MAX_FINITE_ULP, spacing)


def _position_close(lo, hi, sigma):
    with np.errstate(over="ignore", invalid="ignore"):
        width = hi - lo
        threshold = np.maximum(reference.POSITION_RTOL * sigma,
                               reference.POSITION_ULPS * np.maximum(_ulp(lo), _ulp(hi)))
        finite = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(width) & np.isfinite(threshold)
        return finite & (lo < hi) & ((width <= threshold) | (np.nextafter(lo, hi) == hi))


def _pack(members, pool, n):
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    min_sigma = np.full(n, np.inf)
    max_slope = np.ones(n)
    eligible = np.ones(n, dtype=bool)
    packed, cost = [], np.zeros(n, dtype=np.int64)
    positive_count = np.zeros(n, dtype=np.int64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for member in members:
            w, mu, s = member.weights, member.locations, member.scales
            live = w > 0.
            scaled = w / w.max(axis=1, keepdims=True)
            norm = scaled / scaled.sum(axis=1, keepdims=True)
            eligible &= ((norm > 0.) | ~live).all(axis=1)
            span = INITIAL_SIGMAS * s
            lo = np.minimum(lo, np.min(np.where(live, mu - span, np.inf), axis=1))
            hi = np.maximum(hi, np.max(np.where(live, mu + span, -np.inf), axis=1))
            min_sigma = np.minimum(min_sigma, np.min(np.where(live, s, np.inf), axis=1))
            # Vector CDF calls touch stored zero columns too. Scalar fallback
            # charges the live-only rows it packs itself.
            cost += w.shape[1]
            positive_count += live.sum(axis=1)
            slopes = survival_knots = None
            if member.u is not None:
                g = np.where(member.active[:, None], member.g, member.u)
                slopes = np.diff(g, axis=1) / np.diff(member.u)
                survival_knots = (1. - member.u)[::-1]
                max_slope = np.maximum(max_slope, slopes.max(axis=1))
                cost += len(member.u)
            packed.append(_Packed(member, norm, slopes, survival_knots))
        width = hi - lo
        eligible &= (np.isfinite(lo) & np.isfinite(hi) & np.isfinite(width) & np.isfinite(max_slope)
                     & (width > 0.) & (width / min_sigma <= MAX_FAST_WIDTH_IN_MIN_SIGMAS))
        eligible &= (pool > 0.).all()

        # The approximation is used only to propose a point. Anchor arithmetic
        # and an unrepresentable origin can never validate a reported root.
        safe_lo = np.where(eligible, lo, 0.)
        safe_width = np.where(eligible, width, 1.)
        center = np.zeros(n)
        raw_second = np.zeros(n)
        for w, entry in zip(pool, packed, strict=True):
            m, norm = entry.member, entry.norm
            live = m.weights > 0.
            relative_mu = (np.where(live, m.locations, safe_lo[:, None]) - safe_lo[:, None]) / safe_width[:, None]
            relative_sd = np.where(live, m.scales, 0.) / safe_width[:, None]
            center += w * (norm * relative_mu).sum(axis=1)
            raw_second += w * (norm * (relative_mu * relative_mu + relative_sd * relative_sd)).sum(axis=1)
        deviation = np.sqrt(np.maximum(raw_second - center * center, 0.))
        origin = safe_lo + safe_width * center
        deviation *= safe_width
    return packed, cost, positive_count, lo, hi, min_sigma, max_slope, eligible, origin, deviation


def _member_probability(entry, row, x, derivative):
    member = entry.member
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        cols = member.weights.shape[1]
        component_step = min(cols, max(1, MAX_COMPONENT_CELLS // len(row)))
        cdf, sf = np.zeros(len(row)), np.zeros(len(row))
        density = np.zeros(len(row)) if derivative else None
        for start in range(0, cols, component_step):
            part = slice(start, start + component_step)
            w, mu, s = entry.norm[row, part], member.locations[row, part], member.scales[row, part]
            live = member.weights[row, part] > 0.
            # Mask structurally absent component coordinates before subtraction.
            z = (x[:, None] - np.where(live, mu, x[:, None])) / s
            small = ndtr(-np.abs(z))
            cdf += (w * np.where(z <= 0., small, 1. - small)).sum(axis=1)
            sf += (w * np.where(z >= 0., small, 1. - small)).sum(axis=1)
            if derivative:
                density += ((w * np.exp(-.5 * z * z)) / s).sum(axis=1) * INV_SQRT_2PI
        if member.u is None:
            return cdf, sf, density
        u = member.u
        from_lower = cdf <= sf
        low_idx = np.searchsorted(u, cdf, side="right") - 1
        high_idx = u.size - 1 - np.searchsorted(entry.survival_knots, sf, side="right")
        j = np.clip(np.where(from_lower, low_idx, high_idx), 0, u.size - 2)
        dist = np.where(from_lower, cdf - u[j], sf - (1. - u[j + 1]))
        fraction = np.clip(dist / (u[j + 1] - u[j]), 0., 1.)
        g0, g1 = member.g[row, j], member.g[row, j + 1]
        a, b = np.where(from_lower, g0, g1), np.where(from_lower, g1, g0)
        active = member.active[row]
        cdf = np.where(active, (1. - fraction) * a + fraction * b, cdf)
        sf = np.where(active, (1. - fraction) * (1. - a) + fraction * (1. - b), sf)
        if derivative:
            density *= np.where(active, entry.slopes[row, j], 1.)
    return cdf, sf, density


class _Tile:
    def __init__(self, packed, pool, row, level, probabilities, sf_target, cost, margin, budget):
        self.packed, self.pool, self.budget = packed, pool, budget
        self.row, self.level, self.levels = row, level, probabilities
        self.sf_target = sf_target
        self.cost, self.margin = cost, margin
        self.calls = np.zeros(len(row), dtype=np.int32)

    def _charge(self, lane):
        per_root = self.calls[lane] >= reference.MAX_EVALS_PER_ROOT
        if per_root.any():
            i = lane[np.flatnonzero(per_root)[0]]
            raise UnresolvedQuantile("ROOT_WORK_LIMIT", row=int(self.row[i]), level=int(self.level[i]))
        cumulative = np.cumsum(self.cost[lane])
        exceeded = cumulative > self.budget.limit - self.budget.used
        if exceeded.any():
            i = lane[np.flatnonzero(exceeded)[0]]
            raise UnresolvedQuantile("WORK_LIMIT", row=int(self.row[i]), level=int(self.level[i]))
        if cumulative.size:
            self.budget.add(int(cumulative[-1]))
        self.calls[lane] += 1

    def compare(self, lane, x, derivative=False):
        self._charge(lane)
        cdf, sf = np.zeros(len(lane)), np.zeros(len(lane))
        density = np.zeros(len(lane)) if derivative else None
        row = self.row[lane]
        for w, entry in zip(self.pool, self.packed, strict=True):
            c, s, d = _member_probability(entry, row, x, derivative)
            cdf += w * c
            sf += w * s
            if derivative:
                density += w * d
        p = self.levels[lane]
        residual = np.where(p <= .5, cdf - p, self.sf_target[lane] - sf)
        margin = self.margin[lane]
        sign = np.where(residual < -margin, -1, np.where(residual > margin, 1, 0))
        return sign, residual, density


def _fast_tile(tile, eligible, left, right, sigma, x):
    n = len(x)
    solved = np.zeros(n, dtype=bool)
    can_try_local = np.zeros(n, dtype=bool)
    bracket_lo, bracket_hi = np.full(n, np.nan), np.full(n, np.nan)
    lane = np.flatnonzero(eligible)
    if not lane.size:
        return solved, can_try_local, bracket_lo, bracket_hi
    lo_sign, _, _ = tile.compare(lane, left[lane])
    hi_sign, _, _ = tile.compare(lane, right[lane])
    lane = lane[(lo_sign == -1) & (hi_sign == 1)]
    can_try_local[lane] = True
    for _ in range(MAX_NEWTON_STEPS):
        if not lane.size:
            break
        here = x[lane]
        sign, residual, density = tile.compare(lane, here, derivative=True)
        left[lane] = np.where(sign == -1, here, left[lane])
        right[lane] = np.where(sign == 1, here, right[lane])
        close = _position_close(left[lane], right[lane], sigma[lane])
        finished = lane[close]
        solved[finished] = True
        bracket_lo[finished], bracket_hi[finished] = left[finished], right[finished]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            step = residual / density
            proposal = here - step
            safe = (np.isfinite(proposal) & np.isfinite(density) & (density > 0.)
                    & (proposal > left[lane]) & (proposal < right[lane]))
            x[lane] = np.where(safe, proposal, _midpoint(left[lane], right[lane]))
            # A small Newton step is a proposal for the endpoint check. It is
            # intentionally not a convergence or a residual-sign assertion.
            nearest = np.maximum(.2 * reference.POSITION_RTOL * sigma[lane], _ulp(here))
            ready = (safe & (np.abs(step) <= nearest)) | (sign == 0)
            uncertain = (sign == 0) & ~safe
            x[lane[uncertain]] = here[uncertain]
        lane = lane[~(close | ready)]

    lane = np.flatnonzero(can_try_local & ~solved)
    if lane.size:
        center = x[lane]
        pad = np.maximum(.45 * reference.POSITION_RTOL * sigma[lane], 2. * _ulp(center))
        a, b = np.maximum(left[lane], center - pad), np.minimum(right[lane], center + pad)
        with np.errstate(over="ignore", invalid="ignore"):
            # One rounding step towards the proposal avoids exceeding the
            # frozen width by a rounding unit when the endpoints lie on binades.
            too_wide = ~_position_close(a, b, sigma[lane])
            a = np.where(too_wide & (a < center), np.nextafter(a, center), a)
            b = np.where(too_wide & (b > center), np.nextafter(b, center), b)
        valid = np.isfinite(a) & np.isfinite(b) & _position_close(a, b, sigma[lane])
        checked = lane[valid]
        can_try_local[lane[~valid]] = False
        if checked.size:
            a, b = a[valid], b[valid]
            lower_sign, _, _ = tile.compare(checked, a)
            upper_sign, _, _ = tile.compare(checked, b)
            direct = (lower_sign == -1) & (upper_sign == 1)
            solved[checked[direct]] = True
            can_try_local[checked[(lower_sign == 1) | (upper_sign == -1)]] = False
            bracket_lo[checked], bracket_hi[checked] = a, b
    return solved, can_try_local, bracket_lo, bracket_hi


def _validate_outers(members, levels, pool_weights, preserve_outer):
    p = np.asarray(levels, dtype=np.float64)
    if p.ndim != 2 or not ((p > 0.) & (p < 1.)).all():
        raise ValueError("levels must have shape [N,P] with probabilities strictly inside (0,1)")
    if not members:
        raise ValueError("at least one Gaussian member is required")
    raw = np.ones(len(members)) if pool_weights is None else np.asarray(pool_weights, dtype=np.float64)
    if raw.shape != (len(members),) or not np.isfinite(raw).all() or not (raw > 0.).all():
        raise ValueError("pool weights must be positive and finite")
    if preserve_outer:
        # A wire pool can intentionally retain weights a few ULPs from one.
        # Preserve its stored CDF; its survival target is sum(weights) - p.
        return p, raw, raw, math.fsum([*raw, -1.])
    with np.errstate(under="ignore"):
        normalized = raw / raw.max()
        normalized /= math.fsum(normalized)
    return p, raw, normalized, 0.


def _fallback(comp, a, b, try_local):
    if try_local:
        lo, hi = comp(float(a)), comp(float(b))
        if lo == 0:
            return (float(a),) * 3, True
        if hi == 0:
            return (float(b),) * 3, True
        if lo == -1 and hi == 1 and reference._close(float(a), float(b), comp.min_sigma):
            return (reference._midpoint(float(a), float(b)), float(a), float(b)), True
    return reference._solve(comp), False


def _solve_packet(members, p, raw, pool, pool_drift, budget, preserve_outer):
    q, lo, hi = (np.empty_like(p) for _ in range(3))
    calls, exact = (np.zeros(p.shape, dtype=np.int32) for _ in range(2))
    if not p.size:
        return BatchInversion(q, lo, hi, calls, exact, 0, 0, 0, 0)
    packed, costs, positive_count, left, right, sigma, slope, eligible, center, deviation = _pack(members, pool, p.shape[0])
    # Same practical comparator margin. Add a term for larger vector reductions.
    components = sum(m.weights.shape[1] for m in members)
    margin = np.maximum(64, 8 + 2 * positive_count + 2 * len(members)) * reference.EPS * slope
    tile_roots = min(MAX_ROOTS_PER_TILE, max(1, MAX_COMPONENT_CELLS // components))
    row_cache = {}
    fast_roots = local_roots = full_roots = 0
    for start in range(0, p.size, tile_roots):
        index = np.arange(start, min(p.size, start + tile_roots))
        rows, cols = np.divmod(index, p.shape[1])
        probs = p[rows, cols]
        sf_target = (1. - probs) + pool_drift
        good = eligible[rows] & (probs >= MIN_FAST_PROBABILITY) & (probs <= 1. - MIN_FAST_PROBABILITY) & (sf_target > 0.)
        tile = _Tile(packed, pool, rows, cols, probs, sf_target, costs[rows], margin[rows], budget)
        left_tile, right_tile = left[rows], right[rows]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            x = center[rows] + deviation[rows] * ndtri(probs)
            x = np.where(np.isfinite(x) & (x > left_tile) & (x < right_tile), x, _midpoint(left_tile, right_tile))
        solved, local, a, b = _fast_tile(tile, good, left_tile, right_tile, sigma[rows], x)
        q[rows[solved], cols[solved]] = _midpoint(a[solved], b[solved])
        lo[rows[solved], cols[solved]], hi[rows[solved], cols[solved]] = a[solved], b[solved]
        calls[rows, cols] = tile.calls
        fast_roots += int(solved.sum())
        for k in np.flatnonzero(~solved):
            i, j = int(rows[k]), int(cols[k])
            if i not in row_cache:
                row_cache[i] = [reference._MemberRow(member, i) for member in members]
            try:
                comp = reference._Comparator(row_cache[i], raw, float(p[i, j]), budget, preserve_outer=preserve_outer)
                comp.calls = int(tile.calls[k])
                (q[i, j], lo[i, j], hi[i, j]), local_done = _fallback(comp, a[k], b[k], local[k])
            except UnresolvedQuantile as exc:
                raise UnresolvedQuantile(exc.reason, row=i, level=j) from exc
            calls[i, j], exact[i, j] = comp.calls, comp.exact
            local_roots += int(local_done)
            full_roots += int(not local_done)
    for i, row in enumerate(p):
        order = np.argsort(row, kind="stable")
        if (np.diff(q[i, order]) < 0.).any():
            raise UnresolvedQuantile("OUTPUT_MONOTONICITY_UNRESOLVED", row=i)
    return BatchInversion(q, lo, hi, calls, exact, budget.used, fast_roots, local_roots, full_roots)


def _slice_member(m, rows):
    return Member(m.weights[rows], m.locations[rows], m.scales[rows], m.u,
                  None if m.g is None else m.g[rows], None if m.active is None else m.active[rows])


def _stream_quantiles(members, levels, pool_weights, preserve_outer, level_check, work_limit, enclosures):
    members = tuple(members)
    p, raw, pool, drift = _validate_outers(members, levels, pool_weights, preserve_outer)
    out = np.empty_like(p)
    enclosure = QuantileEnclosures(out, np.empty_like(p), np.empty_like(p)) if enclosures else None
    if not p.size:
        return enclosure if enclosures else out
    cols = sum(m.weights.shape[1] for m in members)
    work_per_call = cols + sum(0 if m.u is None else len(m.u) for m in members)
    # A packet's bound scales with stored columns. Per-root work remains
    # bounded even when the caller asks for many packets, as in sampling.
    row_step = min(MAX_PACKET_ROWS, max(1, MAX_COMPONENT_CELLS // max(cols, 1)))
    request_budget = None if work_limit is None else reference._Budget(work_limit)
    for i in range(0, len(p), row_step):
        rows = slice(i, min(i + row_step, len(p)))
        packet = tuple(reference._check_member(_slice_member(m, rows), rows.stop - i) for m in members)
        for j in range(0, p.shape[1], MAX_PACKET_LEVELS):
            columns = slice(j, j + MAX_PACKET_LEVELS)
            part = p[rows, columns]
            if level_check is not None:
                level_check(rows, part)
            max_work = 5 * reference.MAX_EVALS_PER_ROOT * part.size * work_per_call
            budget = reference._Budget(max_work) if request_budget is None else request_budget
            try:
                solved = _solve_packet(packet, part, raw, pool, drift, budget, preserve_outer)
            except UnresolvedQuantile as err:
                raise UnresolvedQuantile(err.reason, row=None if err.row is None else i + err.row,
                                         level=None if err.level is None else j + err.level) from err
            out[rows, columns] = solved.value
            if enclosures:
                enclosure.lower[rows, columns] = solved.lower
                enclosure.upper[rows, columns] = solved.upper
        for k in range(rows.start, rows.stop):
            order = np.argsort(p[k], kind="stable")
            if (np.diff(out[k, order]) < 0.).any():
                raise UnresolvedQuantile("OUTPUT_MONOTONICITY_UNRESOLVED", row=k)
    return enclosure if enclosures else out


def quantiles_rows(members, levels, *, pool_weights=None, preserve_outer=False, level_check=None, work_limit=None):
    """Invert requested levels without imposing packet-axis limits on callers."""
    return _stream_quantiles(members, levels, pool_weights, preserve_outer, level_check, work_limit, False)


def quantile_enclosures(members, levels, *, pool_weights=None, preserve_outer=False, work_limit=None):
    """Return values and verified location bounds through the same checked stream."""
    return _stream_quantiles(members, levels, pool_weights, preserve_outer, None, work_limit, True)
