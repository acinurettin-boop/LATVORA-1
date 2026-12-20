"""Scalar fallback for checked PIT Gaussian-mixture and pool inversion."""

from dataclasses import dataclass
from fractions import Fraction
import math
import struct

import numpy as np
from scipy.special import erf, log_ndtr, ndtr, ndtri_exp


EPS = np.finfo(np.float64).eps
FLOAT_MAX = float(np.finfo(np.float64).max)
SIGN_BIT = 1 << 63
BIT_MASK = (1 << 64) - 1
SQRT_2 = math.sqrt(2)
POSITION_RTOL = 2e-12
POSITION_ULPS = 8
MAX_EVALS_PER_ROOT = 192
MAX_ORDERED_STEPS = 64


class UnresolvedQuantile(ValueError):
    def __init__(self, reason, *, row=None, level=None):
        super().__init__(reason)
        self.reason, self.row, self.level = reason, row, level


@dataclass(frozen=True)
class Member:
    weights: np.ndarray
    locations: np.ndarray
    scales: np.ndarray
    u: np.ndarray | None = None
    g: np.ndarray | None = None
    active: np.ndarray | None = None


@dataclass(frozen=True)
class Inversion:
    value: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    evaluations: np.ndarray
    exact_comparisons: np.ndarray
    work_units: int


def _fraction(value):
    return Fraction.from_float(float(value))


def _signed(value):
    return (value > 0) - (value < 0)


def _as_float(value):
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf


def _log_positive(value):
    ordinary = _as_float(value)
    if ordinary >= np.finfo(np.float64).tiny and math.isfinite(ordinary):
        return math.log(ordinary)
    return math.log(value.numerator) - math.log(value.denominator)


def _affine(loc, scale, z):
    if not math.isfinite(z):
        return z
    fma = getattr(math, "fma", None)
    if fma is not None:
        try:
            return fma(scale, z, loc)
        except OverflowError:
            pass
    direct = loc + scale * z
    if math.isfinite(direct):
        return direct
    return _as_float(_fraction(loc) + _fraction(scale) * _fraction(z))


def _midpoint(lo, hi):
    return lo * .5 + hi * .5 if lo < 0 < hi else lo + (hi - lo) * .5


def _ordered(x):
    bits = struct.unpack(">Q", struct.pack(">d", x))[0]
    return (~bits & BIT_MASK) if bits & SIGN_BIT else bits | SIGN_BIT


def _unorder(key):
    bits = (key & ~SIGN_BIT) if key & SIGN_BIT else (~key & BIT_MASK)
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


class _Budget:
    def __init__(self, work_limit):
        if type(work_limit) is not int or work_limit < 1:
            raise ValueError("work_limit must be a positive integer")
        self.used, self.limit = 0, work_limit

    def add(self, units):
        if self.used + units > self.limit:
            raise UnresolvedQuantile("WORK_LIMIT")
        self.used += units


def _check_member(member, n):
    w, mu, s = (np.asarray(arr, dtype=np.float64) for arr in (member.weights, member.locations, member.scales))
    if (w.ndim != 2 or w.shape != mu.shape or w.shape != s.shape or w.shape[0] != n or not w.shape[1]
            or not (np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(s).all())
            or (w < 0).any() or (s <= 0).any() or not (w > 0).any(axis=1).all()):
        raise ValueError("invalid [N,K] Gaussian member")
    u, g = member.u, member.g
    if u is None and g is None:
        return Member(w, mu, s, None, None)
    if u is None or g is None:
        raise ValueError("member needs both PIT knot arrays")
    u, g = np.asarray(u, dtype=np.float64), np.asarray(g, dtype=np.float64)
    active = np.ones(n, dtype=bool) if member.active is None else np.asarray(member.active, dtype=bool)
    if u.ndim != 1 or u.size < 2 or g.shape != (n, u.size) or active.shape != (n,):
        raise ValueError("invalid PIT knot arrays")
    if not active.any():
        return Member(w, mu, s)
    active_g = g[active]
    if (not (np.isfinite(u).all() and np.isfinite(active_g).all())
            or u[0] != 0 or u[-1] != 1 or not ((active_g[:, 0] == 0) & (active_g[:, -1] == 1)).all()
            or not ((np.diff(u) > 0).all() and (np.diff(active_g, axis=1) > 0).all())):
        raise ValueError("PIT knots must increase strictly from zero to one")
    return Member(w, mu, s, u, g, active)


def _tails(terms, baseline):
    """Compare a dyadic mass residual plus signed Gaussian tails in log-magnitude."""
    remaining = [(key, coeff) for key, coeff in terms.items() if coeff]
    if not remaining:
        return _signed(baseline)
    directions = {_signed(coeff) for _, coeff in remaining}
    if baseline:
        directions.add(_signed(baseline))
    if len(directions) == 1:
        return next(iter(directions))
    if not baseline and len(remaining) == 2:
        (left, a), (right, b) = remaining
        if a == -b and left[0] == right[0]:
            order = _signed(left[1] - right[1])
            return _signed(a) * order * (-1 if left[0] == "tail" else 1)

    values = [(_signed(baseline), _log_positive(abs(baseline)))] if baseline else []
    for (kind, exact_z), coeff in remaining:
        z = _as_float(exact_z)
        if kind == "tail":
            logfunc = float(log_ndtr(-z))
        else:
            # erf(z/sqrt(2))/2 ~ z/sqrt(2*pi) at subnormal z.
            logfunc = (math.log(float(erf(z / SQRT_2)) * .5) if z > 1e-150 else
                       _log_positive(exact_z) - .5 * math.log(2 * math.pi))
        values.append((_signed(coeff), _log_positive(abs(coeff)) + logfunc))
    maxlog = max(logval for _, logval in values)
    if not math.isfinite(maxlog):
        return None
    scaled = [direction * math.exp(logval - maxlog) for direction, logval in values]
    residual = math.fsum(scaled)
    # Leave close backend transcendental cancellation unresolved. Pairwise exact cancellation was removed first.
    tol = 96 * EPS * (1 + abs(maxlog)) * math.fsum(map(abs, scaled))
    return _signed(residual) if abs(residual) > tol else None


class _MemberRow:
    def __init__(self, member, i):
        positive = member.weights[i] > 0.
        self.w, self.m, self.s = (arr[i, positive] for arr in (member.weights, member.locations, member.scales))
        w = self.w / self.w.max()
        self.norm = w / math.fsum(w)
        self.u, self.g = (None, None) if member.u is None or not member.active[i] else (member.u, member.g[i])
        self.cost = len(w) + (0 if self.u is None else len(self.u))
        self._rational = None
        self._plain_location_bounds = None
        self.max_slope = 1.0
        if self.u is not None:
            with np.errstate(over="ignore"):
                self.max_slope = float(np.max(np.diff(self.g) / np.diff(self.u)))

    def _exact_fields(self):
        if self._rational is None:
            raw_weights = list(map(_fraction, self.w))
            sw = sum(raw_weights)
            locations = list(map(_fraction, self.m))
            if self.u is None:
                self._plain_location_bounds = min(locations), max(locations)
            self._rational = ([w / sw for w in raw_weights], locations, list(map(_fraction, self.s)),
                              [] if self.u is None else list(map(_fraction, self.u)),
                              [] if self.g is None else list(map(_fraction, self.g)))
        return self._rational

    def normal_target(self, p):
        if self.u is None:
            return float(ndtri_exp(math.log(p))) if p <= .5 else -float(ndtri_exp(math.log1p(-p)))
        # Keep (1-u) directly for upper-tail inverse levels that would round u to 1.
        idx = min(int(np.searchsorted(self.g, p, side="right")) - 1, self.g.size - 2)
        g0, g1 = map(_fraction, self.g[idx:idx + 2])
        u0, u1 = map(_fraction, self.u[idx:idx + 2])
        u = u0 + (_fraction(p) - g0) * (u1 - u0) / (g1 - g0)
        return float(ndtri_exp(_log_positive(u))) if u <= Fraction(1, 2) else -float(ndtri_exp(_log_positive(1 - u)))

    def direct(self, x):
        with np.errstate(over="ignore", under="ignore"):
            delta = x - self.m
            z = delta / self.s
            wide = ~np.isfinite(delta)
            z[wide] = x / self.s[wide] - self.m[wide] / self.s[wide]
            c, s = float(np.dot(self.norm, ndtr(z))), float(np.dot(self.norm, ndtr(-z)))
        if self.u is not None:
            # Use the low-magnitude tail to locate the affine segment. It is also the best-conditioned interpolation.
            if c <= s:
                j = min(int(np.searchsorted(self.u, c, side="right")) - 1, self.u.size - 2)
                t = (c - self.u[j]) / (self.u[j + 1] - self.u[j])
                c, s = ((1 - t) * self.g[j] + t * self.g[j + 1],
                        (1 - t) * (1 - self.g[j]) + t * (1 - self.g[j + 1]))
            else:
                u = 1 - self.u[::-1]
                g = 1 - self.g[::-1]
                j = min(int(np.searchsorted(u, s, side="right")) - 1, u.size - 2)
                t = (s - u[j]) / (u[j + 1] - u[j])
                s, c = ((1 - t) * g[j] + t * g[j + 1],
                        (1 - t) * self.g[-1 - j] + t * self.g[-2 - j])
        return c, s

    def affine_residual(self, x):
        ws, mu, sig, uk, gk = self._exact_fields()
        baseline, terms = Fraction(), {}
        for w, m, s in zip(ws, mu, sig, strict=True):
            z = (x - m) / s
            sign = _signed(z)
            if abs(z) <= 1:
                baseline += w / 2
                if z:
                    key = ("erf", abs(z))
                    terms[key] = terms.get(key, 0) + sign * w
            else:
                if sign > 0:
                    baseline += w
                key = ("tail", abs(z))
                terms[key] = terms.get(key, 0) - sign * w
        if not uk:
            return baseline, terms
        lo, hi = 0, len(uk) - 1
        while hi - lo > 1:
            j = (hi + lo) // 2
            sign = _tails(terms, baseline - uk[j])
            if sign is None:
                return None
            if sign == 0:
                return gk[j], {}
            if sign < 0:
                hi = j
            else:
                lo = j
        slope = (gk[hi] - gk[lo]) / (uk[hi] - uk[lo])
        return gk[lo] + slope * (baseline - uk[lo]), {key: slope * coeff for key, coeff in terms.items()}

    def one_sided_terms(self, x, signed_outer):
        """Write the smaller normal tails directly when all offsets share a sign."""
        ws, mu, sig, _, _ = self._exact_fields()
        half_mass, terms = Fraction(), {}
        for w, m, s in zip(ws, mu, sig, strict=True):
            coeff = w * signed_outer
            if x == m:
                half_mass += coeff / 2
            else:
                key = ("tail", abs(x - m) / s)
                terms[key] = terms.get(key, 0) + coeff
        return half_mass, terms


class _Comparator:
    def __init__(self, members, pool_weights, probability, budget, *, preserve_outer=False):
        self.members, self.budget, self.p = members, budget, probability
        self.row_cost = sum(m.cost for m in members)
        self.max_slope = max(m.max_slope for m in members)
        self.exact = self.calls = 0
        pool_raw = list(map(_fraction, pool_weights))
        pool_sum = sum(pool_raw)
        if preserve_outer:
            self.pool = pool_weights
            self.pool_exact = pool_raw
            if _fraction(probability) >= pool_sum:
                raise UnresolvedQuantile("NO_VERIFIED_FINITE_BRACKET")
            self.sf_target = _as_float(pool_sum - _fraction(probability))
        else:
            w = pool_weights / max(pool_weights)
            self.pool = w / math.fsum(w)
            self.pool_exact = [w / pool_sum for w in pool_raw]
            self.sf_target = 1. - probability
        self.min_sigma = min(float(m.s.min()) for m in members)
        self.max_sigma = max(float(m.s.max()) for m in members)

    def __call__(self, x):
        if self.calls >= MAX_EVALS_PER_ROOT:
            raise UnresolvedQuantile("ROOT_WORK_LIMIT")
        self.calls += 1
        self.budget.add(self.row_cost)
        if math.isfinite(self.max_slope):
            probability_is_cdf = self.p <= .5
            index = 0 if probability_is_cdf else 1
            target = self.p if probability_is_cdf else self.sf_target
            val = math.fsum(w * m.direct(x)[index] for w, m in zip(self.pool, self.members, strict=True))
            residual = val - target if probability_is_cdf else target - val
            # Absolute margin covers roundoff in global mass and mapped interpolation, including a CDF plateau.
            if abs(residual) > 64 * EPS * max(self.max_slope, 1.):
                return _signed(residual)
        self.exact += 1
        self.budget.add(self.row_cost * 4)
        baseline, terms = -_fraction(self.p), {}
        x = _fraction(x)
        for w, m in zip(self.pool_exact, self.members, strict=True):
            pair = m.affine_residual(x)
            if pair is None:
                return None
            face, density = pair
            baseline += w * face
            for key, coeff in density.items():
                terms[key] = terms.get(key, 0) + w * coeff
        sign = _tails(terms, baseline)
        if sign is not None or len(self.members) != 1 or self.members[0].u is not None:
            return sign
        member = self.members[0]
        lower = self.p <= .5
        left, right = member._plain_location_bounds
        if (lower and x > left) or (not lower and x < right):
            return None
        # Avoid the artificial half-mass minus erf cancellation for these tails.
        # This is a second decomposition at the same location, with the same sign margin.
        self.budget.add(self.row_cost * 4)
        outer = self.pool_exact[0]
        half_mass, tails = member.one_sided_terms(x, outer if lower else -outer)
        offset = -_fraction(self.p) if lower else outer - _fraction(self.p)
        return _tails(tails, offset + half_mass)


def _close(lo, hi, sigma):
    width = hi - lo
    return width <= max(POSITION_RTOL * sigma, POSITION_ULPS * max(math.ulp(lo), math.ulp(hi)))


def _initial(comp):
    candidates = set()
    hot_score, hot = -math.inf, None
    for weight, m in zip(comp.pool_exact, comp.members, strict=True):
        z = m.normal_target(comp.p)
        ws, _, _, _, _ = m._exact_fields()
        for w, mu, sigma in zip(ws, m.m, m.s, strict=True):
            mu, sigma = float(mu), float(sigma)
            x = _affine(mu, sigma, z)
            candidates.add(mu)
            if math.isfinite(x):
                candidates.add(x)
                p = _log_positive(w * weight)
                if p > hot_score:
                    hot_score, hot = p, x
            for at in (-1., 1.):
                point = _affine(mu, sigma, z + at)
                if math.isfinite(point):
                    candidates.add(point)
    lo, hi = -math.inf, math.inf
    seen = set()

    def visit(x):
        nonlocal lo, hi
        if not lo < x < hi or x in seen or not math.isfinite(x):
            return None
        seen.add(x)
        sign = comp(x)
        if sign == 0:
            return x
        if sign == -1:
            lo = x
        elif sign == 1:
            hi = x
        return None

    if hot is not None:
        padding = max(.45 * POSITION_RTOL * comp.min_sigma, 2 * math.ulp(hot))
        for x in (hot, hot - padding, hot + padding):
            exact = visit(x)
            if exact is not None:
                return exact, exact
        if math.isfinite(lo) and math.isfinite(hi) and _close(lo, hi, comp.min_sigma):
            return lo, hi
    candidates.update((-FLOAT_MAX, FLOAT_MAX))
    ordered = sorted(candidates)
    # Binary-search on the anchors. An unresolved anchor cannot discard either side; check nearest safe bounds.
    a, b = 0, len(ordered)
    while a < b:
        mid = (a + b) // 2
        x = ordered[mid]
        exact = visit(x)
        if exact is not None:
            return exact, exact
        if x <= lo:
            a = mid + 1
        elif x >= hi:
            b = mid
        else:
            for check in (ordered[a], ordered[b - 1]):
                exact = visit(check)
                if exact is not None:
                    return exact, exact
            break
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise UnresolvedQuantile("NO_VERIFIED_FINITE_BRACKET")
    return lo, hi


def _widened_bracket(comp, lo, hi, x, padding, a, b):
    """Verified bracket around ``x`` when the residual sign is unresolved at ``x`` and at ``x +- padding``.

    The first probe is scaled by the narrowest live component. Where a wide component carries the density at the root,
    the band in which the comparator cannot resolve ``F(x) - p`` is wider than that probe. Each unresolved side is
    doubled until it shows the expected sign, staying within the position tolerance of the widest live component.
    ``None`` keeps the earlier refusal: the band is wider than that tolerance, or a side shows the root outside it.
    Only this formerly refused branch runs it, so every root resolved before is unchanged.
    """
    if a == 1 or b == -1:
        return None
    sigma = comp.max_sigma
    # The probe points whose signs are a and b; a side already showing its expected sign keeps its point.
    left, right = max(lo, x - padding), min(hi, x + padding)
    d = padding
    while a != -1 or b != 1:
        d *= 2.
        if 2. * d > POSITION_RTOL * sigma:
            return None
        if a != -1:
            left = max(lo, x - d)
            a = -1 if left == lo else comp(left)
        if b != 1:
            right = min(hi, x + d)
            b = 1 if right == hi else comp(right)
        if a == 0:
            return left, left, left
        if b == 0:
            return right, right, right
        if a == 1 or b == -1:
            return None
    return (_midpoint(left, right), left, right) if _close(left, right, sigma) else None


def _solve(comp):
    lo, hi = _initial(comp)
    if lo == hi:
        return lo, lo, hi
    if lo < 0 < hi:
        near_zero = comp(0.)
        if near_zero == 0:
            return 0., 0., 0.
        if near_zero == -1:
            lo = 0.
        elif near_zero == 1:
            hi = 0.
    ordered = False
    ordered_steps = 0
    for attempt in range(MAX_EVALS_PER_ROOT):
        if _close(lo, hi, comp.min_sigma) or math.nextafter(lo, hi) == hi:
            return _midpoint(lo, hi), lo, hi
        if attempt == 12:
            ordered = True
        if ordered:
            if ordered_steps >= MAX_ORDERED_STEPS:
                break
            ordered_steps += 1
            x = _unorder((_ordered(lo) + _ordered(hi)) // 2)
        else:
            x = _midpoint(lo, hi)
        s = comp(x)
        if s == 0:
            return x, x, x
        if s == -1:
            lo = x
        elif s == 1:
            hi = x
        else:
            padding = max(.45 * POSITION_RTOL * comp.min_sigma, 2 * math.ulp(x))
            left, right = max(lo, x - padding), min(hi, x + padding)
            a = -1 if left == lo else comp(left)
            b = 1 if right == hi else comp(right)
            if a == 0:
                return left, left, left
            if b == 0:
                return right, right, right
            if a == -1 and b == 1 and _close(left, right, comp.min_sigma):
                return _midpoint(left, right), left, right
            widened = _widened_bracket(comp, lo, hi, x, padding, a, b)
            if widened is not None:
                return widened
            raise UnresolvedQuantile("UNRESOLVED_RESIDUAL_WITH_WIDE_BRACKET")
    raise UnresolvedQuantile("POSITION_TOLERANCE_NOT_REACHED")


