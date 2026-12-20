"""Serving distribution for a weighted CDF pool of independently calibrated Gaussian mixtures."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from inspect import getattr_static
import math

import numpy as np
from scipy.special import log_ndtr, logsumexp

from . import dist
from ._pit_crps import PITCRPSNumericalError, mapped_crps
from .calibration import (
    DEFAULT_INTEGRATION_CELLS,
    DEFAULT_INTEGRATION_POINTS,
    DEFAULT_INTEGRATION_SIGMAS,
    CalibratedMixture,
    _QUANTILE_GEOMETRY_LIMIT,
    _mapped_center_median,
    _native_quantile_member,
    _quantile_member_cdf,
)
from .forecast import (
    DISTRIBUTION_BUDGET_EXCEEDED,
    DISTRIBUTION_NONFINITE,
    DISTRIBUTION_SHAPE_INVALID,
    DISTRIBUTION_UNREPRESENTABLE,
    DISTRIBUTION_VALUE_INVALID,
    WEIGHT_SUM_TOL,
    ForecastSchemaError,
    _distribution_parameter,
    _mixture_arrays,
)

PIT_POOL_TYPE = "gmm_pit_pool_v1"

_F64_INFO = np.finfo(np.float64)
_MIN_NORMAL = float(_F64_INFO.tiny)
_F64_EPS = float(_F64_INFO.eps)

# The steepest valid endpoint slope is at most the reciprocal of the
# smallest positive float64. At 56 sigmas even that slope leaves less mass
# than the smallest representable request. Keep the normal bracket unless
# a mapped tail actually falls outside it.
_PIT_TAIL_BRACKET_SIGMAS = 56.0
_PIT_BRACKET_TAIL_BOUND = math.exp(
    log_ndtr(-dist.QUANTILE_BRACKET_SIGMAS) - math.log(_F64_INFO.smallest_subnormal)
)


def _canonical_wire_pool_weights(weights) -> tuple[float, ...]:
    """Keep rounding-only wire weights exact and normalize larger tolerated drift."""
    invalid = "CDF pool weights must be positive and finite"
    parsed = []
    for index, raw in enumerate(weights):
        try:
            weight = _distribution_parameter(raw, "weight", ndim=0).item()
        except ForecastSchemaError as exc:
            detail = invalid if exc.code == DISTRIBUTION_NONFINITE else str(exc)
            raise ForecastSchemaError(f"PIT pool member {index}: {detail}", code=exc.code) from exc
        if weight <= 0.0:
            raise ForecastSchemaError(f"PIT pool member {index}: {invalid}", code=DISTRIBUTION_VALUE_INVALID)
        parsed.append(weight)
    weights = tuple(parsed)
    if not weights:
        raise ForecastSchemaError(invalid, code=DISTRIBUTION_SHAPE_INVALID)
    try:
        total = math.fsum(weights)
    except OverflowError as exc:
        raise ForecastSchemaError("PIT pool weights must sum to one", code=DISTRIBUTION_VALUE_INVALID) from exc
    if abs(total - 1.0) > WEIGHT_SUM_TOL:
        raise ForecastSchemaError("PIT pool weights must sum to one", code=DISTRIBUTION_VALUE_INVALID)
    if abs(total - 1.0) <= 8.0 * math.ulp(1.0):
        return weights
    normalized = tuple(w / total for w in weights)
    if any(w <= 0.0 for w in normalized):
        raise ForecastSchemaError(
            "PIT pool weights must remain representable and positive after normalization",
            code=DISTRIBUTION_UNREPRESENTABLE,
        )
    return normalized


def _wire_pool_member(value, max_integration_cells: int):
    if not isinstance(value, Mapping):
        raise ForecastSchemaError("PIT pool member must be an object", code=DISTRIBUTION_SHAPE_INVALID)
    if "weight" not in value or value["weight"] is None:
        raise ForecastSchemaError("PIT pool member requires weight", code=DISTRIBUTION_SHAPE_INVALID)
    w, loc, scale = _mixture_arrays(*(value.get(k) for k in ("weights", "loc", "scale")))
    u, g = value.get("pit_u"), value.get("pit_g")
    has_integration_settings = "integration_points" in value or "integration_sigmas" in value
    n_grid = value.get("integration_points", DEFAULT_INTEGRATION_POINTS)
    n_sigmas = value.get("integration_sigmas", DEFAULT_INTEGRATION_SIGMAS)
    if type(n_grid) is not int or n_grid < 16:
        raise ForecastSchemaError("PIT integration_points must be an integer >= 16", code=DISTRIBUTION_VALUE_INVALID)
    invalid_sigmas = "PIT integration_sigmas must be positive and finite"
    if type(n_sigmas) not in (int, float):
        raise ForecastSchemaError(invalid_sigmas, code=DISTRIBUTION_VALUE_INVALID)
    try:
        n_sigmas = float(n_sigmas)
    except OverflowError as exc:
        raise ForecastSchemaError(invalid_sigmas, code=DISTRIBUTION_UNREPRESENTABLE) from exc
    if not math.isfinite(n_sigmas):
        raise ForecastSchemaError(invalid_sigmas, code=DISTRIBUTION_NONFINITE)
    if n_sigmas <= 0.0:
        raise ForecastSchemaError(invalid_sigmas, code=DISTRIBUTION_VALUE_INVALID)
    if (u is None) != (g is None):
        raise ForecastSchemaError("PIT knots require both pit_u and pit_g", code=DISTRIBUTION_SHAPE_INVALID)
    if u is not None:
        if has_integration_settings and n_grid * w.size > max_integration_cells:
            raise ForecastSchemaError(
                "PIT integration_points times component count exceeds max_integration_cells",
                code=DISTRIBUTION_BUDGET_EXCEEDED,
            )
        u = _distribution_parameter(u, "pit_u", ndim=1)
        g = _distribution_parameter(g, "pit_g", ndim=1)
        invalid_knots = "PIT knots must increase strictly from zero to one"
        if u.shape != g.shape or u.size < 2:
            raise ForecastSchemaError(invalid_knots, code=DISTRIBUTION_SHAPE_INVALID)
        if any(x[0] != 0.0 or x[-1] != 1.0 or (x[1:] <= x[:-1]).any() for x in (u, g)):
            raise ForecastSchemaError(invalid_knots, code=DISTRIBUTION_VALUE_INVALID)
        g = g[None, :]
    elif has_integration_settings:
        raise ForecastSchemaError("PIT integration settings require map knots", code=DISTRIBUTION_SHAPE_INVALID)
    return value["weight"], CalibratedMixture(
        w[None, :], loc[None, :], scale[None, :], u, g, n_grid=n_grid, n_sigmas=n_sigmas
    )


class PITPool:
    """A batch of predictive distributions with F(x) = sum_i weight_i * g_i(F_i(x))."""

    def __init__(self, members, weights=None):
        self.members = tuple(members)
        if not self.members or any(m.n != self.members[0].n for m in self.members):
            raise ValueError("CDF pool needs members with the same number of rows")
        if weights is None:
            weights_arr = np.ones(len(self.members), dtype=np.float64)
        else:
            raw = np.asarray(weights)
            if raw.dtype.kind == "b" or (
                isinstance(weights, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in weights)
            ):
                raise ValueError("CDF pool weights must be positive and finite")
            weights_arr = np.asarray(raw, dtype=np.float64)
        if (
            weights_arr.shape != (len(self.members),)
            or not np.isfinite(weights_arr).all()
            or (weights_arr <= 0.0).any()
        ):
            raise ValueError("CDF pool weights must be positive and finite")
        with np.errstate(over="ignore", under="ignore"):
            try:
                total = math.fsum(weights_arr)
            except OverflowError:
                weights_arr = weights_arr / weights_arr.max()
                total = math.fsum(weights_arr)
            normalized = weights_arr / total
        # The wire and mapped-score contracts require strictly positive float64
        # masses. Do not silently lose a member when its mass underflows.
        if (normalized <= 0.0).any():
            raise PITCRPSNumericalError(
                "CDF pool weights must remain representable and positive after normalization"
            )
        self.weights = tuple(float(v) for v in normalized)

    @classmethod
    def _from_validated(cls, members: tuple, weights: tuple[float, ...]) -> PITPool:
        if not members or any(m.n != members[0].n for m in members):
            raise ValueError("CDF pool needs members with the same number of rows")
        pool = object.__new__(cls)
        pool.members = members
        pool.weights = weights
        return pool

    @property
    def n(self) -> int:
        return self.members[0].n

    @classmethod
    def union(cls, groups) -> PITPool:
        """Give each eligible resolution equal weight, retaining its own relative seed weights."""
        groups = tuple(groups)
        return cls(
            [m for g in groups for m in g.members],
            [w for g in groups for w in g.weights],
        )

    def take(self, idx) -> PITPool:
        members = tuple(m.take(idx) for m in self.members)
        # Row selection retains the stored probability law, including wire rounding.
        if type(self) is PITPool:
            return self._from_validated(members, self.weights)
        subset = type(self)(members, self.weights)
        subset.weights = self.weights
        return subset

    def cdf(self, x):
        with np.errstate(under="ignore"):
            p = self.weights[0] * self.members[0].cdf(x)
            for w, m in zip(self.weights[1:], self.members[1:], strict=True):
                p += w * m.cdf(x)
        return self._recover_tail(x, p, survival=False)

    def prob_above(self, x):
        with np.errstate(under="ignore"):
            p = self.weights[0] * self.members[0].prob_above(x)
            for w, m in zip(self.weights[1:], self.members[1:], strict=True):
                p += w * m.prob_above(x)
        return self._recover_tail(x, p, survival=True)

    def _log_tail(self, x, *, survival: bool):
        logs = [
            math.log(w) + (m._logsf(x) if survival else m._logcdf(x))
            for w, m in zip(self.weights, self.members, strict=True)
        ]
        return logsumexp(logs, axis=0)

    def _recover_tail(self, x, probability, *, survival: bool):
        # Combining individually projected masses can lose a representable
        # total when positive weighted contributions round to zero.
        if self.weights != (1.0,):
            rare = probability < dist.QUANTILE_LOG_TAIL
            if rare.any() and all(type(m) is CalibratedMixture for m in self.members):
                selected = self.take(np.nonzero(rare)[0])
                points = np.broadcast_to(x, probability.shape)[rare, None]
                with np.errstate(under="ignore"):
                    probability[rare] = np.exp(selected._log_tail(points, survival=survival)[:, 0])
        # Preserve the wire weights and bound the projected probability.
        return np.minimum(probability, 1.0)

    def logpdf(self, y):
        """Log density of the actual weighted CDF pool."""
        return logsumexp(
            [math.log(w) + m.logpdf(y) for w, m in zip(self.weights, self.members, strict=True)],
            axis=0,
        )

    def nll(self, y):
        return -self.logpdf(y)

    def bounds(self, sigmas):
        """Bracket the positive-weight components of every member."""
        lows, highs = zip(*(m._positive_support_bounds(sigmas) for m in self.members), strict=True)
        return np.minimum.reduce(lows), np.maximum.reduce(highs)

    def quantiles_rows(self, levels):
        """Quantiles at row-specific probability levels [N,P] via bisection."""
        return self._quantiles_rows(levels)

    def _quantiles_rows(self, levels, *, survival: bool = False):
        """Invert the CDF, or accept directly represented upper-tail masses."""
        levels = np.asarray(levels, dtype=np.float64)
        if (
            levels.ndim != 2
            or levels.shape[0] != self.n
            or not ((levels > 0.0) & (levels < 1.0)).all()
        ):
            raise ValueError("quantile levels must have shape [N,P] and lie strictly in (0,1)")
        if levels.shape[1] == 0:
            return np.empty(levels.shape, dtype=np.float64)
        if (levels == 0.5).all():
            median = _analytic_pool_median(self)
            if median is not None and np.isfinite(median).all():
                return np.broadcast_to(median[:, None], levels.shape).copy()

        lo, hi = self.bounds(dist.QUANTILE_BRACKET_SIGMAS)
        lo = np.broadcast_to(lo[:, None], levels.shape).copy()
        hi = np.broadcast_to(hi[:, None], levels.shape).copy()

        upper_levels = levels if survival else 1.0 - levels
        use_upper = np.ones(levels.shape, dtype=bool) if survival else (levels >= dist.QUANTILE_UPPER_TAIL)
        log_lower = ~use_upper & (levels < dist.QUANTILE_LOG_TAIL)
        log_upper = use_upper & (upper_levels < dist.QUANTILE_LOG_TAIL)

        need_cdf = bool((~use_upper & ~log_lower).any())
        need_sf = bool((use_upper & ~log_upper).any())
        has_tiny = bool(log_lower.any())
        has_upper = bool(use_upper.any())
        has_tiny_upper = bool(log_upper.any())

        target = np.where(use_upper, -upper_levels, levels) if has_upper else levels
        if has_tiny:
            target = np.where(log_lower, np.log(levels), target)
        if has_tiny_upper:
            target = np.where(log_upper, -np.log(upper_levels), target)

        cdf, prepared = None, False
        if has_tiny or has_upper:
            active_regimes = int(need_cdf) + int(need_sf) + int(has_tiny) + int(has_tiny_upper)
            if active_regimes == 1:
                if need_sf:
                    tail_cdf = lambda x: -self.prob_above(x)
                elif has_tiny:
                    tail_cdf = lambda x: self._log_tail(x, survival=False)
                else:
                    tail_cdf = lambda x: -self._log_tail(x, survival=True)
            else:
                def tail_cdf(x):
                    value = None
                    if need_cdf:
                        value = self.cdf(x)
                    if need_sf:
                        sf = -self.prob_above(x)
                        value = sf if value is None else np.where(use_upper, sf, value)
                    if has_tiny:
                        lt = self._log_tail(x, survival=False)
                        value = lt if value is None else np.where(log_lower, lt, value)
                    if has_tiny_upper:
                        ut = -self._log_tail(x, survival=True)
                        value = ut if value is None else np.where(log_upper, ut, value)
                    return value

            cdf, prepared = tail_cdf, True

        left_risk = ~use_upper & (levels <= _PIT_BRACKET_TAIL_BOUND)
        right_risk = use_upper & (upper_levels <= _PIT_BRACKET_TAIL_BOUND)
        if (
            (left_risk.any() or right_risk.any())
            and all(type(m) is CalibratedMixture for m in self.members)
            and any(m.active_recal.any() for m in self.members)
        ):
            wider_lo, wider_hi = self.bounds(_PIT_TAIL_BRACKET_SIGMAS)
            if left_risk.any():
                left = self._log_tail(lo, survival=False) > np.log(levels)
                lo = np.where(left_risk & left, wider_lo[:, None], lo)
            if right_risk.any():
                right = self._log_tail(hi, survival=True) > np.log(upper_levels)
                hi = np.where(right_risk & right, wider_hi[:, None], hi)

        limit = dist._FLOAT64_MAX
        wide = bool(((np.abs(lo) > limit / 2.0) | (np.abs(hi) > limit / 2.0)).any())
        if wide:
            evaluate = self.cdf if cdf is None else cdf
            left_out = (lo == -limit) & (evaluate(lo) > target)
            right_out = (hi == limit) & (evaluate(hi) < target)

        for _ in range(dist.QUANTILE_ITERS):
            mid = lo * 0.5 + hi * 0.5 if wide else (lo + hi) * 0.5
            if not ((lo < mid) & (mid < hi)).any():
                break
            if not prepared:
                prepared = True
                cdf = _quantile_pool_cdf(self, lo, hi, levels)
            below = (self.cdf(mid) if cdf is None else cdf(mid)) < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        else:
            evaluate = self.cdf if cdf is None else cdf
            lo, hi = dist._finish_quantile_bracket(lo, hi, lambda x: evaluate(x) < target)

        if wide:
            q = np.where(left_out, -np.inf, np.where(right_out, np.inf, lo * 0.5 + hi * 0.5))
        else:
            q = (lo + hi) * 0.5
        if (levels == 0.5).any():
            median = _analytic_pool_median(self)
            if median is not None:
                q = np.where((levels == 0.5) & np.isfinite(median[:, None]), median[:, None], q)
        return q

    def arithmetic_moments(self):
        """Mean and variance of expm1(log return) under the stored member weights."""
        return self._moment_dispatch(True)

    def centered_arithmetic_mean(self, center, *, absolute_mean=False):
        """E[expm1(R - center)] per row, retaining each member's PIT map and pool weight (``absolute_mean``: see
        :meth:`decision_means`)."""
        from ._mapped_moments import moment_arrays

        center = np.asarray(center, dtype=np.float64)
        if center.shape != (self.n,) or not np.all(np.isfinite(center)):
            raise ValueError("expected one finite log-return center per row")
        members = [replace(m._moment_member(), locations=m.loc - center[:, None]) for m in self.members]
        return moment_arrays(members, ("arithmetic_mean",), self.weights, preserve_outer=True,
                             absolute_mean=absolute_mean)[0]

    def decision_means(self):
        """(E[expm1 R], E[R]) per row for decision surfaces: first moments only, no variance.

        A mean near zero is accepted when its error bound stays below ``MEAN_ABSOLUTE_SCALE_BUDGET`` times the row's
        pooled component scale; a decision reads a mean in absolute units (bps), so a relative bound on a
        near-zero mean refused calibrated rows that every decision could use."""
        return self._checked_moments(("arithmetic_mean", "log_mean"), np.arange(self.n), absolute_mean=True)

    def log_moments(self):
        """Return the rowwise mean and variance of the log return under the pooled law."""
        return self._moment_dispatch(False)

    def _checked_moments(self, fields, indices=None, *, absolute_mean=False):
        from ._mapped_moments import PACKET_ROWS, UnresolvedMoment, moment_arrays

        if indices is None:
            return moment_arrays(
                tuple(m._moment_member() for m in self.members), fields, self.weights, preserve_outer=True,
                absolute_mean=absolute_mean,
            )
        out = [np.empty(len(indices)) for _ in fields]
        for start in range(0, len(indices), PACKET_ROWS):
            batch = indices[start:start + PACKET_ROWS]
            try:
                checked = moment_arrays(
                    tuple(m.take(batch)._moment_member() for m in self.members),
                    fields,
                    self.weights,
                    preserve_outer=True,
                    absolute_mean=absolute_mean,
                )
            except UnresolvedMoment as exc:
                i = None if exc.row is None else int(batch[exc.row])
                raise UnresolvedMoment(exc.reason, row=i) from exc
            for column, values in zip(out, checked, strict=True):
                column[start:start + len(batch)] = values
        return tuple(out)

    def _moment_dispatch(self, arithmetic: bool):
        """Keep the ordinary arithmetic of rows with no active PIT map."""
        from ._mapped_moments import MIN_NORMAL, UnresolvedMoment, _repair_plain_pool_mean

        active = np.logical_or.reduce([m.active_recal for m in self.members])
        fields = ("arithmetic_mean", "arithmetic_variance") if arithmetic else ("log_mean", "log_variance")
        if active.all():
            return self._checked_moments(fields)
        plain = np.flatnonzero(~active)
        pairs = ()
        try:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                pairs = tuple(m._plain(plain)._plain_moments(arithmetic) for m in self.members)
                mean, variance = self._moments(pairs)
                bad = ~np.isfinite(mean) | ~np.isfinite(variance) | (variance <= 0.0)
                zeros = np.flatnonzero(mean == 0.0)
                if zeros.size:
                    for w, (member_mean, _) in zip(self.weights, pairs, strict=True):
                        values = member_mean[zeros]
                        bad[zeros] |= (values != 0.0) & (np.abs(w * values) < MIN_NORMAL)
        except UnresolvedMoment:
            # An inner member may be out of range while its weighted pool still fits.
            mean, variance = (np.empty(len(plain)) for _ in fields)
            bad = np.ones(len(plain), dtype=bool)
        if bad.any():
            mean[bad], variance[bad] = self._checked_moments(fields, plain[bad])
        if not bad.all():
            _repair_plain_pool_mean(mean, tuple(m for m, _ in pairs), self.weights, plain, ~bad, fields[0])
            # Sum component contributions before projecting a subnormal pool variance.
            tiny_variance = (~bad) & (variance < MIN_NORMAL)
            if tiny_variance.any():
                variance[tiny_variance] = self._checked_moments((fields[1],), plain[tiny_variance])[0]
        if not active.any():
            return mean, variance
        pooled = (np.empty(self.n), np.empty(self.n))
        mapped = np.flatnonzero(active)
        for dest, low, high in zip(pooled, (mean, variance), self._checked_moments(fields, mapped), strict=True):
            dest[plain], dest[mapped] = low, high
        return pooled

    def _arithmetic_summary(self):
        """Serving requires a mean and log variance, not a representable variance."""
        return self._checked_moments(("arithmetic_mean", "log_arithmetic_variance"))

    def _moments(self, pairs):
        means, variances = zip(*pairs, strict=True)
        mean = self.weights[0] * means[0]
        for w, u in zip(self.weights[1:], means[1:], strict=True):
            mean += w * u
        # A rounded weighted sum of identical means can move by an ulp,
        # which may dwarf the entire spread of a concentrated law.
        same = np.logical_and.reduce([u == means[0] for u in means])
        center = np.where(same, means[0], mean) if math.fsum(self.weights) == 1. else mean
        var = self.weights[0] * (variances[0] + (means[0] - center) ** 2)
        for w, u, v in zip(self.weights[1:], means[1:], variances[1:], strict=True):
            var += w * (v + (u - center) ** 2)
        return mean, var

    def crps(self, y):
        """Exact Gaussian CRPS on identity rows. Integrate the CDF only where a PIT map is active."""
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (self.n,) or not np.isfinite(y).all():
            raise ValueError("PIT pool metrics need one finite observation per row")
        active = np.logical_or.reduce([m.active_recal for m in self.members])
        crps = np.empty(self.n)
        plain = np.flatnonzero(~active)
        single_member = len(self.members) == 1
        for a in range(0, len(plain), 128):
            idx = plain[a:a + 128]
            weights = []
            for w, member in zip(self.weights, self.members, strict=True):
                mass = member.weights[idx]
                with np.errstate(over="ignore", invalid="ignore"):
                    total = mass.sum(axis=1, keepdims=True)
                    wide = np.isposinf(total[:, 0])
                    if wide.any():
                        large = mass[wide]
                        mass[wide] = large / large.max(axis=1, keepdims=True)
                        total[wide] = mass[wide].sum(axis=1, keepdims=True)
                    weights.append(w * (mass / total))
            if single_member:
                m0 = self.members[0]
                mixture = CalibratedMixture(weights[0], m0.loc[idx], m0.scale[idx])
            else:
                mixture = CalibratedMixture(
                    np.concatenate(weights, axis=1),
                    np.concatenate([m.loc[idx] for m in self.members], axis=1),
                    np.concatenate([m.scale[idx] for m in self.members], axis=1),
                )
            crps[idx] = mixture.crps(y[idx])
        mapped = np.flatnonzero(active)
        if mapped.size:
            crps[mapped] = mapped_crps(self.members, self.weights, y[mapped], mapped)[0]
        return crps

    def metrics(self, y):
        """Point scores in log-return units."""
        y = np.asarray(y, dtype=np.float64)
        crps = self.crps(y)
        mean, variance = self.log_moments()
        std = np.sqrt(np.maximum(variance, 0.0))
        tiny = np.flatnonzero((variance > 0.0) & (variance < _MIN_NORMAL))
        if tiny.size:
            # Preserve precision before projecting a positive subnormal variance.
            log_variance = self._checked_moments(("log_log_variance",), tiny)[0]
            std[tiny] = np.exp(0.5 * log_variance)
        nll = self.nll(y)
        return {
            "crps": crps,
            "nll": nll,
            "pit": self.cdf(y),
            "mean": mean,
            "std": std,
            "p_up": self.prob_above(np.zeros(self.n)),
        }

    @classmethod
    def from_dict(cls, value: Mapping, *, max_integration_cells: int = DEFAULT_INTEGRATION_CELLS) -> PITPool:
        """Read a single-row wire distribution, CDF knots and optional legacy integration settings.

        An explicit override must fit the decoder work budget (grid points times component count).
        The default uses ``CalibratedMixture``'s chunk cell budget.
        Outer weights accepted within the wire tolerance are normalized if their sum
        differs from one beyond floating-point roundoff. Schema failures raise
        ``ForecastSchemaError`` with a distribution error code.
        """
        if type(max_integration_cells) is not int or max_integration_cells < 1:
            raise ForecastSchemaError(
                "PIT max_integration_cells must be a positive integer", code=DISTRIBUTION_VALUE_INVALID
            )
        kind = value.get("type") if isinstance(value, Mapping) else None
        if not isinstance(kind, str):
            raise ForecastSchemaError("unsupported PIT pool distribution type", code=DISTRIBUTION_SHAPE_INVALID)
        if kind != PIT_POOL_TYPE:
            raise ForecastSchemaError("unsupported PIT pool distribution type", code=DISTRIBUTION_VALUE_INVALID)
        entries = value.get("members")
        if not isinstance(entries, list) or not entries:
            raise ForecastSchemaError("PIT pool needs a nonempty member list", code=DISTRIBUTION_SHAPE_INVALID)
        members, weights = [], []
        for index, entry in enumerate(entries):
            try:
                weight, member = _wire_pool_member(entry, max_integration_cells)
            except ForecastSchemaError as exc:
                raise ForecastSchemaError(f"PIT pool member {index}: {exc}", code=exc.code) from exc
            weights.append(weight)
            members.append(member)
        canonical_weights = _canonical_wire_pool_weights(weights)
        if cls is PITPool:
            return cls._from_validated(tuple(members), canonical_weights)
        pool = cls(members, canonical_weights)
        pool.weights = canonical_weights
        return pool

    def as_dict(self) -> dict:
        if self.n != 1:
            raise ValueError("distribution serialization needs exactly one row")
        members = []
        for w, m in zip(self.weights, self.members, strict=True):
            out = {
                "weight": float(w),
                "weights": m.weights[0].tolist(),
                "loc": m.loc[0].tolist(),
                "scale": m.scale[0].tolist(),
            }
            if m.active_recal[0]:
                out.update(pit_u=m.recal_u.tolist(), pit_g=m.recal_g[0].tolist())
                if m.n_grid != DEFAULT_INTEGRATION_POINTS:
                    out["integration_points"] = int(m.n_grid)
                if m.n_sigmas != DEFAULT_INTEGRATION_SIGMAS:
                    out["integration_sigmas"] = float(m.n_sigmas)
            members.append(out)
        return {"type": PIT_POOL_TYPE, "members": members}


_QUANTILE_POOL_METHODS = tuple(
    (name, getattr_static(PITPool, name))
    for name in ("__getattribute__", "cdf", "bounds", "n", "_recover_tail", "_log_tail", "take")
)
_QUANTILE_POOL_DATA = {"members", "weights"}
_QUANTILE_POOL_LOGSUMEXP = logsumexp
_QUANTILE_DEFAULT_ERR = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}


def _native_quantile_pool(pool) -> bool:
    return (
        type(pool) is PITPool
        and _QUANTILE_POOL_DATA.isdisjoint(PITPool.__dict__)
        and logsumexp is _QUANTILE_POOL_LOGSUMEXP
        and all(
            getattr_static(PITPool, name, None) is original and name not in pool.__dict__
            for name, original in _QUANTILE_POOL_METHODS
        )
        and _QUANTILE_POOL_DATA <= pool.__dict__.keys()
        and type(pool.members) is tuple
        and type(pool.weights) is tuple
        and bool(pool.members)
        and len(pool.members) == len(pool.weights)
        and all(type(w) is float and 0.0 < w <= 2.0 for w in pool.weights)
    )


def _separated_pool_center(pool, row, medians):
    """Invert within a shared mode gap without adding tiny tails to 1/2.

    Certify the mass split *inside each member* before applying outer
    weights. At four sigmas the deviation of each CDF from .5 is < 1e-4,
    so a PIT map linear on each side of .5 there has a known exact slope.
    """
    lo, hi = min(medians), max(medians)
    weights, locs, scales, slopes = [], [], [], []
    for outer, m in zip(pool.weights, pool.members, strict=True):
        live = m.weights[row] > 0
        loc, sd, mass = m.loc[row, live], m.scale[row, live], m.weights[row, live]
        with np.errstate(over="ignore"):
            left, right = loc + 4*sd <= lo, loc - 4*sd >= hi
        if (not np.all(left | right) or not np.array_equal(np.sort(mass[left]), np.sort(mass[right]))
                or not (sd > 0.).all() or not np.isfinite(sd).all()):
            return np.nan
        slope = (1., 1.)
        if m.active_recal[row]:
            u, g = m.recal_u, m.recal_g[row]
            j = int(np.searchsorted(u, .5))
            if 0 < j < len(u)-1 and u[j] == g[j] == .5 and u[j-1] <= .4999 and u[j+1] >= .5001:
                slope = ((.5-g[j-1]) / (.5-u[j-1]), (g[j+1]-.5) / (u[j+1]-.5))
            elif (0 < j < len(u) and u[j-1] <= .4999 and u[j] >= .5001
                  and u[j-1] == 1.-u[j] and g[j-1] == 1.-g[j]):
                # An even symmetric grid has no knot at 1/2.
                slope = ((g[j]-g[j-1]) / (u[j]-u[j-1]),) * 2
            else:
                return np.nan
            if min(slope) <= 0.:
                return np.nan
        order = np.argsort(loc)
        weights.append(math.log(outer) + np.log(mass[order]))
        locs.append(loc[order])
        scales.append(sd[order])
        slopes.append(np.broadcast_to(np.log(slope), (len(loc), 2)))
    loc, sd, logmass, slope = map(np.concatenate, (locs, scales, weights, slopes))
    centers = np.repeat(medians, [len(x) for x in locs])
    left = loc < lo
    with np.errstate(over="ignore", under="ignore"):
        for _ in range(60):
            mid = lo*.5 + hi*.5
            lw = logmass + np.where(mid < centers, slope[:, 0], slope[:, 1])
            tails = lw + log_ndtr(-np.abs(mid-loc)/sd)
            a, b = logsumexp(tails[left]), logsumexp(tails[~left])
            if not (np.isfinite(a) or np.isfinite(b)):
                return np.nan
            if a == b:
                return mid
            if a > b:
                lo = mid
            else:
                hi = mid
    return lo*.5 + hi*.5


def _analytic_pool_median(pool):
    if (
        not _native_quantile_pool(pool)
        or abs(math.fsum(pool.weights) - 1.0) > 8.0 * math.ulp(1.0)
        or not all(_native_quantile_member(m) for m in pool.members)
    ):
        return None
    medians = []
    for member in pool.members:
        if (
            not np.isfinite(member.weights).all()
            or (member.weights < 0.0).any()
            or member.loc.shape != member.weights.shape
            or member.scale.shape != member.weights.shape
        ):
            return None
        medians.append(_mapped_center_median(member))
    shared = medians[0]
    if len(medians) == 1:
        return shared
    result = np.where(np.all(np.asarray(medians) == shared, axis=0), shared, np.nan)
    # Two equally weighted Gaussian members also have a closed-form median.
    if pool.weights == (0.5, 0.5):
        a, b = pool.members
        pair = (
            np.isfinite(medians).all(axis=0)
            & (medians[0] != medians[1])
            & ~a.active_recal
            & ~b.active_recal
            & ((a.weights > 0.0).sum(1) == 1)
            & ((b.weights > 0.0).sum(1) == 1)
        )
        if pair.any():
            loc = np.stack(medians, axis=-1)[pair]
            widths = np.column_stack(
                [np.max(np.where(m.weights[pair] > 0.0, m.scale[pair], 0.0), axis=1) for m in (a, b)]
            )
            result[pair] = dist._analytic_normal_median(
                np.ones_like(loc), loc, widths, np.ones_like(loc, dtype=bool)
            )
    # Flatten only rows without active PIT maps. Mapped components do not form a Gaussian mixture.
    plain = ~np.isfinite(result) & ~np.any([m.active_recal for m in pool.members], axis=0)
    # Unequal outer weights can round distinct atom masses to an apparent equality.
    if plain.any() and len(set(pool.weights)) == 1:
        mass = np.concatenate([m.weights[plain] for m in pool.members], axis=1)
        loc = np.concatenate([m.loc[plain] for m in pool.members], axis=1)
        width = np.concatenate([m.scale[plain] for m in pool.members], axis=1)
        live = np.concatenate([m.weights[plain] > 0 for m in pool.members], axis=1)
        exact = dist._analytic_normal_median(mass, loc, width, live, raw_weights=True)
        result[plain] = exact
    unresolved = ~np.isfinite(result) & np.isfinite(medians).all(axis=0)
    if unresolved.any() and all(m.weights.shape[1] >= 2 for m in pool.members):
        centers = np.asarray(medians)
        for row in np.flatnonzero(unresolved):
            result[row] = _separated_pool_center(pool, row, centers[:, row])
    return result


def _quantile_pool_cdf(pool, lo, hi, levels):
    """Prepare native members only; other pools keep their per-midpoint dispatch."""
    if (
        not levels.size
        or not _native_quantile_pool(pool)
        or np.geterr() != _QUANTILE_DEFAULT_ERR
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or not (np.abs(lo) <= _QUANTILE_GEOMETRY_LIMIT).all()
        or not (np.abs(hi) <= _QUANTILE_GEOMETRY_LIMIT).all()
    ):
        return None
    projected_floor = float(levels.min()) * _F64_EPS / (4.0 * len(pool.members))
    members = tuple(_quantile_member_cdf(member, projected_floor) for member in pool.members)
    if any(cdf is None for cdf in members):
        return None
    weights = pool.weights
    if len(members) == 1:
        w0, eval0 = weights[0], members[0]
        return eval0 if w0 == 1.0 else (lambda x: w0 * eval0(x))

    w0, eval0 = weights[0], members[0]
    rest = tuple(zip(weights[1:], members[1:], strict=True))

    def cdf(x):
        total = w0 * eval0(x)
        for w, evaluate in rest:
            total += w * evaluate(x)
        return total

    return cdf


def pool_for_forecast(forecast) -> PITPool:
    """View one canonical forecast as a CDF pool, including a legacy Gaussian mixture."""
    if getattr(forecast, "pit_pool", None) is not None:
        return forecast.pit_pool
    if forecast.weights is None or forecast.loc is None or forecast.scale is None:
        raise ForecastSchemaError("forecast has no distribution", code=DISTRIBUTION_SHAPE_INVALID)
    return PITPool([CalibratedMixture([forecast.weights], [forecast.loc], [forecast.scale])])
