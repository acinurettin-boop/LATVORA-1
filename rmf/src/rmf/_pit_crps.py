"""Row-local quadrature for CRPS of piecewise-linear PIT-mapped Gaussian CDFs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from . import dist


_TOLERANCE = 1e-8
_ANCHORS = np.array([-8., -4., -2., -1., 0., 1., 2., 4., 8.])
_TAIL_RADII = (8., 12., 16., 24., 32., 40.)
_GAUSS_OFFSET = math.sqrt(3. / 5.) / 2.
_NODES = np.array([0., .5 - _GAUSS_OFFSET, .5, .5 + _GAUSS_OFFSET, 1.])
_EPS = np.finfo(np.float64).eps
_MIN_NORMAL = np.finfo(np.float64).tiny
_MIN_SUBNORMAL = math.ulp(0.)
_ANCHORS_PER_COMPONENT = len(_ANCHORS) + 2
_MAX_PANELS = 8192
_MAX_COMPONENT_PANEL_CELLS = 2_000_000
_PANEL_BLOCK_CELLS = 1_000_000
_SEED_ITERATES = 8
_SEED_MAX_FRACTION = 16
_SEED_WIDTH_SIGMAS = 2. ** -16
_LOG_NORMALIZER = .5 * math.log(2. * math.pi)
_HERMITE_COEFFICIENTS = ((1,), (0, 1), (1, 0, 1), (0, 3, 0, 1),
                         (3, 0, 6, 0, 1), (0, 15, 0, 10, 0, 1))


class PITCRPSNumericalError(ValueError):
    """The mapped CRPS could not be resolved within float64 geometry or work limits."""


def _hermite_bounds():
    # For derivatives 1–6, abs(He_(j-1)(z))*phi(z) <= C_j*exp(-z²/4).
    monomial = [(2. * k / math.e) ** (.5 * k) for k in range(6)]
    return np.log([sum(c * m for c, m in zip(poly, monomial))
                   for poly in _HERMITE_COEFFICIENTS]) - _LOG_NORMALIZER


_LOG_HERMITE_BOUNDS = _hermite_bounds()
_SMOOTH_LOG_PAD = 2. ** -30
# sup |z|^k phi(z) is attained at |z|=sqrt(k), including k=0.
_GLOBAL_HERMITE = tuple(
    math.fsum(c * (k / math.e) ** (.5 * k) for k, c in enumerate(poly)) * math.exp(-_LOG_NORMALIZER)
    for poly in _HERMITE_COEFFICIENTS)
_SMOOTH_SIXTH_LINEAR = math.log(2. * _GLOBAL_HERMITE[5])
_SMOOTH_SIXTH_QUADRATIC = math.log(
    12. * _GLOBAL_HERMITE[0] * _GLOBAL_HERMITE[4]
    + 30. * _GLOBAL_HERMITE[1] * _GLOBAL_HERMITE[3]
    + 20. * _GLOBAL_HERMITE[2] ** 2)


@dataclass(frozen=True)
class _Member:
    mass: float
    log_probability: np.ndarray
    probability: np.ndarray
    loc: np.ndarray
    scale: np.ndarray
    log_scale: np.ndarray
    knots: np.ndarray | None
    survival_knots: np.ndarray | None
    rows: np.ndarray | None
    slopes: np.ndarray | None
    max_slope: np.ndarray | float
    conditioning: np.ndarray | None
    mixed_activity: np.ndarray | None
    input_margin: np.ndarray


def _difference(a, b):
    """Represent a finite float64 subtraction's rounded value and residual."""
    delta = a - b
    virtual_b = a - delta
    virtual_a = delta + virtual_b
    residual = (a - virtual_a) + (virtual_b - b)
    return delta, residual


def _binary64_units(value):
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


def _normalized_probabilities(weights, live):
    """Compute direct weights, resolving rounding ties for subnormal masses."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        totals = weights.sum(axis=1, keepdims=True)
        probabilities = weights / totals
        overflow = ~np.isfinite(totals[:, 0])
        if overflow.any():
            raw = weights[overflow]
            _, exponents = np.frexp(raw.max(axis=1))
            scaled = np.ldexp(raw, 1 - exponents[:, None])
            probabilities[overflow] = scaled / scaled.sum(axis=1, keepdims=True)

    # Rare cases only. Exact integer ratios avoid two successive float64
    # roundings where a positive effective weight could cross the half-ulp tie.
    subnormal = live & (probabilities <= _MIN_NORMAL)
    for row in np.flatnonzero(subnormal.any(axis=1)):
        units = [_binary64_units(w) for w in weights[row]]
        total = sum(units)
        for col in np.flatnonzero(subnormal[row]):
            count, remainder = divmod(units[col] << 1074, total)
            twice = 2 * remainder
            if twice > total or (twice == total and count % 2):
                count += 1
            probabilities[row, col] = math.ldexp(float(count), -1074)
    return probabilities


def _prepare(members, masses, y):
    logs = [dist._np_log_softmax(m.logits) for m in members]
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        log_scales = [
            logsumexp(p + np.log(np.where(m.weights > 0., m.scale, 1.)), axis=1) + math.log(w)
            for m, p, w in zip(members, logs, masses, strict=True)
        ]
        weighted_scale = np.exp(logsumexp(log_scales, axis=0))
    if not (np.isfinite(weighted_scale) & (weighted_scale > 0.)).all():
        raise PITCRPSNumericalError("PIT CRPS needs a finite positive weighted Gaussian scale")

    # Power-of-two coordinates rescale all representable normal differences
    # and sigmas exactly. The tolerance still uses the weighted Gaussian scale.
    _, exponents = np.frexp(weighted_scale)
    unit = np.ldexp(np.ones_like(weighted_scale), exponents - 1)
    budget_scale = weighted_scale / unit
    dominant = np.maximum.reduce([
        p.max(axis=1) + math.log(w) for p, w in zip(logs, masses, strict=True)
    ])
    origins = [
        np.where(p + math.log(w) == dominant[:, None], m.loc, np.inf).min(axis=1)
        for m, p, w in zip(members, logs, masses, strict=True)
    ]
    origin = np.minimum.reduce(origins)
    if not np.isfinite(origin).all():
        raise PITCRPSNumericalError("PIT CRPS needs a finite origin")
    scaled_members = []
    for m, log_p, w in zip(members, logs, masses, strict=True):
        live = m.weights > 0.
        if not (np.isfinite(m.weights) & (m.weights >= 0.)).all() or not live.any(axis=1).all():
            raise PITCRPSNumericalError("PIT CRPS needs finite nonnegative component weights with a positive row sum")
        probability = _normalized_probabilities(m.weights, live)
        if not np.isfinite(probability).all():
            raise PITCRPSNumericalError("PIT CRPS cannot normalize component weights in float64")
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            shifted = np.where(live, m.loc, origin[:, None])
            physical_scale = np.where(live, m.scale, unit[:, None])
            delta, residual = _difference(shifted, origin[:, None])
            loc, scale = delta / unit[:, None], physical_scale / unit[:, None]
            coordinate_error = np.abs(residual) / physical_scale
            resolves = (loc - scale < loc) & (loc < loc + scale) & ((loc != 0.) | (delta == 0.))
        if not (np.isfinite(loc) & np.isfinite(scale) & resolves & ((probability > 0.) | ~live)).all():
            raise PITCRPSNumericalError("PIT CRPS cannot resolve a positive component in float64")

        # Covers log/exp normalization and summation in the practical precision guard.
        normalization_cost = np.max(np.where(live, np.abs(log_p), 0.), axis=1)
        if not (coordinate_error <= _TOLERANCE).all():
            raise PITCRPSNumericalError("PIT CRPS component coordinate residual exceeds float64 tolerance")
        # Exact-zero products and sums add no probability rounding uncertainty.
        # Their storage and Gaussian work remain in the caller's component budgets.
        input_margin = (_EPS * (16. + 2. * live.sum(axis=1) + 2. * normalization_cost)
                        + 8. * coordinate_error.max(axis=1))
        knots, survival_knots, rows, slopes, conditioning = None, None, None, None, None
        max_slope, mixed_activity = 1., None
        active = m.active_recal
        if active.any():
            knots = m.recal_u
            survival_knots = (1. - knots)[::-1]
            rows = m.recal_g
            if not active.all():
                mixed_activity = active
            active_rows = rows if mixed_activity is None else rows[active]
            dx = np.diff(knots)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                active_slopes = np.diff(active_rows, axis=1) / dx
                active_conditioning = active_slopes * np.minimum(knots[1:], 1. - knots[:-1])
            valid = ((dx > 0.).all() and knots[0] == 0. and knots[-1] == 1.
                     and knots[1] >= _MIN_NORMAL / (_TOLERANCE ** 2))
            # A transient conformal-fit candidate can have flat segments in float64.
            # Wire/native persisted calibrations still require strictly increasing knots.
            if (not valid or not (np.isfinite(active_conditioning) & (active_slopes >= 0.)).all()
                    or not ((active_rows[:, 0] == 0.) & (active_rows[:, -1] == 1.)).all()):
                raise PITCRPSNumericalError("PIT CRPS cannot resolve the PIT knot geometry in float64")
            if (32. * _EPS * active_conditioning > _TOLERANCE / 4.).any():
                raise PITCRPSNumericalError("PIT CRPS cannot resolve an ill-conditioned interior PIT map")
            if mixed_activity is None:
                slopes, conditioning = active_slopes, active_conditioning
            else:
                slopes = np.ones((len(rows), len(dx)))
                conditioning = np.ones_like(slopes)
                slopes[active], conditioning[active] = active_slopes, active_conditioning
            max_slope = slopes.max(axis=1)
        scaled_members.append(_Member(w, log_p, probability, loc, scale, np.log(scale),
                                      knots, survival_knots, rows, slopes, max_slope, conditioning,
                                      mixed_activity, input_margin))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        delta, residual = _difference(y, origin)
        truth, truth_uncertainty = delta / unit, np.abs(residual) / unit
    if not (np.isfinite(truth) & np.isfinite(truth_uncertainty)).all():
        raise PITCRPSNumericalError("PIT CRPS outcome lies outside finite float64 integration geometry")
    return scaled_members, unit, budget_scale, truth, truth_uncertainty


def _tail_edges(members, tolerance):
    """Choose a radius using a Gaussian L1 tail bound for the clipped-outcome identity."""
    log_terms = np.stack([
        logsumexp(m.log_probability + m.log_scale, axis=1) + math.log(m.mass) + np.log(m.max_slope)
        for m in members
    ])
    log_total = logsumexp(log_terms, axis=0)
    radius = np.zeros(len(tolerance))
    log_budget = np.log(tolerance) - math.log(4.)
    for candidate in _TAIL_RADII:
        # Allow rounding in the conversion of the outer bracket to standardized coordinates.
        z = candidate - .5
        log_error = math.log(4.) + log_total - .5 * z * z - _LOG_NORMALIZER - 2. * math.log(z)
        radius = np.where((radius == 0.) & (log_error <= log_budget), candidate, radius)
    if (radius == 0.).any():
        raise PITCRPSNumericalError("PIT CRPS tail bound exceeds the tolerance at the largest radius")
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        lower = np.minimum.reduce([
            np.where(m.probability > 0., m.loc - radius[:, None] * m.scale, np.inf).min(axis=1)
            for m in members
        ])
        upper = np.maximum.reduce([
            np.where(m.probability > 0., m.loc + radius[:, None] * m.scale, -np.inf).max(axis=1)
            for m in members
        ])
        for m in members:
            interior = ((m.loc - lower[:, None]) / m.scale >= radius[:, None] - .5) & (
                (upper[:, None] - m.loc) / m.scale >= radius[:, None] - .5)
            if not (interior | (m.probability == 0.)).all():
                raise PITCRPSNumericalError("PIT CRPS cannot represent a verified outer bracket")
        z = radius - .5
        bound = np.exp(math.log(4.) + log_total - .5 * z * z - _LOG_NORMALIZER - 2. * np.log(z))
        width = upper - lower
    if not (np.isfinite(width) & (width > 0.)).all():
        raise PITCRPSNumericalError("PIT CRPS outer bracket is outside finite float64 geometry")
    return lower, upper, radius, np.maximum(bound, _MIN_SUBNORMAL)


def _segment(member, lower, upper):
    lo = np.searchsorted(member.knots, lower, side="right") - 1
    hi = member.knots.size - 1 - np.searchsorted(member.survival_knots, upper, side="right")
    return np.clip(np.where(lower <= upper, lo, hi), 0, member.knots.size - 2)


def _mapped_probability(member, rows, left, cdf, sf, z, panel_index=None):
    idx = _segment(member, cdf, sf)
    low, high = member.knots[idx], member.knots[idx + 1]
    g0, g1 = member.rows[rows[:, None], idx], member.rows[rows[:, None], idx + 1]
    from_lower = cdf <= sf
    distance = np.where(from_lower, cdf - low, sf - (1. - high))
    fraction = np.clip(distance / (high - low), 0., 1.)
    # Only rescue tails for which loss of a subnormal probability term could
    # affect the mapped fraction. The nearest knot is zero in this coordinate.
    outermost = np.where(from_lower, idx == 0, idx == member.knots.size - 2)
    tiny_tail = np.minimum(cdf, sf) < (2. * z.shape[2] * _MIN_NORMAL / _EPS)
    rescue = outermost & tiny_tail
    complement = 1. - fraction
    log_margin = np.zeros_like(fraction)
    if rescue.any():
        rr, node = np.nonzero(rescue)
        sign = np.where(from_lower[rescue], 1., -1.)
        # Evaluate only the rescued Gaussian coordinates from the original panel
        # tensor, avoiding a copy for the mapped subset of a mixed batch.
        rescue_z = z[rr if panel_index is None else panel_index[rr], node]
        log_tail = logsumexp(member.log_probability[rows[rr]] + log_ndtr(sign[:, None] * rescue_z), axis=1)
        log_width = np.log((high - low)[rescue])
        with np.errstate(under="ignore", invalid="ignore"):
            log_fraction = np.minimum(0., log_tail - log_width)
            fraction[rescue] = np.exp(log_fraction)
            complement[rescue] = -np.expm1(log_fraction)
        # Magnitude allowance for log_ndtr, log-sum and exponent subtraction.
        # This screens sensitive geometry; it is not a library error bound.
        log_margin[rescue] = 16. * _EPS * (1. + np.abs(log_width) + np.minimum(np.abs(log_tail), 1500.))
    a = np.where(from_lower, g0, g1)
    b = np.where(from_lower, g1, g0)
    a = np.where(left[:, None], a, 1. - a)
    b = np.where(left[:, None], b, 1. - b)
    mapped = complement * a + fraction * b
    tail_amount = np.where(rescue, fraction * (g1 - g0), 0.)
    return mapped, tail_amount, log_margin


def _condition_limit(member, row, first, last, hi_cdf, lo_sf):
    """Bound slope times small-tail probability over the segments of each panel."""
    pmax = np.minimum(np.minimum(hi_cdf, lo_sf), .5) * (1. + member.input_margin[row])
    slope0, slope1 = member.slopes[row, first], member.slopes[row, last]
    c0 = np.minimum(member.conditioning[row, first], pmax * slope0)
    c1 = np.minimum(member.conditioning[row, last], pmax * slope1)
    condition = np.maximum(c0, c1)
    slope = np.maximum(slope0, slope1)
    broad = (last - first > 1) | (last < first)
    if broad.any():
        # Exact reduction only for panels crossing multiple knots. Chunked by the
        # same cell policy as the Gaussian evaluations. Broad panels take neither
        # analytic rule, but their slope bound still covers interior segments.
        knots = np.arange(member.slopes.shape[1])
        within = (first[broad, None] <= knots) & (knots <= last[broad, None])
        within |= (last < first)[broad, None]
        condition[broad] = np.max(np.where(within, member.conditioning[row[broad]], 0.), axis=1)
        slope[broad] = np.max(np.where(within, member.slopes[row[broad]], 0.), axis=1)
    return condition, slope, np.abs(slope1 - slope0)


def _density_derivative_logs(nearest):
    """Log envelopes for standardized Gaussian derivatives of orders 1–6."""
    # Every z^k*phi(z), k <= 5, decreases on z >= sqrt(5). Replacing a
    # more distant lower endpoint by 1024 only increases that envelope.
    z = np.minimum(nearest, 1024.)
    tail = z >= math.sqrt(5.)
    global_decay = -.25 * z * z
    has_tail = bool(tail.any())
    if has_tail:
        zt = z[tail]
        zt2 = zt * zt
        gaussian_t = -.5 * zt2 - _LOG_NORMALIZER
        # He_0..He_5 magnitudes in the exact Horner order of polyval(zt, _HERMITE_COEFFICIENTS[j]).
        # He_0 == 1 contributes log(1) == 0.
        tail_polys = (None, zt, 1. + zt2, (3. + zt2) * zt, 3. + ((6. + zt2) * zt) * zt,
                      (15. + ((10. + zt2) * zt) * zt) * zt)
    for poly, constant in zip(tail_polys if has_tail else (None,) * 6, _LOG_HERMITE_BOUNDS, strict=True):
        global_bound = constant + global_decay
        if has_tail:
            if poly is None:
                tail_bound = gaussian_t
            else:
                with np.errstate(divide="ignore"):
                    tail_bound = gaussian_t + np.log(poly)
            global_bound[tail] = np.minimum(global_bound[tail], tail_bound)
        yield global_bound


def _standardized_interior(start_z, end_z):
    # Interpolate Gaussian coordinates to avoid sub-ulp physical node collapse.
    nodes = _NODES[1:-1, None]
    z = (1. - nodes) * start_z[:, None, :] + nodes * end_z[:, None, :]
    if np.isnan(z).any():
        raise PITCRPSNumericalError("PIT CRPS panel spans unrepresentable Gaussian coordinates")
    return z


def _gaussian_tails(z, probability):
    small = ndtr(-np.abs(z))
    cdf = (np.where(z <= 0., small, 1. - small) * probability).sum(axis=2)
    sf = (np.where(z >= 0., small, 1. - small) * probability).sum(axis=2)
    return cdf, sf


def _gaussian_side(z, probability, left):
    """The CDF on left panels and the SF elsewhere; identical to selecting from _gaussian_tails."""
    small = ndtr(-np.abs(z))
    near = np.where(left[:, None, None], z <= 0., z >= 0.)
    return (np.where(near, small, 1. - small) * probability).sum(axis=2)


def _active_panels(member, row):
    """Select panels whose member CDF has a nonidentity PIT map."""
    if member.knots is None:
        return None
    if member.mixed_activity is None:
        return slice(None)
    selected = np.flatnonzero(member.mixed_activity[row])
    if selected.size == len(row):
        return slice(None)
    return selected if selected.size else None


def _evaluate(members, row, start, end, truth):
    """Evaluate an analytic smooth or kink rule and its real-arithmetic error envelope."""
    width = end - start
    on_left = end <= truth[row]
    q = np.zeros((len(row), len(_NODES)))
    derivative = np.zeros((6, len(row)))
    first_variation = np.zeros(len(row))
    uncertainty = np.zeros(len(row))
    smooth = np.ones(len(row), dtype=bool)
    at_most_one_knot = smooth.copy()
    for m in members:
        loc, scale = m.loc[row], m.scale[row]
        selected = _active_panels(m, row)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            start_z, end_z = (start[:, None] - loc) / scale, (end[:, None] - loc) / scale
            z = np.empty((len(row), len(_NODES), loc.shape[1]))
            z[:, 0], z[:, -1] = start_z, end_z
            z[:, 1:-1] = _standardized_interior(start_z, end_z)
            if selected is None:
                mapped = _gaussian_side(z, m.probability[row, None, :], on_left)
            else:
                left_tail, right_tail = _gaussian_tails(z, m.probability[row, None, :])
        margin = m.input_margin[row]
        if selected is None:
            slope, jump = 1., 0.
            condition = np.maximum(mapped[:, 0], mapped[:, -1])
        else:
            panel_index = selected if isinstance(selected, np.ndarray) else None
            r = row[selected]
            lower, upper = left_tail[selected], right_tail[selected]
            mapped, tail_amount, log_margin = _mapped_probability(
                m, r, on_left[selected], lower, upper, z, panel_index)
            pad = margin[selected] + log_margin.max(axis=1)
            first = _segment(m, lower[:, 0] * (1. - pad), upper[:, 0] * (1. + pad))
            last = _segment(m, lower[:, -1] * (1. + pad), upper[:, -1] * (1. - pad))
            smooth[selected] &= first == last
            at_most_one_knot[selected] &= (last >= first) & (last - first <= 1)
            condition, slope, jump = _condition_limit(m, r, first, last, lower[:, -1], upper[:, 0])
            # In the log rescue path the direct raw tail can be zero or subnormal.
            condition = np.maximum(condition, tail_amount.max(axis=1))
            if panel_index is None:
                margin = pad
            else:
                direct = np.where(on_left[:, None], left_tail, right_tail)
                direct[selected] = mapped
                direct_condition = np.maximum(direct[:, 0], direct[:, -1])
                full_slope, full_jump = np.ones(len(row)), np.zeros(len(row))
                direct_condition[selected], full_slope[selected], full_jump[selected] = condition, slope, jump
                mapped, condition, slope, jump = direct, direct_condition, full_slope, full_jump
                margin[selected] = pad
        max_mapped = np.maximum(mapped[:, 0], mapped[:, -1])
        uncertainty += m.mass * (margin * condition + 8. * _EPS * max_mapped + _MIN_SUBNORMAL)
        q += m.mass * mapped
        nearest = np.maximum(np.maximum(start_z, -end_z), 0.)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            ratio_log = np.log(width)[:, None] - m.log_scale[row]
            amp_log = math.log(m.mass) + np.asarray(np.log(slope))[..., None]
            log_amp = amp_log + m.log_probability[row]
            member_derivative = [
                np.exp(log_amp + j * ratio_log + bound).sum(axis=1)
                for j, bound in enumerate(_density_derivative_logs(nearest), start=1)
            ]
            derivative += member_derivative
            jump_fraction = np.divide(jump, slope, out=np.zeros(len(row)), where=np.asarray(slope) > 0.)
            first_variation += member_derivative[1] + np.where(jump_fraction > 0.,
                                                              jump_fraction * member_derivative[0], 0.)

    # Use sqrt(h)*Q rather than h*Q² to preserve small contributions from wide gaps.
    np.clip(q, 0., 1., out=q)
    root_width = np.sqrt(width)
    f = (root_width[:, None] * q) ** 2
    lo, hi = f[:, 0], f[:, -1]
    avg = lo * .5 + hi * .5
    peak = np.maximum(q[:, 0], q[:, -1])
    uncertainty += (4. + 2. * len(members)) * _EPS * peak
    peak_upper = np.minimum(1., peak + uncertainty)
    variation_upper = np.minimum(1., np.abs(q[:, -1] - q[:, 0]) + 2. * uncertainty)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        delta = root_width * uncertainty
        cdf_guard = delta * (2. * root_width * peak + delta)
        envelope = np.abs(hi - lo) * .5
        padded_envelope = envelope + cdf_guard
        d1, d2, d3, d4, d5, d6 = derivative
        gauss = (5. / 18.) * f[:, 1] + (5. / 18.) * f[:, 3] + (4. / 9.) * f[:, 2]
        sixth = 2. * peak_upper * d6 + 12. * d1 * d5 + 30. * d2 * d4 + 20. * d3 ** 2
        gauss_error = (width / 2_016_000.) * sixth
        simpson = lo / 6. + (2. / 3.) * f[:, 2] + hi / 6.
        variation = 2. * (peak_upper * first_variation + d1 * variation_upper)
        simpson_error = (width / 24.) * variation
    use_gauss = smooth & (gauss_error < padded_envelope)
    use_simpson = ~smooth & at_most_one_knot & (simpson_error < padded_envelope)
    value = np.where(use_gauss, gauss, np.where(use_simpson, simpson, avg))
    bound = np.where(use_gauss, gauss_error, np.where(use_simpson, simpson_error, envelope))
    # Propagate a practical probability uncertainty through the physical panel width.
    # A Darboux bound itself uses both uncertain endpoint values.
    precision = np.where(use_gauss | use_simpson, cdf_guard, 2. * cdf_guard) + 8. * _EPS * value
    flat = smooth & (np.abs(q[:, -1] - q[:, 0]) <= 2. * uncertainty)
    return value, bound, precision, flat


def _evaluate_blocked(members, row, start, end, truth, cells):
    components = sum(m.probability.shape[1] for m in members)
    knots = max((len(m.knots) for m in members if m.knots is not None), default=1)
    # Keep the quadrature work set small without changing a panel's arithmetic.
    step = min(2048, max(1, cells // max(len(_NODES) * components, knots)))
    values, errors, precision = (np.empty(len(row)) for _ in range(3))
    flat = np.empty(len(row), dtype=bool)
    for a in range(0, len(row), step):
        sl = slice(a, a + step)
        values[sl], errors[sl], precision[sl], flat[sl] = _evaluate(members, row[sl], start[sl], end[sl], truth)
    if not (np.isfinite(values) & np.isfinite(errors) & np.isfinite(precision)).all():
        raise PITCRPSNumericalError("PIT CRPS panel estimate exceeds finite float64 arithmetic")
    return values, errors, precision, flat


def _mass_upper(masses):
    total = math.fsum(masses)
    return np.nextafter(np.nextafter(max(1., total), np.inf), np.inf)


def _checked_smooth_panels(row, start, end, lower, upper, seeds, complete):
    """Select interiors disjoint from all checked PIT knot brackets on complete rows."""
    smooth = np.zeros(len(row), dtype=bool)
    if not seeds:
        return smooth
    cuts = np.r_[0, np.cumsum(np.bincount(row, minlength=len(complete)))]
    for r in np.flatnonzero(complete & (cuts[1:] > cuts[:-1])):
        brackets = np.concatenate([hint[r] for hint in seeds])
        brackets = brackets[np.isfinite(brackets[:, 0])]
        if not ((lower[r] < brackets[:, 0]) & (brackets[:, 1] < upper[r])).all():
            continue
        panels = slice(cuts[r], cuts[r + 1])
        opened = np.searchsorted(np.sort(brackets[:, 0]), end[panels], side="left")
        closed = np.searchsorted(np.sort(brackets[:, 1]), start[panels], side="right")
        smooth[panels] = opened == closed
    return smooth


def _smooth_row_bounds(members):
    """Log bounds for the global GL3 remainder and practical precision allowance."""
    upper = _mass_upper(m.mass for m in members)
    n = len(members[0].scale)
    min_scale = np.full(n, np.inf)
    max_slope = np.ones(n)
    uncertainty = np.full(n, (4. + 2. * len(members)) * _EPS * upper)
    for m in members:
        min_scale = np.minimum(min_scale, np.min(np.where(m.probability > 0., m.scale, np.inf), axis=1))
        max_slope = np.maximum(max_slope, m.max_slope)
        if m.knots is None:
            condition = 1.
            margin = m.input_margin
        else:
            condition = m.conditioning.max(axis=1)
            log_width = -math.log(float(np.diff(m.knots).min()))
            # On an outer segment the condition bound also covers every
            # rescued mapped tail amount, which is at most that segment's Δg.
            margin = m.input_margin + 16. * _EPS * (1. + log_width + 1500.)
            if m.mixed_activity is not None:
                margin = np.where(m.mixed_activity, margin, m.input_margin)
        uncertainty += m.mass * (margin * condition + 8. * _EPS + _MIN_SUBNORMAL)
    # The additive log cushion inflates the real-arithmetic bounds computed
    # in float64. The CDF/SF precision allowance is still practical,
    # not a certified floating-point error enclosure.
    log_upper = math.log(upper)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_slope = np.log(np.nextafter(max_slope, np.inf))
        sixth = np.logaddexp(_SMOOTH_SIXTH_LINEAR + log_slope, _SMOOTH_SIXTH_QUADRATIC + 2. * log_slope)
        remainder = (2. * log_upper + sixth - math.log(2_016_000.)
                     - 6. * np.log(np.nextafter(min_scale, 0.)))
        precision = np.logaddexp(np.log(uncertainty) + np.log(2. * upper + uncertainty),
                                 math.log(8. * _EPS) + 2. * log_upper)
    return remainder, precision


def _smooth_panel_bounds(members, row, start, end):
    remainder, precision = _smooth_row_bounds(members)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        width_log = np.log(np.nextafter(end - start, np.inf))
        error = np.nextafter(np.exp(7. * width_log + remainder[row] + _SMOOTH_LOG_PAD), np.inf)
        guard = np.nextafter(np.exp(width_log + precision[row] + _SMOOTH_LOG_PAD), np.inf)
    return error, guard


def _evaluate_smooth(members, row, start, end, truth, cells):
    """Evaluate the actual pooled mapped CDF or SF at the three GL3 nodes."""
    components = sum(m.probability.shape[1] for m in members)
    knots = max((len(m.knots) for m in members if m.knots is not None), default=1)
    step = min(2048, max(1, cells // max(len(_NODES) * components, knots)))
    values = np.empty(len(row))
    for a in range(0, len(row), step):
        sl = slice(a, a + step)
        r = row[sl]
        left = end[sl] <= truth[r]
        q = np.zeros((len(r), 3))
        for m in members:
            loc, scale = m.loc[r], m.scale[r]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                z0, z1 = (start[sl, None] - loc) / scale, (end[sl, None] - loc) / scale
                z = _standardized_interior(z0, z1)
                cdf, sf = _gaussian_tails(z, m.probability[r, None, :])
            selected = _active_panels(m, r)
            if selected is None:
                mapped = np.where(left[:, None], cdf, sf)
            elif isinstance(selected, np.ndarray):
                mapped = np.where(left[:, None], cdf, sf)
                mapped[selected], _, _ = _mapped_probability(
                    m, r[selected], left[selected], cdf[selected], sf[selected], z, selected)
            else:
                mapped, _, _ = _mapped_probability(m, r, left, cdf, sf, z)
            q += m.mass * mapped
        np.clip(q, 0., 1., out=q)
        f = (np.sqrt(end[sl] - start[sl])[:, None] * q) ** 2
        values[sl] = (5. / 18.) * f[:, 0] + (5. / 18.) * f[:, 2] + (4. / 9.) * f[:, 1]
    if not np.isfinite(values).all():
        raise PITCRPSNumericalError("PIT CRPS panel estimate exceeds finite float64 arithmetic")
    return values


def _width_enclosure(start, end, masses):
    """Midpoint and radius for a panel whose entire squared probability is bounded."""
    # Include near-one outer sums and final rounding of the stored masses.
    mass_upper = _mass_upper(masses)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mass_squared_upper = np.nextafter(mass_upper * mass_upper, np.inf)
        width_upper = np.nextafter(end - start, np.inf)
        bound = np.nextafter(width_upper * mass_squared_upper, np.inf)
        midpoint = .5 * bound
        # Halving an odd subnormal can round to zero or round up.
        radius = np.nextafter(np.maximum(midpoint, bound - midpoint), np.inf)
    return midpoint, radius


def _matching_panels(previous, row, start, end, truth):
    """Match unchanged pilot panels, including which side of the outcome they use."""
    old_row, old_start, old_end, old_left = previous[:4]
    # _initial_panels and its ordered subsets have distinct, increasing
    # starts within each row. Search floats directly, preserving exact
    # endpoint and outcome-side checks even when rows have disappeared.
    old_ends = np.bincount(old_row, minlength=len(truth)).cumsum()
    new_ends = np.bincount(row, minlength=len(truth)).cumsum()
    at = np.empty(len(row), dtype=np.intp)
    i = j = 0
    for stop_i, stop_j in zip(old_ends, new_ends):
        if stop_j > j:
            at[j:stop_j] = i + np.searchsorted(old_start[i:stop_i], start[j:stop_j])
        i, j = stop_i, stop_j
    valid = at < len(old_row)
    current = np.flatnonzero(valid)
    found = at[current]
    same = ((old_row[found] == row[current]) & (old_start[found] == start[current])
            & (old_end[found] == end[current])
            & (old_left[found] == (end[current] <= truth[row[current]])))
    return current[same], found[same]


def _evaluate_revised(members, row, start, end, truth, cells, tolerance, smooth, *, previous=None):
    """Use cheap bounds only on tiny or checked-smooth revised panels."""
    midpoint, radius = _width_enclosure(start, end, (m.mass for m in members))
    small_budget = np.nextafter(tolerance / 16., 0.)
    small = np.isfinite(radius) & (radius <= small_budget[row])
    if small.any():
        grouped = _row_sum(row[small], radius[small], len(truth))
        group_upper = np.nextafter(np.nextafter(grouped, np.inf), np.inf)
        small &= group_upper[row] <= small_budget[row]
    eligible = np.flatnonzero(~small & smooth & ((end <= truth[row]) | (start >= truth[row])))
    selected = np.empty(0, dtype=np.intp)
    if eligible.size:
        r = row[eligible]
        error, precision = _smooth_panel_bounds(members, r, start[eligible], end[eligible])
        count = np.bincount(row, minlength=len(truth))
        share = np.nextafter(tolerance[r] / (4. * count[r]), 0.)
        accepted = np.nextafter(error + precision, np.inf) <= share
        selected = eligible[accepted]
    if not small.any() and not selected.size and previous is None:
        return _evaluate_blocked(members, row, start, end, truth, cells)
    values = midpoint.copy()
    errors = radius.copy()
    guard = np.zeros(len(row))
    flat = np.zeros(len(row), dtype=bool)
    other = ~small
    if selected.size:
        values[selected] = _evaluate_smooth(members, row[selected], start[selected], end[selected], truth, cells)
        errors[selected], guard[selected] = error[accepted], precision[accepted]
        other[selected] = False
    if previous is not None and other.any():
        remaining = np.flatnonzero(other)
        matched, old = _matching_panels(previous, row[remaining], start[remaining], end[remaining], truth)
        reused = remaining[matched]
        for output, initial in zip((values, errors, guard, flat), previous[4:], strict=True):
            output[reused] = initial[old]
        other[reused] = False
    if other.any():
        values[other], errors[other], guard[other], flat[other] = _evaluate_blocked(
            members, row[other], start[other], end[other], truth, cells)
    return values, errors, guard, flat


def _seed_tail(member, rows, x, direction, *, density=False):
    """Use the panel evaluator's smaller-tail Gaussian orientation."""
    scale = member.scale[rows, None, :]
    p = member.probability[rows, None, :]
    z = (x[..., None] - member.loc[rows, None, :]) / scale
    signed = direction[None, :, None] * z
    small = ndtr(-np.abs(signed))
    tail = (p * np.where(signed <= 0., small, 1. - small)).sum(axis=2)
    if not density:
        return tail
    pdf = (p * np.exp(-.5 * z * z - _LOG_NORMALIZER) / scale).sum(axis=2)
    return tail, pdf


def _seed_levels(knots, components):
    interior = knots[1:-1]
    smallest = np.minimum(interior, 1. - interior)
    return interior[smallest >= (2. * components * _MIN_NORMAL / _EPS)]


def _seed_member(member, selected, levels):
    """Produce checked, narrow knot brackets; nonfinites mark unused hints."""
    live = member.probability[selected] > 0.
    p = member.probability[selected, None, :]
    width_limit = _SEED_WIDTH_SIGMAS * np.min(np.where(live, member.scale[selected], np.inf), axis=1)
    lower_tail = levels <= .5
    direction = np.where(lower_tail, 1., -1.)
    target = np.minimum(levels, 1. - levels)[None, :]
    margin = np.maximum(4. * member.input_margin[selected], 64. * _EPS)[:, None]
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        own = member.loc[selected, None, :] + member.scale[selected, None, :] * ndtri(levels)[None, :, None]
        lo = np.min(np.where(live[:, None, :], own, np.inf), axis=2)
        hi = np.max(np.where(live[:, None, :], own, -np.inf), axis=2)
        x = np.clip(np.sum(np.where(live[:, None, :], own, 0.) * p, axis=2), lo, hi)
        for i in range(_SEED_ITERATES):
            tail, pdf = _seed_tail(member, selected, x, direction, density=True)
            residual = (tail - target) * direction[None, :]
            movable = (np.abs(residual) > .25 * margin * target) & (lo < hi)
            if i == _SEED_ITERATES - 1 or not movable.any():
                break
            lo = np.where(movable & (residual < 0.), x, lo)
            hi = np.where(movable & (residual > 0.), x, hi)
            advance = x - residual / pdf
            median = lo + .5 * (hi - lo)
            x = np.where(movable, np.where((lo < advance) & (advance < hi), advance, median), x)

        spacing = np.maximum(x - np.nextafter(x, -np.inf), np.nextafter(x, np.inf) - x)
        half = np.maximum(2. * (np.abs(residual) + margin * target) / pdf, 8. * spacing)
        a, b = x - half, x + half
        pa, pb = _seed_tail(member, selected, a, direction), _seed_tail(member, selected, b, direction)
        below, above = np.where(lower_tail, pa, pb), np.where(lower_tail, pb, pa)
    resolved = (np.isfinite(a) & np.isfinite(b) & (a < x) & (x < b) & (b - a <= width_limit[:, None])
                & (below < target * (1. - margin)) & (above > target * (1. + margin)))
    return np.where(resolved[..., None], np.stack((a, b), axis=2), np.nan)


def _seed_brackets(members, components, limit, n):
    schedules, node_cells = [], np.zeros(n, dtype=np.int64)
    complete = np.ones(n, dtype=bool)
    for member in members:
        if member.knots is None:
            continue
        count = member.probability.shape[1]
        levels = _seed_levels(member.knots, count)
        active = np.ones(n, dtype=bool) if member.mixed_activity is None else member.mixed_activity
        schedules.append((member, levels, active))
        if levels.size != member.knots.size - 2:
            complete[active] = False
        # CDF and density each count as one Gaussian node per component.
        # Each level also costs one inverse-normal starting estimate.
        node_cells[active] += levels.size * ((2 * _SEED_ITERATES + 2) * count + 1)
    nodes_per_panel = len(_NODES) * components
    charged = (node_cells + nodes_per_panel - 1) // nodes_per_panel
    allowed = charged <= limit // _SEED_MAX_FRACTION
    brackets = []
    for member, levels, active in schedules:
        selected = np.flatnonzero(active & allowed)
        if not len(selected) or not levels.size:
            continue
        seeds = np.full((n, len(levels), 2), np.nan)
        checked = _seed_member(member, selected, levels)
        seeds[selected] = checked
        complete[selected] &= np.isfinite(checked).all(axis=(1, 2))
        brackets.append(seeds)
    return brackets, np.where(allowed, charged, 0), complete & allowed


def _initial_panels(members, selected, lower, upper, radius, truth, seeds):
    if not len(selected):
        return selected, np.empty(0), np.empty(0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        nodes = np.column_stack((lower[selected], truth[selected], upper[selected]))
        scales = np.column_stack((_ANCHORS + np.zeros((len(selected), 1)), -radius[selected], radius[selected]))
        blocks = [nodes]
        for hint in seeds:
            bracket = hint[selected]
            inside = (bracket[..., 0] > lower[selected, None]) & (bracket[..., 1] < upper[selected, None])
            kept = np.where(inside[..., None], bracket, lower[selected, None, None])
            blocks.append(kept.reshape(len(selected), -1))
        for m in members:
            anchors = m.loc[selected, :, None] + m.scale[selected, :, None] * scales[:, None, :]
            anchors = np.where(m.probability[selected, :, None] > 0., anchors, lower[selected, None, None])
            blocks.append(anchors.reshape(len(selected), -1))
    edges = np.concatenate(blocks, axis=1)
    edges.sort(axis=1)
    i, j = np.nonzero(edges[:, 1:] > edges[:, :-1])
    return selected[i], edges[i, j], edges[i, j + 1]


def _row_sum(row, values, n):
    # Pairwise row order is fixed by refinement. fsum avoids loss in long plateaus
    # and leaves the vectorized accumulation to the adaptation loops.
    order = np.argsort(row, kind="stable")
    ordered = values[order].tolist()
    cuts = np.r_[0, np.cumsum(np.bincount(row, minlength=n))].tolist()
    return np.fromiter((math.fsum(ordered[a:b]) for a, b in zip(cuts, cuts[1:])), dtype=np.float64, count=n)


def _integrate(members, masses, truth, components, cells, row_limit, seed_enabled):
    maps, unit, budget_scale, truth, truth_uncertainty = _prepare(members, masses, truth)
    n = len(truth)
    lower, upper, radius, tail_error = _tail_edges(maps, _TOLERANCE * budget_scale)
    clipped = np.clip(truth, lower, upper)
    limit = min(row_limit, _MAX_COMPONENT_PANEL_CELLS // components)
    row, start, end = _initial_panels(maps, np.arange(n), lower, upper, radius, clipped, ())
    work = np.bincount(row, minlength=n)
    if (work > limit).any():
        raise PITCRPSNumericalError("PIT CRPS starting geometry exceeds the row work budget")
    values, errors, precision, flat = _evaluate_blocked(maps, row, start, end, clipped, cells)
    previous = (row, start, end, end <= clipped[row], values, errors, precision, flat)
    lower_panel = np.nextafter(values - errors, -np.inf)
    lower_panel = np.maximum(np.nextafter(lower_panel - precision, -np.inf), 0.)
    pilot = np.nextafter(_row_sum(row, lower_panel, n), -np.inf)
    with np.errstate(under="ignore"):
        tolerance = _TOLERANCE * np.minimum(pilot, budget_scale)
    if not (np.isfinite(tolerance) & (tolerance > 0.)).all():
        raise PITCRPSNumericalError("PIT CRPS cannot resolve a positive pilot lower bound")
    changed = np.zeros(n, dtype=bool)
    if (tail_error > .25 * tolerance).any():
        lower, upper, expanded, tail_error = _tail_edges(maps, tolerance)
        clipped = np.clip(truth, lower, upper)
        changed = expanded != radius
        radius = expanded

    # Fix the tolerance with the original geometry before applying optional hints.
    seeds, charged, complete = (_seed_brackets(maps, components, limit, n)
                                if seed_enabled else ((), 0, np.zeros(n, dtype=bool)))
    work += charged
    for hint in seeds:
        inside = (hint[..., 0] > lower[:, None]) & (hint[..., 1] < upper[:, None])
        changed |= inside.any(axis=1)
    if (work > limit).any():
        raise PITCRPSNumericalError("PIT CRPS pilot and knots exceed the row work budget")
    if changed.any():
        selected = np.flatnonzero(changed)
        add, a, b = _initial_panels(maps, selected, lower, upper, radius, clipped, seeds)
        if all(m.knots is None for m in maps):
            smooth = np.ones(len(add), dtype=bool)
        else:
            smooth = _checked_smooth_panels(add, a, b, lower, upper, seeds, complete)
        # A non-smooth panel equal to a pilot panel is either tiny (no Gaussian work) or
        # reused from the pilot, whose cost is already charged.
        matched, _ = _matching_panels(previous, add, a, b, clipped)
        matched = matched[~smooth[matched]]
        work += np.bincount(add, minlength=n) - np.bincount(add[matched], minlength=n)
        if (work > limit).any():
            raise PITCRPSNumericalError("PIT CRPS revised geometry exceeds the row work budget")
        v, e, p, f = _evaluate_revised(maps, add, a, b, clipped, cells, tolerance, smooth, previous=previous)
        keep = ~changed[row]
        row, start, end, values, errors, precision, flat = [
            np.concatenate((old[keep], new))
            for old, new in zip((row, start, end, values, errors, precision, flat), (add, a, b, v, e, p, f), strict=True)
        ]

    with np.errstate(over="ignore", invalid="ignore"):
        outside = np.abs(truth - clipped)
    while True:
        error = tail_error + np.bincount(row, weights=errors, minlength=n)
        accumulated = outside + np.bincount(row, weights=values, minlength=n)
        final_rounding = 8. * _EPS * accumulated
        output_guard = truth_uncertainty + final_rounding
        guard = output_guard + np.bincount(row, weights=precision, minlength=n)
        # The nonflat coarse quadrature may strongly overestimate a narrow endpoint
        # on a wide panel. Its provisional output rounding can shrink after refinement.
        flat_guard = (truth_uncertainty + 8. * _EPS * outside
                      + np.bincount(row[flat], weights=precision[flat], minlength=n))
        if (flat_guard > tolerance * .5).any():
            raise PITCRPSNumericalError("PIT CRPS float64 plateau sensitivity exceeds the row tolerance")
        combined = error + guard
        needs_refinement = combined > tolerance
        if not needs_refinement.any():
            break
        count = np.bincount(row, minlength=n)
        split = needs_refinement[row] & ((errors + precision) >= .5 * combined[row] / count[row])
        active = row[split]
        work += 2 * np.bincount(active, minlength=n)
        if not len(active) or (work > limit).any():
            if (guard[needs_refinement] > tolerance[needs_refinement] * .5).any():
                raise PITCRPSNumericalError("PIT CRPS float64 sensitivity exceeds the row work budget")
            raise PITCRPSNumericalError("PIT CRPS analytic bound exceeds the row work budget")
        a, b = start[split], end[split]
        middle = a + .5 * (b - a)
        if not ((a < middle) & (middle < b)).all():
            raise PITCRPSNumericalError("PIT CRPS cannot resolve a panel subdivision in float64")
        child_rows = np.concatenate((active, active))
        child_start, child_end = np.concatenate((a, middle)), np.concatenate((middle, b))
        v, e, p, f = _evaluate_blocked(maps, child_rows, child_start, child_end, clipped, cells)
        keep = ~split
        row, start, end, values, errors, precision, flat = [
            np.concatenate((old[keep], new)) for old, new in
            zip((row, start, end, values, errors, precision, flat), (child_rows, child_start, child_end, v, e, p, f), strict=True)
        ]

    try:
        crps = outside + _row_sum(row, values, n)
    except OverflowError as exc:
        raise PITCRPSNumericalError("PIT CRPS exceeds finite float64 output range") from exc
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        result = unit * crps
        spacing = (np.nextafter(result, np.inf) - result) / unit
    guard += np.maximum(spacing - final_rounding, 0.)
    if not (np.isfinite(result) & (error + guard <= tolerance)).all():
        raise PITCRPSNumericalError("PIT CRPS output precision exceeds the row tolerance")
    return result, error * unit, guard * unit, tolerance * unit


def mapped_crps(members, masses, y, indices=None):
    """Return scores, analytic envelopes, precision guards and targets in input units.

    The row target is 1e-8 times the smaller of weighted mean Gaussian scale and
    a pilot lower bound on CRPS. Truncation and quadrature envelopes refer to real
    arithmetic. The separate float64 sensitivity screen is not a certificate.
    """
    if not members:
        raise ValueError("at least one Gaussian member is required")
    if len(masses) != len(members):
        raise ValueError("pool masses must match the number of members")
    if not len(y):
        return tuple(np.empty(0) for _ in range(4))
    if any(not math.isfinite(w) or w <= 0. for w in masses):
        raise PITCRPSNumericalError("PIT CRPS cannot resolve a positive normalized pool weight")
    components = sum(m.weights.shape[1] for m in members)
    chunk_cells = min(m.chunk_cells for m in members)
    cells = min(_PANEL_BLOCK_CELLS, chunk_cells)
    total_knots = sum(len(m.recal_u) for m in members if m.recal_u is not None)
    anchor_cells = components * _ANCHORS_PER_COMPONENT + 3
    if cells < max(len(_NODES) * components, total_knots, anchor_cells):
        raise PITCRPSNumericalError("PIT CRPS panel exceeds the integration cell budget")
    row_limit = min(_MAX_PANELS, chunk_cells)
    seed_counts = [max(0, len(m.recal_u) - 2) if m.recal_u is not None else 0 for m in members]
    seed_anchors = anchor_cells + 2 * sum(seed_counts)
    seed_cells = max(p * m.weights.shape[1] for p, m in zip(seed_counts, members, strict=True))
    seed_storage = max(seed_anchors, seed_cells)
    seed_enabled = seed_storage <= cells
    row_cells = max(total_knots, seed_storage if seed_enabled else anchor_cells)
    # Quadrature uses ufuncs and reductions, not BLAS. Avoid process-global
    # thread-limit changes when unrelated predictions or training may run.
    workers = min(os.cpu_count() or 1, 8, chunk_cells // cells) if len(y) >= 32768 else 1
    max_step = 512 if workers > 1 else 128
    step = max(1, min(max_step, chunk_cells // row_limit, cells // row_cells))
    values, errors, guard, tolerance = (np.empty(len(y)) for _ in range(4))
    n_packets = (len(y) + step - 1) // step
    n_workers = min(n_packets, workers)

    def _run_packet(a):
        sl = slice(a, min(a + step, len(y)))
        idx = np.arange(a, sl.stop) if indices is None else indices[sl]
        values[sl], errors[sl], guard[sl], tolerance[sl] = _integrate(
            [m.take(idx) for m in members], masses, y[sl], components, cells, row_limit, seed_enabled)

    if n_workers <= 1:
        for a in range(0, len(y), step):
            _run_packet(a)
        return values, errors, guard, tolerance

    # Each worker creates one member slice at a time and writes only its own
    # disjoint output rows. Grouping also bounds the number of submitted tasks.
    def _run_group(first):
        for a in range(first, len(y), n_workers * step):
            _run_packet(a)

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for _ in executor.map(_run_group, range(0, n_workers * step, step)):
            pass
    return values, errors, guard, tolerance
