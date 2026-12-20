"""Low-dimensional PIT recalibration from strictly mature forecast records."""
from __future__ import annotations

import math
from operator import index

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .calibration import ks_uniform
from .distribution_transport import _body_breakpoints
from .forecast_distribution import PITPool
from .labels import _index_vector


_DAY_NS = 86_400_000_000_000
_NS_LIMITS = np.iinfo(np.int64)
_BODY = .9
_LEVELS = np.array([.5, .8, .95])
_NODES, _WEIGHTS = roots_legendre(16)
_OPEN_PROBABILITY = (np.nextafter(0., 1.), np.nextafter(1., 0.))


def _pool(law):
    return law if isinstance(law, PITPool) else PITPool([law])


def _supported(zero):
    return (zero >= 1e-12) & (zero <= 1. - 1e-12)


def _shape(p, zero):
    """A signed perturbation of the conditional probability mass near zero."""
    delta = p - zero
    size = _BODY * np.where(delta < 0., zero, 1. - zero)
    valid = _supported(zero)
    t = np.minimum(np.abs(delta) / np.where(valid, size, 1.), 1.)
    return (np.where(valid, delta * (1. - t)**2, 0.),
            np.where(valid, (1. - t) * (1. - 3. * t), 0.))


def _crps_terms(pool, outcome, zero):
    """Compute A and B for the exact expansion CRPS(F + a * shape) = CRPS(F) + a*A + a²*B."""
    linear, quadratic = np.zeros(len(outcome)), np.zeros(len(outcome))
    eligible = np.flatnonzero(_supported(zero))
    for start in range(0, len(eligible), 64):
        rows = eligible[start:start + 64]
        member, p0, y = pool.take(rows), zero[rows], outcome[rows]
        levels = np.column_stack((p0 * (1. - _BODY), p0 + (1. - p0) * _BODY))
        lower, upper = member.quantiles_rows(levels).T
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("PIT transport tail cutoffs must be finite")
        knots = _body_breakpoints(member, np.finfo(np.float64).max)
        edges = np.column_stack((lower, upper, np.zeros(len(rows)), y, knots))
        edges = np.sort(np.clip(edges, lower[:, None], upper[:, None]), axis=1)
        left, right = edges[:, :-1] * .5, edges[:, 1:] * .5
        half = right - left
        points = ((left + right)[..., None] + half[..., None] * _NODES).reshape(len(rows), -1)
        p = member.cdf(points)
        change, _ = _shape(p, p0[:, None])
        term = (2. * change * (p - (points >= y[:, None]))).reshape(len(rows), -1, len(_NODES))
        linear[rows] = (half * (term @ _WEIGHTS)).sum(1)
        quadratic[rows] = (half * ((change**2).reshape(term.shape) @ _WEIGHTS)).sum(1)
    return linear, quadratic


class PITTransport:
    """Continuous recalibration of a frozen calibrated mixture or three-seed pool.

    At each P(Y <= 0) the CDF is fixed. The outer tenth of each side's
    probability mass is fixed too. The two interior polynomial pieces have
    derivative 1 + a*(1-t)*(1-3*t) >= 1/2 for |a| <= 1/2, so the law
    stays monotone and its density is the base density times this derivative.
    """

    def __init__(self, law, coefficient):
        self.base = _pool(law)
        a = np.asarray(coefficient, dtype=np.float64)
        if a.ndim == 0:
            a = np.full(self.base.n, a)
        if a.shape != (self.base.n,) or not (np.isfinite(a) & (np.abs(a) <= .5)).all():
            raise ValueError("PIT transport needs a finite coefficient in [-0.5, 0.5] per forecast")
        self.coefficient = a.copy()
        self._zero = self.base.cdf(np.zeros(self.base.n))

    @property
    def n(self):
        return self.base.n

    def take(self, rows):
        return PITTransport(self.base.take(rows), self.coefficient[rows])

    def _change(self, u):
        if u.ndim == 1:
            return _shape(u, self._zero), self.coefficient
        return _shape(u, self._zero[:, None]), self.coefficient[:, None]

    def cdf(self, x):
        p = self.base.cdf(x)
        (change, _), a = self._change(p)
        return p + a * change

    def prob_above(self, x):
        (change, _), a = self._change(self.base.cdf(x))
        return self.base.prob_above(x) - a * change

    def logpdf(self, outcome):
        (_, jac), a = self._change(self.base.cdf(outcome))
        return self.base.logpdf(outcome) + np.log1p(a * jac)

    def nll(self, outcome):
        return -self.logpdf(outcome)

    def quantile(self, levels):
        wanted = np.asarray(levels, dtype=np.float64)
        if wanted.ndim != 1 or not ((wanted > 0.) & (wanted < 1.)).all():
            raise ValueError("quantile levels must be one-dimensional and lie in (0, 1)")
        wanted = np.broadcast_to(wanted, (self.base.n, len(wanted)))
        p = wanted.copy()
        for _ in range(8):
            (change, jac), a = self._change(p)
            p = np.clip(p - (p - wanted + a * change) / (1. + a * jac), *_OPEN_PROBABILITY)
        return self.base.quantiles_rows(p)

    def crps(self, outcome):
        y = np.asarray(outcome, dtype=np.float64)
        if y.shape != (self.base.n,) or not np.isfinite(y).all():
            raise ValueError("PIT transport needs one finite outcome per forecast")
        result = self.base.crps(y)
        rows = np.flatnonzero(self.coefficient != 0.)
        if rows.size:
            a = self.coefficient[rows]
            linear, quadratic = _crps_terms(self.base.take(rows), y[rows], self._zero[rows])
            change = a * (linear + a * quadratic)
            if not np.isfinite(change).all():
                raise ValueError("PIT transport produced an unrepresentable CRPS change")
            result[rows] += change
        return result


def _day_weights(asof):
    days, inverse, counts = np.unique(asof // _DAY_NS, return_inverse=True, return_counts=True)
    return len(days), (1. / (len(days) * counts))[inverse]


def _coverage_error(pit, weights):
    coverage = weights @ (np.abs(pit[:, None] - .5) <= _LEVELS / 2.)
    return np.abs(coverage - _LEVELS).sum()


def _coefficient(stats, fit_mask, w, check_weights):
    linear, quadratic, jac, pit, change = stats
    # A NaN makes ordinary score comparisons false; never admit an invalid map.
    if (not all(np.isfinite(x).all() for x in stats) or (quadratic < 0.).any()
            or ((pit < -1e-12) | (pit > 1.+1e-12)).any()
            or ((jac < -1./3.-1e-12) | (jac > 1.+1e-12)).any()):
        return 0.
    l, q, j = linear[fit_mask], quadratic[fit_mask], jac[fit_mask]
    lin, quad = w @ l, w @ q

    def derivative(a):
        return lin + 2. * (quad + .007) * a - .20 * (w @ (j / (1. + a*j)))

    if derivative(-.5) >= 0.:
        a = -.5
    elif derivative(.5) <= 0.:
        a = .5
    else:
        a = brentq(derivative, -.5, .5, xtol=1e-10)

    check = ~fit_mask
    old_pit = pit[check]
    new_pit = old_pit + a*change[check]
    v = check_weights
    if (v @ (a * (linear[check] + a*quadratic[check])) >= 0.
            or v @ (-np.log1p(a*jac[check])) > 0.
            or _coverage_error(new_pit, v) > _coverage_error(old_pit, v) + 1e-12
            or ks_uniform(new_pit, weights=v) > ks_uniform(old_pit, weights=v) + 1e-12):
        return 0.
    return float(a)


def fit_delayed_pit_transport(law, outcome, issued, label_available, *, asof, bar_seconds, delay, horizon):
    """Fit the coefficient for one (delay, horizon) cell at its UTC issue day.

    Supply the frozen-law archive in standardized return units. Maturity is
    strict at both cutoff times, and pending labels may be NaN. Recent mature
    dates check the fitted coefficient before activation. Sparse or degrading
    corrections return the underlying law's identity coefficient, zero.
    """
    if any(isinstance(x, (bool, np.bool_)) for x in (asof, bar_seconds, delay, horizon)):
        raise ValueError("PIT transport requires an integer timestamp and integer query coordinates")
    try:
        when, d, h = index(asof), index(delay), index(horizon)
    except TypeError as exc:
        raise ValueError("PIT transport requires an integer timestamp and integer query coordinates") from exc
    sec = float(bar_seconds)
    if (not _NS_LIMITS.min < when <= _NS_LIMITS.max or not 0 <= d <= _NS_LIMITS.max
            or not 1 <= h <= _NS_LIMITS.max or sec <= 0. or not math.isfinite(sec)):
        raise ValueError("invalid delay, horizon or bar length for PIT transport")
    ts = _index_vector(issued, "issued")
    available = _index_vector(label_available, "label_available")
    outcome = np.asarray(outcome, dtype=np.float64)
    if outcome.shape != ts.shape or ts.shape != available.shape or len(outcome) != law.n:
        raise ValueError("PIT transport archive rows must align")

    day = when // _DAY_NS * _DAY_NS
    days_to_label = ((d + h) * sec) / 86_400.
    if not math.isfinite(days_to_label):
        return 0.
    lag = math.ceil(days_to_label)
    boundary = day - (lag + 8) * _DAY_NS
    if boundary <= _NS_LIMITS.min:
        return 0.
    lookback = max(_NS_LIMITS.min, boundary - min(256, max(42, 4*lag + 16)) * _DAY_NS)
    known = available != _NS_LIMITS.min
    fit = known & (lookback <= ts) & (ts < boundary) & (available < boundary)
    check = known & (boundary <= ts) & (ts < day) & (available < day)
    use = fit | check
    if (use & (available <= ts)).any() or not np.isfinite(outcome[use]).all():
        raise ValueError("PIT transport needs a finite outcome and causal maturity for each eligible record")
    n, w = _day_weights(ts[fit])
    m, v = _day_weights(ts[check])
    if n < 6 or m < 4 or min(fit.sum(), check.sum()) < 24:
        return 0.

    pool = _pool(law).take(use)
    y = outcome[use]
    if not np.isfinite(pool.logpdf(y)).all():
        return 0.
    zero = pool.cdf(np.zeros(len(y)))
    if not np.isfinite(zero).all() or ((zero < -1e-12) | (zero > 1.+1e-12)).any():
        return 0.
    linear, quadratic = _crps_terms(pool, y, zero)
    if not np.isfinite(linear).all() or not np.isfinite(quadratic).all():
        return 0.
    pit = pool.cdf(y)
    delta, jac = _shape(pit, zero)
    return _coefficient((linear, quadratic, jac, pit, delta), fit[use], w, v)
