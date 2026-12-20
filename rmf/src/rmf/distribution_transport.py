"""Compact, direction-preserving transport of a continuous return distribution."""
from __future__ import annotations

import numpy as np
from scipy.special import roots_legendre


class CentralTransport:
    """Alter dispersion near zero while leaving both outer tails intact.

    On the standardized interval [-radius, radius], map the magnitude ratio t
    to t + (slope - 1) t (1 - t)^2. The derivative at zero is slope and
    returns to one at the edge. The transform is odd and strictly increasing.
    """

    def __init__(self, slope, *, radius: float = 2.0):
        slope = np.asarray(slope, dtype=np.float64)
        if slope.ndim != 1 or not np.all(np.isfinite(slope) & (slope >= .5) & (slope <= 1.5)):
            raise ValueError("need one finite central slope in [0.5, 1.5] per forecast")
        if not np.isfinite(radius) or radius <= 0.:
            raise ValueError("transport radius must be finite and positive")
        self.slope = slope.copy()
        self.radius = float(radius)

    def _inputs(self, x):
        value = np.asarray(x, dtype=np.float64)
        if value.ndim not in (1, 2) or value.shape[0] != len(self.slope):
            raise ValueError("transport requires a value or a vector per forecast")
        correction = self.slope - 1.
        return value, correction if value.ndim == 1 else correction[:, None]

    def forward(self, x):
        value, a = self._inputs(x)
        t = np.minimum(np.abs(value), self.radius) / self.radius
        return value + a * np.sign(value) * (self.radius * t * (1. - t)**2)

    def inverse(self, x):
        """Return the original abscissa and log forward Jacobian at it."""
        value, a = self._inputs(x)
        u = np.minimum(np.abs(value), self.radius) / self.radius
        t = u.copy()
        for _ in range(7):
            derivative = 1. + a * (1. - t) * (1. - 3. * t)
            t = np.clip(t - (t + a * t * (1. - t)**2 - u) / derivative, 0., 1.)
        derivative = 1. + a * (1. - t) * (1. - 3. * t)
        live = (np.abs(value) < self.radius) & (a != 0.)
        return np.where(live, np.copysign(self.radius * t, value), value), np.where(live, np.log(derivative), 0.)

    def take(self, indices):
        return CentralTransport(self.slope[indices], radius=self.radius)

    def crps_delta(self, law, y, *, order: int = 48, chunk: int = 128):
        """Integrate the CRPS difference on the compact support of the change."""
        y, _ = self._inputs(y)
        if y.ndim != 1 or not np.isfinite(y).all() or order < 2 or chunk < 1:
            raise ValueError("invalid transport CRPS inputs")
        indices = np.flatnonzero(self.slope != 1.)
        out = np.zeros(len(y), dtype=np.float64)
        for start in range(0, len(indices), chunk):
            use = indices[start:start + chunk]
            f = law.take(use)
            t = self.take(use)
            breakpoints = _body_breakpoints(f, self.radius)
            base = [np.full((len(use), 1), -self.radius), np.zeros((len(use), 1)),
                    np.clip(y[use, None], -self.radius, self.radius), np.full((len(use), 1), self.radius)]
            # Both the raw PIT knots and their transported locations are
            # slope breaks of the CRPS-difference integrand.
            if breakpoints.size:
                base.extend((breakpoints, t.forward(breakpoints)))
            edges = np.sort(np.concatenate(base, axis=1), axis=1)
            half = np.diff(edges, axis=1) * .5
            nodes, weights = roots_legendre(max(8, order // 8) if breakpoints.size else order)
            x = (edges[:, :-1] + half)[..., None] + half[..., None] * nodes
            flat = x.reshape(len(use), -1)
            before = f.cdf(flat)
            after = f.cdf(t.inverse(flat)[0])
            indicator = flat >= y[use, None]
            integrand = ((after - before) * (after + before - 2. * indicator)).reshape(x.shape)
            out[use] = (half * (integrand @ weights)).sum(1)
        return out


    def apply(self, law):
        """Wrap a batch of already calibrated forecasts in standardized return units."""
        return TransportedLaw(law, self)


def _body_breakpoints(law, radius):
    from .dist import gmm_quantile_np

    parts = []
    for m in getattr(law, "members", (law,)):
        has_map = m.active_recal
        if has_map.any():
            values = gmm_quantile_np(m.logits[has_map], m.loc[has_map], m.scale[has_map], m.recal_u[1:-1])
            knots = np.zeros((law.n, values.shape[1]))
            knots[has_map] = values
            parts.append(knots)
        narrow = (m.weights > 0.) & (m.scale < radius / 16.)
        if narrow.any():
            loc = np.where(narrow, m.loc, 0.)
            sg = np.where(narrow, m.scale, 0.)
            parts.append(np.concatenate((loc - 4. * sg, loc, loc + 4. * sg), axis=1))
    return np.clip(np.concatenate(parts, axis=1), -radius, radius) if parts else np.empty((law.n, 0))


class TransportedLaw:
    """One coherent CDF, inverse and density for the transported law."""

    def __init__(self, base, transport: CentralTransport):
        if base.n != len(transport.slope):
            raise ValueError("transport and distribution row counts differ")
        self.base = base
        self.transport = transport

    @property
    def n(self):
        return self.base.n

    def take(self, indices):
        return self.transport.take(indices).apply(self.base.take(indices))

    def cdf(self, x):
        return self.base.cdf(self.transport.inverse(x)[0])

    def prob_above(self, x):
        return self.base.prob_above(self.transport.inverse(x)[0])

    def logpdf(self, y):
        x, jacobian = self.transport.inverse(y)
        return self.base.logpdf(x) - jacobian

    def nll(self, y):
        return -self.logpdf(y)

    def quantile(self, p):
        p = np.asarray(p, dtype=np.float64)
        if p.ndim != 1 or not np.all((p > 0.) & (p < 1.)):
            raise ValueError("quantile levels must be in (0, 1)")
        if hasattr(self.base, "quantiles_rows"):
            old = self.base.quantiles_rows(np.broadcast_to(p, (self.n, len(p))))
        else:
            old = self.base.quantile(p)
        return self.transport.forward(old)

    def crps(self, y, *, order: int = 48):
        return self.base.crps(y) + self.transport.crps_delta(self.base, y, order=order)


# Identity included first for deterministic ties. A single scalar has much
# less sampling variance than an unrestricted per-side PIT map.
_SLOPES = (1., .9, 1.1, .8, 1.2, .7, 1.3, .6, 1.4)
_LEVELS = np.array([.5, .8, .95])
_DAY_NS = 86_400_000_000_000
_MISSING_TIME = np.iinfo(np.int64).min


def fit_central_slope(law, y, asof, maturity, *, check_start: int, fit_end: int) -> dict:
    """Fit one slope on an archived cell, with a disjoint chronological check.

    The caller supplies frozen-law forecasts in protocol-standardized units.
    Labels that were unavailable at the boundary cannot enter either split.
    Unknown maturity uses the int64 NaT sentinel and can accompany a NaN outcome.
    Sparse support holds the original law. Fitting uses issue-day weights.
    """
    y = np.asarray(y, dtype=np.float64)
    asof, maturity = np.asarray(asof), np.asarray(maturity)
    if (y.shape != (law.n,) or asof.shape != y.shape or maturity.shape != y.shape
            or asof.dtype.kind != "i" or maturity.dtype.kind != "i"
            or (asof == _MISSING_TIME).any()
            or check_start >= fit_end):
        raise ValueError("unaligned transport calibration archive")
    known = maturity != _MISSING_TIME
    fit = (asof < check_start) & known & (maturity < check_start)
    check = (asof >= check_start) & (asof < fit_end) & known & (maturity < fit_end)
    eligible = fit | check
    if (eligible & (maturity <= asof)).any():
        raise ValueError("noncausal calibration label")
    if not np.isfinite(y[eligible]).all():
        raise ValueError("invalid mature calibration label")
    days, day_index, counts = np.unique(asof[fit] // _DAY_NS, return_inverse=True, return_counts=True)
    info = dict(slope=1., fit_days=int(len(days)), guard_rows=int(check.sum()))
    if len(days) < 6 or info["guard_rows"] < 32:
        return info
    weight = 1. / (len(counts) * counts[day_index])
    fl, cl = law.take(fit), law.take(check)
    yf, yc = y[fit], y[check]
    crps_f = fl.crps(yf)
    nll_f = fl.nll(yf)
    if not np.isfinite(nll_f).all():
        return info

    best, chosen = np.inf, 1.
    for slope in _SLOPES:
        t = CentralTransport(np.full(len(yf), slope))
        candidate = t.apply(fl)
        crps = crps_f if slope == 1. else crps_f + t.crps_delta(fl, yf)
        nll = nll_f if slope == 1. else candidate.nll(yf)
        score = weight @ (crps + .20 * nll) + .003 * (slope - 1.)**2
        if np.isfinite(score) and score < best:
            best, chosen = score, slope

    t = CentralTransport(np.full(len(yc), chosen))
    candidate = t.apply(cl)
    crps_delta = float(t.crps_delta(cl, yc).mean())
    baseline_nll, new_nll = cl.nll(yc), candidate.nll(yc)
    if not np.isfinite(baseline_nll).all() or not np.isfinite(new_nll).all():
        return info
    nll_delta = float((new_nll - baseline_nll).mean())
    coverage = lambda u: np.mean(np.abs(u[:, None] - .5) <= _LEVELS / 2., axis=0)
    c0, c1 = coverage(cl.cdf(yc)), coverage(candidate.cdf(yc))
    if crps_delta < 0. and nll_delta <= 0. and (np.abs(c1 - _LEVELS) <= np.abs(c0 - _LEVELS) + 1e-12).all():
        info["slope"] = chosen
    return dict(info, proposed=chosen, guard_sCRPS_delta=crps_delta, guard_NLL_delta=nll_delta,
                guard_coverage_reference=c0.tolist(), guard_coverage_candidate=c1.tolist())
