"""Causal constant-mean GARCH(1,1) with unit-variance Student t innovations."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import betaln, stdtrit
from scipy.stats import qmc

from .inputs import ns_vector, query, timestamp
from .laws import CRPSBudget, NumericalRefusal, PathApproximation, StudentTMixture


@dataclass(frozen=True)
class ReturnHistory:
    """Log closes at their observed events, with actual input availability.

    Supply the true per-as-of vintage, not final revised prices. Missing candles
    have no row. A visible event following an unavailable interior row is refused:
    reconstruct the causal snapshot upstream instead of filling or skipping it here.
    """

    log_close: np.ndarray
    event_ns: np.ndarray
    available_ns: np.ndarray

    def returns(self, asof_ns, *, last_event_ns=None, strict=False):
        close = np.asarray(self.log_close)
        if close.ndim != 1:
            raise ValueError("GARCH history needs a vector of log closes")
        event = ns_vector(self.event_ns, len(close))
        available = ns_vector(self.available_ns, len(close))
        if (event[1:] <= event[:-1]).any() or (available < event).any():
            raise ValueError("GARCH close events must be increasing and available no earlier than close")
        cutoff = timestamp(asof_ns)
        known = available < cutoff if strict else available <= cutoff
        indices = np.flatnonzero(known)
        if not len(indices):
            raise ValueError("GARCH has no visible history at this as-of")
        end = int(indices[-1]) + 1
        if len(indices) != end:
            raise ValueError("GARCH needs the complete visible input vintage, without unreleased interior rows")
        if last_event_ns is not None and event[end - 1] != timestamp(last_event_ns):
            raise ValueError("GARCH forecast anchor is not the latest visible event")
        visible = np.asarray(close[:end], dtype=np.float64)
        if not np.isfinite(visible).all():
            raise ValueError("GARCH needs finite visible log closes")
        return np.diff(visible)


def _filter(resid, omega, alpha, beta, initial):
    if not len(resid):
        return np.empty(0)
    out = np.empty(len(resid))
    out[0] = initial
    if len(resid) > 1:
        out[1:] = lfilter([1.], [1., -beta], omega + alpha * resid[:-1] ** 2,
                         zi=[beta * initial])[0]
    return out


@dataclass(frozen=True)
class GARCHParameters:
    mean: float
    omega: float
    alpha: float
    beta: float
    df: float

    def __post_init__(self):
        if (not all(isfinite(x) for x in (self.mean, self.omega, self.alpha, self.beta, self.df))
                or self.omega <= 0. or self.alpha < 0. or self.beta < 0.
                or self.alpha + self.beta >= 1. or self.df <= 2.):
            raise ValueError("need finite stationary GARCH(1,1), omega > 0, df > 2")

    @property
    def unconditional_variance(self):
        return self.omega / (1. - self.alpha - self.beta)

    def update(self, variance, residual):
        return self.omega + self.alpha * residual ** 2 + self.beta * variance


@dataclass(frozen=True)
class GARCHState:
    asof_ns: int
    last_event_ns: int
    next_variance: float


@dataclass(frozen=True)
class PathPlan:
    """The caller freezes path size and scramble seed before evaluating the campaign."""

    power: int
    scramble_seed: int
    max_path_draws: int = 1_048_576

    def __post_init__(self):
        if (type(self.power) is not int or not 1 <= self.power <= 14
                or type(self.scramble_seed) is not int or not 0 <= self.scramble_seed < (1 << 64)
                or type(self.max_path_draws) is not int or self.max_path_draws < 1):
            raise ValueError("invalid Sobol path count, seed or work budget")


@dataclass(frozen=True)
class FittedGARCHt:
    parameters: GARCHParameters
    fit_end_ns: int
    n_train: int
    fit_mean_nll: float
    optimizer_iterations: int

    def state_at(self, history: ReturnHistory, *, asof_ns, last_event_ns):
        asof = timestamp(asof_ns)
        event = timestamp(last_event_ns)
        if asof < self.fit_end_ns:
            raise ValueError("GARCH forecast precedes frozen fit boundary")
        returns = history.returns(asof, last_event_ns=event)
        p = self.parameters
        variance = p.unconditional_variance
        if len(returns):
            resid = returns - p.mean
            filtered = _filter(resid, p.omega, p.alpha, p.beta, variance)
            variance = float(p.update(filtered[-1], resid[-1]))
        if not isfinite(variance) or variance <= 0.:
            raise NumericalRefusal("invalid GARCH variance after filtering the visible vintage")
        return GARCHState(asof, event, variance)

    def forecast(self, state: GARCHState, *, delay, horizon, paths=None, crps_budget=CRPSBudget()):
        if state.asof_ns < self.fit_end_ns or state.last_event_ns > state.asof_ns:
            raise ValueError("invalid GARCH forecast anchor")
        return forecast(self.parameters, state.next_variance, delay=delay, horizon=horizon,
                        paths=paths, crps_budget=crps_budget)


def fit_garch_t(history: ReturnHistory, *, fit_end_ns, min_returns=100, max_iter=180) -> FittedGARCHt:
    """MLE using only closes known strictly before the requested training boundary.

    Optimize in sample-standard-deviation units, then convert the fitted mean and
    variance intercept back to log-return units. Two deterministic starts.
    """
    cutoff = timestamp(fit_end_ns)
    if type(min_returns) is not int or min_returns < 2 or type(max_iter) is not int or max_iter < 1:
        raise ValueError("invalid GARCH fit row or iteration budget")
    returns = history.returns(cutoff, strict=True)
    if len(returns) < min_returns:
        raise ValueError(f"GARCH needs at least {min_returns} mature training returns")
    scale = float(np.std(returns))
    if not isfinite(scale) or scale <= 0.:
        raise ValueError("GARCH requires nonconstant training returns")
    center = float(np.mean(returns))
    normalized = (returns - center) / scale

    def loss(theta):
        mu, log_variance, persistence, arch_fraction, df = theta
        base = np.exp(log_variance)
        alpha = persistence * arch_fraction
        beta = persistence - alpha
        resid = normalized - mu
        variance = _filter(resid, (1. - persistence) * base, alpha, beta, base)
        scale2 = variance * (df - 2.) / df
        log_pdf = (-0.5 * np.log(df * scale2) - betaln(0.5, df / 2.)
                   - 0.5 * (df + 1.) * np.log1p(resid ** 2 / (df * scale2)))
        return -float(np.mean(log_pdf))

    bounds = ((-5., 5.), (-8., 8.), (0., 0.999), (0., 1.), (2.1, 80.))
    fits = [minimize(loss, init, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": max_iter, "ftol": 1e-11})
            for init in ((0., 0., 0.96, 0.08, 7.), (0., 0., 0.7, 0.25, 15.))]
    passed = [fit for fit in fits if fit.success and isfinite(fit.fun)]
    if not passed:
        raise NumericalRefusal(f"GARCH MLE did not converge: {[str(fit.message) for fit in fits]}")
    best = min(passed, key=lambda fit: fit.fun)
    mu, log_variance, persistence, fraction, df = (float(v) for v in best.x)
    alpha = persistence * fraction
    fitted = GARCHParameters(center + scale * mu,
                             (1. - persistence) * np.exp(log_variance) * scale ** 2,
                             alpha, persistence - alpha, df)
    return FittedGARCHt(fitted, cutoff, len(returns), float(best.fun + log(scale)),
                        int(best.nit))


def forecast(p: GARCHParameters, next_variance, *, delay, horizon, paths=None,
             crps_budget=CRPSBudget()) -> StudentTMixture:
    """Rao–Blackwellized path law for log C[k+d+h] - log C[k+d].

    Simulate d+h-1 innovations. The first d update volatility but are outside
    the label. Integrate the last conditional t innovation analytically.
    """
    delay, horizon = query(delay, horizon)
    next_variance = float(next_variance)
    if not isfinite(next_variance) or next_variance <= 0.:
        raise ValueError("GARCH needs positive finite next-bar conditional variance")
    unit_scale = sqrt((p.df - 2.) / p.df)
    steps = delay + horizon - 1
    if not steps:
        return StudentTMixture([1.], [p.mean], [sqrt(next_variance) * unit_scale],
                               p.df, budget=crps_budget)
    if not isinstance(paths, PathPlan):
        raise ValueError("multi-step GARCH requires a predeclared Sobol PathPlan")
    count = 1 << paths.power
    if steps * count > paths.max_path_draws or steps > qmc.Sobol.MAXDIM:
        raise NumericalRefusal("GARCH Sobol path draw budget exceeded")
    points = qmc.Sobol(d=steps, scramble=True,
                       rng=np.random.default_rng(paths.scramble_seed)).random_base2(paths.power)
    if (points <= 0.).any() or (points >= 1.).any():
        raise NumericalRefusal("an exact endpoint occurred in the GARCH Sobol paths")
    innovations = stdtrit(p.df, points) * unit_scale
    variance = np.full(count, next_variance)
    loc = np.full(count, horizon * p.mean)
    for step in range(steps):
        residual = np.sqrt(variance) * innovations[:, step]
        if step >= delay:
            loc += residual
        variance = p.update(variance, residual)
    if not np.isfinite(loc).all() or not np.isfinite(variance).all() or (variance <= 0.).any():
        raise NumericalRefusal("invalid GARCH path state within budget")
    return StudentTMixture(np.full(count, 1. / count), loc, np.sqrt(variance) * unit_scale,
                           p.df, budget=crps_budget,
                           path_approximations=[PathApproximation(count, steps, paths.scramble_seed, delay, horizon)])
