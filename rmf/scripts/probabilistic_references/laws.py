"""Continuous predictive laws in actual log-return units."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from typing import Protocol

import numpy as np
from scipy.integrate import quad
from scipy.special import betaln, logsumexp, stdtr

from rmf import dist


class NumericalRefusal(RuntimeError):
    """A law or a requested score exceeded the declared numerical budget."""


class Law(Protocol):
    def cdf(self, x): ...
    def sf(self, x): ...
    def logpdf(self, x): ...
    def crps(self, y: float) -> float: ...


def _components(weights, loc, scale):
    arrays = [np.array(value, dtype=np.float64, copy=True) for value in (weights, loc, scale)]
    w, mu, sigma = arrays
    if (w.ndim != 1 or not w.size or mu.shape != w.shape or sigma.shape != w.shape
            or not all(np.isfinite(a).all() for a in arrays)
            or (w <= 0).any() or (sigma <= 0).any()
            or not np.isclose(w.sum(), 1.0, rtol=0., atol=1e-8)):
        raise ValueError("mixture requires finite aligned vectors, positive scales and weights summing to 1")
    w /= w.sum()
    for array in arrays:
        array.setflags(write=False)
    return w, mu, sigma


def _observation(y):
    y = float(y)
    if not isfinite(y):
        raise ValueError("CRPS needs one finite observation")
    return y


def _pool_components(laws):
    if not laws:
        raise ValueError("prediction pool needs at least one law")
    return (np.concatenate([m.weights / len(laws) for m in laws]),
            np.concatenate([m.loc for m in laws]),
            np.concatenate([m.scale for m in laws]))


class GaussianMixture:
    """One law using the native float64 Gaussian kernels and analytic CRPS."""

    def __init__(self, weights, loc, scale):
        self.weights, self.loc, self.scale = _components(weights, loc, scale)
        self.logits = np.log(self.weights)
        self.logits.setflags(write=False)

    @classmethod
    def union(cls, laws):
        return cls(*_pool_components(tuple(laws)))

    def cdf(self, x):
        return dist.gmm_cdf_np(self.logits, self.loc, self.scale, x)

    def sf(self, x):
        return dist.gmm_prob_above_np(self.logits, self.loc, self.scale, x)

    def logpdf(self, x):
        return dist.gmm_logpdf_np(self.logits, self.loc, self.scale, x)

    def crps(self, y):
        return float(dist.gmm_crps_np(self.logits, self.loc, self.scale, _observation(y)))


@dataclass(frozen=True)
class CRPSResult:
    method: str
    value: float
    estimated_quadrature_error: float
    omitted_tail_bound: float
    cdf_evaluations: int


@dataclass(frozen=True)
class CRPSBudget:
    """Absolute tolerance is in actual log returns. Work limits count scalar component CDF evaluations."""

    abs_tol: float = 1e-9
    rel_tol: float = 1e-7
    max_component_evaluations: int = 8_000_000
    max_subintervals: int = 160

    def __post_init__(self):
        if (not isfinite(self.abs_tol) or self.abs_tol <= 0
                or not isfinite(self.rel_tol) or self.rel_tol < 0
                or type(self.max_component_evaluations) is not int or self.max_component_evaluations < 1
                or type(self.max_subintervals) is not int or self.max_subintervals < 2):
            raise ValueError("invalid CRPS work or error budget")


@dataclass(frozen=True)
class PathApproximation:
    paths: int
    prefix_steps: int
    scramble_seed: int
    delay: int
    horizon: int


class StudentTMixture:
    """Finite mixture of location/scale t densities with finite log-return variance.

    No arithmetic exp-return moment is exposed. The CRPS diagnostics concern this
    finite law only. They do not certify accuracy of a simulated GARCH path law.
    """

    def __init__(self, weights, loc, scale, df, *, budget=CRPSBudget(), path_approximations=()):
        self.weights, self.loc, self.scale = _components(weights, loc, scale)
        nu = np.asarray(df, dtype=np.float64)
        if nu.ndim == 0:
            nu = np.full(len(self.weights), nu)
        if nu.shape != self.weights.shape or not np.isfinite(nu).all() or (nu <= 2.).any():
            raise ValueError("Student t degrees of freedom must be finite, aligned and > 2")
        self.df = np.array(nu, copy=True)
        self.df.setflags(write=False)
        self.budget = budget
        self.path_approximations = tuple(path_approximations)
        self._log_w = np.log(self.weights)
        self._log_std_norm = -0.5 * np.log(self.df) - betaln(0.5, self.df / 2.)
        # One-sided t tail bound: T_nu(-z) <= c_nu * nu^((nu-1)/2) * z^(-nu).
        self._log_tail_factor = self._log_std_norm + (self.df - 1.) / 2. * np.log(self.df)

    @classmethod
    def union(cls, laws):
        laws = tuple(laws)
        params = _pool_components(laws)
        budget = CRPSBudget(
            abs_tol=min(m.budget.abs_tol for m in laws),
            rel_tol=min(m.budget.rel_tol for m in laws),
            max_component_evaluations=min(m.budget.max_component_evaluations for m in laws),
            max_subintervals=min(m.budget.max_subintervals for m in laws),
        )
        return cls(*params, np.concatenate([m.df for m in laws]), budget=budget,
                   path_approximations=[path for m in laws for path in m.path_approximations])

    def _z(self, x):
        return (np.asarray(x, dtype=np.float64)[..., None] - self.loc) / self.scale

    def cdf(self, x):
        return stdtr(self.df, self._z(x)) @ self.weights

    def sf(self, x):
        return stdtr(self.df, -self._z(x)) @ self.weights

    def logpdf(self, x):
        z = self._z(x)
        log_kernel = np.logaddexp(0., 2. * np.log(np.abs(z), where=z != 0.,
                                                   out=np.full_like(z, -np.inf)) - np.log(self.df))
        return logsumexp(self._log_w + self._log_std_norm - np.log(self.scale)
                         - 0.5 * (self.df + 1.) * log_kernel, axis=-1)

    def crps(self, y):
        return self.crps_result(y).value

    def _analytic_crps(self, y):
        # Jordan, Krüger and Lerch (2019), scoringRules appendix for Student t.
        nu, mu, sigma = float(self.df[0]), float(self.loc[0]), float(self.scale[0])
        z = abs((y - mu) / sigma)
        beta_term = (2. * np.sqrt(nu) / (nu - 1.)
                     * np.exp(betaln(0.5, nu - 0.5) - 2. * betaln(0.5, nu / 2.)))
        log_kernel = np.logaddexp(0., 2. * log(z) - log(nu)) if z else 0.
        density_term = (2. * nu / (nu - 1.)
                        * np.exp(self._log_std_norm[0] - 0.5 * (nu - 1.) * log_kernel))
        value = sigma * (z * (1. - 2. * stdtr(nu, -z)) + density_term - beta_term)
        if not isfinite(value) or value < 0:
            raise NumericalRefusal("non-finite or negative analytic Student t CRPS")
        return CRPSResult("analytic_student_t", float(value), 0., 0., 0)

    def _omitted_tail(self, distances):
        # Jensen bounds the squared mixture tail by the weighted component tails squared.
        # Integrate each polynomial envelope from its positive starting distance to infinity.
        v = (2. * self._log_tail_factor + 2. * self.df * np.log(self.scale)
             + (1. - 2. * self.df) * np.log(distances) - np.log(2. * self.df - 1.))
        return float(np.exp(logsumexp(self._log_w + v)))

    def crps_result(self, y, *, budget=None):
        y = _observation(y)
        if len(self.weights) == 1:
            return self._analytic_crps(y)
        budget = self.budget if budget is None else budget
        radius = float(np.max(self.scale)) * 2.
        center_low, center_high = min(y, self.loc.min()), max(y, self.loc.max())
        for _ in range(32):
            lo, hi = center_low - radius, center_high + radius
            if not isfinite(lo) or not isfinite(hi) or not (lo < center_low <= center_high < hi):
                raise NumericalRefusal("cannot establish finite Student t CRPS bounds")
            tail = self._omitted_tail(self.loc - lo) + self._omitted_tail(hi - self.loc)
            if tail <= budget.abs_tol / 4.:
                break
            radius *= 2.
        else:
            raise NumericalRefusal("Student t CRPS tail bound exceeded tolerance")

        # Separate known centers and scale shoulders so broad tails do not hide sharp modes.
        offsets = (-4., -1., 0., 1., 4.)
        if len(self.weights) <= 24:
            shoulders = np.concatenate([self.loc + k * self.scale for k in offsets])
        else:
            probabilities = np.array([0., 0.25, 0.5, 0.75, 1.])
            shoulders = np.concatenate([np.quantile(self.loc + k * self.scale, probabilities)
                                        for k in offsets])
            # Retain the narrowest and largest components even if a coarse
            # quantile grid misses their centers. QUADPACK still gives an estimate.
            important = np.unique(np.r_[np.argmin(self.scale), np.argmax(self.weights)])
            shoulders = np.r_[shoulders, self.loc[important],
                              self.loc[important] - self.scale[important],
                              self.loc[important] + self.scale[important]]
        shoulders = np.unique(shoulders)
        term_count = 0

        def integral(fn, low, high):
            def integrand(x):
                nonlocal term_count
                term_count += len(self.weights)
                if term_count > budget.max_component_evaluations:
                    raise NumericalRefusal("Student t CRPS component-evaluation budget exceeded")
                return float(fn(x)) ** 2

            points = shoulders[(low < shoulders) & (shoulders < high)]
            if len(points) >= budget.max_subintervals:
                raise NumericalRefusal("Student t CRPS subdivision budget exceeded")
            result = quad(integrand, low, high, points=points, limit=budget.max_subintervals,
                          epsabs=budget.abs_tol / 8., epsrel=budget.rel_tol / 8., full_output=1)
            if len(result) != 3:
                raise NumericalRefusal(f"Student t CRPS quadrature: {result[3]}")
            return result[0], result[1]

        left, left_error = integral(self.cdf, lo, y)
        right, right_error = integral(self.sf, y, hi)
        value = left + right
        error = left_error + right_error
        if not isfinite(value) or not isfinite(error) or error + tail > budget.abs_tol + budget.rel_tol * value:
            raise NumericalRefusal("Student t CRPS estimated quadrature error and tail bound exceeded tolerance")
        return CRPSResult("quadrature_estimate", value, error, tail, term_count // len(self.weights))
