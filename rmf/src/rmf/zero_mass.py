"""Zero-inflated predictive law (opt-in research and serving helper; nothing in the default path calls it).

Repeated closes (1m crypto: 17-22 % exact-zero first-horizon returns) are an atom at 0 that a continuous mixture can only
smear. ``ZeroInflatedLaw`` keeps the continuous law ``G`` (a ``PITPool``) for the moving part and adds the atom:

    F(x) = p0 * 1{x >= 0} + (1 - p0) * G(x)

The CRPS is exact: CRPS_F(y) = p0 |y| + (1 - p0) CRPS_G(y) - p0 (1 - p0) CRPS_G(0) (kernel form of the CRPS).
The log score is the mixed one (counting measure at 0, Lebesgue elsewhere): -log p0 on a zero, -log(1-p0) - log g(y) else.
``pit`` is randomized on the atom, so a calibrated law gives uniform PIT values.
"""
from __future__ import annotations

import numpy as np

from .forecast_distribution import PITPool


def zero_mass_rate(y, *, tol: float = 0.0, prior_rate: float = 0.0, prior_rows: float = 20.0) -> float:
    """Shrunk frequency of |y| <= tol (a Beta prior worth ``prior_rows`` rows at ``prior_rate``)."""
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).all() or tol < 0 or not 0.0 <= prior_rate < 1.0 or prior_rows < 0:
        raise ValueError("finite outcomes, tol >= 0, prior_rate in [0, 1) and prior_rows >= 0 required")
    return float((np.count_nonzero(np.abs(y) <= tol) + prior_rows * prior_rate) / (y.size + prior_rows)) if (
        y.size + prior_rows) > 0 else 0.0


class ZeroInflatedLaw:
    def __init__(self, pool: PITPool, p0, *, tol: float = 0.0):
        p0 = np.asarray(p0, dtype=np.float64)
        p0 = np.full(pool.n, float(p0)) if p0.ndim == 0 else p0
        if p0.shape != (pool.n,) or not np.all(np.isfinite(p0) & (p0 >= 0.0) & (p0 < 1.0)) or tol < 0:
            raise ValueError("one zero mass in [0, 1) per row and tol >= 0 required")
        self.pool, self.p0, self.tol, self.n = pool, p0, float(tol), pool.n

    def _zero(self, y):
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (self.n,) or not np.isfinite(y).all():
            raise ValueError("one finite observation per row required")
        return y, np.abs(y) <= self.tol

    def _band(self):
        """``(G(-tol), G(tol), 1 - B)`` per row: with ``tol > 0`` the moving part is ``G`` conditioned on ``|x| > tol``
        (the band of width 2 tol belongs to the atom), so the law integrates to one; ``tol = 0``: ``G`` itself."""
        if self.tol == 0.0:
            z = self.pool.cdf(np.zeros(self.n))
            return z, z, np.ones(self.n)
        lo, hi = self.pool.cdf(np.full(self.n, -self.tol)), self.pool.cdf(np.full(self.n, self.tol))
        return lo, hi, np.maximum(1.0 - (hi - lo), 1e-300)

    def _g_moving(self, x):
        """CDF of the moving part (G outside the band, renormalised; flat inside it)."""
        lo, hi, keep = self._band()
        g = self.pool.cdf(x)
        return np.where(x < -self.tol, g, np.where(x > self.tol, g - (hi - lo), lo)) / keep

    def cdf(self, x):
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), (self.n,))
        return self.p0 * (x >= 0.0) + (1.0 - self.p0) * self._g_moving(x)

    def crps(self, y):
        """Exact for ``tol = 0``; with ``tol > 0`` an outcome in the band is scored as 0 and the moving part's CRPS is
        that of ``G`` (its band mass, small by construction, is not removed from the kernel)."""
        y, zero = self._zero(y)
        y = np.where(zero, 0.0, y)
        p = self.p0
        return p * np.abs(y) + (1.0 - p) * self.pool.crps(y) - p * (1.0 - p) * self.pool.crps(np.zeros(self.n))

    def nll(self, y):
        y, zero = self._zero(y)
        _, _, keep = self._band()
        with np.errstate(divide="ignore"):
            moving = -np.log1p(-self.p0) + self.pool.nll(np.where(zero, 0.0, y)) + np.log(keep)
            return np.where(zero, -np.log(self.p0), moving)

    def pit(self, y, rng=None):
        y, zero = self._zero(y)
        g = self._g_moving(np.where(zero, 0.0, y))
        u = (1.0 - self.p0) * g + self.p0 * (y > 0.0)
        if zero.any():
            v = (rng or np.random.default_rng(0)).random(self.n)
            u = np.where(zero, (1.0 - self.p0) * g + v * self.p0, u)
        return u
