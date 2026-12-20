"""``tail_gpd_splice`` (research tool, opt-in; not part of a served calibration artifact).

A generalised Pareto (GPD) splice of the PIT tails: beyond ``lo`` / ``1 - lo`` a calibrated forecast has tail
exceedances ``e = -log(u / lo)`` (lower) or ``-log((1 - u) / lo)`` (upper) that are Exp(1) = GPD(xi = 0, beta = 1).
:func:`fit_tail_splice` fits ``(xi, beta)`` per tail by probability-weighted moments (Hosking & Wallis 1987) on PITs of
a calibration window together with the observed tail mass; :func:`apply_tail_splice` maps new PITs through the fitted
tail law; the body ``[lo, 1 - lo]`` maps linearly onto ``[m_lo, 1 - m_hi]`` (the observed tail masses), so the map is
monotone and continuous, and the identity for a calibrated forecast (``m = lo``, ``xi = 0``, ``beta = 1``).  Pair it
with :func:`rmf.signal_significance.tail_calibration` (Allen et al. 2025) to judge the tails before and after.
"""
from __future__ import annotations

import numpy as np

XI_MAX = 0.5


def _gpd_pwm(e: np.ndarray) -> tuple[float, float]:
    e = np.sort(np.asarray(e, dtype=np.float64))
    n = e.size
    b0 = e.mean()
    b1 = float(np.sum(e * (np.arange(n) / max(n - 1, 1)))) / n
    den = max(2.0 * b1 - b0, 1e-12)                  # Hosking & Wallis with a1 = b0 - b1 (exponential: b1 = 3 b0 / 4)
    xi = float(np.clip(2.0 - b0 / den, -XI_MAX, XI_MAX))
    beta = float(max(2.0 * b0 * (b0 - b1) / den, 1e-6))
    return xi, beta


def _gpd_sf(e, xi: float, beta: float):
    e = np.maximum(np.asarray(e, dtype=np.float64), 0.0)
    if abs(xi) < 1e-9:
        return np.exp(-e / beta)
    base = np.maximum(1.0 + xi * e / beta, 0.0)
    return np.where(base > 0, base ** (-1.0 / xi), 0.0)


def fit_tail_splice(pit, *, lo: float = 0.05, min_exceed: int = 30) -> dict:
    u = np.asarray(pit, dtype=np.float64)
    u = u[np.isfinite(u)]
    if not 0.0 < lo < 0.5:
        raise ValueError("lo must be in (0, 0.5)")
    out = {"lo": float(lo), "n": int(u.size)}
    for name, tail in (("lower", u[u < lo] / lo), ("upper", (1.0 - u[u > 1.0 - lo]) / lo)):
        if tail.size < min_exceed:
            out[name] = None
            continue
        xi, beta = _gpd_pwm(-np.log(np.clip(tail, 1e-300, 1.0)))
        out[name] = {"xi": xi, "beta": beta, "mass": float(tail.size / max(u.size, 1)), "n": int(tail.size)}
    return out


def apply_tail_splice(pit, fit: dict) -> np.ndarray:
    u0 = np.asarray(pit, dtype=np.float64)
    u = u0.copy()
    lo = float(fit["lo"])
    m = {k: (fit[k]["mass"] if fit.get(k) else lo) for k in ("lower", "upper")}
    # When only one tail is supported its empirical mass can exceed 1-lo.
    # Reserve at most the remaining mass for the unfitted tail.
    for name, opposite in (("lower", "upper"), ("upper", "lower")):
        if fit.get(name) is None:
            m[name] = min(m[name], 1.0 - m[opposite])
    body = (u0 >= lo) & (u0 <= 1.0 - lo)
    u[body] = m["lower"] + (u0[body] - lo) * (1.0 - m["lower"] - m["upper"]) / (1.0 - 2.0 * lo)
    for name in ("lower", "upper"):
        p = fit.get(name)
        sel = (u0 < lo) if name == "lower" else (u0 > 1.0 - lo)
        v = u0[sel] if name == "lower" else 1.0 - u0[sel]
        if p:
            # P(U <= u) = mass * P(E >= e) under the fitted exceedance law, e = -log(v / lo)
            e = -np.log(np.clip(v / lo, 1e-300, 1.0))
            mapped = np.clip(p["mass"] * _gpd_sf(e, p["xi"], p["beta"]), 0.0, p["mass"])
        else:
            mapped = v * m[name] / lo
        mapped = np.where(v == 0., 0., mapped)  # the PIT transform fixes both endpoints
        u[sel] = mapped if name == "lower" else 1.0 - mapped
    return u
