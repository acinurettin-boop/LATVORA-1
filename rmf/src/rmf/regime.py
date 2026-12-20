"""Causal regime state and regime-conditional (Mondrian) calibration.

Everything is a forward filter (as-of; no smoother): a value at bar t reads bars <= t only.

- ``bocpd``: Bayesian online change-point detection (Adams & MacKay 2007) with a Normal-Gamma model; returns
  P(run length <= L) per bar (a "recent change" probability).
- ``jump_ratio``: (RV - BV) / RV over a trailing window (Barndorff-Nielsen & Shephard bipower variation).
- ``absorption_ratio``: share of cross-sectional variance in the first k eigenvectors of a trailing window
  (Kritzman et al. 2011; rises in crises).
- ``regime_probs``: soft (calm, transition, crisis) weights from a trailing-volatility percentile and the change
  probability.
- ``fit_regime_scales`` / ``apply_regime_scale``: one sigma multiplier per regime stratum, empirical-Bayes shrunk to
  the global multiplier by n / (n + n0) (thin crisis strata borrow strength); the live multiplier is the
  probability-weighted log-mix, so it moves smoothly between regimes.
- ``mix_pit_maps``: convex combination of increasing PIT maps (still a valid increasing map).
"""
from __future__ import annotations

import math

import numpy as np


def bocpd(x, hazard: float = 1 / 250, short: int = 10, mu0: float = 0.0, kappa0: float = 1.0, a0: float = 1.0,
          b0: float = 1.0, max_run: int = 500) -> np.ndarray:
    from scipy.special import gammaln
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros(len(x))
    r = np.array([1.0])
    mu, kap, a, b = np.array([mu0]), np.array([kappa0]), np.array([a0]), np.array([b0])
    for t, xt in enumerate(x):
        if not np.isfinite(xt):
            out[t] = out[t - 1] if t else 0.0
            continue
        scale2 = b * (kap + 1) / (a * kap)
        nu = 2 * a
        z = (xt - mu) ** 2 / (nu * scale2)
        logp = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * math.pi * scale2)
                - (nu + 1) / 2 * np.log1p(z))
        pred = np.exp(logp - logp.max())
        grow = r * pred * (1 - hazard)
        cp = (r * pred * hazard).sum()
        r = np.append(cp, grow)
        r /= r.sum()
        mu_n = (kap * mu + xt) / (kap + 1)
        b_n = b + kap * (xt - mu) ** 2 / (2 * (kap + 1))
        mu, kap, a, b = np.append(mu0, mu_n), np.append(kappa0, kap + 1), np.append(a0, a + 0.5), np.append(b0, b_n)
        if len(r) > max_run:
            r, mu, kap, a, b = (v[:max_run] for v in (r, mu, kap, a, b))
            r /= r.sum()
        out[t] = r[:short].sum()
    return out


def jump_ratio(r, window: int = 48) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    out = np.full(len(r), np.nan)
    if window < 2:
        raise ValueError("bipower variation needs at least two returns")
    for t in range(window - 1, len(r)):
        w = r[t - window + 1:t + 1]
        if not np.isfinite(w).all():
            continue
        rv = float((w * w).sum())
        bv = float((math.pi / 2) * (window / (window - 1)) * (np.abs(w[1:]) * np.abs(w[:-1])).sum())
        out[t] = max(0.0, (rv - bv) / rv) if rv > 0 else 0.0
    return out


def absorption_ratio(R, window: int = 60, k: int = 1) -> np.ndarray:
    """R [T, N] returns; share of variance in the top ``k`` eigenvectors of each trailing ``window``."""
    R = np.asarray(R, dtype=np.float64)
    out = np.full(len(R), np.nan)
    if window < 2 or k < 1:
        raise ValueError("need at least two rows and one eigenvalue")
    for t in range(window - 1, len(R)):
        w = R[t - window + 1:t + 1]
        w = w[:, np.isfinite(w).all(0)]
        if w.shape[1] < 2:
            continue
        ev = np.linalg.eigvalsh(np.cov(w, rowvar=False))[::-1]
        out[t] = float(ev[:k].sum() / ev.sum()) if ev.sum() > 0 else np.nan
    return out


def regime_probs(vol_pct, change_prob, *, calm: float = 0.4, crisis: float = 0.85, temp: float = 0.08) -> np.ndarray:
    """Soft (calm, transition, crisis) from the trailing-volatility percentile in [0, 1] and P(recent change)."""
    v = np.asarray(vol_pct, dtype=np.float64)
    c = np.asarray(change_prob, dtype=np.float64)
    s_crisis = 1 / (1 + np.exp(-(v - crisis) / temp))
    s_calm = 1 / (1 + np.exp((v - calm) / temp)) * (1 - c)
    s_tr = np.clip(1 - s_crisis - s_calm, 0.0, None) + c * (1 - s_crisis)
    p = np.stack((s_calm, s_tr, s_crisis), -1)
    return p / p.sum(-1, keepdims=True)


def _validate_rows(y, p, n0):
    if (y.ndim != 1 or p.ndim != 2 or p.shape[0] != len(y) or not p.shape[1]
            or not np.isfinite(y).all() or not np.isfinite(p).all() or (p < 0).any()
            or not np.isfinite(n0) or n0 < 0):
        raise ValueError("invalid regime calibration sample or prior")


def fit_regime_scales(z, regime_p, *, n0: float = 200.0) -> dict:
    """Sigma multipliers per regime: c_r^2 = weighted mean z^2, shrunk in log to the global by n_r / (n_r + n0)."""
    z = np.asarray(z, dtype=np.float64)
    P = np.asarray(regime_p, dtype=np.float64)
    _validate_rows(z, P, n0)
    g = math.log(max(float(np.mean(z * z)), 1e-12)) / 2 if len(z) else 0.
    out = {"global": math.exp(g), "regimes": []}
    for r in range(P.shape[1]):
        w = P[:, r]
        n = float(w.sum())
        lc = math.log(max(float((w * z * z).sum() / max(n, 1e-12)), 1e-12)) / 2 if n > 0 else g
        k = n / (n + n0) if n else 0.
        out["regimes"].append({"n_eff": n, "shrink": k, "scale": math.exp(k * lc + (1 - k) * g)})
    return out


def apply_regime_scale(fit: dict, regime_p) -> np.ndarray:
    P = np.asarray(regime_p, dtype=np.float64)
    logs = np.log([r["scale"] for r in fit["regimes"]])
    return np.exp(P @ logs)


def mix_pit_maps(maps, weights, u):
    """maps: callables u -> G_r(u) (increasing); weights [..., R] summing to 1."""
    w = np.asarray(weights, dtype=np.float64)
    return sum(w[..., r] * np.asarray(m(u)) for r, m in enumerate(maps))


def fit_regime_pit_maps(u, regime_p, *, bins: int = 20, n0: float = 200.0) -> dict:
    """Soft regime-conditioned (Mondrian) PIT recalibration fitted on matured calibration rows: per regime r the
    soft-count histogram of the PITs (weights pi_r) shrunk to the global one by kappa_r = n_r / (n_r + n0); each map
    G_r is the piecewise-linear CDF of its histogram (strictly increasing: +1 pseudo-count per bin)."""
    u = np.asarray(u, dtype=np.float64)
    p = np.asarray(regime_p, dtype=np.float64)
    _validate_rows(u, p, n0)
    u = np.clip(u, 0.0, 1.0)
    if bins < 1:
        raise ValueError("bins must be positive")
    if not len(u):
        x = np.linspace(0., 1., bins + 1)
        return {"x": x, "y": np.tile(x, (p.shape[1], 1)), "kappa": [0.] * p.shape[1]}
    idx = np.minimum((u * bins).astype(int), bins - 1)
    glob = np.bincount(idx, minlength=bins).astype(np.float64)
    # Apply the documented +1 count per bin before normalising each histogram.
    glob = (glob + 1.) / (glob.sum() + bins)
    knots_y = []
    kappas = []
    for r in range(p.shape[1]):
        c = np.bincount(idx, weights=p[:, r], minlength=bins)
        n_r = c.sum()
        k = n_r / (n_r + n0) if n_r else 0.
        dens = k * ((c + 1.) / (n_r + bins)) + (1 - k) * glob
        cumulative = np.cumsum(dens)
        knots_y.append(np.r_[0.0, cumulative / cumulative[-1]])
        kappas.append(float(k))
    return {"x": np.linspace(0, 1, bins + 1), "y": np.stack(knots_y), "kappa": kappas}


def apply_regime_pit_maps(layer: dict, u, regime_p):
    """G_t(u) = sum_r pi_{t,r} G_r(u): a convex mix of increasing maps is increasing (a valid PIT transport)."""
    maps = [(lambda yy: (lambda v: np.interp(v, layer["x"], yy)))(y) for y in layer["y"]]
    return mix_pit_maps(maps, regime_p, np.asarray(u, dtype=np.float64))
