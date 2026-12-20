"""Fast CRPS paths (opt-in library; the default training loss stays ``dist.gmm_crps``).

- ``gmm_crps_triu``: the closed-form GMM CRPS with the pair term over the upper triangle only (K(K-1)/2 pairs plus the
  diagonal instead of K^2): the same value up to summation order; useful for K >= 8 and the 2K tailguard mixture.
- Spline quantile function (SQF, Gasthaus et al. 2019): a monotone piecewise-linear Q(tau) on knots
  0 = tau_0 < ... < tau_L = 1 (or an inner body [tau_0, tau_L] with GPD tails). ``sqf_crps`` is the exact CRPS
  = int_0^1 2 (1{y < Q(tau)} - tau) (Q(tau) - y) dtau, O(L) per row, no numerical integration, differentiable.
  ``sqf_from_raw`` builds non-decreasing knots from unconstrained head outputs (q_0 + cumsum softplus).
  ``sqf_cdf`` / ``sqf_var_es``: CDF by interpolation; VaR / ES at alpha in closed form (trapezoids are exact).
- GPD tails (Pickands-Balkema-de Haan): ``gpd_tail_quantile`` extends the body below tau_0 / above tau_L with shape
  xi in [0, 0.35]; ``sqf_gpd_crps`` = exact body + closed-form tail integrals.
"""
from __future__ import annotations

import numpy as np
import torch

from . import dist as D


def gmm_crps_triu(logits, mu, sigma, y):
    from .tailrisk import _active_gmm
    active, w, mu, sigma = _active_gmm(logits, mu, sigma)
    if (any(v.dtype not in (torch.float32, torch.float64) for v in (logits, mu, sigma, y))
            or bool(D._crps_wide(active, mu, sigma, y).any())):
        return D.gmm_crps(logits, mu, sigma, y)
    k = mu.shape[-1]
    obs = D._crps_observation_term(logits, mu, sigma, y, _w=w)
    diag = (w * w * D._A(torch.zeros_like(mu), sigma * np.sqrt(2.0))).sum(-1)
    i, j = torch.triu_indices(k, k, 1, device=mu.device)
    s, _ = D._lifted_hypot(sigma[..., i], sigma[..., j])
    off = (w[..., i] * w[..., j] * D._A(mu[..., i] - mu[..., j], s)).sum(-1)
    result = obs - 0.5 * (diag + 2.0 * off)
    if bool((result <= torch.finfo(result.dtype).eps ** .5 * obs).any()):
        return D.gmm_crps(logits, mu, sigma, y)
    return result


def sqf_from_raw(raw, q0=None, *, min_step: float = 1e-6):
    """raw [..., L+1] -> knots q [..., L+1]: q_0 = raw[..., 0] (or q0), increments softplus(raw[..., 1:]) + min_step."""
    base = raw[..., :1] if q0 is None else q0.unsqueeze(-1)
    inc = torch.nn.functional.softplus(raw[..., 1:]) + min_step
    return torch.cat([base, base + torch.cumsum(inc, -1)], -1)


def _seg_integral(a, b, qa, s, y):
    """int_a^b 2 (1{y < Q} - t) (Q - y) dt for Q(t) = qa + s (t - a) on one segment (s >= 0)."""
    e = qa - y - s * a                                              # Q - y = s t + e
    c = torch.where(s > 0, a + (y - qa) / torch.where(s > 0, s, torch.ones_like(s)),
                    torch.where(qa > y, a, b))
    c = torch.minimum(torch.maximum(c, a), b)

    def g(t, ind):
        return ind * (s * t * t + 2 * e * t) - (2.0 / 3.0) * s * t ** 3 - e * t * t

    return (g(c, 0.0) - g(a, 0.0)) + (g(b, 1.0) - g(c, 1.0))


def sqf_crps(tau, q, y):
    """tau [L+1] (0 .. 1, increasing), q [..., L+1] non-decreasing, y [...] -> CRPS [...] (exact)."""
    tau = torch.as_tensor(tau, dtype=q.dtype, device=q.device)
    a, b = tau[:-1], tau[1:]
    qa, qb = q[..., :-1], q[..., 1:]
    s = (qb - qa) / (b - a)
    return _seg_integral(a, b, qa, s, y.unsqueeze(-1)).sum(-1)


def sqf_cdf(tau, q, x, *, xi_lo=0., xi_hi=0.):
    """Right-continuous inverse of the linear body and the two matched GPD tails."""
    tau, q, x = (np.asarray(v, dtype=np.float64) for v in (tau, q, x))
    if (tau.ndim != 1 or len(tau) < 2 or q.ndim < 1 or q.shape[-1] != len(tau)
            or not np.isfinite(tau).all() or tau[0] < 0 or tau[-1] > 1 or not (np.diff(tau) > 0).all()
            or not np.isfinite(q).all() or (np.diff(q, axis=-1) < 0).any()):
        raise ValueError("invalid spline knots")
    shape = np.broadcast_shapes(q.shape[:-1], x.shape, np.shape(xi_lo), np.shape(xi_hi))
    x = np.broadcast_to(x, shape)
    q = np.broadcast_to(q, (*shape, len(tau)))
    if x.size and not any(q.strides[:-1]):
        body = np.interp(x, q.reshape(-1, len(tau))[0], tau)
    else:
        body = np.array([np.interp(v, row, tau)
                         for row, v in zip(q.reshape(-1, len(tau)), x.ravel())]).reshape(shape)

    def tail(mass, slope, distance, xi):
        if mass == 0.:
            return 0.
        width = slope * mass
        xi = np.clip(np.asarray(xi, dtype=float), 0., .35)
        with np.errstate(over="ignore"):
            z = np.maximum(distance, 0.) / np.where(width > 0., width, 1.)
            small = xi < 1.e-9
            k = np.where(small, 1., xi)
            t = np.where(small, z, np.log1p(k*z)/k)
            return np.where(width > 0., mass * np.exp(-t), 0.)

    lo = tail(tau[0], (q[..., 1]-q[..., 0])/(tau[1]-tau[0]), q[..., 0]-x, xi_lo)
    hi = tail(1.-tau[-1], (q[..., -1]-q[..., -2])/(tau[-1]-tau[-2]), x-q[..., -1], xi_hi)
    # A flat final segment puts the remaining mass at the upper endpoint.
    right = (x > q[..., -1]) | ((x == q[..., -1]) & (q[..., -1] == q[..., -2]))
    return np.where(x < q[..., 0], lo, np.where(right, 1.-hi, body))


XI_SMALL = 1e-4


def _boxcox_ratio(log_r, xi):
    """phi(l, xi) = (exp(xi l) - 1) / xi, with its Taylor form l (1 + xi l / 2 + (xi l)^2 / 6) for |xi l| < 1e-4:
    smooth in xi through 0 (d phi / d xi = l^2 / 2 at xi = 0) and free of the r**xi - 1 cancellation."""
    u = xi * log_r
    small = u.abs() < XI_SMALL
    safe = torch.where(small, torch.ones_like(xi), xi)
    return torch.where(small, log_r * (1.0 + 0.5 * u + u * u / 6.0), torch.expm1(u) / safe)


def gpd_tail_quantile(t, t0, q0, scale, xi, *, lower: bool = True):
    """Quantile beyond the body knot (t0, q0): lower tail t < t0, upper tail t > t0 (then t0 = tau_L)."""
    q0 = torch.as_tensor(q0)
    xi = torch.clamp(torch.as_tensor(xi, dtype=q0.dtype, device=q0.device), 0.0, 0.35)
    r = (t0 / t) if lower else ((1 - t0) / (1 - t))
    ex = _boxcox_ratio(torch.log(torch.as_tensor(r, dtype=q0.dtype, device=q0.device)), xi)
    return q0 - scale * ex if lower else q0 + scale * ex


def _tail_slope(tau, q):
    return tau[0] * (q[..., 1] - q[..., 0]) / (tau[1] - tau[0])


def sqf_var_es(tau, q, alpha: float = 0.05, lo_scale=None, lo_xi=None):
    """Lower-tail VaR_alpha and ES_alpha = (1/alpha) int_0^alpha Q(t) dt of the spline + GPD lower tail, exact.

    The GPD tail Q(t) = q_0 - s phi(ln(tau_0 / t), xi) on (0, tau_0) is integrated in closed form (it was dropped
    before: ES started at tau_0, violating ES <= VaR). ``lo_scale`` defaults to the continuity slope
    tau_0 (q_1 - q_0) / (tau_1 - tau_0), ``lo_xi`` to 0 (exponential tail)."""
    tau = torch.as_tensor(tau, dtype=q.dtype, device=q.device)
    s = _tail_slope(tau, q) if lo_scale is None else lo_scale
    xi = torch.zeros_like(q[..., 0]) if lo_xi is None else torch.clamp(lo_xi, 0.0, 0.35)
    t0, q0 = tau[0], q[..., 0]

    def tail_int(a):                                     # int_0^a Q(t) dt, a <= tau_0
        ell = torch.log(t0 / a)
        small = xi.abs() < XI_SMALL
        xs = torch.where(small, torch.ones_like(xi), xi)
        psi = torch.where(small, 1.0 + ell + xi * (1.0 + ell + 0.5 * ell * ell),
                          (torch.exp(xi * ell) / (1.0 - xi) - 1.0) / xs)
        return a * q0 - s * a * psi

    if float(alpha) <= float(t0):
        al = torch.as_tensor(float(alpha), dtype=q.dtype, device=q.device)
        var = q0 - s * _boxcox_ratio(torch.log(t0 / al), xi)
        return var, tail_int(al) / al
    al = torch.as_tensor(alpha, dtype=q.dtype, device=q.device)
    idx = torch.searchsorted(tau, al.reshape(1)).clamp(1, len(tau) - 1)[0]
    ta, tb = tau[idx - 1], tau[idx]
    v = q[..., idx - 1] + (q[..., idx] - q[..., idx - 1]) * (al - ta) / (tb - ta)
    full = ((q[..., 1:idx] + q[..., :idx - 1]) * 0.5 * (tau[1:idx] - tau[:idx - 1])).sum(-1)
    part = 0.5 * (q[..., idx - 1] + v) * (al - ta)
    # a grid starting at tau_0 = 0 has no GPD tail: its integral is 0 (tail_int(0) is 0 * log(0 / 0) = NaN)
    tail = tail_int(t0) if float(t0) > 0.0 else torch.zeros_like(q0)
    return v, (tail + full + part) / al


def _gpd_tail_crps(t0, q0, y, scale, xi):
    """2 int_0^t0 (1{y < Q(t)} - t)(Q(t) - y) dt for Q(t) = q0 - scale phi(ln(t0 / t), xi), closed form (float64).

    With d = (q0-y)+, the crossing is t* = t0 exp(-L).
    Integrating the positive part by parts gives
        int (Q-y)+ dt = t0 [d - s (1-exp(-(1-xi)L))/(1-xi)].
    This removes the difference of two terms proportional to 1/xi and
    keeps the derivative at xi=0 without approximating the integral.
    """
    dt, dev = y.dtype, y.device
    # DirectML has no float64: evaluate the tail on the CPU there (autograd follows the device move)
    work = torch.device("cpu") if dev.type == "privateuseone" else dev
    # Do not stage Python floats in the default (usually float32) dtype.
    q0, y, s, xi = (v.to(device=work, dtype=torch.float64) if torch.is_tensor(v)
                    else torch.as_tensor(v, device=work, dtype=torch.float64) for v in (q0, y, scale, xi))
    t0 = float(t0)
    s = s.clamp_min(1e-12)
    xi = xi.clamp(0.0, 0.35)
    d = (q0 - y).clamp_min(0.0)
    # Only the crossing needs k. At k>=1e40 the exponential below is
    # <1e-73 even for xi=.35. Keep d unbounded in the linear term.
    k = torch.minimum(d, s * 1.e40) / s
    u = xi * k
    small = u.abs() < XI_SMALL
    v = torch.where(small, u, 0.)
    series = k * (1. + v * (-.5 + v * (1. / 3. - .25 * v)))
    L = torch.where(small, series, torch.log1p(u) / torch.where(small, 1., xi))
    positive = d + s * (torch.expm1(-(1. - xi) * L) / (1. - xi))
    out = ((y - q0) * t0 + s * (t0 / (2. - xi))) * t0 + (2. * t0) * positive
    return out.to(device=dev, dtype=dt)


def sqf_gpd_crps(tau, q, y, lo_scale, lo_xi, hi_scale, hi_xi):
    """Body [tau_0, tau_L] exact (O(L)) + GPD tails on [0, tau_0] and [tau_L, 1] in closed form (no quadrature: the
    16-node Gauss-Legendre rule it replaces had stepped xi gradients at the t^-xi singularity and the kink Q = y)."""
    tau_t = torch.as_tensor(tau, dtype=q.dtype, device=q.device)
    body = sqf_crps(tau_t, q, y)
    lo = _gpd_tail_crps(float(tau_t[0]), q[..., 0], y, lo_scale, lo_xi)
    hi = _gpd_tail_crps(1.0 - float(tau_t[-1]), -q[..., -1], -y, hi_scale, hi_xi)    # mirror: t -> 1 - t, Q -> -Q
    return body + lo + hi
