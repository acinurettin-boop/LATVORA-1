"""Ensembles of Gaussian mixtures: uncertainty decomposition, CRPS-optimal convex stacking and online weights.

Members m = 1..M give mixtures (w_m [n, K_m], mu_m, sigma_m) on the same rows (numpy; ragged K allowed).

- ``decompose``: law of total variance with member weights pi: aleatoric = sum pi_m Var_m, epistemic (moment) =
  sum pi_m (mean_m - mean)^2, and the distributional disagreement
  1/2 sum_{m,l} pi_m pi_l int (F_m - F_l)^2 dx = sum_{m,l} pi_m pi_l (E|X_m - X_l| - (E|X_m - X_m'| + E|X_l - X_l'|)/2) / 2,
  exact for Gaussian mixtures and independent of the outcome (available at issue time).
- ``crps_stack``: CRPS(sum_m p_m F_m, y) = sum_m p_m E|X_m - y| - 1/2 sum_{m,l} p_m p_l E|X_m - X_l|: convex in p on
  the simplex (the pair matrix is conditionally negative definite); solved by projected gradient with a ridge to a
  prior weight (equal by default).
- ``Hedge``: exponentially weighted online weights from matured CRPS (Bernstein-free Hedge; eta * cumulative loss).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr


def _A(d, s):
    """E|N(d, s^2)| = s * 2 phi(d/s) + d (2 Phi(d/s) - 1)."""
    d, s = np.asarray(d, dtype=np.float64), np.asarray(s, dtype=np.float64)
    pos = s > 0
    ss = np.where(pos, s, 1.0)
    t = d / ss
    a = ss * 2.0 * np.exp(-0.5 * t * t) / math.sqrt(2 * math.pi) + d * (2.0 * ndtr(t) - 1.0)
    return np.where(pos, a, np.abs(d))          # s = 0: a point mass, E|d| = |d| (no 0 / 0)


def _pair(wa, ma, sa, wb, mb, sb):
    """Row-wise E|Xa - Xb| for independent mixtures a, b: [n]."""
    d = ma[:, :, None] - mb[:, None, :]
    s = np.sqrt(sa[:, :, None] ** 2 + sb[:, None, :] ** 2)
    return (wa[:, :, None] * wb[:, None, :] * _A(d, s)).sum((1, 2))


def _abs_y(w, m, s, y):
    return (w * _A(y[:, None] - m, s)).sum(1)


def _probability_rows(weights):
    if (not np.isfinite(weights).all() or (weights < 0.).any() or not weights.shape[-1]
            or not (weights > 0.).any(-1).all()):
        raise ValueError("mixture weights must be nonnegative, finite and have positive mass")
    with np.errstate(over="ignore", under="ignore"):
        total = weights.sum(-1, keepdims=True)
        scaled = weights / np.where(np.isfinite(total), 1., weights.max(-1, keepdims=True))
        p = scaled / scaled.sum(-1, keepdims=True)
    if np.any((weights > 0.) & (p == 0.)):
        raise ValueError("a positive mixture weight is not representable")
    return p


def _norm(members):
    out = []
    for w, m, s in members:
        w = np.asarray(w, dtype=np.float64)
        m, s = np.asarray(m, dtype=np.float64), np.asarray(s, dtype=np.float64)
        if w.ndim != 2 or w.shape != m.shape or w.shape != s.shape:
            raise ValueError("expected matching mixture arrays [rows, components]")
        empty = w == 0.
        out.append((_probability_rows(w), np.where(empty, 0.0, m), np.where(empty, 1.0, s)))
    return out


def decompose(members, pi=None) -> dict:
    from . import dist
    mem = _norm(members)
    M = len(mem)
    pi = np.full(M, 1.0 / M) if pi is None else np.asarray(pi, dtype=np.float64) / np.sum(pi)
    means = np.stack([(w * m).sum(1) for w, m, _ in mem])                          # [M, n]
    vars_ = np.stack([dist.gmm_var_np(dist._np_log_weights(w), m, s) for w, m, s in mem])
    mbar = pi @ means
    ale = pi @ vars_
    epi = pi @ (means - mbar) ** 2
    self_e = [_pair(*a, *a) for a in mem]
    dis = np.zeros(len(mbar))
    for i in range(M):
        for j in range(i + 1, M):
            dis += pi[i] * pi[j] * (_pair(*mem[i], *mem[j]) - 0.5 * (self_e[i] + self_e[j]))
    return {"mean": mbar, "aleatoric_var": ale, "epistemic_var": epi, "total_var": ale + epi,
            "crps_disagreement": dis}


class PITDiagnostics(NamedTuple):
    """One opt-in serving record, evaluated with its batch of calibrated laws."""
    values: dict | None


def calibrated_gain(pool, members, weights, y):
    """Weighted integral of squared CDF differences to the pool.

    The observation cancels from the difference of scores. A common central
    reference avoids subtracting two large, distant-observation scores.
    """
    from ._pit_crps import PITCRPSNumericalError
    individual = sum(w * m.crps(y) for w, m in zip(weights, members, strict=True))
    pooled = pool.crps(y)
    gain = individual - pooled
    if np.any(~np.isfinite(gain) | (gain < -1e-7 * np.maximum(individual, pooled))):
        raise PITCRPSNumericalError("unresolved calibrated disagreement")
    return np.maximum(gain, 0.)


def calibrated_rows(pool):
    """Law of total variance in log-return units, including each member's PIT map."""
    from ._mapped_moments import UnresolvedMoment
    from ._pit_crps import PITCRPSNumericalError
    try:
        means, variances = map(np.stack, zip(*(m.log_moments() for m in pool.members)))
        weights = np.asarray(pool.weights)
        mean = weights @ means
        within = weights @ variances
        with np.errstate(over="ignore", invalid="ignore"):
            between = weights @ (means - mean) ** 2
            total = within + between
        if not np.isfinite(total).all() or not np.isfinite(mean).all():
            raise UnresolvedMoment("log-return uncertainty exceeds precision")
        gain = calibrated_gain(pool, pool.members, weights, mean)
        fields = dict(mean=mean, aleatoric_var=within, epistemic_var=between,
                      total_var=total, crps_disagreement=gain)
        return [PITDiagnostics({k: float(v[i]) for k, v in fields.items()}) for i in range(pool.n)]
    except (UnresolvedMoment, PITCRPSNumericalError):
        # Isolate a numerical refusal, without substituting an uncalibrated law
        # or losing otherwise usable forecasts in the same request.
        if pool.n == 1:
            return [PITDiagnostics(None)]
        mid = pool.n // 2
        return calibrated_rows(pool.take(slice(0, mid))) + calibrated_rows(pool.take(slice(mid, None)))


def crps_terms(members, y):
    mem = _norm(members)
    y = np.asarray(y, dtype=np.float64)
    g = np.array([_abs_y(w, m, s, y).mean() for w, m, s in mem])
    M = len(mem)
    H = np.zeros((M, M))
    for i in range(M):
        for j in range(i, M):
            H[i, j] = H[j, i] = _pair(*mem[i], *mem[j]).mean()
    return g, H


def _simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.nonzero(u - css / (np.arange(len(v)) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0.0)


def crps_stack(members, y, *, ridge: float = 0.0, prior=None, iters: int = 2000) -> dict:
    g, H = crps_terms(members, y)
    M = len(g)
    prior = np.full(M, 1.0 / M) if prior is None else np.asarray(prior, dtype=np.float64)
    p = prior.copy()
    lr = 1.0 / (np.linalg.norm(H, 2) + 2 * ridge + 1e-12)          # 1 / Lipschitz constant of the gradient
    crps = lambda q: float(g @ q - 0.5 * q @ H @ q)                  # noqa: E731  the pool's CRPS (no penalty)
    obj = lambda q: crps(q) + ridge * float(((q - prior) ** 2).sum())   # noqa: E731
    for _ in range(iters):
        grad = g - H @ p + 2 * ridge * (p - prior)
        p = _simplex(p - lr * grad)
    return {"weights": p, "crps": crps(p), "crps_prior": crps(prior), "objective": obj(p),
            "member_crps": (g - 0.5 * np.diag(H)).tolist()}       # each member's own CRPS: E|X - y| - E|X - X'| / 2


class Hedge:
    def __init__(self, n_members: int, eta: float = 2.0):
        self.cum = np.zeros(n_members)
        self.eta = float(eta)

    def update(self, losses) -> np.ndarray:
        self.cum += np.asarray(losses, dtype=np.float64)
        return self.weights()

    def weights(self) -> np.ndarray:
        z = -self.eta * (self.cum - self.cum.min())
        w = np.exp(z)
        return w / w.sum()


def weighted_union(members, weights):
    """Linear pool of member mixtures with stacking / Hedge weights (instead of equal_weight_union_v1):
    members = [(w [n, k_m], mu, sigma), ...] -> one mixture (w [n, sum k], mu, sigma)."""
    mem = _norm(members)
    p = np.asarray(weights, dtype=np.float64)
    if p.shape != (len(mem),) or not mem:
        raise ValueError("weighted union needs one weight per member")
    p = _probability_rows(p)
    with np.errstate(under="ignore"):
        w = np.concatenate([pi * m[0] for pi, m in zip(p, mem)], 1)
    live = np.concatenate([(pi > 0.) & (m[0] > 0.) for pi, m in zip(p, mem)], 1)
    if np.any(live & (w == 0.)):
        raise ValueError("a positive pooled component weight is not representable")
    return w, np.concatenate([m[1] for m in mem], 1), np.concatenate([m[2] for m in mem], 1)
