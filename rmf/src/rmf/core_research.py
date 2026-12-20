"""Opt-in research cores. Nothing in the default path calls them.

* ``HurdleSignLaw`` (P1-04): one coherent law for strict down / exact zero / up and the magnitudes,
      F(y<0) = p- G-(y),  F(0) = p- + p0,  F(y>0) = p- + p0 + p+ G+(y),
  with p0 = 1 - p_move, p+ = p_move q_up, p- = p_move (1 - q_up) and G-/G+ the continuous pool ``G`` truncated to
  its own sign. Direction, flat, quantiles, mean, PIT and the mixed log score all come from this one F.
* ``GatedCDFLaw`` / ``fit_rel_gate`` (P1-06/08): F = (1 - g) F_SELF + g F_PEER, g in [0, 1] per row (g = 0 is exactly
  SELF); the gate per bin is shrunk paired proper-score evidence, 0 without support.
* ``energy_score`` / ``variogram_score`` / ``simulate_factor_paths`` (P2-01): joint-path scores and coherent
  scenarios (shared factor + idiosyncratic innovations; endpoints add up within every scenario).
* ``peer_marginal_value`` (P1-07): paired score gain of real peers over no-peer and placebo peers with a day-block
  bootstrap (all assets of one date resampled together).
* ``gradient_conflict`` / ``pcgrad`` (P1-03): per-loss gradient norms and cosine matrix on shared parameters; PCGrad
  projection as a research flag only.
* ``har_residual_log_scale`` (P1-01): log sigma = log sigma_HAR + bound * tanh(delta), delta zero-init -> HAR exactly.
* ``encoder_ablation_overrides`` (P1-02): the matched TCN-only / Transformer-only / joint arms as config overrides.
"""
from __future__ import annotations

import math

import numpy as np

_GRID = 4001
_TAIL = 1e-5


def _rows(x, n, name):
    x = np.asarray(x, dtype=np.float64)
    x = np.full(n, float(x)) if x.ndim == 0 else x
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"{name}: one finite value per row required")
    return x


def causal_zero_rate(outcome, key, asof, label_available, *, prior_rows: float = 20.0) -> np.ndarray:
    """Per row: exact-zero frequency of the same ``key`` (e.g. target|d|h) outcomes whose labels were available by
    the row's issue time (label_available <= asof), shrunk to 0 with ``prior_rows`` pseudo-rows; clipped to 0.999.
    The row's own and later outcomes never enter (causal)."""
    y = np.asarray(outcome, dtype=np.float64)
    k, a, la = np.asarray(key), np.asarray(asof), np.asarray(label_available)
    if not (y.ndim == 1 and k.shape == a.shape == la.shape == y.shape):
        raise ValueError("outcome, key, asof, label_available must be aligned 1-D arrays")
    if not (math.isfinite(prior_rows) and prior_rows > 0):
        raise ValueError("prior_rows must be > 0")
    if y.size and not np.all(la > a):
        raise ValueError("every label must mature after its issue (label_available > asof)")
    p0 = np.zeros(y.size)
    for g in np.unique(k):
        idx = np.flatnonzero(k == g)
        o = np.argsort(la[idx], kind="stable")
        known = np.isfinite(y[idx][o])
        cz = np.r_[0.0, np.cumsum((y[idx][o] == 0) & known)]
        cn = np.r_[0.0, np.cumsum(known)]
        n = np.searchsorted(la[idx][o], a[idx], side="right")
        p0[idx] = cz[n] / (cn[n] + prior_rows)
    return np.clip(p0, 0.0, 0.999)


class HurdleSignLaw:
    def __init__(self, pool, p_move, q_up):
        self.pool, self.n = pool, pool.n
        pm, qu = _rows(p_move, self.n, "p_move"), _rows(q_up, self.n, "q_up")
        if np.any((pm < 0) | (pm > 1) | (qu < 0) | (qu > 1)):
            raise ValueError("p_move and q_up must lie in [0, 1]")
        self.p0, self.p_up, self.p_down = 1.0 - pm, pm * qu, pm * (1.0 - qu)
        self.g0 = np.clip(pool.cdf(np.zeros(self.n)), 1e-300, 1.0 - 1e-16)    # G(0): mass of G below zero

    def probabilities(self):
        """(strict down, exact zero, up); they sum to one exactly."""
        return self.p_down, self.p0, self.p_up

    def cdf(self, x):
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), (self.n,))
        g = self.pool.cdf(x)
        neg = self.p_down * np.minimum(g / self.g0, 1.0)
        pos = self.p_up * np.clip((g - self.g0) / (1.0 - self.g0), 0.0, 1.0)
        return np.where(x < 0, neg, self.p_down + self.p0 + pos)

    def cdf_left(self, x):
        """F(x-): differs from F(x) only at the atom x = 0."""
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), (self.n,))
        return np.where(x == 0, self.p_down, self.cdf(x))

    def nll(self, y):
        """Mixed log score (counting measure at 0 + Lebesgue): -log p0 on 0, -log p_sign - log g(y) / side mass else."""
        y = _rows(y, self.n, "y")
        lg = self.pool.logpdf(np.where(y == 0, 1e-12, y))
        with np.errstate(divide="ignore"):
            up = -np.log(self.p_up) - lg + np.log1p(-self.g0)
            dn = -np.log(self.p_down) - lg + np.log(self.g0)
            return np.where(y == 0, -np.log(self.p0), np.where(y > 0, up, dn))

    def pit(self, y, seed: int = 0):
        """Randomized on the atom, F(y-) + V (F(y) - F(y-)), V from a reproducible seed."""
        y = _rows(y, self.n, "y")
        v = np.random.default_rng(seed).random(self.n)
        lo, hi = self.cdf_left(y), self.cdf(y)
        return lo + v * (hi - lo)

    def quantile(self, level):
        """Generalised inverse; levels inside [p-, p- + p0] give the atom's plateau 0."""
        u = _rows(level, self.n, "level")
        if np.any((u <= 0) | (u >= 1)):
            raise ValueError("levels must lie in (0, 1)")
        neg = np.where(self.p_down > 0, u / np.maximum(self.p_down, 1e-300) * self.g0, 0.5)
        pos = np.where(self.p_up > 0, self.g0 + (u - self.p_down - self.p0) / np.maximum(self.p_up, 1e-300)
                       * (1.0 - self.g0), 0.5)
        tgt = np.clip(np.where(u < self.p_down, neg, pos), 1e-12, 1 - 1e-12)
        q = self.pool.quantiles_rows(tgt[:, None])[:, 0]
        return np.where(u < self.p_down, np.minimum(q, 0.0),
                        np.where(u <= self.p_down + self.p0, 0.0, np.maximum(q, 0.0)))

    def _grid(self, y=None):
        lo = self.pool.quantiles_rows(np.full((self.n, 1), _TAIL))[:, 0]
        hi = self.pool.quantiles_rows(np.full((self.n, 1), 1 - _TAIL))[:, 0]
        if y is not None:
            lo, hi = np.minimum(lo, y), np.maximum(hi, y)
        lo, hi = np.minimum(lo, -1e-12), np.maximum(hi, 1e-12)
        t = np.linspace(0.0, 1.0, _GRID)
        return lo[:, None] + (hi - lo)[:, None] * t[None, :]

    def _cdf_grid(self, xs):
        return np.column_stack([self.cdf(xs[:, j]) for j in range(xs.shape[1])])

    def mean(self):
        """E[Y] = integral of (1 - F) over x > 0 minus integral of F over x < 0 (numerical, bounded grid)."""
        xs = self._grid()
        F = self._cdf_grid(xs)
        integrand = np.where(xs >= 0, 1.0 - F, -F)
        return np.trapezoid(integrand, xs, axis=1)

    def crps(self, y):
        y = _rows(y, self.n, "y")
        xs = self._grid(y)
        F = self._cdf_grid(xs)
        return np.trapezoid((F - (xs >= y[:, None])) ** 2, xs, axis=1)


class GatedCDFLaw:
    """F = (1 - g) F_self + g F_peer per row; g = 0 returns SELF exactly (cdf, pdf, quantile)."""

    def __init__(self, self_law, peer_law, g):
        if self_law.n != peer_law.n:
            raise ValueError("SELF and peer laws need the same rows")
        self.s, self.p, self.n = self_law, peer_law, self_law.n
        self.g = _rows(g, self.n, "gate")
        if np.any((self.g < 0) | (self.g > 1)):
            raise ValueError("gate must lie in [0, 1]")

    def cdf(self, x):
        fs = self.s.cdf(x)
        return np.where(self.g == 0, fs, (1 - self.g) * fs + self.g * self.p.cdf(x))

    def nll(self, y):
        a, b = -self.s.nll(y), -self.p.nll(y)
        with np.errstate(divide="ignore"):
            mix = np.logaddexp(np.log1p(-np.minimum(self.g, 1 - 1e-16)) + a, np.log(np.maximum(self.g, 1e-300)) + b)
        return -np.where(self.g == 0, a, np.where(self.g == 1, b, mix))

    def pit(self, y):
        return self.cdf(y)


def fit_rel_gate(score_self, score_peer, bins, dates, *, prior_days: float = 20.0, g_max: float = 1.0,
                 min_days: int = 21) -> dict:
    """Gate per bin from paired OOF proper scores (lower = better). Per bin: the day-mean gain
    d = mean_day(score_self - score_peer); its t statistic over independent days; gate = g_max * clip(t-shrunk
    gain / |gain|, 0, 1) * D / (D + prior_days). No improvement, fewer than ``min_days`` days, or a non-positive
    gain -> 0 (SELF). Unknown bins at serving -> 0."""
    s0, s1 = np.asarray(score_self, float), np.asarray(score_peer, float)
    b, dt = np.asarray(bins), np.asarray(dates)
    if not (s0.shape == s1.shape == b.shape == dt.shape) or not np.isfinite(s0).all() or not np.isfinite(s1).all():
        raise ValueError("aligned finite paired scores, bins and dates required")
    out = {}
    for k in np.unique(b):
        m = b == k
        days, inv = np.unique(dt[m], return_inverse=True)
        D = days.size
        gain = np.bincount(inv, s0[m] - s1[m]) / np.bincount(inv)
        if D < min_days or gain.mean() <= 0:
            out[k.item() if hasattr(k, "item") else k] = 0.0
            continue
        t = gain.mean() / (gain.std(ddof=1) / math.sqrt(D) + 1e-300)
        js = max(0.0, 1.0 - 1.645 ** 2 / t ** 2)            # positive-part shrinkage at the one-sided 5 % value
        out[k.item() if hasattr(k, "item") else k] = float(g_max * js * D / (D + prior_days))
    return out


def gate_for(gates: dict, bins) -> np.ndarray:
    return np.array([float(gates.get(k.item() if hasattr(k, "item") else k, 0.0)) for k in np.asarray(bins)])


def energy_score(samples, y) -> float:
    """ES = E||X - y|| - 0.5 E||X - X'|| for path samples [S, T] and one realised path [T]."""
    X, y = np.asarray(samples, float), np.asarray(y, float)
    if X.ndim != 2 or y.shape != (X.shape[1],):
        raise ValueError("samples [S, T] and a path [T] required")
    a = np.linalg.norm(X - y, axis=1).mean()
    b = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2).mean()
    return float(a - 0.5 * b)


def variogram_score(samples, y, p: float = 0.5) -> float:
    """VS_p = sum_{i<j} (|y_i - y_j|^p - E|X_i - X_j|^p)^2 (Scheuerer & Hamill)."""
    X, y = np.asarray(samples, float), np.asarray(y, float)
    if X.ndim != 2 or y.shape != (X.shape[1],):
        raise ValueError("samples [S, T] and a path [T] required")
    i, j = np.triu_indices(y.size, 1)
    ey = np.abs(y[i] - y[j]) ** p
    ex = (np.abs(X[:, i] - X[:, j]) ** p).mean(0)
    return float(np.sum((ey - ex) ** 2))


def simulate_factor_paths(sigma_steps, beta, *, factor_sigma, n_samples: int, seed: int = 0):
    """Coherent increment scenarios: dr_j = beta f_j + e_j, f ~ N(0, factor_sigma_j^2), e ~ N(0, sigma_j^2).
    Returns cumulative paths [S, T]; R(d, h) = path[d + h - 1] - path[d - 1] adds up within every scenario."""
    sig, fs = np.asarray(sigma_steps, float), np.asarray(factor_sigma, float)
    if sig.ndim != 1 or fs.shape != sig.shape or np.any(sig < 0) or np.any(fs < 0):
        raise ValueError("non-negative per-step sigmas of one length required")
    rng = np.random.default_rng(seed)
    dr = beta * rng.standard_normal((n_samples, sig.size)) * fs + rng.standard_normal((n_samples, sig.size)) * sig
    return np.cumsum(dr, axis=1)


def peer_marginal_value(score_no_peer, score_peer, score_placebo, dates, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Day-block bootstrap of the paired gains (lower score = better): real peers vs no peer and vs placebo peers.
    A peer set is useful only if both upper 95 % bounds of (peer - baseline) are below zero."""
    s0, s1, s2 = (np.asarray(x, float) for x in (score_no_peer, score_peer, score_placebo))
    days, inv = np.unique(np.asarray(dates), return_inverse=True)
    cnt = np.bincount(inv)
    d_np = np.bincount(inv, s1 - s0) / cnt
    d_pl = np.bincount(inv, s1 - s2) / cnt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, days.size, (n_boot, days.size))
    out = {}
    for name, d in (("vs_no_peer", d_np), ("vs_placebo", d_pl)):
        bs = d[idx].mean(1)
        out[name] = {"mean": float(d.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975))}
    out["useful"] = bool(out["vs_no_peer"]["hi"] < 0 and out["vs_placebo"]["hi"] < 0)
    out["days"] = int(days.size)
    return out


def gradient_conflict(losses: dict, params) -> dict:
    """Per-loss gradient norms and the cosine matrix on the shared ``params`` (torch). Debug sampling only."""
    import torch
    params = [p for p in params if p.requires_grad]
    names, flat = list(losses), []
    for k in names:
        gs = torch.autograd.grad(losses[k], params, retain_graph=True, allow_unused=True)
        flat.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                               for g, p in zip(gs, params)]).detach())
    G = torch.stack(flat)
    nrm = G.norm(dim=1)
    cos = (G @ G.T) / (nrm[:, None] * nrm[None, :]).clamp_min(1e-30)
    return {"names": names, "norm": nrm.tolist(), "cosine": cos.tolist(),
            "zero_frac": [(g == 0).float().mean().item() for g in G]}


def pcgrad(grads):
    """PCGrad (Yu et al. 2020) on flat per-task gradients [K, P]: project each onto the normal plane of every
    conflicting other (fixed order, deterministic). Research flag only; returns the summed gradient."""
    G = grads.clone()
    for i in range(G.shape[0]):
        for j in range(grads.shape[0]):
            if i != j:
                dot = G[i] @ grads[j]
                if dot < 0:
                    G[i] = G[i] - dot / grads[j].pow(2).sum().clamp_min(1e-30) * grads[j]
    return G.sum(0)


def har_residual_log_scale(log_sigma_har, delta, bound: float = 0.5):
    """log sigma = log sigma_HAR + bound * tanh(delta): delta = 0 (zero init) gives the HAR scale exactly; the bound
    caps the deep residual at exp(+-bound). Works on numpy arrays and torch tensors."""
    if not bound > 0:
        raise ValueError("bound must be > 0")
    try:
        import torch
        if isinstance(delta, torch.Tensor):
            return log_sigma_har + bound * torch.tanh(delta)
    except ImportError:                                   # pragma: no cover
        pass
    return np.asarray(log_sigma_har, float) + bound * np.tanh(np.asarray(delta, float))


ENCODER_ABLATION_ARMS = ("joint", "tcn_only", "transformer_only")


def encoder_ablation_overrides(arm: str) -> dict:
    """Config overrides of the matched encoder ablation (outside the Full Hybrid preset, which requires the
    transformer scale encoder): joint = TCN state encoder + Transformer scale encoder; tcn_only = no scale encoder;
    transformer_only = the scale encoder with the patch state encoder in place of the TCN."""
    if arm == "joint":
        return {"net.encoder": "tcn", "net.scale_encoder": "transformer"}
    if arm == "tcn_only":
        return {"net.encoder": "tcn", "net.scale_encoder": "none"}
    if arm == "transformer_only":
        return {"net.encoder": "patch", "net.scale_encoder": "transformer"}
    raise ValueError(f"arm must be one of {ENCODER_ABLATION_ARMS}")
