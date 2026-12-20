"""Multi-horizon consistency of the forecast laws (1, 3, 6 ... bars).

- ``mixture_moments``: mean / variance of a mixture (torch).
- ``termstruct_penalty``: training regulariser over the Q queries of a row (opt-in ``train.w_termstruct``):
  variance in RETURN units (standardised variance * scale^2) must not fall with the horizon beyond a mean-reversion
  allowance eta (Var(h_j) >= eta * Var(h_i) for h_i < h_j at the SAME delay d), squared hinge, averaged over valid
  ordered pairs.
- ``reconcile_variances``: post-hoc projection (pool-adjacent-violators) of per-horizon variances onto the
  non-decreasing cone, the least-squares reconciliation of a monotone term structure.
- ``non_crossing``: sorts quantile vectors (the monotone rearrangement of Chernozhukov et al. 2010).
"""
from __future__ import annotations

import numpy as np
import torch


def mixture_moments(logits, mu, sigma):
    from .models.tailguard import _active_parameters
    mu, sigma = _active_parameters(logits, mu, sigma)
    w = torch.softmax(logits, -1)
    m = (w * mu).sum(-1)
    v = (w * (sigma * sigma + (mu - m.unsqueeze(-1)).square())).sum(-1)
    return m, v.clamp_min(0.0)


def termstruct_penalty(logits, mu, sigma, horizons, valid, scale=None, *, eta: float = 0.9, delays=None):
    """logits/mu/sigma [B, Q, K], horizons [B, Q], valid [B, Q] bool, scale [B, Q] (return units), delays [B, Q]
    (only queries with the same delay are compared; None = all one delay) -> scalar."""
    keep = valid.unsqueeze(-1)
    _, v = mixture_moments(torch.where(keep, logits, 0.), torch.where(keep, mu, 0.), torch.where(keep, sigma, 1.))
    if scale is not None:
        scale = torch.where(valid, scale, 1.)
        v = v * scale * scale
    h = horizons.to(v.dtype)
    earlier = (h.unsqueeze(-1) < h.unsqueeze(-2)) & valid.unsqueeze(-1) & valid.unsqueeze(-2)   # [B, i, j]: h_i < h_j
    if delays is not None:
        d = delays.to(v.dtype).expand_as(v)
        earlier = earlier & (d.unsqueeze(-1) == d.unsqueeze(-2))
    gap = torch.relu(eta * v.unsqueeze(-1) - v.unsqueeze(-2))
    n = earlier.sum().clamp_min(1)
    return (gap * gap * earlier).sum() / n


def reconcile_variances(v):
    from .isotonic import pava
    v = np.asarray(v, dtype=np.float64)
    return np.apply_along_axis(pava, -1, v)


def non_crossing(q):
    return np.sort(np.asarray(q, dtype=np.float64), axis=-1)
