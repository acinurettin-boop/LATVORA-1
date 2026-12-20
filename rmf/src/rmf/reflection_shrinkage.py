"""Experimental sign-confidence shrinkage for Gaussian mixture forecasts.

This transform preserves the absolute-value distribution exactly, and maps
P(X>0) to (1-2*alpha)*P(X>0)+alpha for continuous mixtures. It is opt-in:
do not enable without resolution/horizon-specific chronological validation.
"""
import numpy as np
from .dist import _np_log_softmax


def reflect_mixture(logits, loc, scale, alpha):
    """Return a mixture of X and -X; alpha in [0, 0.5].

    Inputs share shape (..., K); alpha broadcasts to (...). Inactive
    components may have -inf logits. Active parameters must be finite and
    scales strictly positive. All-zero alpha leaves the mixture unchanged.
    """
    l, m, s = (np.asarray(x, dtype=np.float64) for x in (logits, loc, scale))
    if l.ndim < 1 or l.shape[-1] == 0 or l.shape != m.shape or l.shape != s.shape:
        raise ValueError("mixture arrays must have the same nonempty component shape")
    if np.any(~np.isfinite(l) & (l != -np.inf)):
        raise ValueError("logits must be finite or -inf")
    active = l != -np.inf
    if np.any(~active.any(axis=-1)):
        raise ValueError("each mixture needs at least one active component")
    if np.any(active & (~np.isfinite(m) | ~np.isfinite(s) | (s <= 0))):
        raise ValueError("invalid active mixture parameters")
    a = np.broadcast_to(np.asarray(alpha, dtype=np.float64), l.shape[:-1])
    if np.any(~np.isfinite(a) | (a < 0) | (a > .5)):
        raise ValueError("alpha must be finite and in [0, 0.5]")
    if not np.any(a):
        return l, m, s
    # Canonicalize inactive parameters, so downstream arithmetic cannot
    # encounter an invalid value even if it does not mask structural zeros.
    m = np.where(active, m, 0.)
    s = np.where(active, s, 1.)
    lw = _np_log_softmax(l)
    log_a = np.full(a.shape, -np.inf, dtype=np.float64)
    np.log(a, out=log_a, where=a > 0)
    return (
        np.concatenate((lw + np.log1p(-a)[..., None],
                        lw + log_a[..., None]), axis=-1),
        np.concatenate((m, -m), axis=-1),
        np.concatenate((s, s), axis=-1),
    )