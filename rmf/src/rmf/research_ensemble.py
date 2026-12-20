"""Research-only convex mixture of normalized probabilistic forecasts.

Both component forecasts MUST be in identical standardized target units (the
same causal protocol reference volatility, delay and forecast horizon). For
example, convert each model's mu/sigma from its native effective scale to
protocol z-space before calling this function. No fit, future data or trading
decision is performed here. Existing production artifact schemas are unchanged.
"""
from __future__ import annotations

import math
import numpy as np
from .dist import _np_log_softmax


def blend_gaussian_mixtures(neural: tuple[np.ndarray, np.ndarray, np.ndarray],
                            har: tuple[np.ndarray, np.ndarray, np.ndarray],
                            *, har_weight: float = 0.5
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one normalized GMM with total weight (1-w)*neural + w*HAR.

    Inputs: (unnormalized logits, means, strictly-positive component sigmas).
    A logit of -inf represents an absent component. Each row needs positive mass.
    Each input must be [..., K] and have identical leading shape [...]. A zero
    or unit blend weight is EXACTLY the corresponding input, without rounding.
    This is not calibrated PnL, a profit signal or a sealed model-selection gate.
    """
    if not math.isfinite(float(har_weight)) or not 0 <= float(har_weight) <= 1:
        raise ValueError("har_weight must be finite in [0,1]")
    predictions = []
    for name, triple in (("neural", neural), ("har", har)):
        if len(triple) != 3:
            raise ValueError(f"{name} requires logits, mu, sigma")
        lg, mu, sg = (np.asarray(a, dtype=np.float64) for a in triple)
        if lg.ndim < 1 or lg.shape[-1] == 0 or lg.shape != mu.shape or lg.shape != sg.shape:
            raise ValueError(f"{name} components must share [..., K] shapes")
        finite = np.isfinite(lg)
        if not ((finite | np.isneginf(lg)).all() and finite.any(axis=-1).all()):
            raise ValueError(f"{name} requires valid logits with positive mass in each row")
        if not (np.isfinite(mu).all() and (np.isfinite(sg) & (sg > 0)).all()):
            raise ValueError(f"{name} requires finite means and positive finite sigma")
        predictions.append((lg, mu, sg))
    (lg_a, mu_a, sg_a), (lg_b, mu_b, sg_b) = predictions
    if lg_a.shape[:-1] != lg_b.shape[:-1]:
        raise ValueError("mixtures must share the same batch and query dimensions")
    if har_weight == 0:
        return (lg_a.copy(), mu_a.copy(), sg_a.copy())
    if har_weight == 1:
        return (lg_b.copy(), mu_b.copy(), sg_b.copy())
    a = _np_log_softmax(lg_a) + math.log1p(-har_weight)
    b = _np_log_softmax(lg_b) + math.log(har_weight)
    return (np.concatenate((a, b), axis=-1),
            np.concatenate((mu_a, mu_b), axis=-1),
            np.concatenate((sg_a, sg_b), axis=-1))
