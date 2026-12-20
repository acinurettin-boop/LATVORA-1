"""Training-objective options for the neural trainer and REL stage C.  Every key defaults to the release behaviour, is hash-neutral at its
default and is left out of an artifact's ``configs["train"]`` there, so a default training is bit-identical to the code
before the keys existed.  None of the options is measured; each is a candidate for the end-of-round measurement.

Scale space of the loss (``train.loss_scale``; G3)
-------------------------------------------------
The mixture is a density of ``z = y / (b_model * scale_mult)`` (``b_model`` = the batch scale ``vol_k * sqrt(h)`` of the
model's own volatility estimator, ``scale_mult`` = the family-D scale term).  ``"model"`` (default, the release loss)
takes the loss in the standardisation ``y / b_model``::

    NLL_model  = NLL_GMM(z) + log(scale_mult)        CRPS_model = scale_mult * CRPS_GMM(z)

Selection scores the CRPS in the volatility standardisation ``y / b_ref`` (``trainer.protocol_scale``:
``vol_ref_k * sqrt(h)``, the close-return reference of a stream whose features use another estimator, e.g. Yang-Zhang;
``b_ref = b_model`` for the close estimator).  ``"reference"`` takes the loss in that standardisation: with
``r = b_model / b_ref`` and ``a = scale_mult * r``::

    NLL_ref  = NLL_GMM(z) + log(a)   = NLL_model + log(r)
    CRPS_ref = a * CRPS_GMM(z)       = r * CRPS_model

(a positive rescaling of a Gaussian mixture is exact: the CRPS of ``y / b_ref`` under the mixture rescaled by ``a`` is
``a * CRPS_GMM(z)``, its log density gains ``-log(a)``; ``tests/test_loss_options.py``).  ``r`` is a function of the
features at the as-of only (``vol_k`` and ``vol_ref_k`` of the anchor bar, both point-in-time; ``h`` cancels), never of a
label or of a parameter: it is computed in float64 outside the graph, so ``log(r)`` is a constant of the objective (the
NLL gradient is unchanged) and the only change of the gradient is the CRPS factor ``r`` -- a per-(row, query) reweighting
of the CRPS term.  A learned scale can therefore not move the weight of its own row.  Guard: ``r`` is clamped to
``[1 / train.loss_ref_ratio_max, train.loss_ref_ratio_max]`` (default 4.0, the bounds of ``calibration.stack_mult_bounds``);
where ``b_ref`` or ``b_model`` is not a positive finite number (a row selection does not score) ``r = 1``, i.e. the row
keeps its model-scale loss.  For the close estimator ``r = 1`` exactly and ``"reference"`` trains bit for bit like
``"model"`` (only the config hash differs).  REL stage C (``relational.data_loss``) uses the same ``r`` (cached per row
by ``relational.base_cache``) and the same two formulas.

Brier term on ``p_up`` (``train.w_brier``; E1)
---------------------------------------------
``per += w_brier * (P(Y > 0) - 1[y > 0])^2`` with ``P(Y > 0)`` from the same mixture (``dist.gmm_brier_up``; the
forecast's ``p_up``).  Proper for the binary up event, differentiable, scale-free (unchanged by ``train.loss_scale``).
Default 0: the term is not computed at all.  In REL stage C the base mixture is frozen and the relational term moves only
the scale, which does not change ``P(Y > 0)``: the term is a constant of the stage-C objective and is not evaluated there.
``train.w_nll`` / ``train.w_crps`` (the 1 / 1 mixture of the release) are the older keys of the same loss.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

LOSS_SCALES = ("model", "reference")                 # train.loss_scale
# the train.* keys of this module with their defaults (= the release loss); hash-neutral and artifact-neutral there
LOSS_DEFAULTS = {"loss_scale": "model", "loss_ref_ratio_max": 4.0, "w_brier": 0.0}
ROBUST_NLL_DEFAULTS = {"nll_soft_cap": 0.0, "nll_tail_tau": 2.0}


class LossOptionError(ValueError):
    pass


def loss_options(tcfg: Mapping) -> dict:
    """``{"loss_scale", "ref_max", "w_brier"}`` of a train section (a section without the keys reads as the defaults);
    ``ref_max`` is ``None`` under ``loss_scale="model"`` (no ratio is computed) and the clamp bound otherwise."""
    scale = str(tcfg.get("loss_scale", LOSS_DEFAULTS["loss_scale"]))
    rmax = float(tcfg.get("loss_ref_ratio_max", LOSS_DEFAULTS["loss_ref_ratio_max"]))
    wb = float(tcfg.get("w_brier", LOSS_DEFAULTS["w_brier"]))
    if scale not in LOSS_SCALES:
        raise LossOptionError(f"train.loss_scale must be one of {LOSS_SCALES}, got {scale!r}")
    if not (math.isfinite(rmax) and rmax >= 1.0):
        raise LossOptionError(f"train.loss_ref_ratio_max must be a finite number >= 1, got {rmax!r}")
    if not (math.isfinite(wb) and wb >= 0.0):
        raise LossOptionError(f"train.w_brier must be a finite number >= 0, got {wb!r}")
    return {"loss_scale": scale, "ref_max": rmax if scale == "reference" else None, "w_brier": wb}


def robust_nll_options(tcfg: Mapping) -> dict:
    """``{"nll_soft_cap", "nll_tail_tau"}`` validated from a train section."""
    ncap = float(tcfg.get("nll_soft_cap", ROBUST_NLL_DEFAULTS["nll_soft_cap"]))
    ntau = float(tcfg.get("nll_tail_tau", ROBUST_NLL_DEFAULTS["nll_tail_tau"]))
    if not (math.isfinite(ncap) and ncap >= 0.0):
        raise LossOptionError(f"train.nll_soft_cap must be a finite number >= 0, got {ncap!r}")
    if not (math.isfinite(ntau) and ntau > 0.0):
        raise LossOptionError(f"train.nll_tail_tau must be a finite number > 0, got {ntau!r}")
    _check_tail_scale(ncap, ntau)
    return {"nll_soft_cap": ncap, "nll_tail_tau": ntau}


def _check_tail_scale(soft_cap: float, tau: float) -> None:
    if soft_cap > 0.0 and tau <= 0.5:
        raise LossOptionError("train.nll_tail_tau must be > 0.5 when train.nll_soft_cap > 0: "
                              "the extreme-residual log-scale derivative 1 - 2*tau must be negative")


def temper_nll_z(nll_z, soft_cap: float, tau: float):
    """Smooth C^1 Student-t-like logarithmic tail on z-space GMM NLL above ``soft_cap``.

    * Identity for ``nll_z <= soft_cap`` (exact GMM NLL on the entire normal body);
    * Strictly increasing everywhere with ``phi'(c-) = phi'(c+) = 1``;
    * Applied before adding linear ``log(scale_mult)``. For fixed Gaussian-mixture
      parameters and a diverging residual the scale score tends to ``1 - 2*tau``.
      Active tempering requires ``tau > 1/2``: below that threshold narrowing an
      already inadequate scale lowers the surrogate; at the boundary its outward
      scale gradient vanishes asymptotically. The transformed Gaussian tail
      kernel ``exp(-phi(nll_z)) ~ |z|**(-2*tau)`` is integrable only above it.

    This is a robust training surrogate, not a normalized Student-t likelihood
    or a proper GMM log score in the modified tail. Its numerical reduction is
    not evidence of better fitting; evaluation uses the unmodified density NLL.
    """
    if soft_cap <= 0.0:
        return nll_z
    if not (math.isfinite(soft_cap) and math.isfinite(tau)):
        raise LossOptionError("active NLL tempering needs finite soft_cap and tau")
    _check_tail_scale(soft_cap, tau)
    import torch

    t = float(tau)
    cap = float(soft_cap)
    limit = torch.finfo(nll_z.dtype).max
    if cap >= limit:
        return nll_z
    # An unusually large finite configuration scalar must not become inf when
    # it is converted to the tensor dtype.
    if t > limit:
        return temper_nll_z(nll_z.double(), cap, t).to(nll_z.dtype)
    excess = (nll_z - cap).clamp_min(0.0)
    if t < 1.0:
        # For the admitted range 1/2 < tau < 1, excess/tau can overflow even
        # though tau*log1p(excess/tau) and its derivative are representable.
        large = excess > limit * t
        regular = torch.where(large, torch.zeros_like(excess), excess)
        big = torch.where(large, excess, torch.ones_like(excess))
        tail = torch.where(large, torch.log(big) - math.log(t) + torch.log1p(t / big),
                           torch.log1p(regular / t))
    else:
        tail = torch.log1p(excess / t)
    return torch.where(nll_z > cap, cap + t * tail, nll_z)


def reference_ratio_raw(prepared, batch: Mapping, h_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(r f64[B,Q], ok bool[B,Q])``: ``r = b_model / b_ref`` before the clamp (module docstring), ``1`` where ``ok`` is
    False (``b_model`` or ``b_ref`` not a positive finite number).  Point-in-time: reads the batch scale and
    ``trainer.protocol_scale`` (the reference volatility of the stream's last bar available at the as-of) only."""
    from .trainer import protocol_scale              # trainer imports this module

    b_model = np.asarray(batch["scale"], dtype=np.float64)
    b_ref = np.asarray(protocol_scale(prepared, batch, h_q, b_model), dtype=np.float64)
    ok = np.isfinite(b_model) & np.isfinite(b_ref) & (b_model > 0) & (b_ref > 0)
    r = np.where(ok, b_model / np.where(ok, b_ref, 1.0), 1.0)
    return r, ok


def clamp_ratio(r: np.ndarray, ratio_max: float) -> np.ndarray:
    """``r`` clamped to ``[1 / ratio_max, ratio_max]`` (float64)."""
    return np.clip(np.asarray(r, dtype=np.float64), 1.0 / float(ratio_max), float(ratio_max))


def reference_ratio(prepared, batch: Mapping, h_q: np.ndarray, ratio_max: float) -> np.ndarray:
    """The clamped ratio ``r f64[B,Q]`` of ``train.loss_scale="reference"``."""
    r, _ = reference_ratio_raw(prepared, batch, h_q)
    return clamp_ratio(r, ratio_max)


def ratio_summary(r_raw: np.ndarray, ok: np.ndarray, valid: np.ndarray, ratio_max: float) -> dict:
    """Diagnostic of the ratio on the valid cells (``valid`` = label valid): count, cells without a reference
    (``r = 1``), min / median / max of the unclamped ratio and the number of cells the clamp moves."""
    v = np.asarray(valid, dtype=bool)
    use = v & np.asarray(ok, dtype=bool)
    x = np.asarray(r_raw, dtype=np.float64)[use]
    lo, hi = 1.0 / float(ratio_max), float(ratio_max)
    out = {"cells": int(v.sum()), "no_reference": int((v & ~np.asarray(ok, dtype=bool)).sum()),
           "clamped": int(((x < lo) | (x > hi)).sum()), "ratio_max": float(ratio_max)}
    if x.size:
        out.update(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))
    return out
